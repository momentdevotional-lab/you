"""Train the Rust-compatible Don't Care AI Transformer on Colab GPU (or CPU).

Features:
- Presets: --preset micro | small | 150m (150m matches config/dcai23m.toml)
- Trains (or reuses) a ByteLevel BPE tokenizer (8192 vocab)
- Masks prompt tokens (-100) so loss is computed on assistant answers only
- Batched validation loss every --eval-every steps, logged to train_log.jsonl with fsync
- Saves best.pt whenever validation loss improves + optional early stopping
- Optional --drive-dir mirrors best.pt, last.pt, tokenizer.json, and train_log.jsonl
"""
import argparse
import json
import os
import random
import shutil
import time
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from model150m import DCAI150M, PRESETS, rust_export_param_count


def mirror_to_drive(src_path, drive_dir):
    if not drive_dir or not os.path.exists(src_path):
        return
    os.makedirs(drive_dir, exist_ok=True)
    dst = os.path.join(drive_dir, os.path.basename(src_path))
    tmp = dst + ".tmp"
    shutil.copy2(src_path, tmp)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="micro",
                    help="Model size preset (default: micro for ~1.2k rows; use 150m for large datasets)")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drive-dir", default=None, help="Optional Google Drive backup folder")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="Stop after N consecutive evals without val improvement (0=disabled)")
    ap.add_argument("--tokenizer", default=None, help="Existing tokenizer.json to reuse")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = dict(PRESETS[a.preset])
    if a.ctx > cfg["ctx"]:
        raise SystemExit(f"--ctx ({a.ctx}) exceeds preset {a.preset} max ctx ({cfg['ctx']})")

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    def load_jsonl(path):
        out = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    rows = []
    for fn in a.data:
        rows.extend(load_jsonl(fn))
    val_rows = load_jsonl(a.val) if a.val else []

    if not rows:
        raise SystemExit("No training rows loaded.")

    tok_path = os.path.join(a.out, "tokenizer.json")
    fixed = a.tokenizer or tok_path
    if a.resume and not os.path.exists(fixed):
        raise SystemExit("Resume requires the original tokenizer.json")

    if os.path.exists(fixed):
        tok = Tokenizer.from_file(fixed)
        if os.path.abspath(fixed) != os.path.abspath(tok_path):
            shutil.copy2(fixed, tok_path)
    else:
        texts = [r["prompt"] + "\n" + r["response"] for r in rows]
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(
            texts,
            trainers.BpeTrainer(
                vocab_size=cfg["vocab"],
                special_tokens=["<unk>", "<eos>", "<pad>"],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            ),
        )
        tok.save(tok_path)

    if tok.get_vocab_size() > cfg["vocab"]:
        raise SystemExit(f"Tokenizer vocab {tok.get_vocab_size()} exceeds model vocab {cfg['vocab']}")
    mirror_to_drive(tok_path, a.drive_dir)

    EOS, PAD = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")

    def encode(data_rows):
        seqs = []
        for r in data_rows:
            p = tok.encode(r["prompt"] + "\n").ids
            q = tok.encode(r["response"]).ids + [EOS]
            if len(p) + len(q) <= a.ctx:
                seqs.append((p + q, [-100] * len(p) + q))
        return seqs

    seqs = encode(rows)
    val_seqs = encode(val_rows)
    if not seqs:
        raise SystemExit("All training sequences exceeded --ctx; increase --ctx.")

    try:
        import torch_xla.core.xla_model as xm
        has_tpu = True
    except ImportError:
        xm = None
        has_tpu = False

    if has_tpu:
        dev = xm.xla_device()
        use_amp = False
    elif torch.cuda.is_available():
        dev = "cuda"
        use_amp = True
    else:
        dev = "cpu"
        use_amp = False

    model = DCAI150M(cfg).to(dev)
    pt_params = sum(p.numel() for p in model.parameters())
    rs_params = rust_export_param_count(cfg)
    print(
        f"preset={a.preset} dev={dev} tpu={has_tpu} PyTorch_params={pt_params:,} "
        f"Rust_export_params={rs_params:,} train_seqs={len(seqs)}/{len(rows)} "
        f"val_seqs={len(val_seqs)}/{len(val_rows)} vocab={tok.get_vocab_size()}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, min(50, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.1, 1.0 - s / max(1, a.steps))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def make_batch(pick):
        m = max(len(i) for i, _ in pick)
        X = torch.full((len(pick), m), PAD, dtype=torch.long)
        Y = torch.full((len(pick), m), -100, dtype=torch.long)
        for j, (i, l) in enumerate(pick):
            X[j, : len(i) - 1] = torch.tensor(i[:-1], dtype=torch.long)
            Y[j, : len(l) - 1] = torch.tensor(l[1:], dtype=torch.long)
        return X.to(dev), Y.to(dev)

    def eval_val():
        if not val_seqs:
            return None
        model.eval()
        losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            for i in range(0, len(val_seqs), a.batch):
                chunk = val_seqs[i : i + a.batch]
                _, lv = model(*make_batch(chunk))
                losses.append(lv.item() * len(chunk))
        model.train()
        return sum(losses) / len(val_seqs)

    def save_ckpt(obj, name, mirror=False):
        path = os.path.join(a.out, name)
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)
        if mirror:
            mirror_to_drive(path, a.drive_dir)

    start = 0
    best_val = float("inf")
    bad_evals = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        start = int(ck["step"])
        best_val = float(ck.get("best_val", float("inf")))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            if use_amp and "scaler" in ck:
                scaler.load_state_dict(ck["scaler"])
        random.seed(a.seed + start)
        print(f"RESUMED from step {start} (best_val={best_val:.4f})", flush=True)

    log_path = os.path.join(a.out, "train_log.jsonl")
    t0 = time.time()
    model.train()
    with open(log_path, "a", encoding="utf-8") as log_f:
        for step in range(start + 1, a.steps + 1):
            pick = random.sample(seqs, min(a.batch, len(seqs)))
            X, Y = make_batch(pick)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(X, Y)
            opt.zero_grad(set_to_none=True)
            if has_tpu:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                xm.optimizer_step(opt, barrier=True)
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            rec = {"step": step, "loss": round(loss.item(), 4)}
            do_eval = val_seqs and (step == 1 or step % a.eval_every == 0 or step == a.steps)
            if do_eval:
                vloss = eval_val()
                rec["val"] = round(vloss, 4)
                if vloss < best_val:
                    best_val = vloss
                    bad_evals = 0
                    save_ckpt(
                        {"model": {k: v.detach().half().cpu() for k, v in model.state_dict().items()}, "cfg": cfg, "step": step, "best_val": best_val, "dtype": "fp16"},
                        "best.pt",
                        mirror=True,
                    )
                    print(f"BEST step={step} loss={loss.item():.4f} val={vloss:.4f}", flush=True)
                else:
                    bad_evals += 1

            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if step % a.eval_every == 0 or step == a.steps:
                os.fsync(log_f.fileno())
                mirror_to_drive(log_path, a.drive_dir)

            if step % max(10, a.eval_every) == 0 or step == a.steps:
                elapsed = time.time() - t0
                msg = f"step {step}/{a.steps} loss={rec['loss']:.4f}"
                if "val" in rec:
                    msg += f" val={rec['val']:.4f} best={best_val:.4f}"
                print(f"{msg} ({elapsed:.1f}s)", flush=True)

            if step % a.save_every == 0 or step == a.steps:
                save_ckpt(
                    {
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "step": step,
                        "best_val": best_val,
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                    },
                    "last.pt",
                    mirror=True,
                )

            if a.early_stop_patience > 0 and bad_evals >= a.early_stop_patience:
                print(f"EARLY_STOP at step {step} (no val improvement for {bad_evals} evals)", flush=True)
                break

    print(f"TRAIN_DONE best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
