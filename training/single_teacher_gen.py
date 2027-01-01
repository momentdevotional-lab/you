"""Single-teacher distillation generator using ONLY Qwen/Qwen3.5-4B (Apache-2.0).

Streams prompts from a JSONL file, generates responses in durable batches,
strips any <think>...</think> blocks, supports safe resume after disconnects,
and flushes + fsyncs after every batch.

Example (Colab T4 pilot run with NF4 4-bit quantization):
    python3 training/single_teacher_gen.py \
        --prompts dataset_80k/train_80k.jsonl \
        --out runs/qwen35_pilot.jsonl \
        --limit 1000 \
        --batch 4 \
        --max-new 640 \
        --load-4bit
"""
import argparse
import hashlib
import json
import os
import re
import time

TEACHER_MODEL = "Qwen/Qwen3.5-4B"
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def strip_thinking(text: str) -> str:
    cleaned = THINK_RE.sub("", text or "")
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def make_row_id(row: dict, prompt: str) -> str:
    raw_id = row.get("id")
    if raw_id is not None and str(raw_id).strip() != "":
        return str(raw_id).strip()
    return hashlib.sha1(prompt.strip().encode("utf-8")).hexdigest()[:16]


def load_prompts(path: str, limit: int) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping malformed prompt line {line_no}", flush=True)
                continue
            prompt = (row.get("prompt") or "").strip()
            if not prompt:
                continue
            items.append(
                {
                    "id": make_row_id(row, prompt),
                    "category": str(row.get("category") or "general").strip(),
                    "prompt": prompt,
                }
            )
            if limit > 0 and len(items) >= limit:
                break
    return items


def load_completed_ids(out_path: str) -> set[str]:
    """Read existing output JSONL, skip/truncate corrupt trailing lines, return completed IDs."""
    completed: set[str] = set()
    if not os.path.exists(out_path):
        return completed

    valid_end = 0
    corrupt_count = 0
    with open(out_path, "rb") as fh:
        while True:
            line_start = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            if not raw.strip():
                valid_end = fh.tell()
                continue
            try:
                obj = json.loads(raw.decode("utf-8"))
                if isinstance(obj, dict) and obj.get("id") is not None:
                    completed.add(str(obj["id"]))
                    valid_end = fh.tell()
                else:
                    corrupt_count += 1
                    print(
                        f"Skipping invalid output record at byte {line_start}",
                        flush=True,
                    )
            except (UnicodeDecodeError, json.JSONDecodeError):
                corrupt_count += 1
                print(
                    f"Skipping corrupt output line at byte {line_start}",
                    flush=True,
                )
                # Stop trusting trailing bytes after a corrupt tail line
                break

    if corrupt_count > 0:
        with open(out_path, "r+b") as fh:
            fh.truncate(valid_end)
            fh.flush()
            os.fsync(fh.fileno())
        print(
            f"Truncated corrupt tail to byte {valid_end}; kept {len(completed)} valid rows.",
            flush=True,
        )

    return completed


def format_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds != seconds:
        return "0m 00s"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def load_model_and_tokenizer(load_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    print(f"Teacher model: {TEACHER_MODEL} | device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_4bit and has_cuda:
        from transformers import BitsAndBytesConfig

        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        print("Loading in NF4 4-bit via bitsandbytes...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        if load_4bit and not has_cuda:
            print(
                "Warning: --load-4bit requested without CUDA; falling back to CPU float32.",
                flush=True,
            )
        if has_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER_MODEL,
            torch_dtype=dtype,
            device_map="auto" if has_cuda else None,
            trust_remote_code=True,
        )
        if not has_cuda:
            model = model.to(device)

    model.eval()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser(
        description=f"Durable single-teacher distillation with {TEACHER_MODEL}"
    )
    ap.add_argument(
        "--prompts",
        required=True,
        help="Input JSONL with 'prompt' and optional 'id', 'category'",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output JSONL path",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max prompts to load (0 = all)",
    )
    ap.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Generation batch size (default: 4 on T4)",
    )
    ap.add_argument(
        "--max-new",
        type=int,
        default=640,
        help="Maximum new tokens per response (default: 640)",
    )
    ap.add_argument(
        "--load-4bit",
        action="store_true",
        help="Load model in NF4 4-bit quantization via bitsandbytes",
    )
    args = ap.parse_args()

    if args.batch < 1:
        raise ValueError("--batch must be >= 1")
    if args.max_new < 1:
        raise ValueError("--max-new must be >= 1")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_prompts = load_prompts(args.prompts, args.limit)
    completed_ids = load_completed_ids(args.out)
    pending = [item for item in all_prompts if item["id"] not in completed_ids]

    print(
        f"Loaded {len(all_prompts)} prompts | already completed: {len(completed_ids)} "
        f"| remaining: {len(pending)}",
        flush=True,
    )
    if not pending:
        print("Nothing left to generate. Done!", flush=True)
        return

    import torch

    model, tokenizer = load_model_and_tokenizer(args.load_4bit)
    model_device = next(model.parameters()).device

    t_start = time.monotonic()
    done_this_run = 0
    total_pending = len(pending)

    with open(args.out, "a", encoding="utf-8") as out_fh:
        for start in range(0, total_pending, args.batch):
            batch_items = pending[start : start + args.batch]
            formatted = [format_prompt(tokenizer, item["prompt"]) for item in batch_items]

            enc = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(model_device)
            input_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                generated = model.generate(
                    **enc,
                    max_new_tokens=args.max_new,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_tokens = generated[:, input_len:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for item, raw_resp in zip(batch_items, decoded):
                record = {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "response": strip_thinking(raw_resp),
                    "teacher_model": TEACHER_MODEL,
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            out_fh.flush()
            os.fsync(out_fh.fileno())

            done_this_run += len(batch_items)
            elapsed = max(time.monotonic() - t_start, 1e-6)
            rows_per_min = (done_this_run / elapsed) * 60.0
            remaining = total_pending - done_this_run
            eta_sec = (remaining / rows_per_min) * 60.0 if rows_per_min > 0 else 0.0
            print(
                f"Progress: {done_this_run}/{total_pending} "
                f"({rows_per_min:.2f} rows/min | ETA: {format_eta(eta_sec)})",
                flush=True,
            )

    print(
        f"DONE! Wrote {done_this_run} new rows to {args.out} "
        f"(total completed: {len(completed_ids) + done_this_run}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
