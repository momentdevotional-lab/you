"""Export a PyTorch checkpoint + tokenizer.json directly to Rust INT8 (`DCAIQ8`) + `DCBPE2`.

No bloated FP32 `model.bin` output (~572 MB for 150M). Writes:
- `model.q8.bin`   — Rust-native per-row symmetric INT8 (`DCAIQ8`, ~143 MB for 150M)
- `tokenizer.bpe`  — Rust GPT-2 split BPE (`DCBPE2`)

Usage:
    python training/to_rust.py runs/my_run/best.pt runs/my_run/tokenizer.json OUT_DIR
"""
import json
import os
import struct
import sys
import zlib
import numpy as np


def byte_chars():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + n)
            n += 1
    return table


def tokenizer_order(tok):
    """Returns (rust merges, order) where order[rust_id] = python_id."""
    vocab = dict(tok["model"]["vocab"])
    for t in tok.get("added_tokens", []):
        vocab[t["content"]] = t["id"]
    chars = byte_chars()
    missing = [b for b in range(256) if chars[b] not in vocab]
    if missing:
        raise ValueError(
            f"tokenizer.json is missing {len(missing)} base byte tokens "
            "(train tokenizer with initial_alphabet=ByteLevel.alphabet())"
        )
    ids = {chars[b]: b for b in range(256)}
    order = [vocab[chars[b]] for b in range(256)]
    merges = []
    for m in tok["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        if a not in ids or b not in ids:
            raise ValueError(f"Unknown merge token pair: {(a, b)}")
        merges.append((ids[a], ids[b]))
        ids[a + b] = len(order)
        if a + b not in vocab:
            raise ValueError(f"Merged token {a + b!r} missing from tokenizer vocab")
        order.append(vocab[a + b])
    used = set(order)
    order += sorted(i for i in vocab.values() if i not in used)
    return merges, order


def quantize_rowwise_int8(mat):
    """Matches Rust `src/model/int8.rs::QMat::from_mat` exactly."""
    w = np.asarray(mat, dtype=np.float32)
    r, c = w.shape
    if r == 0 or c == 0:
        return np.zeros((r, c), dtype=np.int8), np.zeros((r,), dtype=np.float32)
    finite = np.isfinite(w)
    safe = np.where(finite, np.abs(w), 0.0)
    mx = safe.max(axis=1)
    scale = np.where((mx > 0.0) & np.isfinite(mx), mx / 127.0, 1.0).astype(np.float32)
    inv = np.where(scale != 0.0, 1.0 / scale, 0.0).astype(np.float32)
    q = np.where(finite, np.rint(w * inv[:, None]), 0.0)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scale


def pack_qm(mat):
    q, scale = quantize_rowwise_int8(mat)
    r, c = q.shape
    return struct.pack("<II", r, c) + np.ascontiguousarray(q, dtype=np.int8).tobytes() + np.ascontiguousarray(scale, dtype="<f4").tobytes()


def pack_vec(v):
    arr = np.ascontiguousarray(v, dtype="<f4").reshape(-1)
    return struct.pack("<I", arr.size) + arr.tobytes()


def write_rust_int8(sd, tok, cfg, step, out):
    os.makedirs(out, exist_ok=True)
    merges, order = tokenizer_order(tok)
    assert len(set(order)) == len(order) <= cfg["vocab"], "tokenizer does not fit model"
    order += sorted(set(range(cfg["vocab"])) - set(order))

    d, heads, kv = cfg["dim"], cfg["heads"], cfg["kv_heads"]
    hd = d // heads

    def pairs(w, n):
        idx = [h * hd + e + half * (hd // 2) for h in range(n) for e in range(hd // 2) for half in (0, 1)]
        return w[idx]

    zero = np.zeros((d,), np.float32)
    empty = np.zeros((0, 0), np.float32)

    flags = 1 | 0x100  # RoPE (1) | tied embeddings (0x100)
    buf = bytearray()
    buf += b"DCAIQ8\0\0"
    buf += struct.pack(
        "<10I",
        1,              # INT8_VERSION
        cfg["vocab"],
        cfg["ctx"],
        d,
        cfg["layers"],
        heads,
        cfg["ffn"],
        0,              # norm_code: RMSNorm
        1,              # act_code: SwiGLU
        flags,
    )
    buf += struct.pack("<fII", 1e-6, kv, int(step))

    buf += pack_qm(sd["emb.weight"][order])  # wte
    buf += pack_qm(empty)                    # whead (tied)
    buf += pack_qm(empty)                    # wpe (RoPE)
    buf += pack_vec(sd["norm.w"])            # lnf_g
    buf += pack_vec(zero)                    # lnf_b

    for i in range(cfg["layers"]):
        g = lambda n: sd[f"blocks.{i}.{n}"]
        buf += pack_vec(g("n1.w"))
        buf += pack_vec(zero)
        buf += pack_qm(pairs(g("q.weight"), heads).T)
        buf += pack_qm(pairs(g("k.weight"), kv).T)
        buf += pack_qm(g("v.weight").T)
        buf += pack_qm(g("o.weight").T)
        buf += pack_vec(g("n2.w"))
        buf += pack_vec(zero)
        buf += pack_qm(g("up.weight").T)
        buf += pack_qm(g("gate.weight").T)
        buf += pack_qm(g("down.weight").T)

    crc = zlib.crc32(buf) & 0xFFFFFFFF
    buf += struct.pack("<I", crc) + b"CKS8"

    q8_path = os.path.join(out, "model.q8.bin")
    with open(q8_path, "wb") as f:
        f.write(buf)

    bpe_path = os.path.join(out, "tokenizer.bpe")
    with open(bpe_path, "wb") as f:
        f.write(b"DCBPE2\0\0" + struct.pack("<I", len(merges)))
        for a, b in merges:
            f.write(struct.pack("<II", a, b))

    print(f"wrote {q8_path} ({len(buf):,} bytes, INT8 DCAIQ8, CRC={crc:#x})")
    print(f"wrote {bpe_path} ({len(merges):,} merges, DCBPE2)")
    return q8_path, bpe_path


if __name__ == "__main__":
    import torch
    src, tok_path, out = sys.argv[1:4]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = {k: v.float().numpy() for k, v in ck["model"].items()}
    write_rust_int8(sd, json.load(open(tok_path, encoding="utf-8")), ck["cfg"], ck["step"], out)
