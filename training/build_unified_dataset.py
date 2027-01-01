#!/usr/bin/env python3
"""
Fix malformed JSONL lines, merge all existing datasets (80k, 100k_premium, 150k_complex),
add 250,000 (2.5 lakh) hard mathematics and programming/debugging questions,
analyze every question, and export GitHub-safe (<80 MB) compressed shards.
"""

import collections
import gzip
import hashlib
import json
import os
import random
import re
import zipfile
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "dataset_unified"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def fix_150k_train_zip():
    src_zip = ROOT / "dataset_150k_complex_train.zip"
    tmp_zip = ROOT / "dataset_150k_complex_train.fixed.zip"
    kept = 0
    dropped = 0
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            if item.filename.endswith(".jsonl"):
                lines_out = []
                with zin.open(item) as f:
                    for raw in f:
                        try:
                            json.loads(raw)
                            lines_out.append(raw)
                            kept += 1
                        except json.JSONDecodeError:
                            dropped += 1
                zout.writestr(item.filename, b"".join(lines_out))
            else:
                zout.writestr(item, zin.read(item.filename))
    tmp_zip.replace(src_zip)
    print(f"[fix] dataset_150k_complex_train.zip: kept {kept:,}, dropped {dropped:,} malformed lines")


def load_existing_datasets():
    seen = set()
    rows = []
    sources_info = [
        ("dataset_80k.zip", "dataset_80k"),
        ("dataset_100k_premium.zip", "dataset_100k_premium"),
        ("dataset_150k_complex_train.zip", "dataset_150k_complex"),
        ("dataset_150k_complex_val.zip", "dataset_150k_complex"),
    ]
    for zname, default_src in sources_info:
        zpath = ROOT / zname
        added = 0
        with zipfile.ZipFile(zpath, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".jsonl"):
                    continue
                with zf.open(name) as f:
                    for raw in f:
                        obj = json.loads(raw)
                        p = (obj.get("prompt") or "").strip()
                        r = (obj.get("response") or "").strip()
                        if not p or not r:
                            continue
                        key = norm_prompt(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        rows.append({
                            "prompt": p,
                            "response": r,
                            "category": obj.get("category") or default_src,
                            "source": obj.get("source") or default_src,
                        })
                        added += 1
        print(f"[merge] {zname}: +{added:,} unique rows (total {len(rows):,})")
    return rows, seen


def fetch_extra_250k(seen: set):
    extra = []

    # 1. 125,000 Hard Mathematics from AI-MO/NuminaMath-CoT
    print("[fetch] Streaming 125,000 hard math questions from AI-MO/NuminaMath-CoT...")
    ds_math = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    math_added = 0
    for row in ds_math:
        p = (row.get("problem") or "").strip()
        r = (row.get("solution") or "").strip()
        if not p or not r:
            continue
        key = norm_prompt(p)
        if key in seen:
            continue
        seen.add(key)
        extra.append({
            "prompt": p,
            "response": r,
            "category": "hard_math",
            "source": "AI-MO/NuminaMath-CoT",
        })
        math_added += 1
        if math_added >= 125_000:
            break
    print(f"[fetch] Added {math_added:,} hard_math rows")

    # 2. 125,000 Programming & Debugging
    print("[fetch] Streaming programming & debugging questions...")
    code_added = 0
    ds_magic = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    for row in ds_magic:
        p = (row.get("problem") or "").strip()
        r = (row.get("solution") or "").strip()
        if not p or not r:
            continue
        key = norm_prompt(p)
        if key in seen:
            continue
        seen.add(key)
        extra.append({
            "prompt": p,
            "response": r,
            "category": "programming_debugging",
            "source": "ise-uiuc/Magicoder-OSS-Instruct-75K",
        })
        code_added += 1
        if code_added >= 125_000:
            break

    if code_added < 125_000:
        ds_cf = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
        for row in ds_cf:
            p = (row.get("query") or "").strip()
            r = (row.get("answer") or "").strip()
            if not p or not r:
                continue
            key = norm_prompt(p)
            if key in seen:
                continue
            seen.add(key)
            extra.append({
                "prompt": p,
                "response": r,
                "category": "programming_debugging",
                "source": "m-a-p/CodeFeedback-Filtered-Instruction",
            })
            code_added += 1
            if code_added >= 125_000:
                break

    print(f"[fetch] Added {code_added:,} programming_debugging rows")
    return extra


def analyze_rows(rows):
    cats = collections.Counter()
    srcs = collections.Counter()
    prompt_lens = []
    resp_lens = []
    unclosed_fences = 0

    for row in rows:
        cats[row["category"]] += 1
        srcs[row["source"]] += 1
        prompt_lens.append(len(row["prompt"]))
        resp_lens.append(len(row["response"]))
        if row["response"].count("```") % 2 != 0:
            unclosed_fences += 1

    prompt_lens.sort()
    resp_lens.sort()
    n = len(rows)
    return {
        "total_rows": n,
        "categories": dict(cats.most_common()),
        "sources": dict(srcs.most_common()),
        "prompt_chars_avg": round(sum(prompt_lens) / n, 1),
        "prompt_chars_p50": prompt_lens[n // 2],
        "prompt_chars_p95": prompt_lens[int(n * 0.95)],
        "response_chars_avg": round(sum(resp_lens) / n, 1),
        "response_chars_p50": resp_lens[n // 2],
        "response_chars_p95": resp_lens[int(n * 0.95)],
        "unclosed_code_fences": unclosed_fences,
    }


def write_sharded_gz(rows, prefix: str, max_bytes: int = 75 * 1024 * 1024):
    shards = []
    shard_idx = 1
    out_path = OUT_DIR / f"{prefix}_part{shard_idx:02d}.jsonl.gz"
    f = gzip.open(out_path, "wb", compresslevel=6)
    count = 0
    for row in rows:
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        f.write(line)
        count += 1
        if count % 5000 == 0 and out_path.stat().st_size >= max_bytes:
            f.close()
            shards.append({"file": out_path.name, "rows": count, "bytes": out_path.stat().st_size})
            shard_idx += 1
            out_path = OUT_DIR / f"{prefix}_part{shard_idx:02d}.jsonl.gz"
            f = gzip.open(out_path, "wb", compresslevel=6)
            count = 0
    f.close()
    if count > 0:
        shards.append({"file": out_path.name, "rows": count, "bytes": out_path.stat().st_size})
    elif out_path.exists():
        out_path.unlink()
    return shards


def main():
    fix_150k_train_zip()
    rows, seen = load_existing_datasets()
    extra = fetch_extra_250k(seen)
    rows.extend(extra)

    random.seed(42)
    random.shuffle(rows)

    val_size = int(len(rows) * 0.10)
    val_rows = rows[:val_size]
    train_rows = rows[val_size:]

    print(f"[split] train={len(train_rows):,}, val={len(val_rows):,}")
    analysis = analyze_rows(rows)
    print("[analysis]", json.dumps(analysis, indent=2))

    train_shards = write_sharded_gz(train_rows, "train")
    val_shards = write_sharded_gz(val_rows, "val")

    manifest = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_shards": train_shards,
        "val_shards": val_shards,
        "analysis": analysis,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] Wrote {len(train_shards)} train shards and {len(val_shards)} val shards to {OUT_DIR}")


if __name__ == "__main__":
    main()
