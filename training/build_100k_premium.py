"""Stream and build a 100,000-row (1 lakh) premium multi-domain dataset:
- Web design, coding & debugging
- High-quality mathematics
- General reasoning
- Web search / QA / knowledge
"""
import json
import os
import random
from datasets import load_dataset

OUT_DIR = "dataset_100k_premium"
os.makedirs(OUT_DIR, exist_ok=True)

SOURCES = [
    # (hf_name, config, split, target_count, prompt_fn, response_fn)
    (
        "nickrosh/Evol-Instruct-Code-80k-v1",
        None,
        "train",
        25000,
        lambda r: (r.get("instruction") or "").strip(),
        lambda r: (r.get("output") or "").strip(),
    ),
    (
        "meta-math/MetaMathQA",
        None,
        "train",
        25000,
        lambda r: (r.get("query") or "").strip(),
        lambda r: (r.get("response") or "").strip(),
    ),
    (
        "teknium/OpenHermes-2.5",
        None,
        "train",
        30000,
        lambda r: next((c["value"].strip() for c in r.get("conversations", []) if c.get("from") == "human"), ""),
        lambda r: next((c["value"].strip() for c in r.get("conversations", []) if c.get("from") == "gpt"), ""),
    ),
    (
        "tatsu-lab/alpaca",
        None,
        "train",
        20000,
        lambda r: ((r.get("instruction") or "") + ("\n" + r["input"] if r.get("input") else "")).strip(),
        lambda r: (r.get("output") or "").strip(),
    ),
]

rows = []
for name, cfg, split, target, p_fn, r_fn in SOURCES:
    print(f"Streaming {target} rows from {name}...", flush=True)
    count = 0
    try:
        ds = load_dataset(name, cfg, split=split, streaming=True)
        for item in ds:
            p, r = p_fn(item), r_fn(item)
            if len(p) >= 10 and len(r) >= 10:
                rows.append({"prompt": p, "response": r})
                count += 1
                if count >= target:
                    break
    except Exception as e:
        print(f"Warning: {name} stopped at {count} rows: {e}", flush=True)
    print(f"Collected {count} rows from {name}", flush=True)

random.seed(42)
random.shuffle(rows)
val_n = min(10000, max(1000, len(rows) // 10))
val_rows = rows[:val_n]
train_rows = rows[val_n:]

with open(os.path.join(OUT_DIR, "train_100k.jsonl"), "w", encoding="utf-8") as f:
    for r in train_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open(os.path.join(OUT_DIR, "val_100k.jsonl"), "w", encoding="utf-8") as f:
    for r in val_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"DONE: train={len(train_rows)} val={len(val_rows)} total={len(rows)}", flush=True)
