"""Stream and build a 150,000-row tough, complex multi-domain dataset:
- Multi-turn conversations (ultrachat_200k)
- Structured output & tool use / function calling (glaive-function-calling-v2)
- System design, error handling & real-world debugging (Magicoder-Evol-Instruct-110K)
- High-complex mathematics (NuminaMath-CoT)
- Science & Space (sciq + camel-ai/physics)
"""
import json
import os
import random
from datasets import load_dataset

OUT_DIR = "dataset_150k_complex"
os.makedirs(OUT_DIR, exist_ok=True)


def fmt_ultrachat(r):
    msgs = r.get("messages", [])
    if len(msgs) < 2:
        return "", ""
    # Format multi-turn history into prompt, last assistant reply as response
    hist = []
    for m in msgs[:-1]:
        role = m.get("role", "user")
        hist.append(f"{role}: {m.get('content', '').strip()}")
    p = "\n".join(hist).strip()
    resp = msgs[-1].get("content", "").strip()
    return p, resp


def fmt_glaive(r):
    sys_p = (r.get("system") or "").strip()
    chat = (r.get("chat") or "").strip()
    if "ASSISTANT:" not in chat:
        return "", ""
    parts = chat.split("ASSISTANT:", 1)
    p = (sys_p + "\n" + parts[0]).strip()
    resp = parts[1].strip()
    return p, resp


SOURCES = [
    (
        "HuggingFaceH4/ultrachat_200k",
        None,
        "train_sft",
        35000,
        lambda r: fmt_ultrachat(r)[0],
        lambda r: fmt_ultrachat(r)[1],
    ),
    (
        "glaiveai/glaive-function-calling-v2",
        None,
        "train",
        25000,
        lambda r: fmt_glaive(r)[0],
        lambda r: fmt_glaive(r)[1],
    ),
    (
        "ise-uiuc/Magicoder-Evol-Instruct-110K",
        None,
        "train",
        35000,
        lambda r: (r.get("instruction") or "").strip(),
        lambda r: (r.get("response") or "").strip(),
    ),
    (
        "AI-MO/NuminaMath-CoT",
        None,
        "train",
        30000,
        lambda r: (r.get("problem") or "").strip(),
        lambda r: (r.get("solution") or "").strip(),
    ),
    (
        "camel-ai/physics",
        None,
        "train",
        15000,
        lambda r: (r.get("message_1") or "").strip(),
        lambda r: (r.get("message_2") or "").strip(),
    ),
    (
        "allenai/sciq",
        None,
        "train",
        10000,
        lambda r: (r.get("question") or "").strip(),
        lambda r: ((r.get("correct_answer") or "") + ("\n" + r["support"] if r.get("support") else "")).strip(),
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
val_n = min(15000, max(1000, len(rows) // 10))
val_rows = rows[:val_n]
train_rows = rows[val_n:]

with open(os.path.join(OUT_DIR, "train_150k.jsonl"), "w", encoding="utf-8") as f:
    for r in train_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open(os.path.join(OUT_DIR, "val_150k.jsonl"), "w", encoding="utf-8") as f:
    for r in val_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"DONE: train={len(train_rows)} val={len(val_rows)} total={len(rows)}", flush=True)
