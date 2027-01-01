"""Stream & build a clean, verified 80,000-row dataset for Google Colab GPU training.

All sources are public, permissively licensed (MIT / Apache-2.0) Hugging Face datasets:
- glaiveai/glaive-code-assistant              (Apache-2.0) -> coding, debugging, web design
- microsoft/orca-math-word-problems-200k      (MIT)        -> high-quality math
- glaiveai/glaive-function-calling-v2         (Apache-2.0) -> web search & tool calling
- HuggingFaceH4/ultrachat_200k                (MIT)        -> science, space, physics, web design, chat

Outputs (ready for training/train_150m.py or QLoRA):
- train_80k.jsonl   (72,000 rows: {"prompt", "response", "category", "source"})
- val_80k.jsonl     (8,000 rows)
- manifest.json     (exact counts, rough token total, category & source breakdown, SHA-256)
"""
import argparse
import ast
import hashlib
import json
import os
import random
import re
from collections import Counter

from datasets import load_dataset

WEB_RE = re.compile(
    r"\b(html|css|flexbox|grid layout|responsive|navbar|tailwind|javascript|react|dom|"
    r"landing page|webpage|website|ui component|frontend|svg|animation|button)\b",
    re.I,
)
SCIENCE_RE = re.compile(
    r"\b(physics|quantum|relativity|gravity|black hole|galaxy|planet|orbit|astronomy|"
    r"spacecraft|nasa|rocket|star|nebula|solar system|universe|cosmos|thermodynamics|"
    r"electromagnetism|velocity|acceleration|photon|atom|molecule|chemistry|biology|"
    r"dna|evolution|energy|newton|einstein|entropy|fusion|satellite|telescope|science)\b",
    re.I,
)


def is_clean(prompt, response, max_chars=6000):
    p = (prompt or "").strip()
    r = (response or "").strip()
    if len(p) < 8 or len(r) < 12:
        return False
    if len(p) + len(r) > max_chars:
        return False
    if r.count("```") % 2 != 0:
        return False
    for m in re.finditer(r"```(?:python|py)\s*\n(.*?)```", r, re.S):
        try:
            ast.parse(m.group(1))
        except SyntaxError:
            return False
    return True


def add_row(bucket, seen, target, prompt, response, category, source):
    if len(bucket) >= target:
        return False
    if not is_clean(prompt, response):
        return False
    key = hashlib.sha1(prompt.strip().lower().encode("utf-8")).hexdigest()
    if key in seen:
        return False
    seen.add(key)
    bucket.append(
        {
            "prompt": prompt.strip(),
            "response": response.strip(),
            "category": category,
            "source": source,
        }
    )
    if len(bucket) % 2000 == 0:
        print(f"  [{category}] {len(bucket)}/{target}", flush=True)
    return True


def extract_ultrachat(row):
    msgs = row.get("messages") or []
    user_txt, asst_txt = "", ""
    for m in msgs:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role == "user" and not user_txt:
            user_txt = content
        elif role == "assistant" and user_txt and not asst_txt:
            asst_txt = content
            break
    return user_txt, asst_txt


def write_jsonl(path, rows):
    h = hashlib.sha256()
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/dcai_80k_dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seen = set()

    quotas = {
        "coding_debugging": 20000,
        "web_design": 10000,
        "web_search_tools": 8000,
        "math": 15000,
        "science_space_physics": 12000,
        "general_chat": 15000,
    }
    buckets = {k: [] for k in quotas}

    # 1. Programming, debugging & web design (glaiveai/glaive-code-assistant, Apache-2.0)
    print("Streaming glaiveai/glaive-code-assistant...", flush=True)
    ds_code = load_dataset("glaiveai/glaive-code-assistant", split="train", streaming=True)
    for row in ds_code:
        if len(buckets["coding_debugging"]) >= quotas["coding_debugging"] and len(buckets["web_design"]) >= quotas["web_design"]:
            break
        q = row.get("question") or ""
        a = row.get("answer") or ""
        if WEB_RE.search(q) and len(buckets["web_design"]) < quotas["web_design"]:
            add_row(buckets["web_design"], seen, quotas["web_design"], q, a, "web_design", "glaiveai/glaive-code-assistant")
        else:
            add_row(buckets["coding_debugging"], seen, quotas["coding_debugging"], q, a, "coding_debugging", "glaiveai/glaive-code-assistant")
    print(f"  coding_debugging={len(buckets['coding_debugging'])}, web_design={len(buckets['web_design'])}", flush=True)

    # 2. High-quality math (microsoft/orca-math-word-problems-200k, MIT)
    print("Streaming microsoft/orca-math-word-problems-200k...", flush=True)
    ds_math = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
    for row in ds_math:
        if len(buckets["math"]) >= quotas["math"]:
            break
        add_row(
            buckets["math"],
            seen,
            quotas["math"],
            row.get("question") or "",
            row.get("answer") or "",
            "math",
            "microsoft/orca-math-word-problems-200k",
        )
    print(f"  math={len(buckets['math'])}", flush=True)

    # 3. Web search & tool calling (glaiveai/glaive-function-calling-v2, Apache-2.0)
    print("Streaming glaiveai/glaive-function-calling-v2...", flush=True)
    ds_tools = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    for row in ds_tools:
        if len(buckets["web_search_tools"]) >= quotas["web_search_tools"]:
            break
        sys_txt = (row.get("system") or "").strip()
        chat_txt = (row.get("chat") or "").strip()
        if "USER:" not in chat_txt or "ASSISTANT:" not in chat_txt:
            continue
        parts = chat_txt.split("ASSISTANT:", 1)
        prompt = (sys_txt + "\n" if sys_txt else "") + parts[0].strip()
        resp = parts[1].strip()
        add_row(
            buckets["web_search_tools"],
            seen,
            quotas["web_search_tools"],
            prompt,
            resp,
            "web_search_tools",
            "glaiveai/glaive-function-calling-v2",
        )
    print(f"  web_search_tools={len(buckets['web_search_tools'])}", flush=True)

    # 4. Science, space, physics, extra web design, and general conversation (HuggingFaceH4/ultrachat_200k, MIT)
    print("Streaming HuggingFaceH4/ultrachat_200k (train_sft)...", flush=True)
    ds_chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for row in ds_chat:
        if (
            len(buckets["science_space_physics"]) >= quotas["science_space_physics"]
            and len(buckets["general_chat"]) >= quotas["general_chat"]
            and len(buckets["web_design"]) >= quotas["web_design"]
        ):
            break
        q, a = extract_ultrachat(row)
        if not q or not a:
            continue
        if len(buckets["web_design"]) < quotas["web_design"] and WEB_RE.search(q):
            add_row(buckets["web_design"], seen, quotas["web_design"], q, a, "web_design", "HuggingFaceH4/ultrachat_200k")
        elif len(buckets["science_space_physics"]) < quotas["science_space_physics"] and SCIENCE_RE.search(q):
            add_row(buckets["science_space_physics"], seen, quotas["science_space_physics"], q, a, "science_space_physics", "HuggingFaceH4/ultrachat_200k")
        elif len(buckets["general_chat"]) < quotas["general_chat"]:
            add_row(buckets["general_chat"], seen, quotas["general_chat"], q, a, "general_chat", "HuggingFaceH4/ultrachat_200k")
    print(
        f"  science_space_physics={len(buckets['science_space_physics'])}, "
        f"general_chat={len(buckets['general_chat'])}, web_design={len(buckets['web_design'])}",
        flush=True,
    )

    all_rows = [r for b in buckets.values() for r in b]
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    val_n = int(round(len(all_rows) * 0.10))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    train_path = os.path.join(args.out_dir, "train_80k.jsonl")
    val_path = os.path.join(args.out_dir, "val_80k.jsonl")
    train_sha = write_jsonl(train_path, train_rows)
    val_sha = write_jsonl(val_path, val_rows)

    total_chars = sum(len(r["prompt"]) + len(r["response"]) for r in all_rows)
    manifest = {
        "total_rows": len(all_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "rough_total_tokens": total_chars // 4,
        "categories": dict(Counter(r["category"] for r in all_rows)),
        "sources": dict(Counter(r["source"] for r in all_rows)),
        "licenses": {
            "glaiveai/glaive-code-assistant": "apache-2.0",
            "microsoft/orca-math-word-problems-200k": "mit",
            "glaiveai/glaive-function-calling-v2": "apache-2.0",
            "HuggingFaceH4/ultrachat_200k": "mit",
        },
        "sha256": {
            "train_80k.jsonl": train_sha,
            "val_80k.jsonl": val_sha,
        },
    }
    man_path = os.path.join(args.out_dir, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("DONE!", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
