# Don't Care AI — Rust Architecture, Unified 534K Dataset & Colab GPU Training

Verified **534,333-row** unified dataset (with 250,000 hard mathematics & programming/debugging questions added), PyTorch Colab GPU trainer (`best.pt` saved in FP16), INT8 exporter (`DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe`), and pure Rust Transformer runtime.

## Layout
- `dataset_unified/` — **534,333-row** deduplicated, verified dataset split into GitHub-safe `.jsonl.gz` shards (`train_part01..04.jsonl.gz` = `480,900` rows, `val_part01.jsonl.gz` = `53,433` rows) + `manifest.json` with full analysis.
- `dataset_80k.zip` / `dataset_100k_premium.zip` / `dataset_150k_complex_train.zip` (fixed: 2 malformed JSON lines removed) / `dataset_150k_complex_val.zip` — original component archives.
- `dont-care-ai-rust-v0.1/` — Rust Transformer engine (`config/dcai23m.toml`, `src/arch.rs`, `DCAIQ8` INT8 loader/inference, `DCBPE2` tokenizer).
- `training/` — Clean PyTorch GPU training & Rust export pipeline:
  - `requirements.txt` — minimal Python dependencies for Colab GPU.
  - `build_unified_dataset.py` — fixes malformed JSON, merges all datasets, streams 250K hard math & programming/debugging rows, analyzes every question, and exports `.jsonl.gz` shards.
  - `build_80k_dataset.py` — streams, filters, deduplicates, AST-validates, and splits the 80K dataset.
  - `model150m.py` — RoPE + RMSNorm + SwiGLU + GQA + tied-embeddings Transformer (`micro`, `small`, `150m` presets matching `config/dcai23m.toml`).
  - `train_150m.py` — Colab GPU trainer (BPE tokenizer, prompt-masked loss, batched val eval, FP16 `best.pt` checkpointing, early stopping, `fsync` logs, optional Google Drive backup).
  - `to_rust.py` — exports FP16 `best.pt` + `tokenizer.json` to Rust-native INT8 `DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe`.
  - `colab_rust_gpu_train.ipynb` — ready-to-run Google Colab **GPU** notebook.

## Unified 534K Dataset (`dataset_unified/`)
All rows use the schema `{"prompt": "...", "response": "...", "category": "...", "source": "..."}` with 0 malformed JSON lines and 0 duplicate normalized prompts.

- **Total rows:** `534,333` (`480,900` train, `53,433` val)
- **Prompt length:** avg `762.5` chars (p50 `321`, p95 `2,823`)
- **Response length:** avg `1,180.1` chars (p50 `994`, p95 `2,796`)
- **Unclosed code fences:** `271` rows (`0.05%`)

### Categories
| Category | Rows |
| --- | ---: |
| `hard_math` | 125,000 |
| `programming_debugging` | 125,000 |
| `dataset_150k_complex` | 110,853 |
| `dataset_100k_premium` | 93,795 |
| `coding_debugging` | 20,000 |
| `general_chat` | 15,000 |
| `math` | 14,685 |
| `science_space_physics` | 12,000 |
| `web_design` | 10,000 |
| `web_search_tools` | 8,000 |

### Sources
| Source Dataset | Rows |
| --- | ---: |
| `AI-MO/NuminaMath-CoT` | 125,000 |
| `dataset_150k_complex` | 110,853 |
| `dataset_100k_premium` | 93,795 |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | 75,197 |
| `m-a-p/CodeFeedback-Filtered-Instruction` | 49,803 |
| `glaiveai/glaive-code-assistant` | 30,000 |
| `HuggingFaceH4/ultrachat_200k` | 27,000 |
| `microsoft/orca-math-word-problems-200k` | 14,685 |
| `glaiveai/glaive-function-calling-v2` | 8,000 |

## Quick Colab GPU flow
1. Open `training/colab_rust_gpu_train.ipynb` on a **GPU** runtime (`Runtime -> Change runtime type -> GPU`).
2. Clone the repo and install `training/requirements.txt`.
3. Decompress `dataset_unified/*.jsonl.gz` into `train.jsonl` and `val.jsonl`.
4. Run `training/train_150m.py` (`best.pt` is saved automatically in FP16) and export `DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe` for Rust using `training/to_rust.py`.
