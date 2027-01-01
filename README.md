# Don't Care AI — Rust Architecture, 80K Dataset & Colab GPU Training

Verified 80,000-row MIT/Apache-2.0 dataset, PyTorch Colab GPU trainer (`best.pt` saved in FP16), INT8 exporter (`DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe`), and pure Rust Transformer runtime.

## Layout
- `dataset_80k.zip` — compressed archive (52 MB) containing the full verified 80,000-row dataset (`train_80k.jsonl`, `val_80k.jsonl`, `manifest.json`).
- `dataset_80k/` — dataset metadata committed directly (`manifest.json`); extract `dataset_80k.zip` locally or in Colab to obtain `train_80k.jsonl` (145 MB, exceeds GitHub's 100 MB per-file limit) and `val_80k.jsonl` (17 MB).
- `dont-care-ai-rust-v0.1/` — Rust Transformer engine (`config/dcai23m.toml`, `src/arch.rs`, `DCAIQ8` INT8 loader/inference, `DCBPE2` tokenizer).
- `training/` — Clean PyTorch GPU training & Rust export pipeline:
  - `requirements.txt` — minimal Python dependencies for Colab GPU.
  - `build_80k_dataset.py` — streams, filters, deduplicates, AST-validates, and splits the 80K dataset.
  - `model150m.py` — RoPE + RMSNorm + SwiGLU + GQA + tied-embeddings Transformer (`micro`, `small`, `150m` presets matching `config/dcai23m.toml`).
  - `train_150m.py` — Colab GPU trainer (BPE tokenizer, prompt-masked loss, batched val eval, FP16 `best.pt` checkpointing, early stopping, `fsync` logs, optional Google Drive backup).
  - `to_rust.py` — exports FP16 `best.pt` + `tokenizer.json` to Rust-native INT8 `DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe`.
  - `colab_rust_gpu_train.ipynb` — ready-to-run Google Colab T4 notebook.

## Verified 80K Dataset (`dataset_80k/` & `dataset_80k.zip`)
All rows use the schema `{"prompt": "...", "response": "...", "category": "...", "source": "..."}` with 0 malformed JSON lines, 0 duplicate normalized prompts, 0 unclosed code fences, 0 Python `ast.parse` failures, and 0 train/val overlap.

- **Total rows:** `80,000` (`72,000` train in `dataset_80k/train_80k.jsonl`, `8,000` val in `dataset_80k/val_80k.jsonl`)
- **Rough total tokens:** `39,385,852`
- **SHA-256 checksums (`manifest.json`):**
  - `train_80k.jsonl`: `d4cb046fe283bf0481b4a29ebf6c55306d94aa91cf4355cb8b84b381ed17fb77`
  - `val_80k.jsonl`: `b44ac1b7c08a6ab87383b420e939eafb6383d4cc9835b0832200a850a09e9892`

### Categories
| Category | Rows |
| --- | ---: |
| `coding_debugging` | 20,000 |
| `general_chat` | 15,000 |
| `math` | 15,000 |
| `science_space_physics` | 12,000 |
| `web_design` | 10,000 |
| `web_search_tools` | 8,000 |

### Sources & Licenses
| Source Dataset | License | Rows |
| --- | --- | ---: |
| `glaiveai/glaive-code-assistant` | `apache-2.0` | 30,000 |
| `HuggingFaceH4/ultrachat_200k` (`train_sft`) | `mit` | 27,000 |
| `microsoft/orca-math-word-problems-200k` | `mit` | 15,000 |
| `glaiveai/glaive-function-calling-v2` | `apache-2.0` | 8,000 |

## Quick Colab flow
1. Open `training/colab_rust_gpu_train.ipynb` on a T4 GPU runtime.
2. Clone the repo and install `training/requirements.txt`.
3. Unzip `dataset_80k.zip` (locally or to Google Drive) so `TRAIN_JSONL` and `VAL_JSONL` point to `dataset_80k/train_80k.jsonl` and `dataset_80k/val_80k.jsonl`.
4. Run `training/train_150m.py` (`best.pt` is saved automatically in FP16) and export `DCAIQ8` `model.q8.bin` + `DCBPE2` `tokenizer.bpe` for Rust using `training/to_rust.py`.
