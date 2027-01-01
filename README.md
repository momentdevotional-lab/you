# Don't Care AI — Rust Architecture & Colab GPU Training

Pure code repository: **no datasets, no questions, no answers, no old run logs.**

## Layout
- `dont-care-ai-rust-v0.1/` — Rust Transformer engine (`config/dcai23m.toml`, `src/arch.rs`, `DCAICKP4` loader/inference, `DCBPE2` tokenizer).
- `training/` — Clean PyTorch GPU training & Rust export pipeline:
  - `requirements.txt` — minimal Python dependencies for Colab GPU.
  - `model150m.py` — RoPE + RMSNorm + SwiGLU + GQA + tied-embeddings Transformer (`micro`, `small`, `150m` presets matching `config/dcai23m.toml`).
  - `train_150m.py` — Colab GPU trainer (BPE tokenizer, prompt-masked loss, batched val eval, `best.pt` checkpointing, early stopping, `fsync` logs, optional Google Drive backup).
  - `to_rust.py` — exports `best.pt` + `tokenizer.json` to Rust `DCAICKP4` `model.bin` + `DCBPE2` `tokenizer.bpe`.
  - `colab_rust_gpu_train.ipynb` — ready-to-run Google Colab T4 notebook.

## Input dataset format
Provide your own JSONL files when training (one JSON object per line):
```json
{"prompt": "Your input prompt", "response": "Target answer"}
```

## Quick Colab flow
1. Open `training/colab_rust_gpu_train.ipynb` on a T4 GPU runtime.
2. Install `training/requirements.txt`.
3. Point `TRAIN_JSONL` (and optional `VAL_JSONL`) to your own JSONL files.
4. Train (`best.pt` saved automatically) and export `model.bin` + `tokenizer.bpe` for Rust.
