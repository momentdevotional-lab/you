# Phase 1 — Repository audit (measured, 2026-12-31)

Read from `main` at commit `61f71ba`. Nothing in this file is inferred from
documentation; each line comes from reading the source or running the model.

## Repository layout

| Path | What it is | State |
| --- | --- | --- |
| `dont-care-ai-rust-v0.1/` | Rust crate, 14,450 lines across 30 source files | builds, 160 tests per README |
| `training/` | Python training/distillation pipeline for the 150M student | works, results below |
| `DCAI-RUN-REPORT-v0.1.md` | earlier honest run report | accurate |

## Rust crate internals

- CLI entry `src/main.rs`, subcommand dispatch at line ~979: `train`, `train2`,
  `generate`, `eval`, `harvest`, `teacher` (endpoint-based), `reply`.
- Architecture `src/arch.rs`: `TARGET_PARAMS = 150_004_736`, with two
  independent checks — `analytic_params()` and `Params::param_count()`. This is
  the authoritative student size.
- Model `src/model/transformer.rs`: `Params` holds `wte`, `whead` (empty when
  tied), `wpe` (empty for RoPE), `layers[24]`, `lnf_g`, `lnf_b`.
  Per layer: `ln1_g/b`, `wq(d,d)`, `wk(d,kv_dim)`, `wv(d,kv_dim)`, `wo(d,d)`,
  `ln2_g/b`, `w1(d,dff)`, `w3(d,dff)`, `w2(dff,d)`.
- Checkpoints `src/checkpoint.rs`: magic `DCAICKP2`, version 3, `N_MATS = 11`,
  shapes from `expected_shapes()`, CRC32 trailer `CKS1`, max 512 MB.
  **11 matrices per file** is a hard constraint on any weight import.
- Tokenizer `src/bpe.rs`: byte-level BPE, `save`/`load` present.
- Config `config/dcai23m.toml`: vocab 8192, d 512, L 24, heads 8, kv 4,
  ffn 3442, ctx 1024, RoPE, RMSNorm, SwiGLU, tied.

## Duplication and dead code (found, not fixed)

- `checkpoint.rs` (v2/v3, 11 mats) **and** `checkpoint_v4.rs` coexist.
- `train.rs` and `train_transformer.rs` coexist; `README` describes `train`,
  `main.rs` exposes both `train` and `train2`.
- `core/`, `coding/`, `reasoning/`, `search/`, `webresearch/` are separate
  subsystems; `webresearch` is the one referenced as the reference module.
- Per the earlier run report, several modules were once dead code not declared
  by `main.rs`. Current `main.rs` declares the ones used by the CLI.

## The two different "150M" numbers — both real, not equivalent

| Source | Parameter count | Meaning |
| --- | --- | --- |
| `src/arch.rs::TARGET_PARAMS` | **150,004,736** | the Rust transformer as implemented (includes `wpe`-shaped accounting and 11-matrix layout) |
| `training/model150m.py`, measured on both CPU and T4 | **149,979,648** | the PyTorch reproduction of the same config |

The gap is 25,088 parameters. The PyTorch model has no position table (RoPE)
and ties embeddings; the Rust constant's analytic formula adds `2*d` for final
norm and counts the same tied embedding once. The two are separate
implementations of the same architecture and **are not bit-compatible
checkpoints**. Any statement that they are interchangeable would be false.

## Do trained checkpoints exist?

- **In the repository: no.** Commit `38ea22e` contains logs and benchmark
  answers only.
- 150M PyTorch weights exist **locally only**, fp16, split 4 ways
  (72.7–74.4 MB, 294.1 MB total) at
  `/var/minis/workspace/dcai-runs/t4-404994/`. Not in git.
- **No Rust-format (`DCAICKP2`) checkpoint of a trained model exists anywhere.**
- The one measured 150M result is **0 of 24 measured benchmark tasks**
  (4 unmeasured), with validation loss bottoming at 3.8636 on step 650 and
  rising to 4.3871 by step 2000 — memorisation, not learning.

## What actually works

- Python 150M training loop on T4: **verified**, 2000 steps, ~1.23 s/step.
- 28-task benchmark harness with automatic checks: **verified**, and it
  correctly exposed its own 4 missing answer rows.
- Tokenizer training/save/load at vocab 8192: **verified**.
- Teacher generation from real HF models on T4: **verified** — Qwen3.5-4B
  loaded (9.34 GB) and produced 24 answers before the process was stopped.

## What is incomplete or incompatible

- Benchmark coverage: 24 of 28 tasks only.
- Python and Rust checkpoints are not interchangeable.
- Qwen3.5-4B is **multimodal and hybrid-attention** (see Phase 3).

Nothing was modified in Phase 1.