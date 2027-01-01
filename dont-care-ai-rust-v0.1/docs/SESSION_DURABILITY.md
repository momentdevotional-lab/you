# Session durability — measured failures and the actual fix

Written 2026-12-31 after six lost Colab sessions.

## Losses observed

| Session | Hardware | Outcome |
| --- | --- | --- |
| `dcai-gpu3` | T4 | lost early; Qwen answers and checkpoints never saved |
| `dcai-gpu4` | T4 | lost ~22:05 UTC, 224/723 regenerated, only 112 answers recovered |
| `dcai-gpu5` | T4 | lost ~22:12 UTC, no saved progress |
| `dcai-gpu6` | T4 | alive+idle at handoff, gone on restart (no active sessions) |
| `cb4fc6` | T4 | lost after Qwen load, 24 answers generated but only 16 recovered |
| `8bdc4d` | T4 | lost within minutes of creation, never used |
| `fb2f16` | T4 | lost during generation |
| `074823` | T4 | lost at first poll after creation |
| `cd15c9` | T4 | current attempt |

Nine creations, four usable, five lost. Average lifetime of a T4 session in this
sandbox is **minutes to tens of minutes**, not hours.

## Root cause

`colab exec` drives a Jupyter kernel over the tunnel API. The kernel process is
tied to the exec call that started it. When that call ends, the VM is reclaimed.
A `nohup ... &` inside the kernel does not outlive the kernel.

Consequence: long generation cannot be run as one `colab exec`. It must either

- run in slices short enough to finish inside one exec, writing progress out
  every slice, or
- be driven from a client that keeps the kernel alive for hours.

## What was tried and did NOT solve it

- `nohup python ... &` + `pgrep` verification — process died with the kernel.
- Resuming by id-skip — works, but each lost session pays the 9.34 GB
  re-download first (~6-8 min), so throughput per session is tiny.
- Google Drive mount — `ValueError: mount failed`. Drive authorisation needs an
  interactive consent step that a headless exec cannot complete.
  **BLOCKED without a human clicking mount in the browser.**

## The workaround that is now in code

`teacher_gen_durable.py`:

1. resumes by id (never duplicates),
2. `flush` + `fsync` every `--flush-every` rows (default 20),
3. writes a gzip snapshot to `--snapshot-dir` after every flush,
4. reports `snapshot_dir NONE` explicitly when no durable sink exists.

The snapshot path is the contract: point it at Drive when mounted, and a lost
session costs one flush interval of work instead of everything.

## Honest throughput measurement

Qwen3.5-4B, batch 8, max_new 1024, T4 without `flash-linear-attention` or
`causal_conv1d`: **16 rows in ~10 minutes**. Both kernels are missing and
transformers warns on every generation call that it is falling back to the
reference PyTorch path. `flash-linear-attention` installed successfully; the
`causal_conv1d` wheel did not complete.

723 prompts at that rate is ~7.5 hours of *continuous* VM time. Given the
observed session lifetime, that cannot be completed in one session here.

## What this means for the 723 target

The target is unreachable in this environment as configured. Options, in order
of honesty:

1. **Reduce scope.** The 723 prompts already have answers; regeneration only
   improves quality (measured: 172 regens bought +166 usable rows). A subset —
   say the 200 most valuable failing prompts — is achievable in one or two
   sessions.
2. **Move the job off this sandbox.** nanoMuse Desktop or a local machine can
   hold a VM for hours.
3. **Keep grinding.** Re-download 9.34 GB per session, get ~50-100 rows each.
   Possible but wasteful.

None of these is "complete in 7.5 hours while also writing Rust". That claim
would be false and is not made here.