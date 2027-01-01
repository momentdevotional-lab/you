# Phase 3 — Direct weight transfer: verdict

**Method A is BLOCKED. No teacher weight can be transferred into the student.**

This is a measured conclusion from the teachers' real `config.json` files, not
an assumption. It is reported now, before any import code is written, because
writing a tensor mapper here would be theatre.

## Measured architecture table

| | hidden | layers | heads | kv | ffn | vocab | head_dim |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **student** (`arch.rs`) | 512 | 24 | 8 | 4 | 3442 | 8192 | 64 |
| Qwen3.5-4B | 2560 | 32 | 16 | 4 | 9216 | 248320 | 256 |
| Phi-4-mini-instruct | 3072 | 32 | 24 | 8 | 8192 | 200064 | 128 |

Only `num_kv_heads` overlaps, and matching KV heads alone conveys nothing:
`wk`/`wv` are `(d, kv_dim)` and `d` differs by 5-6x.

## Why not a projection-based transfer

A random or PCA projection from 2560 to 512 would produce tensors of the right
*shape* and no useful *function*. Every weight would be a linear map onto a
subspace the teacher never used. Reporting that as "tensors transferred" would
be exactly the fake result this brief forbids. It is not implemented.

## Structural blockers beyond dimensions

Qwen3.5-4B is `Qwen3_5ForConditionalGeneration` — a **multimodal** model
(`image_token_id` present) with **hybrid attention**:

- `layer_types` alternates `linear_attention` (3 layers) / `full_attention`
  (1 layer), `full_attention_interval = 4`
- `attn_output_gate = true`
- `head_dim = 256`, divisible into hidden 2560 as 10 heads, but configured as
  16 heads with explicit `head_dim`
- vocab 248320 vs student 8192

The student is a plain dense-attention decoder. There is no linear-attention
state to map, and no gated output projection to receive `attn_output_gate`
weights.

## Additional hard constraint: checkpoint format

The Rust checkpoint stores exactly `N_MATS = 11` matrices, shapes from
`expected_shapes(cfg)`. Any imported tensor must fit one of those 11 slots.
Teacher layers number 32 (both teachers) vs the student's 24, so even a
same-width teacher could not map 1:1 without dropping or fusing 8 layers.

## What this means for the plan

Phase 3 falls through to **Method B, response distillation**, exactly as the
brief specifies for this case. Method C (representation/adapter transfer)
requires a shared hidden space; there is none (512 vs 2560 vs 3072 with
different tokenizers), so it is likewise blocked and is not implemented.

Both BLOCKED verdicts are functional, not cosmetic: they are why the teaching
engine must generate responses rather than copy weights.