# Don't Care AI — implemented neural-network architecture

## Status and scope

The repository already contains a real, trainable decoder-only Transformer implemented in Rust. This is not a mock neural-network placeholder and it is not merely an API wrapper. The primary configurable implementation is `src/model/transformer.rs`; `src/model/nn.rs` is an older, smaller neural-network path. The application configuration is mapped into the Transformer by `TransformerConfig::from_app`.

The configured target in `config/dcai23m.toml` is **150,004,736 trainable parameters**. The configuration filename `dcai23m.toml` is misleading; it does not configure a 23-million-parameter model.

## Forward architecture

```text
Token IDs
   |
   v
Byte-level BPE token embeddings (tied input/output embeddings)
   |
   v
24 × pre-normalized decoder blocks
   |-- RMSNorm
   |-- Causal grouped-query self-attention
   |     |-- 8 query heads
   |     |-- 4 key/value heads
   |     |-- RoPE on query/key vectors
   |     `-- residual connection
   |-- RMSNorm
   |-- SwiGLU feed-forward network
   `-- residual connection
   |
   v
Final RMSNorm
   |
   v
Tied vocabulary projection
   |
   v
Next-token logits / cross-entropy objective
```

## Configured dimensions

| Setting | Value |
|---|---:|
| Vocabulary | 8,192 |
| Context window | 1,024 tokens |
| Hidden width | 512 |
| Decoder blocks | 24 |
| Query heads | 8 |
| KV heads | 4 |
| Head dimension | 64 |
| SwiGLU hidden width | 3,442 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Embeddings | Tied |

## Parameter accounting

The implementation's analytic and tensor parameter-count tests assert 150,004,736 parameters for the configured architecture. This count is a shape/configuration fact, not evidence that the model has been trained or that it has useful general capabilities.

At FP32, the raw parameter tensors require approximately 600 MB (decimal). INT8 size estimates do not establish that a complete INT8 inference path is being used successfully. The actual serialized checkpoint and peak runtime memory must be measured.

## Training and inference paths

- `src/bpe.rs`: byte-level BPE tokenizer.
- `src/data.rs`: validated JSONL training examples.
- `src/train_transformer.rs`: corpus packing, training loop, held-out validation, checkpoint promotion, and optimizer-state persistence.
- `src/model/transformer.rs`: Transformer parameters, forward pass, loss, backward pass, optimizer step, and incremental decoding/KV cache.
- `src/checkpoint_v4.rs`: Transformer checkpoint and optimizer-state persistence.
- `src/generate.rs`: checkpoint-backed text generation.
- `src/eval.rs`: evaluation utilities.
- `src/arch.rs`: canonical target configuration, analytic parameter count, and architecture consistency test.

## What this network does not currently prove or provide

- The ZIP contains no pretrained 150M checkpoint. A newly initialized network produces untrained output until trained.
- Training loss reduction alone does not prove reasoning, coding competence, factual reliability, or general intelligence. Those require held-out task benchmarks.
- A text-only decoder is not an image or video generator and does not understand images without a vision encoder and multimodal training.
- Web search, computer control, and voice services are external tool integrations, not capabilities stored in the Transformer weights.
- The configured INT8/Q4 size targets must not be described as verified inference support without end-to-end checkpoint export, load, and generation tests.

## Engineering invariants

1. Keep the existing Transformer and checkpoint formats unless a migration is explicitly designed and tested.
2. Check parameter counts against both the configuration and allocated tensors.
3. Keep training, validation, and test data separated.
4. Check gradients numerically on small deterministic configurations.
5. Compare checkpoints on independent benchmarks before promoting a new model.
6. Never report training or benchmark results that were not actually run.
