# Don't Care AI — system architecture

```text
User
  |
  v
Rust application / orchestrator
  |-------------------|-------------------|-------------------|
  v                   v                   v                   v
Local Transformer   Web tools          Coding tools       Computer / voice tools
(tokenize, train,   (search, fetch,    (repository and    (bounded OS, audio,
 infer, checkpoint)  extract, cite)     sandbox boundary)  transcription, speech)
  |                   |                   |                   |
  +-------------------+-------------------+-------------------+
                      v
             Evidence / response composer
                      v
                    Answer
```

## Design principles
- The neural-network implementation and training pipeline are Rust-based.
- Tool capabilities are separate from model weights; external tools do not become learned model capabilities merely by being connected.
- Web results retain source URLs and retrieval metadata.
- Deep answers distinguish sourced facts from analysis.
- Generated code must not run without an isolated sandbox.
- Dataset provenance, train/validation separation, and checkpoint regression protection are required.

## Model configuration

`config/dcai23m.toml` currently configures a 150,004,736-parameter decoder-only Transformer. The filename is historical and does not describe the actual parameter count. See [`NEURAL_NETWORK_ARCHITECTURE.md`](NEURAL_NETWORK_ARCHITECTURE.md) for the implemented layers, parameter accounting, training path, and limitations.

The 160 MiB quantized-weight budget is a target, not a measured artifact size. Serialized sizes must be measured from a real checkpoint. The repository does not include pretrained 150M weights.
