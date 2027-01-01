# Don't Care AI — Rust neural-network project v0.1

**Don't Care AI** is a Rust AI model/application project with an implemented decoder-only Transformer, training pipeline, inference, and supporting tools.

## Included
- Dependency-free Rust CLI and byte-level BPE tokenizer
- Decoder-only causal Transformer with RoPE, RMSNorm, SwiGLU, full backward propagation, AdamW, checkpoints, and incremental generation
- JSONL corpus cleaning, train/validation split, and corpus-based training commands
- Supporting modules for search, coding, computer control, retrieval, voice, and evaluation
- Default configuration and architecture documentation

The default decoder configuration has 150,004,736 trainable parameters. The
repository does not include pretrained model weights; the configured model
must be trained on a local corpus. Quantized weight-size targets are estimates
until an actual checkpoint is written and measured.

## Requirements and run
Install Rust (`rustc` and `cargo`), then:

```sh
cargo run
cargo run -- --help
cargo run -- --version
cargo test
```

No third-party crates are required by this initial scaffold.

## Teacher-response distillation

`distill` sends one prompt per nonblank line to an OpenAI-compatible
`/chat/completions` endpoint and writes validated teacher responses in the
JSONL format accepted by `train2`. This supports hosted APIs and compatible
local servers (including a Colab-hosted server reachable from this machine);
it does not import arbitrary teacher weights or logits.

```sh
# Prepare a diverse prompt list (at least 4 examples and enough to leave
# both train and validation rows after the deterministic split).
# Set OPENROUTER_API_KEY in your shell environment before running.
cargo run --release -- distill --prompts prompts.txt --out teacher.jsonl \
  --model nvidia/nemotron-3-ultra-550b-a55b:free --domain coding
cargo run --release -- train2 --data teacher.jsonl --config config/default.toml \
  --out runs/150m-distilled --steps 100
```

For a local or Colab-hosted OpenAI-compatible server, supply its reachable
endpoint and model name; use `--api-key-env PROVIDER_API_KEY` for authenticated
services or `--no-api-key` only when the endpoint needs no authentication.
Requests are capped at 20 by default (`--limit`, maximum 200), output files
are not overwritten unless `--append` is supplied, and teacher answers are
written incrementally so completed examples survive interruptions. Hosted
providers may charge for requests and receive the prompts you submit; do not
send private data unless you trust the provider's data handling.

This is response-level supervised distillation, not direct transfer of model
weights or probability logits. Distill focused datasets with `--domain coding`,
`math`, `cybersecurity`, `web`, or `automation`; cybersecurity teaching is
scoped to defensive, authorized work. These prompts guide teacher responses but
do not guarantee that the student becomes capable—evaluate trained checkpoints
on separate, held-out tasks.

## Spoken voice conversations

On Linux, `voice reply` records from the microphone with ALSA `arecord`,
transcribes through OpenAI, generates a response using the local student
checkpoint, synthesizes speech through OpenAI, and plays the output with
`aplay` for WAV or `ffplay`/`mpg123` for MP3. Install the recorder and player
utilities and set `OPENAI_API_KEY` in the environment. Existing WAV, MP3, M4A,
WebM, OGG, and FLAC recordings can also be transcribed.

```sh
cargo run --release -- voice reply --ckpt runs/my-model/best.bin \
  --tokenizer runs/my-model/tokenizer.bpe --out reply.wav --seconds 5
cargo run --release -- voice transcribe --input question.wav --out transcript.txt
cargo run --release -- voice speak --text "Hello there." --out greeting.mp3
```

Voice recordings are sent to OpenAI for transcription and generated response
audio is retrieved from OpenAI; review its current data handling, pricing, and
availability before sending sensitive audio. The CLI announces when it sends
audio/text, saves the speech file before playback, refuses to overwrite
existing output, and caps microphone recording at 30 seconds.

The student still has no image/video encoder or document-understanding
pipeline. Those modalities need architecture changes and their own training
and evaluation. The default build uses CPU kernels. An opt-in CUDA backend is
available for the three dense matrix-product primitives used by the Transformer.
Build it with CUDA Toolkit (`nvcc`) and run with `DCAI_DEVICE=cuda`; set
`DCAI_CUDA_DEVICE=0` to select a device. `DCAI_DEVICE=cpu` (or an unset
variable) keeps the CPU path. CUDA builds require an NVIDIA driver and a
compatible CUDA runtime at execution. This first backend transfers operands
for each matrix product and uses a straightforward CUDA kernel; it is a
functional GPU execution path, not a tuned cuBLAS/batched implementation, so
benchmark it on the target GPU before long training runs.

```sh
# Default build / run: CUDA GPU (requires nvcc + CUDA runtime/driver)
cargo build --release
DCAI_CUDA_DEVICE=0 cargo run --release -- train2 --data data/docs_big.jsonl --config config/default.toml --out runs/cuda --steps 100

# Explicit CPU override
DCAI_DEVICE=cpu cargo run --release --no-default-features -- train2 --data data/docs_big.jsonl --config config/default.toml --out runs/cpu --steps 100
```

## Structure
- `src/core`: request orchestration boundary
- `src/model`: implemented decoder-only Transformer, legacy minimal neural-network path, and INT8 support
- `src/search`: future web search and source retrieval
- `src/reasoning`: evidence-based deep-answer composition
- `src/coding`: coding assistance boundary; sandbox required before execution
- `config/default.toml`: prototype settings
- `docs/ARCHITECTURE.md`: system architecture
- `docs/NEURAL_NETWORK_ARCHITECTURE.md`: implemented neural-network design and execution path
- `assets/dont-care-ai-architecture.png`: project artwork and architecture overview

## Safety and upgrade rules
1. Keep model/application implementation in Rust.
2. Never execute generated code directly on the host; implement an isolated sandbox first.
3. Keep API keys out of source control.
4. Preserve configs and compatible checkpoints when upgrading.
5. Validate datasets and evaluate checkpoints before promotion.

## Next milestones
1. Implement Rust HTTP search adapter with source URLs and retrieval metadata.
2. Continue validating and improving the existing configurable decoder-only Transformer.
3. Strengthen dataset validation, training reproducibility, and independent capability benchmarks.
4. Add sandboxed coding tools and independent evaluation.
5. Benchmark actual checkpoint size, inference latency, memory use, and verified quantized inference.
