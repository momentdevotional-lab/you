# CPU / CUDA runtime selection

- **Default build and runtime: CUDA GPU.** The Cargo default feature enables CUDA, and matrix products dispatch to CUDA unless overridden.
- Build with `cargo build --release`; this requires NVIDIA CUDA Toolkit `nvcc` and a compatible CUDA runtime/driver.
- Select a GPU index with `DCAI_CUDA_DEVICE=0` (default 0).
- Explicit CPU override: `DCAI_DEVICE=cpu cargo run --release --no-default-features -- ...`.
- CUDA mode fails loudly if the runtime cannot find a CUDA device or a CUDA operation fails; it does not silently pretend to run on GPU.
- CUDA is wired into `mm`, `mm_abt`, and `mm_atb`, the dense matrix multiplication primitives used by the Transformer forward/backward paths. Other scalar/elementwise operations remain host-side.
- Each matmul currently copies inputs/results across PCIe and uses a simple CUDA kernel. This is a real CUDA execution path, but not a fully GPU-resident or tuned cuBLAS/batched backend.
