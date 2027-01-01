use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=cuda/matmul.cu");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() { return; }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let obj = out.join("dcai_cuda_matmul.o");
    let lib = out.join("libdcai_cuda_matmul.a");
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".into());

    let status = Command::new(&nvcc)
        .args(["-O3", "-Xcompiler", "-fPIC", "-c", "cuda/matmul.cu", "-o"])
        .arg(&obj).status().expect("CUDA feature requires NVIDIA nvcc in PATH (or set NVCC)");
    assert!(status.success(), "nvcc failed compiling cuda/matmul.cu");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".into());
    let status = Command::new(ar).arg("crus").arg(&lib).arg(&obj)
        .status().expect("failed to invoke ar");
    assert!(status.success(), "failed to archive CUDA object");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=dcai_cuda_matmul");
    println!("cargo:rustc-link-lib=dylib=cudart");
}
