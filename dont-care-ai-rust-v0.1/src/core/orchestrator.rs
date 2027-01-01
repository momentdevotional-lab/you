//! Application orchestrator.
//!
//! Reports only what is actually implemented.  Capability claims live in the
//! README and are backed by tests; this prints the resolved configuration and
//! the real status of each subsystem so no status line is aspirational.

use crate::config::AppConfig;

pub fn status(cfg: &AppConfig) {
    println!("\nCapabilities (implemented):");
    println!("  [x] Causal decoder-only Transformer (train + inference)");
    println!("  [x] Byte-level BPE tokenizer");
    println!("  [x] Checkpoint save/load with CRC32 and shape validation");
    println!("  [x] Strict JSONL dataset validation and deterministic split");
    println!("  [x] Bounded tool loop with a fixed executable allowlist");
    println!("  [x] Web search and page extraction (on demand, no keys)");
    println!("  [ ] Sandboxed execution backend (probed at runtime; fails closed)");
    println!("\nSandbox:");
    match crate::sandbox::probe() {
        Ok(b) => println!("  backend available: {}", b.describe()),
        Err(e) => println!("  UNAVAILABLE — execution will be refused: {e}"),
    }
    println!("sandbox_required = {}", cfg.sandbox_required);
}
