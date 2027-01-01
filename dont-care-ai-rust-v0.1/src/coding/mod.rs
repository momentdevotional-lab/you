//! Future coding assistance. Never execute generated code on the host; add a sandbox first.
#[derive(Debug, Clone)]
#[allow(dead_code)] // reserved for the sandboxed coding layer
pub struct CodeTask { pub language: String, pub request: String }
