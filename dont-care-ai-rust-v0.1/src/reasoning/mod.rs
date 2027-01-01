//! Future evidence-based answer composition and source-grounding layer.
#[derive(Debug, Clone)]
#[allow(dead_code)] // reserved for the source-grounding layer
pub struct Evidence { pub source_url: String, pub excerpt: String }
