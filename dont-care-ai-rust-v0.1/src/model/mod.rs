//! Tokenizer, decoder-only Transformer, training and inference implementation.
pub mod nn;
pub mod int8;
pub mod transformer;

#[derive(Debug, Clone)]
pub struct ModelConfig { pub vocab_size: usize, pub context_length: usize, pub hidden_size: usize, pub layers: usize }
impl Default for ModelConfig {
    fn default() -> Self { Self { vocab_size: 8_192, context_length: 1_024, hidden_size: 512, layers: 8 } }
}
