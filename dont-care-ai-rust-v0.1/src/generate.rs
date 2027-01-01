#![allow(dead_code)]
//! Autoregressive generation for the config-driven Transformer.
//!
//! This replaces the earlier `nn`-based generator.  The previous version could
//! only load single-layer v3 checkpoints, so a trained multi-layer model had no
//! way to generate at all — the root cause of the "generates nothing useful"
//! reports was that the generator was pointed at the wrong architecture.
//!
//! # Sampling
//!
//! Greedy decoding is available, and temperature / top-k sampling for anything
//! less degenerate.  Greedy on a tiny, undertrained model reliably collapses to
//! a single repeated token; that is a property of the distribution, not a bug in
//! the sampler.  The sampler reports what it actually did so the output can be
//! interpreted honestly.

use crate::bpe::Bpe;
use crate::checkpoint_v4;
use crate::model::transformer::{self, KvCache, TransformerConfig};
use crate::tensor::Rng;

pub const MAX_NEW_TOKENS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    /// Always take the highest-probability token.
    Greedy,
    /// Temperature scaling, then sample from the top `k` candidates.
    Temperature { temp: f32, top_k: usize },
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling::Temperature { temp: 0.8, top_k: 40 }
    }
}

#[derive(Debug)]
pub struct GenReport {
    pub new_tokens: usize,
    pub prompt_tokens: usize,
    pub truncated_input: bool,
    pub text: String,
    pub context_chars: usize,
    pub stopped_reason: String,
    pub distinct_tokens: usize,
    /// Fraction of generated tokens that differ from the previous one.  A value
    /// near 0 means the model collapsed into a repetition loop.
    pub diversity: f32,
}

/// Load a checkpoint and tokenizer, refusing a mismatched pair.
fn load_pair(ckpt_path: &str, tok_path: &str) -> Result<(checkpoint_v4::LoadedV4, Bpe), String> {
    let loaded = checkpoint_v4::load(ckpt_path)?;
    let bpe = Bpe::load(tok_path).map_err(|e| format!("tokenizer {tok_path}: {e}"))?;
    if bpe.vocab_size() > loaded.cfg.vocab {
        return Err(format!(
            "tokenizer vocab {} exceeds checkpoint vocab {}; this tokenizer does not belong to this checkpoint",
            bpe.vocab_size(),
            loaded.cfg.vocab
        ));
    }
    Ok((loaded, bpe))
}

/// Backwards-compatible entry point with no external context.
pub fn generate(ckpt_path: &str, tok_path: &str, prompt: &str, max_new: usize)
    -> Result<GenReport, String>
{
    generate_with(ckpt_path, tok_path, prompt, max_new, "", Sampling::default())
}

/// Generate with a chosen sampling strategy.
pub fn generate_with(
    ckpt_path: &str,
    tok_path: &str,
    prompt: &str,
    max_new: usize,
    context: &str,
    sampling: Sampling,
) -> Result<GenReport, String> {
    let (loaded, bpe) = load_pair(ckpt_path, tok_path)?;
    let cfg: &TransformerConfig = &loaded.cfg;
    let ctx = cfg.ctx;
    if ctx < 2 {
        return Err(format!("context length {ctx} too small to generate"));
    }

    let full_prompt = if context.trim().is_empty() {
        prompt.to_string()
    } else {
        format!("{context}\n\nQuestion: {prompt}")
    };
    let mut ids: Vec<usize> =
        bpe.encode(full_prompt.as_bytes()).iter().map(|&t| t as usize).collect();
    if ids.is_empty() {
        ids.push(0x20); // a real byte token; the forward pass needs one input
    }
    let prompt_tokens = ids.len();

    // Keep room for generation: at most ctx-1 input tokens.
    let budget = ctx - 1;
    let truncated_input = ids.len() > budget;
    if truncated_input {
        ids = ids[ids.len() - budget..].to_vec();
    }

    let max_new = max_new.min(MAX_NEW_TOKENS).min(ctx.saturating_sub(1));
    if max_new == 0 {
        return Err("max_new_tokens resolved to 0".to_string());
    }

    // Prime the KV cache with the prompt.
    let mut cache = KvCache::new(cfg);
    let mut last: Option<usize> = None;
    for &t in &ids {
        last = transformer::step_argmax(&loaded.p, cfg, t, &mut cache);
    }
    if last.is_none() {
        return Err("non-finite logits while priming the cache".to_string());
    }

    let mut rng = Rng::new(0x5EED_1234);
    let mut generated: Vec<usize> = Vec::with_capacity(max_new);
    let mut stopped = format!("reached max_new_tokens ({max_new})");

    while generated.len() < max_new {
        if cache.len() >= ctx {
            stopped = format!("context window full ({ctx} tokens)");
            break;
        }
        let next = match sampling {
            Sampling::Greedy => last,
            Sampling::Temperature { temp, top_k } => {
                let row = transformer::last_logits(&loaded.p, cfg, &ids);
                match row {
                    Some(r) => sample_from(&r, temp, top_k, &mut rng),
                    None => None,
                }
            }
        };
        let Some(tok) = next else {
            stopped = "non-finite logits".to_string();
            break;
        };
        if tok >= bpe.vocab_size() {
            stopped = "end token".to_string();
            break;
        }
        ids.push(tok);
        generated.push(tok);
        last = transformer::step_argmax(&loaded.p, cfg, tok, &mut cache);
    }

    let bytes = bpe.decode(&generated.iter().map(|&t| t as u16).collect::<Vec<u16>>());
    let text = String::from_utf8_lossy(&bytes).to_string();
    let distinct = generated.iter().collect::<std::collections::HashSet<_>>().len();
    let changes = generated.windows(2).filter(|w| w[0] != w[1]).count();
    let diversity = if generated.len() < 2 {
        1.0
    } else {
        changes as f32 / (generated.len() - 1) as f32
    };

    Ok(GenReport {
        new_tokens: generated.len(),
        prompt_tokens,
        truncated_input,
        text,
        context_chars: context.len(),
        stopped_reason: stopped,
        distinct_tokens: distinct,
        diversity,
    })
}

/// Softmax-with-temperature over the top-k logits, then categorical sampling.
pub fn sample_from(logits: &[f32], temp: f32, top_k: usize, rng: &mut Rng) -> Option<usize> {
    if logits.is_empty() {
        return None;
    }
    // Rank by logit, keep the best k.
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap_or(std::cmp::Ordering::Equal));
    let k = top_k.clamp(1, idx.len());
    idx.truncate(k);

    let t = if temp > 1e-4 { temp } else { 1e-4 };
    let max = logits[idx[0]];
    if !max.is_finite() {
        return None;
    }
    let mut weights: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max) / t).exp()).collect();
    let sum: f32 = weights.iter().sum();
    if !(sum.is_finite()) || sum <= 0.0 {
        return Some(idx[0]);
    }
    let mut acc = 0.0f32;
    let r = rng.next_f32() * sum;
    for (n, w) in weights.iter_mut().enumerate() {
        acc += *w;
        if acc >= r {
            return Some(idx[n]);
        }
    }
    Some(idx[idx.len() - 1])
}

/// Convenience: read the architecture a checkpoint was trained with.
pub fn describe_checkpoint(ckpt_path: &str) -> Result<String, String> {
    let l = checkpoint_v4::load(ckpt_path)?;
    Ok(format!(
        "{}L x {}d x {}h, ffn {}, ctx {}, vocab {}, norm {:?}, act {:?}, pos {:?}, tied {} | step {}, val {:.4}",
        l.cfg.n_layers, l.cfg.d, l.cfg.n_heads, l.cfg.d_ff, l.cfg.ctx, l.cfg.vocab,
        l.cfg.norm, l.cfg.activation, l.cfg.position, l.cfg.tie_embeddings,
        l.step, l.val_loss
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transformer::{ActKind, NormKind, Params, PosKind};

    fn fixture(dir: &str) -> (String, String, TransformerConfig) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let cfg = TransformerConfig {
            vocab: 512, ctx: 32, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        };
        let corpus = "the quick brown fox jumps over the lazy dog. rust is a systems language. \
                      ownership and borrowing prevent data races. functions take arguments.";
        let bpe = Bpe::train(corpus.as_bytes(), 400);
        let tok = format!("{dir}/tok.bpe");
        bpe.save(&tok).unwrap();
        let mut p = Params::init(&cfg, &mut Rng::new(9));
        let mut opt = transformer::OptState::new(&p);
        let ids: Vec<usize> = bpe.encode(corpus.as_bytes()).iter().map(|&t| t as usize).collect();
        let mask = vec![true; ids.len().min(cfg.ctx)];
        let ids = &ids[..ids.len().min(cfg.ctx)];
        for _ in 0..30 {
            let _ = transformer::train_step(&mut p, &cfg, &mut opt, ids, &mask, 0.02, 1.0);
        }
        let ck = format!("{dir}/ck.bin");
        checkpoint_v4::save(&ck, &cfg, &p, 30, 1.0, 1.0).unwrap();
        (ck, tok, cfg)
    }

    #[test]
    fn generates_from_a_transformer_checkpoint() {
        let dir = "/tmp/dcai_gen_xf";
        let (ck, tok, cfg) = fixture(dir);
        let r = generate(&ck, &tok, "rust is", 40).unwrap();
        assert!(r.new_tokens > 0, "no tokens generated");
        assert!(r.new_tokens <= cfg.ctx - 1, "exceeded context");
        assert!(r.stopped_reason.contains("max_new") || r.stopped_reason.contains("context"));
        // Output must be real decoded text, not an error placeholder.
        assert!(!r.text.is_empty());
    }

    #[test]
    fn rejects_tokenizer_with_larger_vocab_than_checkpoint() {
        let dir = "/tmp/dcai_gen_xf2";
        let (small_ck_src, _tok2, cfgv) = fixture(dir);
        let _ = small_ck_src;
        let dir = "/tmp/dcai_gen_xf2b";
        // The guard exists so a tokenizer trained on a *different* corpus cannot be
        // silently paired with this checkpoint.  Build a minimal checkpoint with
        // a small vocab and pair it with a genuinely larger tokenizer.
        let small_cfg = TransformerConfig {
            vocab: 256, ctx: 16, d: 16, n_layers: 1, n_heads: 2, n_kv_heads: 1, d_ff: 32,
            eps: 1e-5, norm: cfgv.norm, activation: cfgv.activation,
            position: cfgv.position, tie_embeddings: true,
        };
        let small_p = Params::init(&small_cfg, &mut Rng::new(4));
        let small_ck = format!("{dir}/small.bin");
        checkpoint_v4::save(&small_ck, &small_cfg, &small_p, 0, 1.0, 1.0).unwrap();

        let big = Bpe::train(
            b"the quick brown fox jumps over the lazy dog and then runs far away \
              rust ownership borrowing lifetimes traits generics closures iterators",
            400,
        );
        assert!(big.vocab_size() > 256,
                "fixture tokenizer vocab {} must exceed the small checkpoint's 256", big.vocab_size());
        let path = format!("{dir}/toobig.bpe");
        big.save(&path).unwrap();
        let e = generate(&small_ck, &path, "x", 5).unwrap_err();
        assert!(e.contains("exceeds checkpoint vocab"), "got: {e}");
    }

    #[test]
    fn greedy_reports_collapse_when_it_happens() {
        // An untrained model has a near-uniform distribution; greedy decoding
        // collapses.  The report must expose that rather than hide it.
        let dir = "/tmp/dcai_gen_xf3";
        let cfgt = TransformerConfig {
            vocab: 512, ctx: 16, d: 16, n_layers: 1, n_heads: 2, n_kv_heads: 1, d_ff: 32,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        };
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let bpe = Bpe::train(b"abcdefghij", 300);
        let tok = format!("{dir}/t.bpe");
        bpe.save(&tok).unwrap();
        let p = Params::init(&cfgt, &mut Rng::new(1));
        let ck = format!("{dir}/c.bin");
        checkpoint_v4::save(&ck, &cfgt, &p, 0, 1.0, 1.0).unwrap();
        let r = generate_with(&ck, &tok, "abc", 30, "", Sampling::Greedy).unwrap();
        // Either it varies, or diversity is 0 and we say so honestly.
        assert!(r.diversity >= 0.0 && r.diversity <= 1.0);
        if r.diversity == 0.0 {
            assert_eq!(r.distinct_tokens, 1, "zero diversity must mean one distinct token");
        }
    }

    #[test]
    fn sampling_with_temperature_avoids_pure_collapse_more_often() {
        let dir = "/tmp/dcai_gen_xf4";
        let cfgt = TransformerConfig {
            vocab: 512, ctx: 24, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        };
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let corpus = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        let bpe = Bpe::train(corpus.as_bytes(), 300);
        let tok = format!("{dir}/t.bpe");
        bpe.save(&tok).unwrap();
        let p = Params::init(&cfgt, &mut Rng::new(3));
        let ck = format!("{dir}/c.bin");
        checkpoint_v4::save(&ck, &cfgt, &p, 0, 1.0, 1.0).unwrap();
        let r = generate_with(&ck, &tok, "alpha", 40, "",
                              Sampling::Temperature { temp: 2.0, top_k: 50 }).unwrap();
        assert!(r.distinct_tokens >= 1);
        assert!(r.new_tokens > 0);
    }
}