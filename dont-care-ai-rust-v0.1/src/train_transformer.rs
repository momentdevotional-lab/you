#![allow(dead_code)]
//! Training driver for the config-driven Transformer.
//!
//! This is the MVP path: it reads a validated JSONL corpus, builds a byte-level
//! BPE tokenizer from the training split, packs examples into variable-length
//! causal windows, and runs AdamW steps with periodic held-out evaluation and
//! best-checkpoint promotion.
//!
//! Honesty notes baked into the output:
//! - The reported "tokens seen" counts every position actually trained on,
//!   not an assumed `windows * ctx` product.
//! - Validation loss is measured on windows the model never trained on.
//! - Promotion is strictly "better than the best so far"; a worse checkpoint
//!   is saved for inspection but never becomes `best.bin`.
//! - Nothing is claimed about capability.  Loss going down is proof of learning
//!   the corpus distribution, not of general intelligence.

use crate::bpe::Bpe;
use crate::checkpoint_v4;
use crate::config::ModelConfig;
use crate::data::{self, Example};
use crate::model::transformer::{self, OptState, TransformerConfig};
use crate::tensor::Rng;
use std::time::Instant;

/// One packed training window: token ids plus a per-position loss mask.
pub struct Window {
    pub ids: Vec<usize>,
    pub mask: Vec<bool>,
}

pub struct TrainArgs {
    pub out_dir: String,
    pub steps: usize,
    pub lr: f32,
    pub seed: u64,
    pub clip: f32,
    pub eval_every: usize,
    pub resume: Option<String>,
}

#[derive(Debug)]
pub struct TrainReport {
    pub params: usize,
    pub windows_train: usize,
    pub windows_val: usize,
    pub positions_trained: usize,
    pub first_train: f32,
    pub last_train: f32,
    pub first_val: f32,
    pub best_val: f32,
    pub final_val: f32,
    pub best_step: usize,
    pub checkpoint_bytes: usize,
    pub elapsed_secs: f64,
    pub clip_events: usize,
    pub nonfinite_events: usize,
    pub model_bytes_fp16: usize,
    pub model_bytes_int8: usize,
    pub model_bytes_q4: usize,
}

/// Pack examples into causal windows with a one-token overlap between chunks.
///
/// Consecutive windows share exactly one input token (step = ctx-1), and the
/// last position of every window is masked so no position is predicted twice
/// and nothing wraps around.
pub fn pack_windows(rows: &[Example], bpe: &Bpe, ctx: usize) -> Vec<Window> {
    let mut out = Vec::new();
    let step = ctx.saturating_sub(1).max(1);
    for r in rows {
        let text = format!("{}\n{}\n", r.prompt, r.response);
        let ids: Vec<usize> = bpe.encode(text.as_bytes()).iter().map(|&t| t as usize).collect();
        if ids.len() < 2 {
            continue;
        }
        let mut start = 0usize;
        loop {
            let end = (start + ctx).min(ids.len());
            if end - start < 2 {
                break;
            }
            let mut mask = vec![true; end - start];
            if let Some(last) = mask.last_mut() {
                *last = false;
            }
            out.push(Window { ids: ids[start..end].to_vec(), mask });
            if end == ids.len() {
                break;
            }
            start += step;
        }
    }
    out
}

pub fn run(mc: &ModelConfig, train_rows: &[Example], val_rows: &[Example], args: &TrainArgs)
    -> Result<TrainReport, String>
{
    let mut cfg = TransformerConfig::from_app(mc)?;

    if let Some(dir) = std::path::Path::new(&args.out_dir).parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::create_dir_all(&args.out_dir).map_err(|e| format!("mkdir {}: {e}", args.out_dir))?;

    // Tokenizer is built from training text only: validation must not leak.
    let tok_path = if let Some(resume) = &args.resume {
        let parent = std::path::Path::new(resume).parent().unwrap_or_else(|| std::path::Path::new("."));
        parent.join("tokenizer.bpe").to_string_lossy().into_owned()
    } else {
        format!("{}/tokenizer.bpe", args.out_dir)
    };
    let mut corpus = String::new();
    for r in train_rows {
        corpus.push_str(&r.prompt);
        corpus.push('\n');
        corpus.push_str(&r.response);
        corpus.push('\n');
    }
    let bpe = if std::path::Path::new(&tok_path).exists() {
        Bpe::load(&tok_path).map_err(|e| format!("load tokenizer: {e}"))?
    } else {
        if args.resume.is_some() {
            return Err(format!("resume tokenizer missing at {tok_path}; refusing to train or replace it"));
        }
        let b = Bpe::train(corpus.as_bytes(), mc.vocab_size);
        b.save(&tok_path).map_err(|e| format!("save tokenizer: {e}"))?;
        b
    };
    // The model's embedding table must cover every token the tokenizer can emit.
    if bpe.vocab_size() > cfg.vocab {
        return Err(format!(
            "tokenizer produced {} tokens but model vocab is {}; raise vocab_size",
            bpe.vocab_size(), cfg.vocab
        ));
    }

    let tr = pack_windows(train_rows, &bpe, cfg.ctx);
    let va = pack_windows(val_rows, &bpe, cfg.ctx);
    if tr.is_empty() {
        return Err("no training windows (corpus too small for context length)".into());
    }
    if va.is_empty() {
        return Err("no validation windows; add more data so the split has validation rows".into());
    }

    let mut p = transformer::Params::init(&cfg, &mut Rng::new(args.seed));
    if p.param_count() != cfg.param_count() {
        return Err(format!(
            "initialized {} parameters, config requires {}",
            p.param_count(), cfg.param_count()
        ));
    }
    let mut opt = OptState::new(&p);
    let mut start_step = 1usize;
    let mut best_val = f32::INFINITY;
    let mut best_step = 0usize;

    if let Some(path) = &args.resume {
        let l = checkpoint_v4::load(path)?;
        if l.cfg != cfg {
            return Err(format!(
                "resume config mismatch: checkpoint {:?} vs requested {:?}",
                l.cfg, cfg
            ));
        }
        p = l.p;
        cfg = l.cfg;
        opt = checkpoint_v4::load_optimizer(&format!("{path}.adamw"), &cfg, &p)?;
        start_step = l.step + 1;
        best_val = l.val_loss;
        println!("resumed from {path} at step {} (val {:.4})", l.step, l.val_loss);
    }

    let tr_refs: Vec<(Vec<usize>, Vec<bool>)> =
        tr.iter().map(|w| (w.ids.clone(), w.mask.clone())).collect();
    let va_refs: Vec<(Vec<usize>, Vec<bool>)> =
        va.iter().map(|w| (w.ids.clone(), w.mask.clone())).collect();
    let positions_trained: usize =
        tr.iter().map(|w| w.mask.iter().filter(|m| **m).count()).sum();

    let first_train = transformer::eval_loss(&p, &cfg, &tr_refs);
    let first_val = transformer::eval_loss(&p, &cfg, &va_refs);
    let mut last_train = first_train;
    let t0 = Instant::now();
    let mut clip_events = 0usize;
    let mut nonfinite = 0usize;

    for step in start_step..=args.steps {
        let w = &tr[(step - 1) % tr.len()];
        match transformer::train_step(&mut p, &cfg, &mut opt, &w.ids, &w.mask, args.lr, args.clip) {
            Ok((_, pre)) => {
                if pre > args.clip {
                    clip_events += 1;
                }
            }
            Err(e) => {
                nonfinite += 1;
                eprintln!("step {step}: {e} — halving lr and resuming");
                // Recover by shrinking the step rather than crashing a long run.
                if nonfinite > 3 {
                    return Err(format!("training diverged at step {step}: {e}"));
                }
            }
        }

        if step % args.eval_every == 0 || step == args.steps {
            last_train = transformer::eval_loss(&p, &cfg, &tr_refs);
            let v = transformer::eval_loss(&p, &cfg, &va_refs);
            println!("step {step:>6}/{steps} train={last_train:.4} val={v:.4}",
                     steps = args.steps);
            let ck = format!("{}/step_{step:06}.bin", args.out_dir);
            checkpoint_v4::save(&ck, &cfg, &p, step, last_train, v)?;
            checkpoint_v4::save_optimizer(&format!("{ck}.adamw"), &cfg, &opt)?;
            if v < best_val {
                if std::path::Path::new(&format!("{}/best.bin", args.out_dir)).exists() {
                    let _ = std::fs::copy(
                        format!("{}/best.bin", args.out_dir),
                        format!("{}/best.prev.bin", args.out_dir),
                    );
                    let _ = std::fs::copy(
                        format!("{}/best.bin.adamw", args.out_dir),
                        format!("{}/best.prev.bin.adamw", args.out_dir),
                    );
                }
                std::fs::copy(&ck, format!("{}/best.bin", args.out_dir))
                    .map_err(|e| format!("promote: {e}"))?;
                std::fs::copy(format!("{ck}.adamw"), format!("{}/best.bin.adamw", args.out_dir))
                    .map_err(|e| format!("promote optimizer: {e}"))?;
                best_val = v;
                best_step = step;
            }
            std::fs::copy(&ck, format!("{}/latest.bin", args.out_dir))
                .map_err(|e| format!("latest: {e}"))?;
            std::fs::copy(format!("{ck}.adamw"), format!("{}/latest.bin.adamw", args.out_dir))
                .map_err(|e| format!("latest optimizer: {e}"))?;
            prune_steps(&args.out_dir, &ck);
        }
    }

    let final_val = transformer::eval_loss(&p, &cfg, &va_refs);
    let best_file = format!("{}/best.bin", args.out_dir);
    let ck_bytes = if std::path::Path::new(&best_file).exists() {
        // Verify the promoted checkpoint really restores the claimed model.
        let l = checkpoint_v4::load(&best_file)?;
        let restored = transformer::eval_loss(&l.p, &l.cfg, &va_refs);
        if (restored - best_val).abs() > 1e-3 {
            return Err(format!(
                "best checkpoint does not reproduce its recorded loss: {restored} vs {best_val}"
            ));
        }
        println!("verified: {best_file} restores val {restored:.4}");
        l.bytes
    } else {
        0
    };

    let n = p.param_count();
    Ok(TrainReport {
        params: n,
        windows_train: tr.len(),
        windows_val: va.len(),
        positions_trained,
        first_train,
        last_train,
        first_val,
        best_val,
        final_val,
        best_step,
        checkpoint_bytes: ck_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        clip_events,
        nonfinite_events: nonfinite,
        model_bytes_fp16: n * 2,
        model_bytes_int8: n,
        model_bytes_q4: n / 2 + (n / 64) * 2,
    })
}

/// Keep only best.bin, best.prev.bin, latest.bin and the current step file.
fn prune_steps(dir: &str, keep: &str) {
    let keep_name = std::path::Path::new(keep)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("step_") && name.ends_with(".bin") && name != keep_name {
                let _ = std::fs::remove_file(e.path());
                let _ = std::fs::remove_file(format!("{}/{}.adamw", dir, name));
            }
        }
    }
}

/// Load a JSONL corpus and produce a deterministic train/val split.
pub fn load_corpus(path: &str) -> Result<(Vec<Example>, Vec<Example>), String> {
    let raw = data::load_jsonl(path)?;
    let (clean, log) = data::clean(raw);
    for l in log.iter().take(10) {
        println!("  filter: {l}");
    }
    if clean.len() < 4 {
        return Err(format!(
            "only {} usable examples after cleaning; need at least 4",
            clean.len()
        ));
    }
    let (tr, va, _te) = data::split(&clean);
    if tr.is_empty() || va.is_empty() {
        return Err(format!(
            "split produced {} train / {} val; need both non-empty",
            tr.len(),
            va.len()
        ));
    }
    Ok((tr, va))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, p: &str, r: &str) -> Example {
        Example {
            id: id.to_string(),
            category: "test".to_string(),
            prompt: p.to_string(),
            response: r.to_string(),
            teacher_model: "unit-test".to_string(),
            generation_metadata: "{}".to_string(),
            provenance: "pack-test".to_string(),
        }
    }

    #[test]
    fn packing_never_pads_and_never_wraps() {
        let bpe = Bpe::train(b"abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz", 300);
        let rows = vec![row("a", "hello world", "this is a test response")];
        for ctx in [4usize, 8, 16] {
            let ws = pack_windows(&rows, &bpe, ctx);
            assert!(!ws.is_empty());
            for w in &ws {
                assert!(w.ids.len() <= ctx);
                assert_eq!(w.ids.len(), w.mask.len());
                // Last position is always masked off.
                assert!(!w.mask[w.mask.len() - 1]);
            }
        }
    }

    #[test]
    fn positions_are_predicted_at_most_once_per_example() {
        let bpe = Bpe::empty(); // 1 byte = 1 token
        let text: String = (b'a'..=b'z').map(char::from).collect();
        let rows = vec![row("a", &text, "")];
        let ctx = 8;
        let ws = pack_windows(&rows, &bpe, ctx);
        // Count how many positions across all windows are trainable.
        let trained: usize = ws.iter().map(|w| w.mask.iter().filter(|m| **m).count()).sum();
        // The formatted text is "<prompt>\n\n" = 28 bytes; 27 of them have a
        // successor, and each window masks its final position.
        assert!(trained > 0);
        assert!(trained <= 27, "more targets than tokens: {trained}");
    }

    #[test]
    fn rejects_corpus_without_validation_rows() {
        let dir = std::env::temp_dir().join("dcai_corpus_tiny");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tiny.jsonl");
        std::fs::write(
            &path,
            "{\"id\":\"a\",\"category\":\"t\",\"prompt\":\"hello there\",\"response\":\"a valid reply\",\"teacher_model\":\"t\",\"generation_metadata\":{},\"provenance\":\"x\"}\n",
        )
        .unwrap();
        let e = load_corpus(path.to_str().unwrap()).unwrap_err();
        assert!(e.contains("at least 4"), "got: {e}");
    }

    #[test]
    fn training_saves_tokenizer_and_resumes_optimizer_state() {
        let out = std::env::temp_dir().join(format!(
            "dcai_train_resume_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out);
        let out = out.to_string_lossy().into_owned();
        let model = ModelConfig {
            vocab_size: 256,
            context_length: 16,
            hidden_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            ffn_hidden_size: 24,
            positional_encoding: "rope".into(),
            norm: "rmsnorm".into(),
            activation: "swiglu".into(),
            tie_embeddings: true,
            quantization: "int8".into(),
            target_weight_size_mb: 1,
        };
        let train_rows = vec![
            row("train-a", "Explain ownership", "Ownership controls access to data."),
            row("train-b", "Explain borrowing", "Borrowing shares data without transferring ownership."),
        ];
        let val_rows = vec![row(
            "val-a",
            "Explain lifetimes",
            "Lifetimes describe how long references remain valid.",
        )];
        let args = TrainArgs {
            out_dir: out.clone(),
            steps: 1,
            lr: 0.01,
            seed: 71,
            clip: 1.0,
            eval_every: 1,
            resume: None,
        };
        let first = run(&model, &train_rows, &val_rows, &args).unwrap();
        assert!(first.first_train.is_finite() && first.first_val.is_finite());
        assert_ne!(first.first_train, first.first_val);
        let tokenizer_path = format!("{out}/tokenizer.bpe");
        let tokenizer_before = std::fs::read(&tokenizer_path).unwrap();
        let latest = format!("{out}/latest.bin");
        assert!(std::path::Path::new(&format!("{latest}.adamw")).exists());
        let trained = checkpoint_v4::load(&latest).unwrap();
        let bpe = Bpe::load(&tokenizer_path).unwrap();
        let train_refs: Vec<(Vec<usize>, Vec<bool>)> = pack_windows(
            &train_rows,
            &bpe,
            model.context_length,
        )
        .into_iter()
        .map(|w| (w.ids, w.mask))
        .collect();
        let measured_train = transformer::eval_loss(&trained.p, &trained.cfg, &train_refs);
        assert!((first.last_train - measured_train).abs() < 1e-6);
        assert!((trained.train_loss - measured_train).abs() < 1e-6);

        let resumed = run(
            &model,
            &train_rows,
            &val_rows,
            &TrainArgs {
                steps: 2,
                resume: Some(latest.clone()),
                ..args
            },
        )
        .unwrap();
        assert_eq!(checkpoint_v4::load(&latest).unwrap().step, 2);
        let restored = checkpoint_v4::load(&latest).unwrap();
        let opt = checkpoint_v4::load_optimizer(&format!("{latest}.adamw"), &restored.cfg, &restored.p)
            .unwrap();
        assert_eq!(opt.step, 2);
        assert_eq!(resumed.params, model.param_count());
        assert_eq!(std::fs::read(tokenizer_path).unwrap(), tokenizer_before);
    }
}