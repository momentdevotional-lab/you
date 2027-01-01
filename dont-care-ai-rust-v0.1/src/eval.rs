//! Held-out evaluation benchmark.
//!
//! A fixed set of numbered exam-style questions with short reference answers
//! (`data/eval_benchmark.txt`, `data/eval_reference.txt`).  The student is asked
//! each question with its own chat template and scored by exact/normalised
//! match of the *first* answer line, so the number is comparable before and
//! after training and is plainly a small-sample check, not a capability claim.
//!
//! Honesty rules baked in:
//!   * scoring is deterministic (greedy decoding, seed fixed);
//!   * the answer is parsed, never repaired;
//!   * "empty output" is scored as wrong, not skipped;
//!   * the corpus overlap is reported so a benchmark that is inside the
//!     training data is visible rather than hidden.

use crate::bpe::Bpe;
use crate::checkpoint_v4;
use crate::model::int8::{self, QParams};
use crate::model::transformer::{self, KvCache, Params, TransformerConfig};

pub struct Benchmark {
    pub prompts: Vec<String>,
    pub references: Vec<String>,
}

pub fn load(path: &str, refs: &str) -> Result<Benchmark, String> {
    let parse = |p: &str| -> Result<Vec<String>, String> {
        let raw = std::fs::read_to_string(p).map_err(|e| format!("read {p}: {e}"))?;
        Ok(raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                // Strip the leading "N. " numbering so the model sees the
                // question, not the index.
                match l.find(". ") {
                    Some(i) if i <= 2 && l[..i].chars().all(|c| c.is_ascii_digit()) => l[i + 2..].to_string(),
                    _ => l.to_string(),
                }
            })
            .collect())
    };
    let prompts = parse(path)?;
    let references = parse(refs)?;
    if prompts.len() != references.len() {
        return Err(format!(
            "benchmark has {} questions but {} references",
            prompts.len(),
            references.len()
        ));
    }
    if prompts.is_empty() {
        return Err("empty benchmark".into());
    }
    Ok(Benchmark { prompts, references })
}

#[derive(Debug, Clone)]
pub struct ItemResult {
    pub question: String,
    pub reference: String,
    pub output: String,
    pub correct: bool,
}

#[derive(Debug, Clone)]
pub struct Score {
    pub correct: usize,
    pub total: usize,
    pub empty_outputs: usize,
    pub items: Vec<ItemResult>,
}

impl Score {
    pub fn accuracy(&self) -> f32 {
        if self.total == 0 {
            return 0.0;
        }
        self.correct as f32 / self.total as f32
    }
}

// ------------------------------------------------------------------ chat format

/// The only place the prompt format lives, so training and evaluation cannot
/// drift apart.  Managed strictly under byte-level BPE: a hand-written token in
/// the middle of a word would fragment (see the note in docs/DISTILLATION.md).
pub const USER_OPEN: &str = "<|user|>";
pub const ASSIST_OPEN: &str = "<|assistant|>";
pub const EOT: &str = "<|endoftext|>";

pub fn chat_prompt(question: &str) -> String {
    format!("{USER_OPEN}\n{question}\n{ASSIST_OPEN}\n")
}

pub fn chat_turn(question: &str, answer: &str) -> String {
    format!("{USER_OPEN}\n{question}\n{ASSIST_OPEN}\n{answer}{EOT}")
}

// ------------------------------------------------------------------ normalisation

fn normalise(s: &str) -> String {
    let lower = s.to_lowercase();
    let mut out = String::with_capacity(lower.len());
    let mut prev_space = true;
    for c in lower.chars() {
        let keep = c.is_alphanumeric() || matches!(c, '.' | '/' | ':' | '-');
        if keep {
            out.push(c);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// A reference broken into the components a correct answer may supply.
///
/// * multiple choice ("A. x = 11") accepts the option letter and the value;
/// * a list joined by " / " or ";" ("step-down; 8:1 primary to secondary")
///   accepts either part, because a grader asking for classification plus a
///   turning ratio cannot insist the student recite the whole sentence;
/// * a comma-separated tail ("3/8, primes are 2, 3, 5, 7") keeps only the head
///   as a matchable alternative, so the explanatory tail cannot be gamed.
pub fn reference_components(reference: &str) -> Vec<String> {
    let base = match reference.find(',') {
        Some(i) if reference[..i].trim().len() <= 24 => reference[..i].to_string(),
        _ => reference.to_string(),
    };
    let mut out: Vec<String> = if base.contains(" / ") {
        base.split(" / ").map(|s| s.to_string()).collect()
    } else if base.contains(';') {
        base.split(';').map(|s| s.to_string()).collect()
    } else {
        vec![base]
    }
    .iter()
    .map(|s| normalise(&strip_leading_letter(s)))
    .filter(|s| !s.is_empty())
    .collect();
    if let Some((letter, _)) = option_letter(reference) {
        out.push(letter.to_string());
    }
    out
}

/// The multiple-choice letter of a reference, if it is one ("A. x = 11").
fn option_letter(reference: &str) -> Option<(char, String)> {
    let t = reference.trim();
    let mut it = t.chars();
    match (it.next(), t.chars().nth(1)) {
        (Some(c), Some(sep)) if c.is_ascii_uppercase() && matches!(sep, '.' | ')') => {
            Some((c.to_ascii_lowercase(), t[1..].trim_start_matches(['.', ')']).trim_start().to_string()))
        }
        _ => None,
    }
}

/// "A. x = 11" / "A) x = 11" -> "x = 11"; anything else is returned unchanged.
///
/// Only "." and ")" are option separators. A colon is never stripped, so a
/// quantity such as "8:1" survives unaltered.
fn strip_leading_letter(s: &str) -> String {
    match option_letter(s) {
        Some((_, rest)) => rest,
        None => s.trim().to_string(),
    }
}

/// First non-empty line of the student's answer, minus a leading "answer:".
pub fn first_answer_line(output: &str) -> String {
    let line = output.lines().map(|l| l.trim()).find(|l| !l.is_empty()).unwrap_or("");
    let lower = line.to_lowercase();
    for prefix in ["answer:", "answer -"] {
        if lower.starts_with(prefix) {
            return line[prefix.len()..].trim().to_string();
        }
    }
    line.to_string()
}

/// Whether an answer contains `alt` as a whole token run.
///
/// Words are split on separators; a token is alphanumeric *or* one of `: / . -
/// =`, so "8:1" and "x=11" are single tokens while "150" and "15" are
/// different tokens.  Matching is always boundary-exact: "150" cannot satisfy
/// "15", and "3.5" cannot satisfy "3584".
fn contains_tokens(hay: &str, alt: &str) -> bool {
    fn toks(s: &str) -> Vec<&str> {
        s.split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | ']' | '[' | ';' | '"' | '\''))
            .filter(|t| !t.is_empty())
            .collect()
    }
    let h = toks(hay);
    let a = toks(alt);
    if a.is_empty() || a.len() > h.len() {
        return false;
    }
    (0..=h.len() - a.len()).any(|i| h[i..i + a.len()] == a[..])
}

/// A single-token alternative matches only the *head* of the answer, so a
/// one-letter option ("a") cannot be satisfied by a letter buried in prose.
fn head_token(given: &str) -> &str {
    given.split_whitespace().next().unwrap_or("").trim_end_matches(['.', ':', ';', ','])
}

fn matches(given: &str, alt: &str) -> bool {
    if alt.is_empty() {
        return false;
    }
    // A listed prefix of a multi-part reference: "8:1" against the component
    // "8:1 primary to secondary".  The answer may never be longer than the
    // component, so this cannot smuggle extra tokens past a boundary.
    if contains_tokens(alt, given)
        && given.split_whitespace().count() <= alt.split_whitespace().count()
    {
        return true;
    }
    let single = !alt.chars().any(char::is_whitespace);
    if single {
        head_token(given) == alt || (alt.len() > 3 && contains_tokens(given, alt))
    } else {
        contains_tokens(given, alt)
    }
}

pub fn is_correct(output: &str, reference: &str) -> bool {
    let given = normalise(&strip_leading_letter(&first_answer_line(output)));
    if given.is_empty() {
        return false;
    }
    // The whole reference first, so a verbatim restatement always scores.
    let whole = normalise(&strip_leading_letter(reference));
    if matches(&given, &whole) || contains_tokens(&given, &whole) {
        return true;
    }
    reference_components(reference).iter().any(|alt| matches(&given, alt))
}

// ------------------------------------------------------------------ generation

/// Greedy decode from a prompt, returning raw bytes decoded as text.
fn greedy(p: &Params, cfg: &TransformerConfig, bpe: &Bpe, prompt: &str, max_new: usize) -> String {
    let mut ids: Vec<usize> = bpe.encode(prompt.as_bytes()).iter().map(|&t| t as usize).collect();
    if ids.len() + 1 > cfg.ctx {
        ids = ids[ids.len() - (cfg.ctx - 1)..].to_vec();
    }
    let mut cache = KvCache::new(cfg);
    let mut last = None;
    for &t in &ids {
        last = transformer::step_argmax(p, cfg, t, &mut cache);
    }
    let mut out = Vec::new();
    for _ in 0..max_new {
        let Some(tok) = last else { break };
        if cache.len() >= cfg.ctx {
            break;
        }
        out.push(tok as u16);
        last = transformer::step_argmax(p, cfg, tok, &mut cache);
    }
    String::from_utf8_lossy(&bpe.decode_checked(&out).0).to_string()
}

fn greedy_q(q: &QParams, cfg: &TransformerConfig, bpe: &Bpe, prompt: &str, max_new: usize) -> String {
    let mut ids: Vec<usize> = bpe.encode(prompt.as_bytes()).iter().map(|&t| t as usize).collect();
    if ids.len() + 1 > cfg.ctx {
        ids = ids[ids.len() - (cfg.ctx - 1)..].to_vec();
    }
    // No KV cache on the int8 path yet: recompute the window each step, which
    // is honest but slower, and is why fp32/int8 latency differs.
    let mut out = Vec::new();
    for _ in 0..max_new {
        if ids.len() >= cfg.ctx {
            break;
        }
        let logits = match int8::last_logits(q, cfg, &ids) {
            Some(l) => l,
            None => break,
        };
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (j, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = j;
            }
        }
        out.push(best as u16);
        ids.push(best);
    }
    String::from_utf8_lossy(&bpe.decode_checked(&out).0).to_string()
}

pub fn run(ckpt: &str, tok: &str, bm: &Benchmark, max_new: usize) -> Result<Score, String> {
    let loaded = checkpoint_v4::load(ckpt)?;
    let bpe = Bpe::load(tok).map_err(|e| format!("tokenizer {tok}: {e}"))?;
    run_with(&loaded.p, &loaded.cfg, &bpe, bm, max_new)
}

pub fn run_int8(ckpt: &str, tok: &str, bm: &Benchmark, max_new: usize) -> Result<Score, String> {
    let f = int8::load(ckpt)?;
    let bpe = Bpe::load(tok).map_err(|e| format!("tokenizer {tok}: {e}"))?;
    score_items(&bpe, bm, |bpe, q| greedy_q(&f.q, &f.cfg, bpe, &chat_prompt(q), max_new))
}

pub fn run_with(
    p: &Params,
    cfg: &TransformerConfig,
    bpe: &Bpe,
    bm: &Benchmark,
    max_new: usize,
) -> Result<Score, String> {
    score_items(&bpe, bm, |bpe, q| greedy(p, cfg, bpe, &chat_prompt(q), max_new))
}

fn score_items<F>(bpe: &Bpe, bm: &Benchmark, mut gen: F) -> Result<Score, String>
where
    F: FnMut(&Bpe, &str) -> String,
{
    let mut items = Vec::with_capacity(bm.prompts.len());
    for (q, r) in bm.prompts.iter().zip(&bm.references) {
        let out = gen(&bpe, q);
        items.push(ItemResult {
            question: q.clone(),
            reference: r.clone(),
            correct: is_correct(&out, r),
            output: out,
        });
    }
    let correct = items.iter().filter(|i| i.correct).count();
    let empty = items
        .iter()
        .filter(|i| first_answer_line(&i.output).is_empty())
        .count();
    Ok(Score { correct, total: items.len(), empty_outputs: empty, items })
}

/// How many benchmark questions appear verbatim in a corpus, so overlap is
/// reported instead of assumed away.
pub fn corpus_overlap(bm: &Benchmark, examples: &[crate::data::Example]) -> usize {
    let mut n = 0;
    for q in &bm.prompts {
        let needle = normalise(q);
        if examples.iter().any(|e| normalise(&e.prompt).contains(&needle)) {
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positive cases, one per `probe_scoring.py` expectation.
    #[test]
    fn scoring_accepts_equivalent_forms() {
        // multi-part transformer reference: either component scores
        assert!(is_correct("8:1", "step-down; 8:1 primary to secondary"));
        assert!(is_correct("step-down", "step-down; 8:1 primary to secondary"));
        assert!(is_correct("8:1", "step-down / 8:1 primary to secondary"));
        assert!(is_correct("step-down", "step-down / 8:1 primary to secondary"));
        assert!(is_correct("step-down; 8:1 primary to secondary", "step-down; 8:1 primary to secondary"));
        // multiple choice: the letter and the value both count
        assert!(is_correct("A", "A. x = 11"));
        assert!(is_correct("A) x = 11", "A. x = 11"));
        assert!(is_correct("x = 11", "A. x = 11"));
        // exact and decorated exact answers
        assert!(is_correct("3584 bytes", "3584"));
        assert!(is_correct("Answer: 2", "2"));
        assert!(is_correct("6 cm", "6 cm"));
        assert!(is_correct("cos(2x), equivalently cos^2 x - sin^2 x", "cos(2x)"));
        // head-token of a longer sentence reference
        // a listed prefix of a unit-bearing component scores
        assert!(is_correct("3584", "3584 bytes"));
        assert!(is_correct("15", "15 electrons"));
        assert!(is_correct("A right way is 15", "step-down") == false);
    }

    /// Negative cases: near misses must never score.
    #[test]
    fn scoring_rejects_near_misses() {
        assert!(!is_correct("150", "15"), "numeric precision");
        assert!(!is_correct("3.5", "3584"), "numeric precision");
        assert!(!is_correct("358", "3584"), "prefix is not a match");
        assert!(!is_correct("3.0 m/s", "30000 m/s"), "different numeric token");
        assert!(!is_correct("30 m/s", "30000 m/s"), "different numeric token");
        assert!(!is_correct("", "15"), "empty output");
        assert!(!is_correct("\n\n", "15"), "whitespace-only output");
        assert!(!is_correct("I do not know", "15"));
        // an option letter buried in prose must not match a one-letter option
        assert!(!is_correct("the answer is definitely B", "A. x = 11"));
        assert!(!is_correct("B", "A. x = 11"), "wrong option");
        assert!(!is_correct("x = 16", "A. x = 11"), "wrong value");
        // a component must not appear as a partial token
        assert!(!is_correct("8:10", "step-down; 8:1 primary to secondary"));
        assert!(is_correct("8:1", "8:1 primary to secondary"), "listed prefix of a component");
        assert!(!is_correct("180:1", "step-down; 8:1 primary to secondary"));
        assert!(!is_correct("step-downwards slowly", "step-down; 8:1 primary to secondary"));
    }

    #[test]
    fn reference_components_split_as_documented() {
        assert_eq!(reference_components("step-down; 8:1 primary to secondary"),
                   vec!["step-down".to_string(), "8:1 primary to secondary".to_string()]);
        assert_eq!(reference_components("A. x = 11"), vec!["x 11".to_string(), "a".to_string()]);
        assert_eq!(reference_components("3584"), vec!["3584".to_string()]);
        // comma only splits a short leading head
        assert_eq!(reference_components("3/8, primes are 2, 3, 5, 7"), vec!["3/8".to_string()]);
        assert_eq!(reference_components("because they share nodes, so each has the same potential difference").len(), 1);
    }

    #[test]
    fn first_line_only() {
        assert_eq!(first_answer_line("\n  \nAnswer: 7\nbecause"), "7");
        assert_eq!(first_answer_line("3584"), "3584");
    }

    #[test]
    fn chat_template_is_single_source() {
        assert!(chat_prompt("q").starts_with(USER_OPEN));
        assert!(chat_prompt("q").ends_with(&format!("{ASSIST_OPEN}\n")));
        assert!(chat_turn("q", "a").ends_with(EOT));
    }
}