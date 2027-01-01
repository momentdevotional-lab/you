#![allow(dead_code)]
//! Versioned JSONL distillation dataset engine.
//! Schema preserves prompt, response, exact OpenRouter model ID, category,
//! generation metadata and source provenance.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const SCHEMA_VERSION: &str = "v0.1";

#[derive(Clone, Debug)]
pub struct Example {
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub response: String,
    pub teacher_model: String,
    pub generation_metadata: String,
    pub provenance: String,
}

impl Example {
    pub fn to_jsonl(&self) -> String {
        use crate::openrouter::serde_jsonish::escape;
        format!(
            "{{\"id\":\"{}\",\"category\":\"{}\",\"prompt\":\"{}\",\"response\":\"{}\",\"teacher_model\":\"{}\",\"generation_metadata\":{},\"provenance\":\"{}\"}}",
            escape(&self.id), escape(&self.category), escape(&self.prompt),
            escape(&self.response), escape(&self.teacher_model),
            self.generation_metadata, escape(&self.provenance)
        )
    }

    pub fn from_jsonl(line: &str) -> Option<Self> {
        let get = |key: &str| -> Option<String> {
            let needle = format!("\"{}\"", key);
            let i = line.find(&needle)?;
            let t = &line[i + needle.len()..];
            let c = t.find(':')?;
            let t = t[c + 1..].trim_start();
            if !t.starts_with('"') { return None; }
            let mut o = String::new();
            let mut esc = false;
            for ch in t[1..].chars() {
                if esc { o.push('\\'); o.push(ch); esc = false; continue; }
                if ch == '\\' { esc = true; continue; }
                if ch == '"' { break; }
                o.push(ch);
            }
            Some(crate::openrouter::serde_jsonish::unescape(&o))
        };
        Some(Example {
            id: get("id")?,
            category: get("category")?,
            prompt: get("prompt")?,
            response: get("response")?,
            teacher_model: get("teacher_model")?,
            generation_metadata: get("generation_metadata").unwrap_or_else(|| "{}".to_string()),
            provenance: get("provenance")?,
        })
    }

    /// Required fields non-empty, plausible length, no placeholder junk.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() { return Err("empty id".into()); }
        if self.prompt.trim().len() < 4 { return Err("prompt too short".into()); }
        if self.response.trim().len() < 8 { return Err("response too short".into()); }
        if self.category.trim().is_empty() { return Err("empty category".into()); }
        if self.teacher_model.trim().is_empty() { return Err("empty teacher_model".into()); }
        if self.provenance.trim().is_empty() { return Err("empty provenance".into()); }
        if self.prompt.len() > 8000 || self.response.len() > 24000 {
            return Err("example exceeds length cap".into());
        }
        let low = self.response.to_lowercase();
        if low.contains("as an ai language model") || low.contains("i cannot fulfill") {
            return Err("refusal boilerplate".into());
        }
        Ok(())
    }

    fn norm_key(&self) -> String {
        let norm = |s: &str| -> String {
            s.chars().filter(|c| c.is_alphanumeric())
                .flat_map(|c| c.to_lowercase()).collect()
        };
        format!("{}|{}", norm(&self.prompt), norm(&self.response))
    }
}

pub fn load_jsonl(path: &str) -> Result<Vec<Example>, String> {
    let s = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let mut out = Vec::new();
    for (i, line) in s.lines().enumerate() {
        if line.trim().is_empty() { continue; }
        match Example::from_jsonl(line) {
            Some(e) => out.push(e),
            None => return Err(format!("{path}:{} malformed JSONL", i + 1)),
        }
    }
    Ok(out)
}

pub fn write_jsonl(path: &str, rows: &[Example]) -> Result<(), String> {
    if let Some(dir) = Path::new(path).parent() {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    let mut s = String::new();
    for e in rows {
        s.push_str(&e.to_jsonl());
        s.push('\n');
    }
    fs::write(path, s).map_err(|e| format!("write {path}: {e}"))
}

/// Validate, deduplicate and detect contradictory responses to the same prompt.
pub fn clean(examples: Vec<Example>) -> (Vec<Example>, Vec<String>) {
    let mut log = Vec::new();
    let mut seen_key = HashSet::new();
    let mut seen_prompt: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut out = Vec::new();
    for e in examples {
        if let Err(msg) = e.validate() {
            log.push(format!("reject {}: {}", e.id, msg));
            continue;
        }
        let k = e.norm_key();
        if seen_key.contains(&k) {
            log.push(format!("dedup {}", e.id));
            continue;
        }
        let pnorm: String = e.prompt.chars().filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase()).collect();
        if let Some(prev) = seen_prompt.get(&pnorm) {
            if prev != &e.norm_key() {
                log.push(format!("contradiction flagged: {} vs same prompt", e.id));
                continue;
            }
        }
        seen_key.insert(k.clone());
        seen_prompt.insert(pnorm, k);
        out.push(e);
    }
    (out, log)
}

/// Deterministic split by a hash of (category + prompt) so near-duplicates
/// cannot land in both train and test.
fn bucket(e: &Example) -> usize {
    let mut h: u64 = 14695981039346656037;
    for b in format!("{}|{}", e.category, e.prompt).bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    (h % 100) as usize
}

/// Returns (train, val, test) with an 80/10/10 split grouped by content hash.
pub fn split(examples: &[Example]) -> (Vec<Example>, Vec<Example>, Vec<Example>) {
    let (mut tr, mut va, mut te) = (Vec::new(), Vec::new(), Vec::new());
    for e in examples {
        match bucket(e) {
            0..=79 => tr.push(e.clone()),
            80..=89 => va.push(e.clone()),
            _ => te.push(e.clone()),
        }
    }
    (tr, va, te)
}

pub fn stats(rows: &[Example]) -> (usize, usize, usize) {
    let chars: usize = rows.iter().map(|e| e.prompt.len() + e.response.len()).sum();
    let cats: HashSet<&str> = rows.iter().map(|e| e.category.as_str()).collect();
    (rows.len(), chars, cats.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::TEACHER_MODEL;
    fn ex(id: &str, p: &str, r: &str) -> Example {
        Example {
            id: id.into(), category: "general".into(), prompt: p.into(), response: r.into(),
            teacher_model: TEACHER_MODEL.to_string(),
            generation_metadata: "{\"temperature\":0.3}".into(),
            provenance: "unit-test".into(),
        }
    }
    #[test]
    fn jsonl_round_trip() {
        let e = ex("x1", "What is Rust?\nAnswer briefly", "A systems language with ownership.");
        let line = e.to_jsonl();
        let b = Example::from_jsonl(&line).unwrap();
        assert_eq!(b.id, "x1");
        assert_eq!(b.prompt, e.prompt);
        assert_eq!(b.response, e.response);
        assert_eq!(b.teacher_model, TEACHER_MODEL);
    }
    #[test]
    fn clean_dedups_and_rejects() {
        let rows = vec![
            ex("a", "What is 2+2?", "4 is the sum of two and two."),
            ex("b", "What is 2+2?", "4 is the sum of two and two."),
            ex("c", "What is 2+2?", "5 is the sum, clearly wrong."),
            ex("d", "x", "short"),
        ];
        let (clean, log) = clean(rows);
        assert_eq!(clean.len(), 1);
        assert!(log.iter().any(|l| l.contains("dedup")));
        assert!(log.iter().any(|l| l.contains("contradiction")));
        assert!(log.iter().any(|l| l.contains("reject")));
    }
    #[test]
    fn split_is_disjoint_and_deterministic() {
        let rows: Vec<Example> = (0..60).map(|i| ex(&format!("{i}"), &format!("question number {i} about rust"), &format!("answer number {i} with enough text"))).collect();
        let (tr, va, te) = split(&rows);
        assert_eq!(tr.len() + va.len() + te.len(), 60);
        assert!(!tr.is_empty() && !va.is_empty() && !te.is_empty());
        let (tr2, _, _) = split(&rows);
        assert_eq!(tr[0].id, tr2[0].id);
    }
}
