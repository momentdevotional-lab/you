//! Strict TOML-subset configuration for Don't Care AI.
//!
//! Supported surface (deliberately small and explicit):
//!   [section]
//!   key = "string" | key = 123 | key = true
//!   # comments, blank lines
//!
//! Anything else is an error.  The previous parser silently ignored unknown
//! keys and any model setting it did not recognise, which meant a typo in a
//! config file produced a model nobody asked for.  Every documented setting
//! here is validated and every key is consumed by the model or rejected.

use std::collections::BTreeMap;

/// Fully-resolved model architecture.  These values are what `train` builds;
/// nothing in here is decorative.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub ffn_hidden_size: usize,
    pub positional_encoding: String,
    pub norm: String,
    pub activation: String,
    pub tie_embeddings: bool,
    pub quantization: String,
    pub target_weight_size_mb: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub name: String,
    pub model: ModelConfig,
    pub sandbox_required: bool,
}

/// Supported option values, checked at parse time so a model is never built
/// with a setting the implementation does not actually honour.
const POSITIONAL: &[&str] = &["absolute_learned", "rope"];
const NORMS: &[&str] = &["rmsnorm", "layernorm"];
const ACTIVATIONS: &[&str] = &["gelu_tanh", "swiglu"];
const QUANTIZATION: &[&str] = &["int8", "q4", "fp16"];

impl ModelConfig {
    pub fn defaults() -> Self {
        ModelConfig {
            vocab_size: 8_192,
            context_length: 1_024,
            hidden_size: 512,
            num_layers: 24,
            num_heads: 8,
            num_kv_heads: 4,
            ffn_hidden_size: 3_442,
            positional_encoding: "rope".to_string(),
            norm: "rmsnorm".to_string(),
            activation: "swiglu".to_string(),
            tie_embeddings: true,
            quantization: "int8".to_string(),
            target_weight_size_mb: 160,
        }
    }

    /// Parameter count for this exact configuration.
    ///
    /// Mirrors `TransformerConfig::param_count`, which is the layout
    /// `checkpoint_v4` writes and validates against grouped-query attention:
    /// Q/O projections are d*d and K/V projections are d*(d*num_kv_heads/num_heads).
    /// MLP 2*d*ff (GELU-tanh) or 3*d*ff (SwiGLU gate), two norms with gain and
    /// bias each = 4*d, tied embeddings `vocab*d`, and a position table only
    /// when absolute positions are used (RoPE stores none).
    pub fn param_count(&self) -> usize {
        let d = self.hidden_size;
        let ff = self.ffn_hidden_size;
        let mlp = if self.activation == "swiglu" { 3 * d * ff } else { 2 * d * ff };
        let attention = 2 * d * d + 2 * d * d * self.num_kv_heads / self.num_heads;
        let per_layer = attention + mlp + 4 * d;
        let emb = if self.tie_embeddings { self.vocab_size * d } else { 2 * self.vocab_size * d };
        let pos = if self.positional_encoding == "absolute_learned" { self.context_length * d } else { 0 };
        let final_norm = 2 * d; // final norm gain + bias
        emb + pos + self.num_layers * per_layer + final_norm
    }

    /// Serialized size in bytes for the target quantization.
    pub fn serialized_bytes(&self) -> usize {
        let n = self.param_count();
        match self.quantization.as_str() {
            "fp16" => n * 2,
            "int8" => n,
            // 4-bit weights + one f16 scale per 64-value group.
            "q4" => n / 2 + (n / 64) * 2,
            _ => n,
        }
    }

    pub fn serialized_mb(&self) -> f64 {
        self.serialized_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// True when the config fits the declared weight budget.
    pub fn fits_target(&self) -> bool {
        self.serialized_bytes() <= (self.target_weight_size_mb as usize) * 1024 * 1024
    }

    /// Every value must be internally consistent before a model is allocated.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size < 256 {
            return Err(format!("vocab_size {} < 256 (byte-level BPE needs 256 base tokens)", self.vocab_size));
        }
        if self.vocab_size > 65_536 {
            return Err(format!("vocab_size {} > 65536 (token ids are u16)", self.vocab_size));
        }
        if self.context_length == 0 || self.context_length > 8_192 {
            return Err(format!("context_length {} outside [1, 8192]", self.context_length));
        }
        if self.hidden_size == 0 || self.hidden_size > 1_024 {
            return Err(format!("hidden_size {} outside [1, 1024]", self.hidden_size));
        }
        if self.num_heads == 0 {
            return Err("num_heads must be > 0".into());
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err(format!(
                "hidden_size {} not divisible by num_heads {}",
                self.hidden_size, self.num_heads
            ));
        }
        if self.num_kv_heads == 0 || self.num_kv_heads > self.num_heads {
            return Err(format!(
                "num_kv_heads {} outside [1, {}]",
                self.num_kv_heads, self.num_heads
            ));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(format!(
                "num_heads {} not divisible by num_kv_heads {}",
                self.num_heads, self.num_kv_heads
            ));
        }
        if self.ffn_hidden_size == 0 || self.ffn_hidden_size > 8_192 {
            return Err(format!("ffn_hidden_size {} outside [1, 8192]", self.ffn_hidden_size));
        }
        if self.num_layers == 0 || self.num_layers > 64 {
            return Err(format!("num_layers {} outside [1, 64]", self.num_layers));
        }
        if !POSITIONAL.contains(&self.positional_encoding.as_str()) {
            return Err(format!(
                "positional_encoding {:?} unsupported; choose {:?}",
                self.positional_encoding, POSITIONAL
            ));
        }
        if !NORMS.contains(&self.norm.as_str()) {
            return Err(format!("norm {:?} unsupported; choose {:?}", self.norm, NORMS));
        }
        if !ACTIVATIONS.contains(&self.activation.as_str()) {
            return Err(format!("activation {:?} unsupported; choose {:?}", self.activation, ACTIVATIONS));
        }
        if !QUANTIZATION.contains(&self.quantization.as_str()) {
            return Err(format!(
                "quantization {:?} unsupported; choose {:?}",
                self.quantization, QUANTIZATION
            ));
        }
        if self.target_weight_size_mb == 0 {
            return Err("target_weight_size_mb must be > 0".into());
        }
        Ok(())
    }
}

impl AppConfig {
    pub fn defaults() -> Self {
        AppConfig {
            name: "Don't Care AI".to_string(),
            model: ModelConfig::defaults(),
            sandbox_required: true,
        }
    }
}

/// Parse the supported TOML subset.  Rejects unknown sections, unknown keys,
/// duplicate keys, malformed lines and values that fail validation.
pub fn parse(src: &str) -> Result<AppConfig, String> {
    let mut cfg = AppConfig::defaults();
    let mut section = String::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();

    for (lineno, raw) in src.lines().enumerate() {
        let n = lineno + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            if !line.ends_with(']') {
                return Err(format!("line {n}: malformed section header {line:?}"));
            }
            section = line[1..line.len() - 1].trim().to_string();
            if !matches!(section.as_str(), "app" | "model" | "sandbox") {
                return Err(format!("line {n}: unknown section [{section}]"));
            }
            continue;
        }
        let (k, v) = match line.split_once('=') {
            Some(kv) => kv,
            None => return Err(format!("line {n}: expected `key = value`, got {line:?}")),
        };
        let key = k.trim();
        let val = v.trim();
        let full = format!("{section}.{key}");

        if let Some(prev) = seen.insert(full.clone(), n) {
            return Err(format!("line {n}: duplicate key [{section}] {key} (first at line {prev})"));
        }

        match (section.as_str(), key) {
            ("app", "name") => cfg.name = unquote(val, n)?,
            ("app", "sandbox_required") => cfg.sandbox_required = parse_bool(val, n)?,
            ("model", "vocab_size" | "vocab_size_target") => {
                cfg.model.vocab_size = parse_int(val, n)? as usize
            }
            ("model", "context_length") => cfg.model.context_length = parse_int(val, n)? as usize,
            ("model", "hidden_size") | ("model", "d_model") => {
                cfg.model.hidden_size = parse_int(val, n)? as usize
            }
            ("model", "num_layers") => cfg.model.num_layers = parse_int(val, n)? as usize,
            ("model", "num_heads") => cfg.model.num_heads = parse_int(val, n)? as usize,
            ("model", "num_kv_heads") => cfg.model.num_kv_heads = parse_int(val, n)? as usize,
            ("model", "ffn_hidden_size") | ("model", "d_ff") => {
                cfg.model.ffn_hidden_size = parse_int(val, n)? as usize
            }
            ("model", "positional_encoding") => cfg.model.positional_encoding = unquote(val, n)?,
            ("model", "norm") => cfg.model.norm = unquote(val, n)?,
            ("model", "activation") => cfg.model.activation = unquote(val, n)?,
            ("model", "tie_embeddings") => cfg.model.tie_embeddings = parse_bool(val, n)?,
            ("model", "quantization" | "quantization_target") => {
                cfg.model.quantization = unquote(val, n)?
            }
            ("model", "target_weight_size_mb") => {
                cfg.model.target_weight_size_mb = parse_int(val, n)? as u32
            }
            // Recognised but not yet honoured by the implementation: refuse
            // rather than accept a setting that would silently do nothing.
            ("model", "architecture") => {
                let a = unquote(val, n)?;
                if a != "decoder-only-transformer" {
                    return Err(format!(
                        "line {n}: architecture {a:?} unsupported; only decoder-only-transformer"
                    ));
                }
            }
            _ => return Err(format!("line {n}: unknown key [{section}] {key}")),
        }
    }

    if !seen.contains_key("model.num_kv_heads") {
        cfg.model.num_kv_heads = cfg.model.num_heads;
    }
    cfg.model.validate()?;
    Ok(cfg)
}

pub fn load(path: &str) -> Result<AppConfig, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    parse(&src).map_err(|e| format!("{path}: {e}"))
}

fn unquote(v: &str, n: usize) -> Result<String, String> {
    let t = v.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        return Ok(t[1..t.len() - 1].to_string());
    }
    Err(format!("line {n}: expected a quoted string, got {v:?}"))
}

fn parse_int(v: &str, n: usize) -> Result<i64, String> {
    let t = v.trim().trim_start_matches('+');
    t.parse::<i64>().map_err(|_| format!("line {n}: expected an integer, got {v:?}"))
}

fn parse_bool(v: &str, n: usize) -> Result<bool, String> {
    match v.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("line {n}: expected true or false, got {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_parse_and_validate() {
        let c = AppConfig::defaults();
        assert!(c.model.validate().is_ok());
        assert_eq!(c.model.vocab_size, 8_192);
        assert_eq!(c.model.context_length, 1_024);
        assert_eq!(c.model.hidden_size, 512);
        assert_eq!(c.model.num_layers, 24);
        assert_eq!(c.model.num_kv_heads, 4);
    }

    #[test]
    fn unknown_key_is_rejected() {
        let e = parse("[model]\nnot_a_setting = 1\n").unwrap_err();
        assert!(e.contains("unknown key"), "got: {e}");
    }

    #[test]
    fn unknown_section_is_rejected() {
        assert!(parse("[nonsense]\nx = 1\n").unwrap_err().contains("unknown section"));
    }

    #[test]
    fn duplicate_key_is_rejected() {
        let e = parse("[model]\nnum_heads = 4\nnum_heads = 8\n").unwrap_err();
        assert!(e.contains("duplicate key"), "got: {e}");
    }

    #[test]
    fn malformed_line_is_rejected() {
        assert!(parse("[model]\nnum_heads\n").unwrap_err().contains("expected"));
    }

    #[test]
    fn wrong_types_are_rejected() {
        assert!(parse("[model]\nnum_heads = \"eight\"\n").unwrap_err().contains("integer"));
        assert!(parse("[model]\ntie_embeddings = 1\n").unwrap_err().contains("true or false"));
        assert!(parse("[app]\nname = unquoted\n").unwrap_err().contains("quoted string"));
    }

    #[test]
    fn unsupported_enum_values_are_rejected() {
        assert!(parse("[model]\nactivation = \"relu\"\n").unwrap_err().contains("unsupported"));
        assert!(parse("[model]\npositional_encoding = \"alibi\"\n").unwrap_err().contains("unsupported"));
        assert!(parse("[model]\nquantization = \"q2\"\n").unwrap_err().contains("unsupported"));
        assert!(parse("[model]\nnorm = \"batchnorm\"\n").unwrap_err().contains("unsupported"));
    }

    #[test]
    fn architecture_other_than_decoder_is_rejected() {
        let e = parse("[model]\narchitecture = \"encoder-decoder\"\n").unwrap_err();
        assert!(e.contains("unsupported"));
        assert!(parse("[model]\narchitecture = \"decoder-only-transformer\"\n").is_ok());
    }

    #[test]
    fn head_divisibility_is_checked() {
        let e = parse("[model]\nhidden_size = 512\nnum_heads = 7\n").unwrap_err();
        assert!(e.contains("not divisible"), "got: {e}");
    }

    #[test]
    fn grouped_kv_heads_must_divide_query_heads() {
        let e = parse("[model]\nnum_heads = 8\nnum_kv_heads = 3\n").unwrap_err();
        assert!(e.contains("not divisible"), "got: {e}");
        let c = parse("[model]\nnum_heads = 8\nnum_kv_heads = 4\n").unwrap();
        assert_eq!(c.model.num_kv_heads, 4);
    }

    #[test]
    fn values_actually_apply() {
        let c = parse("[model]\nnum_layers = 2\nhidden_size = 128\nnum_heads = 4\n").unwrap();
        assert_eq!(c.model.num_layers, 2);
        assert_eq!(c.model.hidden_size, 128);
        assert_eq!(c.model.num_heads, 4);
    }

    #[test]
    fn parameter_count_matches_hand_calculation() {
        // d=8, ff=16, layers=1, vocab=256, ctx=4, tied
        let c = ModelConfig {
            vocab_size: 256, context_length: 4, hidden_size: 8, num_layers: 1,
            num_heads: 2, num_kv_heads: 2, ffn_hidden_size: 16, positional_encoding: "absolute_learned".into(),
            norm: "rmsnorm".into(), activation: "gelu_tanh".into(),
            tie_embeddings: true, quantization: "int8".into(), target_weight_size_mb: 25,
        };
        // emb 256*8=2048, pos 4*8=32, layer 4*64+2*8*16+4*8 = 256+256+32 = 544,
        // final norm gain+bias = 16.
        assert_eq!(c.param_count(), 2048 + 32 + 544 + 16);
        assert_eq!(c.serialized_bytes(), c.param_count()); // int8
    }

    #[test]
    fn default_architecture_fits_declared_weight_budget() {
        // Tied embeddings, 24 GQA SwiGLU layers, RoPE and RMSNorm.
        let c = ModelConfig::defaults();
        assert_eq!(c.param_count(), 150_004_736);
        assert!(c.serialized_mb() < 160.0, "int8 {}", c.serialized_mb());
        assert!(c.fits_target(), "defaults must fit");
        // fp16 does NOT fit: this is the honest caveat worth recording.
        let mut f = ModelConfig::defaults();
        f.quantization = "fp16".into();
        assert!(!f.fits_target(), "fp16 should exceed the budget");
    }

    #[test]
    fn oversized_architecture_is_reported_not_clamped() {
        let mut c = ModelConfig::defaults();
        c.hidden_size = 1_024;
        c.num_heads = 8;
        c.num_kv_heads = 4;
        c.ffn_hidden_size = 4_096;
        c.num_layers = 24;
        assert!(c.validate().is_ok(), "config is legal");
        assert!(!c.fits_target(), "must report overflow rather than silently resize");
        assert!(c.serialized_mb() > 25.0);
    }
}