//! Teacher metadata: parse a HuggingFace `config.json` into `TeacherArch`.
//!
//! Handles the two shapes actually encountered:
//! - flat (`Phi3ForCausalLM`, `Qwen3ForCausalLM`): fields at top level
//! - nested (`Qwen3_5ForConditionalGeneration`): fields under `text_config`,
//!   plus a `layer_types` array that may mix linear and full attention.
//!
//! Parsing is done on the project's existing `serde_json` dependency; this
//! module adds no new crate.

use crate::teacher::compatibility::TeacherArch;
use serde_json::Value;

fn u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize)
}

fn b(v: &Value, k: &str) -> Option<bool> {
    v.get(k).and_then(|x| x.as_bool())
}

/// Does the config describe a mixed linear/full attention stack?
/// Read from `layer_types` when present, otherwise from
/// `full_attention_interval < num_hidden_layers`.
fn hybrid(v: &Value) -> bool {
    if let Some(types) = v.get("layer_types").and_then(|x| x.as_array()) {
        let has_linear = types.iter().any(|t| t.as_str() == Some("linear_attention"));
        let has_full = types.iter().any(|t| t.as_str() == Some("full_attention"));
        return has_linear && has_full;
    }
    if let (Some(iv), Some(n)) = (u(v, "full_attention_interval"), u(v, "num_hidden_layers")) {
        return iv > 0 && iv < n;
    }
    false
}

/// Parse a config.json body. `name` labels the teacher in reports.
pub fn parse_config_json(name: &str, body: &str) -> Result<TeacherArch, String> {
    let root: Value = serde_json::from_str(body).map_err(|e| format!("invalid JSON: {e}"))?;
    // Nested text_config wins when present; some multimodal configs still put
    // shared fields at the top level, so fall back per-field.
    let text = root.get("text_config").unwrap_or(&root);

    let pick = |k: &str| -> Result<usize, String> {
        u(text, k)
            .or_else(|| u(&root, k))
            .ok_or_else(|| format!("missing field '{k}' in {name}"))
    };

    let hidden_size = pick("hidden_size")?;
    let num_layers = pick("num_hidden_layers")?;
    let num_heads = pick("num_attention_heads")?;
    let num_kv_heads = u(text, "num_key_value_heads")
        .or_else(|| u(&root, "num_key_value_heads"))
        .unwrap_or(num_heads);
    let ffn_size = pick("intermediate_size")?;
    let vocab_size = pick("vocab_size")?;

    // head_dim is sometimes explicit (Qwen3.5 sets 256 with 16 heads on 2560
    // hidden), so it cannot be derived from hidden/heads.
    let head_dim = u(text, "head_dim")
        .or_else(|| u(&root, "head_dim"))
        .unwrap_or_else(|| if num_heads == 0 { 0 } else { hidden_size / num_heads });

    let has_rope = text.get("rope_theta").is_some()
        || root.get("rope_theta").is_some()
        || text.get("rope_scaling").is_some();
    let rmsnorm = text.get("rms_norm_eps").is_some() || root.get("rms_norm_eps").is_some();
    let act = text
        .get("hidden_act")
        .or_else(|| root.get("hidden_act"))
        .and_then(|x| x.as_str())
        .unwrap_or("");
    let swiglu = act.eq_ignore_ascii_case("silu") || act.eq_ignore_ascii_case("swish");

    let gated = b(text, "attn_output_gate").or_else(|| b(&root, "attn_output_gate")).unwrap_or(false);

    Ok(TeacherArch {
        name: name.to_string(),
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        ffn_size,
        vocab_size,
        head_dim,
        rope: has_rope,
        rmsnorm,
        swiglu,
        hybrid_attention: hybrid(text) || hybrid(&root),
        gated_attn_output: gated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::teacher::compatibility::{audit, StudentArch, Verdict};

    const PHI: &str = r#"{
      "architectures": ["Phi3ForCausalLM"],
      "hidden_size": 3072, "num_hidden_layers": 32,
      "num_attention_heads": 24, "num_key_value_heads": 8,
      "intermediate_size": 8192, "vocab_size": 200064,
      "hidden_act": "silu", "rms_norm_eps": 1e-05,
      "rope_theta": 10000.0, "tie_word_embeddings": true
    }"#;

    const QWEN: &str = r#"{
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "model_type": "qwen3_5",
      "image_token_id": 248056,
      "text_config": {
        "hidden_size": 2560, "num_hidden_layers": 32,
        "num_attention_heads": 16, "num_key_value_heads": 4,
        "intermediate_size": 9216, "vocab_size": 248320,
        "head_dim": 256, "hidden_act": "silu", "rms_norm_eps": 1e-06,
        "rope_theta": 10000000.0, "attn_output_gate": true,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"]
      }
    }"#;

    #[test]
    fn parses_flat_phi_config() {
        let t = parse_config_json("phi", PHI).expect("parse");
        assert_eq!(t.hidden_size, 3072);
        assert_eq!(t.num_layers, 32);
        assert_eq!(t.num_kv_heads, 8);
        assert_eq!(t.vocab_size, 200_064);
        assert_eq!(t.head_dim, 3072 / 24); // derived when absent
        assert!(t.rope && t.rmsnorm && t.swiglu);
        assert!(!t.hybrid_attention);
        assert!(!t.gated_attn_output);
    }

    #[test]
    fn parses_nested_qwen_config() {
        let t = parse_config_json("qwen", QWEN).expect("parse");
        assert_eq!(t.hidden_size, 2560);
        assert_eq!(t.num_layers, 32);
        assert_eq!(t.num_heads, 16);
        assert_eq!(t.num_kv_heads, 4);
        assert_eq!(t.ffn_size, 9216);
        assert_eq!(t.vocab_size, 248_320);
        assert_eq!(t.head_dim, 256, "explicit head_dim must win over 2560/16");
        assert!(t.hybrid_attention, "layer_types mixes linear and full");
        assert!(t.gated_attn_output);
    }

    #[test]
    fn missing_required_field_is_an_error() {
        let e = parse_config_json("broken", r#"{"num_hidden_layers": 32}"#).unwrap_err();
        assert!(e.contains("hidden_size"), "unexpected error: {e}");
    }

    #[test]
    fn invalid_json_is_an_error() {
        assert!(parse_config_json("bad", "{not json").is_err());
    }

    #[test]
    fn parsed_teachers_are_incompatible_with_student() {
        let s = StudentArch::from_config();
        for (name, body) in [("phi", PHI), ("qwen", QWEN)] {
            let t = parse_config_json(name, body).expect("parse");
            assert!(matches!(audit(&t, &s), Verdict::Incompatible(_)),
                    "{name} must not be compatible with the student");
        }
    }

    #[test]
    fn explicit_kv_heads_defaults_to_heads_when_absent() {
        let body = r#"{"hidden_size":512,"num_hidden_layers":24,"num_attention_heads":8,
                       "intermediate_size":3442,"vocab_size":8192,"rope_theta":1.0,
                       "rms_norm_eps":1e-6,"hidden_act":"silu"}"#;
        let t = parse_config_json("no-kv", body).expect("parse");
        assert_eq!(t.num_kv_heads, 8);
    }
}