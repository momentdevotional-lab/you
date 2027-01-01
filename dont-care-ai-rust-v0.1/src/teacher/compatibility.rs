//! Teacher compatibility audit: compare a teacher's published architecture
//! against the student's, and refuse weight transfer when it is not valid.
//!
//! This module deliberately contains **no** weight-copying code. The measured
//! teachers (`Qwen/Qwen3.5-4B`, `microsoft/Phi-4-mini-instruct`) differ from
//! the student in hidden size, layer count, head count, FFN width, vocabulary
//! and head dimension. A copy path would be dead code that implies a
//! capability that does not exist, so the verdict is explicit instead.

use crate::arch::model_config;

/// Architecture fields that matter for any tensor-level transfer decision.
#[derive(Debug, Clone, PartialEq)]
pub struct TeacherArch {
    pub name: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub ffn_size: usize,
    pub vocab_size: usize,
    pub head_dim: usize,
    pub rope: bool,
    pub rmsnorm: bool,
    pub swiglu: bool,
    pub hybrid_attention: bool,
    pub gated_attn_output: bool,
}

/// Student side, read from the same config the trainer and generator use.
#[derive(Debug, Clone, PartialEq)]
pub struct StudentArch {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub ffn_size: usize,
    pub vocab_size: usize,
    pub head_dim: usize,
}

impl StudentArch {
    pub fn from_config() -> Self {
        let m = model_config();
        let head_dim = if m.num_heads == 0 { 0 } else { m.hidden_size / m.num_heads };
        StudentArch {
            hidden_size: m.hidden_size,
            num_layers: m.num_layers,
            num_heads: m.num_heads,
            num_kv_heads: m.num_kv_heads,
            ffn_size: m.ffn_hidden_size,
            vocab_size: m.vocab_size,
            head_dim,
        }
    }
}

/// Why a transfer cannot proceed. Every variant is a measured mismatch,
/// not a guess.
#[derive(Debug, Clone, PartialEq)]
pub enum Incompatibility {
    HiddenSize { teacher: usize, student: usize },
    Layers { teacher: usize, student: usize },
    Heads { teacher: usize, student: usize },
    HeadDim { teacher: usize, student: usize },
    Ffn { teacher: usize, student: usize },
    Vocab { teacher: usize, student: usize },
    HybridAttention,
    GatedAttnOutput,
    NotRope,
    NotRmsNorm,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Every structural field matches; per-tensor shape checks still required.
    Compatible,
    /// Copying weights is not mathematically meaningful. Falls back to
    /// response distillation.
    Incompatible(Vec<Incompatibility>),
}

pub fn audit(teacher: &TeacherArch, student: &StudentArch) -> Verdict {
    let mut bad = Vec::new();
    if teacher.hidden_size != student.hidden_size {
        bad.push(Incompatibility::HiddenSize { teacher: teacher.hidden_size, student: student.hidden_size });
    }
    if teacher.num_layers != student.num_layers {
        bad.push(Incompatibility::Layers { teacher: teacher.num_layers, student: student.num_layers });
    }
    if teacher.num_heads != student.num_heads {
        bad.push(Incompatibility::Heads { teacher: teacher.num_heads, student: student.num_heads });
    }
    if teacher.head_dim != student.head_dim {
        bad.push(Incompatibility::HeadDim { teacher: teacher.head_dim, student: student.head_dim });
    }
    if teacher.ffn_size != student.ffn_size {
        bad.push(Incompatibility::Ffn { teacher: teacher.ffn_size, student: student.ffn_size });
    }
    if teacher.vocab_size != student.vocab_size {
        bad.push(Incompatibility::Vocab { teacher: teacher.vocab_size, student: student.vocab_size });
    }
    // Structural features that have no destination slot in the student.
    if teacher.hybrid_attention {
        bad.push(Incompatibility::HybridAttention);
    }
    if teacher.gated_attn_output {
        bad.push(Incompatibility::GatedAttnOutput);
    }
    if !teacher.rope {
        bad.push(Incompatibility::NotRope);
    }
    if !teacher.rmsnorm {
        bad.push(Incompatibility::NotRmsNorm);
    }
    if bad.is_empty() { Verdict::Compatible } else { Verdict::Incompatible(bad) }
}

impl Incompatibility {
    pub fn describe(&self) -> String {
        match self {
            Incompatibility::HiddenSize { teacher, student } =>
                format!("hidden_size {teacher} vs student {student}"),
            Incompatibility::Layers { teacher, student } =>
                format!("num_layers {teacher} vs student {student}"),
            Incompatibility::Heads { teacher, student } =>
                format!("num_heads {teacher} vs student {student}"),
            Incompatibility::HeadDim { teacher, student } =>
                format!("head_dim {teacher} vs student {student}"),
            Incompatibility::Ffn { teacher, student } =>
                format!("ffn {teacher} vs student {student}"),
            Incompatibility::Vocab { teacher, student } =>
                format!("vocab {teacher} vs student {student}"),
            Incompatibility::HybridAttention =>
                "teacher uses hybrid linear/full attention; student is dense-only".to_string(),
            Incompatibility::GatedAttnOutput =>
                "teacher has attn_output_gate; student has no such projection".to_string(),
            Incompatibility::NotRope => "teacher is not RoPE".to_string(),
            Incompatibility::NotRmsNorm => "teacher is not RMSNorm".to_string(),
        }
    }
}

/// The real teachers measured on 2026-12-31. Kept as data so the audit can be
/// re-run and its output compared against the published `config.json`.
pub fn known_teachers() -> Vec<TeacherArch> {
    vec![
        TeacherArch {
            name: "Qwen/Qwen3.5-4B".to_string(),
            hidden_size: 2560,
            num_layers: 32,
            num_heads: 16,
            num_kv_heads: 4,
            ffn_size: 9216,
            vocab_size: 248_320,
            head_dim: 256,
            rope: true,
            rmsnorm: true,
            swiglu: true,
            hybrid_attention: true,
            gated_attn_output: true,
        },
        TeacherArch {
            name: "microsoft/Phi-4-mini-instruct".to_string(),
            hidden_size: 3072,
            num_layers: 32,
            num_heads: 24,
            num_kv_heads: 8,
            ffn_size: 8192,
            vocab_size: 200_064,
            head_dim: 128,
            rope: true,
            rmsnorm: true,
            swiglu: true,
            hybrid_attention: false,
            gated_attn_output: false,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_matches_config() {
        let s = StudentArch::from_config();
        assert_eq!(s.hidden_size, 512);
        assert_eq!(s.num_layers, 24);
        assert_eq!(s.num_heads, 8);
        assert_eq!(s.num_kv_heads, 4);
        assert_eq!(s.ffn_size, 3442);
        assert_eq!(s.vocab_size, 8192);
        assert_eq!(s.head_dim, 64);
    }

    #[test]
    fn qwen_is_incompatible_and_says_why() {
        let s = StudentArch::from_config();
        let t = &known_teachers()[0];
        match audit(t, &s) {
            Verdict::Incompatible(reasons) => {
                assert!(reasons.contains(&Incompatibility::HiddenSize { teacher: 2560, student: 512 }));
                assert!(reasons.contains(&Incompatibility::HybridAttention));
                assert!(reasons.contains(&Incompatibility::GatedAttnOutput));
                assert!(reasons.len() >= 6, "expected >=6 mismatches, got {}", reasons.len());
            }
            Verdict::Compatible => panic!("Qwen3.5-4B must not be reported as compatible"),
        }
    }

    #[test]
    fn phi_is_incompatible_with_no_overlap() {
        let s = StudentArch::from_config();
        let t = &known_teachers()[1];
        match audit(t, &s) {
            Verdict::Incompatible(reasons) => {
                // kv_heads (4 vs 8) is also a mismatch here.
                assert!(reasons.contains(&Incompatibility::HiddenSize { teacher: 3072, student: 512 }));
                assert!(reasons.contains(&Incompatibility::Layers { teacher: 32, student: 24 }));
            }
            Verdict::Compatible => panic!("Phi-4-mini must not be reported as compatible"),
        }
    }

    #[test]
    fn identical_arch_is_compatible() {
        let s = StudentArch::from_config();
        let t = TeacherArch {
            name: "synthetic-self".to_string(),
            hidden_size: s.hidden_size,
            num_layers: s.num_layers,
            num_heads: s.num_heads,
            num_kv_heads: s.num_kv_heads,
            ffn_size: s.ffn_size,
            vocab_size: s.vocab_size,
            head_dim: s.head_dim,
            rope: true,
            rmsnorm: true,
            swiglu: true,
            hybrid_attention: false,
            gated_attn_output: false,
        };
        assert_eq!(audit(&t, &s), Verdict::Compatible);
    }

    #[test]
    fn every_reason_has_a_description() {
        let s = StudentArch::from_config();
        for t in known_teachers() {
            if let Verdict::Incompatible(reasons) = audit(&t, &s) {
                for r in reasons {
                    assert!(!r.describe().is_empty());
                }
            }
        }
    }
}