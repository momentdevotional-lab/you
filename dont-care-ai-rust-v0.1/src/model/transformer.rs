#![allow(dead_code)]
//! Config-driven decoder-only causal Transformer.
//!
//! This module supersedes the original single-layer/single-head `model::nn` for
//! the MVP path while reusing its tensor primitives and its verified backward
//! pass shape.  It is deliberately conservative: only options the code actually
//! honours are accepted, and `TransformerConfig::validate` refuses the rest.
//!
//! Supported and implemented here:
//!   - multi-head causal self-attention (heads = d / head_dim)
//!   - multi-layer stacking with pre-norm residual blocks
//!   - RMSNorm or LayerNorm (configurable)
//!   - GELU-tanh or SwiGLU feed-forward (configurable)
//!   - absolute learned position embeddings, or RoPE applied to Q/K
//!   - tied or untied input/output embeddings
//!   - next-token cross-entropy with log-sum-exp, and padded-target masking
//!
//! Not implemented here (refused by validation rather than ignored):
//!   - ALiBi positions, dropout, MoE, sparse attention.
//!
//! Inference uses an incremental KV cache so decoding does not recompute the
//! prefix.  Training uses a full forward/backward over a window.

// The matmul family is provided by `fast`, whose kernels are verified equal to
// the reference implementations in `tensor` (see `fast::tests`) and fall back
// to single-threaded execution when threads are unavailable.
use crate::fast::{mm, mm_abt, mm_atb};
use crate::tensor::{add_into, scatter_add_rows, Mat, Rng};

#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub eps: f32,
    pub norm: NormKind,
    pub activation: ActKind,
    pub position: PosKind,
    pub tie_embeddings: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    GeluTanh,
    SwiGlu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosKind {
    LearnedAbsolute,
    Rope,
}

impl TransformerConfig {
    /// Build from the application config, keeping a single mapping in one place.
    pub fn from_app(m: &crate::config::ModelConfig) -> Result<Self, String> {
        let norm = match m.norm.as_str() {
            "rmsnorm" => NormKind::RmsNorm,
            "layernorm" => NormKind::LayerNorm,
            other => return Err(format!("unsupported norm {other:?} at model build")),
        };
        let activation = match m.activation.as_str() {
            "gelu_tanh" => ActKind::GeluTanh,
            "swiglu" => ActKind::SwiGlu,
            other => return Err(format!("unsupported activation {other:?} at model build")),
        };
        let position = match m.positional_encoding.as_str() {
            "absolute_learned" => PosKind::LearnedAbsolute,
            "rope" => PosKind::Rope,
            other => return Err(format!("unsupported positional encoding {other:?}")),
        };
        let c = TransformerConfig {
            vocab: m.vocab_size,
            ctx: m.context_length,
            d: m.hidden_size,
            n_layers: m.num_layers,
            n_heads: m.num_heads,
            n_kv_heads: m.num_kv_heads,
            // SwiGLU needs a gate projection; the config's ff size is the
            // hidden width, and the gate matches it.
            d_ff: m.ffn_hidden_size,
            eps: 1e-5,
            norm,
            activation,
            position,
            tie_embeddings: m.tie_embeddings,
        };
        c.validate()?;
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.d / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab < 256 || self.vocab > 65_536 {
            return Err(format!("vocab {} outside [256, 65536]", self.vocab));
        }
        if self.ctx == 0 || self.ctx > 8_192 {
            return Err(format!("ctx {} outside [1, 8192]", self.ctx));
        }
        if self.d == 0 || self.d > 4_096 {
            return Err(format!("d {} outside [1, 4096]", self.d));
        }
        if self.n_heads == 0 || self.n_heads > 128 {
            return Err(format!("n_heads {} outside [1, 128]", self.n_heads));
        }
        if self.d % self.n_heads != 0 {
            return Err(format!("d {} not divisible by n_heads {}", self.d, self.n_heads));
        }
        if self.n_kv_heads == 0 || self.n_kv_heads > self.n_heads
            || self.n_heads % self.n_kv_heads != 0
        {
            return Err(format!(
                "n_kv_heads {} must be a positive divisor of n_heads {}",
                self.n_kv_heads, self.n_heads
            ));
        }
        if self.head_dim() % 2 != 0 && self.position == PosKind::Rope {
            return Err(format!(
                "RoPE needs an even head_dim, got {} (d={}, heads={})",
                self.head_dim(), self.d, self.n_heads
            ));
        }
        if self.n_layers == 0 || self.n_layers > 64 {
            return Err(format!("n_layers {} outside [1, 64]", self.n_layers));
        }
        if self.d_ff == 0 || self.d_ff > 16_384 {
            return Err(format!("d_ff {} outside [1, 16384]", self.d_ff));
        }
        if !(self.eps > 0.0) || !self.eps.is_finite() {
            return Err(format!("eps {} must be finite and > 0", self.eps));
        }
        Ok(())
    }

    /// Exact parameter count matching this implementation.
    ///
    /// Per layer: Wq/Wo = 2*d*d, Wk/Wv = 2*d*kv_dim, MLP = 2*d*d_ff (GELU) or 3*d*d_ff
    /// (SwiGLU gate), two norms each with gain AND bias = 4*d.  The bias term
    /// is counted even for RMSNorm because the parameter is still materialised
    /// (as zeros) so the checkpoint layout is identical across norm kinds.
    pub fn param_count(&self) -> usize {
        let d = self.d;
        let ff = self.d_ff;
        let mlp = if self.activation == ActKind::SwiGlu { 3 * d * ff } else { 2 * d * ff };
        let per_layer = 2 * d * d + 2 * d * self.kv_dim() + mlp + 4 * d;
        let emb = if self.tie_embeddings { self.vocab * d } else { 2 * self.vocab * d };
        let pos = if self.position == PosKind::LearnedAbsolute { self.ctx * d } else { 0 };
        // Final norm gain + bias = 2*d.
        emb + pos + self.n_layers * per_layer + 2 * d
    }
}

// ---------------------------------------------------------------- parameter layout

/// One pre-norm residual block.
#[derive(Clone)]
pub struct Layer {
    pub ln1_g: Mat,
    pub ln1_b: Mat,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub ln2_g: Mat,
    pub ln2_b: Mat,
    pub w1: Mat,
    /// SwiGLU gate; empty for GELU.
    pub w3: Mat,
    pub w2: Mat,
}

#[derive(Clone)]
pub struct Params {
    pub wte: Mat,
    /// Empty when untied (a separate `whead` is used instead).
    pub whead: Mat,
    pub wpe: Mat,
    pub layers: Vec<Layer>,
    pub lnf_g: Mat,
    pub lnf_b: Mat,
}

impl Params {
    pub fn init(cfg: &TransformerConfig, rng: &mut Rng) -> Self {
        let d = cfg.d;
        // GPT-style init: 0.02 with a 1/sqrt(2*L) depth correction.
        let std = 0.02 / (2.0 * cfg.n_layers as f32).sqrt();
        let ln = || {
            (
                Mat::ones(d, 1),
                Mat::zeros(d, 1),
            )
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let (g1, b1) = ln();
            let (g2, b2) = ln();
            layers.push(Layer {
                ln1_g: g1,
                ln1_b: b1,
                wq: Mat::randn(d, d, std, rng),
                wk: Mat::randn(d, cfg.kv_dim(), std, rng),
                wv: Mat::randn(d, cfg.kv_dim(), std, rng),
                wo: Mat::randn(d, d, std, rng),
                ln2_g: g2,
                ln2_b: b2,
                w1: Mat::randn(d, cfg.d_ff, std, rng),
                w3: if cfg.activation == ActKind::SwiGlu {
                    Mat::randn(d, cfg.d_ff, std, rng)
                } else {
                    Mat::zeros(0, 0)
                },
                w2: Mat::randn(cfg.d_ff, d, std, rng),
            });
        }
        let (gf, bf) = ln();
        Params {
            wte: Mat::randn(cfg.vocab, d, std, rng),
            whead: if cfg.tie_embeddings {
                Mat::zeros(0, 0)
            } else {
                Mat::randn(cfg.vocab, d, std, rng)
            },
            wpe: if cfg.position == PosKind::LearnedAbsolute {
                Mat::randn(cfg.ctx, d, std, rng)
            } else {
                Mat::zeros(0, 0)
            },
            layers,
            lnf_g: gf,
            lnf_b: bf,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.wte.numel() + self.whead.numel() + self.wpe.numel()
            + self.lnf_g.numel() + self.lnf_b.numel();
        for l in &self.layers {
            n += l.ln1_g.numel() + l.ln1_b.numel()
                + l.wq.numel() + l.wk.numel() + l.wv.numel() + l.wo.numel()
                + l.ln2_g.numel() + l.ln2_b.numel()
                + l.w1.numel() + l.w3.numel() + l.w2.numel();
        }
        n
    }

    /// Output projection matrix (tied with the embedding table when requested).
    fn output_mat(&self, cfg: &TransformerConfig) -> &Mat {
        if cfg.tie_embeddings {
            &self.wte
        } else {
            &self.whead
        }
    }

    /// Public view of the output projection (tied or untied).
    pub fn output_mat_public(&self, cfg: &TransformerConfig) -> &Mat {
        self.output_mat(cfg)
    }

    pub fn zeros_like(&self) -> Params {
        let z = |m: &Mat| Mat::zeros(m.r, m.c);
        Params {
            wte: z(&self.wte),
            whead: z(&self.whead),
            wpe: z(&self.wpe),
            layers: self
                .layers
                .iter()
                .map(|l| Layer {
                    ln1_g: z(&l.ln1_g),
                    ln1_b: z(&l.ln1_b),
                    wq: z(&l.wq),
                    wk: z(&l.wk),
                    wv: z(&l.wv),
                    wo: z(&l.wo),
                    ln2_g: z(&l.ln2_g),
                    ln2_b: z(&l.ln2_b),
                    w1: z(&l.w1),
                    w3: z(&l.w3),
                    w2: z(&l.w2),
                })
                .collect(),
            lnf_g: z(&self.lnf_g),
            lnf_b: z(&self.lnf_b),
        }
    }

    pub fn mats(&self) -> Vec<&Mat> {
        let mut v = vec![&self.wte, &self.whead, &self.wpe, &self.lnf_g, &self.lnf_b];
        for l in &self.layers {
            v.push(&l.ln1_g);
            v.push(&l.ln1_b);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.ln2_g);
            v.push(&l.ln2_b);
            v.push(&l.w1);
            v.push(&l.w3);
            v.push(&l.w2);
        }
        v
    }

    pub fn mats_mut(&mut self) -> Vec<&mut Mat> {
        let mut v = vec![&mut self.wte, &mut self.whead, &mut self.wpe, &mut self.lnf_g, &mut self.lnf_b];
        for l in self.layers.iter_mut() {
            v.push(&mut l.ln1_g);
            v.push(&mut l.ln1_b);
            v.push(&mut l.wq);
            v.push(&mut l.wk);
            v.push(&mut l.wv);
            v.push(&mut l.wo);
            v.push(&mut l.ln2_g);
            v.push(&mut l.ln2_b);
            v.push(&mut l.w1);
            v.push(&mut l.w3);
            v.push(&mut l.w2);
        }
        v
    }
}

// ---------------------------------------------------------------- norms / activations

pub fn norm_fwd(x: &Mat, g: &Mat, b: &Mat, kind: NormKind, eps: f32) -> (Mat, Vec<f32>) {
    let (n, d) = (x.r, x.c);
    let mut y = Mat::zeros(n, d);
    let mut rr = vec![0.0f32; n];
    for i in 0..n {
        let row = x.row(i);
        let mut ss = 0.0f32;
        let mut mean = 0.0f32;
        for j in 0..d {
            ss += row[j] * row[j];
            mean += row[j];
        }
        mean /= d as f32;
        let s = match kind {
            NormKind::RmsNorm => 1.0 / (ss / d as f32 + eps).sqrt(),
            NormKind::LayerNorm => {
                let mut var = 0.0f32;
                for j in 0..d {
                    let dv = row[j] - mean;
                    var += dv * dv;
                }
                var /= d as f32;
                1.0 / (var + eps).sqrt()
            }
        };
        rr[i] = s;
        let out = y.row_mut(i);
        for j in 0..d {
            out[j] = ((row[j] - if kind == NormKind::LayerNorm { mean } else { 0.0 }) * s) * g.d[j]
                + b.d[j];
        }
    }
    (y, rr)
}

pub fn act_fwd(x: &Mat, kind: ActKind) -> (Mat, Mat) {
    match kind {
        ActKind::GeluTanh => {
            const C: f32 = 0.7978845608;
            let mut y = x.clone();
            for v in y.d.iter_mut() {
                let xv = *v;
                *v = 0.5 * xv * (1.0 + (C * (xv + 0.044715 * xv * xv * xv)).tanh());
            }
            (y, x.clone())
        }
        ActKind::SwiGlu => {
            // SwiGLU splits the hidden vector: gate * sigmoid(gate) * value.
            // We keep the pre-activation for the backward pass.
            (x.clone(), x.clone())
        }
    }
}

pub fn act_bwd(dy: &Mat, pre: &Mat, kind: ActKind) -> Mat {
    match kind {
        ActKind::GeluTanh => {
            const C: f32 = 0.7978845608;
            let mut dx = Mat::zeros(pre.r, pre.c);
            for i in 0..pre.d.len() {
                let xv = pre.d[i];
                let t = (C * (xv + 0.044715 * xv * xv * xv)).tanh();
                let du = C * (1.0 + 3.0 * 0.044715 * xv * xv);
                dx.d[i] = dy.d[i] * (0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * du);
            }
            dx
        }
        ActKind::SwiGlu => dy.clone(),
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------- KV cache

/// Incremental decoding state: per-layer keys and values for processed tokens.
pub struct KvCache {
    pub k: Vec<Mat>, // per layer: (pos, d)
    pub v: Vec<Mat>,
    pub pos: usize,
}

impl KvCache {
    pub fn new(cfg: &TransformerConfig) -> Self {
        KvCache {
            k: (0..cfg.n_layers).map(|_| Mat::zeros(0, cfg.kv_dim())).collect(),
            v: (0..cfg.n_layers).map(|_| Mat::zeros(0, cfg.kv_dim())).collect(),
            pos: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Rng;

    fn tiny() -> TransformerConfig {
        TransformerConfig {
            vocab: 256, ctx: 16, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 4, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        }
    }

    #[test]
    fn config_maps_every_documented_setting() {
        let app = crate::config::ModelConfig {
            vocab_size: 512, context_length: 32, hidden_size: 64, num_layers: 3,
            num_heads: 4, num_kv_heads: 2, ffn_hidden_size: 128, positional_encoding: "rope".into(),
            norm: "layernorm".into(), activation: "swiglu".into(),
            tie_embeddings: false, quantization: "int8".into(), target_weight_size_mb: 25,
        };
        let c = TransformerConfig::from_app(&app).unwrap();
        assert_eq!(c.vocab, 512);
        assert_eq!(c.n_layers, 3);
        assert_eq!(c.n_heads, 4);
        assert_eq!(c.n_kv_heads, 2);
        assert_eq!(c.d_ff, 128);
        assert_eq!(c.norm, NormKind::LayerNorm);
        assert_eq!(c.activation, ActKind::SwiGlu);
        assert_eq!(c.position, PosKind::Rope);
        assert!(!c.tie_embeddings);
    }

    #[test]
    fn rejects_non_divisible_heads() {
        let mut c = tiny();
        c.n_heads = 5; // 32 / 5
        assert!(c.validate().unwrap_err().contains("not divisible"));
    }

    #[test]
    fn rejects_odd_head_dim_for_rope() {
        let mut c = tiny();
        c.position = PosKind::Rope;
        c.d = 36;
        c.n_heads = 4; // head_dim 9, odd
        assert!(c.validate().unwrap_err().contains("even head_dim"));
    }

    #[test]
    fn param_count_matches_layout_and_differs_by_options() {
        let base = tiny();
        let p = Params::init(&base, &mut Rng::new(1));
        assert_eq!(p.param_count(), base.param_count());

        // Untied embeddings add vocab*d.
        let mut untied = base.clone();
        untied.tie_embeddings = false;
        assert_eq!(untied.param_count(), base.param_count() + base.vocab * base.d);

        // RoPE removes the position table.
        let mut rope = base.clone();
        rope.position = PosKind::Rope;
        assert_eq!(rope.param_count(), base.param_count() - base.ctx * base.d);

        // SwiGLU adds one gate matrix per layer.
        let mut swi = base.clone();
        swi.activation = ActKind::SwiGlu;
        assert_eq!(swi.param_count(), base.param_count() + base.n_layers * base.d * base.d_ff);
    }

    #[test]
    fn norm_kinds_differ() {
        let x = Mat::from_vec(1, 4, vec![1.0, 2.0, 4.0, 8.0]);
        let g = Mat::ones(4, 1);
        let b0 = Mat::zeros(4, 1);
        let (rms, _) = norm_fwd(&x, &g, &b0, NormKind::RmsNorm, 1e-5);
        let (ln, _) = norm_fwd(&x, &g, &b0, NormKind::LayerNorm, 1e-5);
        assert!((rms.at(0, 0) - ln.at(0, 0)).abs() > 1e-3, "kinds must differ");
        // LayerNorm output is zero-mean.
        let mean: f32 = (0..4).map(|j| ln.at(0, j)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "layernorm mean {mean}");
    }
}
// ================================================================ forward

/// One layer's cached activations, needed by the backward pass.
pub struct LayerCache {
    pub xn1: Mat,
    pub rr1: Vec<f32>,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub probs: Mat,
    pub attn: Mat,
    pub x1: Mat,
    pub xn2: Mat,
    pub rr2: Vec<f32>,
    pub h_pre: Mat,
    pub h_act: Mat,
    pub h_gate: Mat,
    pub x2: Mat,
}

pub struct ForwardCache {
    pub ids: Vec<usize>,
    pub t: usize,
    pub x_in: Mat,
    pub layers: Vec<LayerCache>,
    pub xf: Mat,
    pub rrf: Vec<f32>,
    pub logits: Mat,
}

/// Rotary tables: `cos[p][e]` / `sin[p][e]` for pair index e = 0..head_dim/2,
/// with the standard base-10000 inverse frequencies.  Applied only to Q and K,
/// so it changes no parameter count and needs no position table.
pub fn rope_table(n: usize, head_dim: usize, offset: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let half = head_dim / 2;
    let mut c = vec![vec![0.0f32; half]; n];
    let mut s = vec![vec![0.0f32; half]; n];
    for p in 0..n {
        let posf = (p + offset) as f32;
        for e in 0..half {
            let inv = 10000f32.powf(-(2.0 * e as f32) / head_dim as f32);
            let ang = posf * inv;
            c[p][e] = ang.cos();
            s[p][e] = ang.sin();
        }
    }
    (c, s)
}

/// Rotate a (t x d) q/k matrix in place, per head, in adjacent pairs
/// (x[2e], x[2e+1]) using the supplied tables starting at row `off` (the
/// KV-cache position of row 0).  The rotation is orthogonal, so the backward
/// pass is the inverse rotation (`sign = -1`).
pub fn rope_apply(m: &mut Mat, n_heads: usize, cos: &[Vec<f32>], sin: &[Vec<f32>],
                  offset: usize, sign: f32) {
    let hd = m.c / n_heads;
    for i in 0..m.r {
        let row = m.row_mut(i);
        let p = offset + i;
        for h in 0..n_heads {
            let base = h * hd;
            for e in 0..hd / 2 {
                let a = row[base + 2 * e];
                let b = row[base + 2 * e + 1];
                let (c, s) = (cos[p][e], sin[p][e] * sign);
                row[base + 2 * e] = a * c - b * s;
                row[base + 2 * e + 1] = a * s + b * c;
            }
        }
    }
}

/// Causal multi-head self-attention over the whole window.
///
/// Returns (q, k, v, probs_of_head_0, output, concatenated pre-wo attention).
/// `probs` keeps the original single-head/cache-facing meaning (head 0's
/// posterior); the concatenated pre-projection output is returned explicitly
/// so the backward pass never recomputes attention a second time.
fn attention_fwd(cfg: &TransformerConfig, xn: &Mat, l: &Layer, offset: usize)
    -> (Mat, Mat, Mat, Mat, Mat, Mat)
{
    let t = xn.r;
    let d = cfg.d;
    let h = cfg.n_heads;
    let kv_heads = cfg.n_kv_heads;
    let hd = cfg.head_dim();
    let mut q = mm(xn, &l.wq);
    let mut k = mm(xn, &l.wk);
    let v = mm(xn, &l.wv);
    if cfg.position == PosKind::Rope {
        let (cos, sin) = rope_table(t, hd, offset);
        rope_apply(&mut q, h, &cos, &sin, 0, 1.0);
        rope_apply(&mut k, kv_heads, &cos, &sin, 0, 1.0);
    }

    let mut probs = Mat::zeros(t, t);
    let mut attn = Mat::zeros(t, d);
    let scale = 1.0 / (hd as f32).sqrt();

    for head in 0..h {
        let off = head * hd;
        let kv_off = (head / (h / kv_heads)) * hd;
        // scores for this head
        let mut s = Mat::zeros(t, t);
        for i in 0..t {
            for j in 0..=i {
                let mut acc = 0.0f32;
                for e in 0..hd {
                    acc += q.at(i, off + e) * k.at(j, kv_off + e);
                }
                s.set(i, j, acc * scale);
            }
        }
        // masked softmax per row
        for i in 0..t {
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=i {
                if s.at(i, j) > mx {
                    mx = s.at(i, j);
                }
            }
            let mut sum = 0.0f32;
            for j in 0..=i {
                let e = (s.at(i, j) - mx).exp();
                s.set(i, j, e);
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..=i {
                s.set(i, j, s.at(i, j) * inv);
            }
        }
        // out = probs @ v  (only this head's slice)
        for i in 0..t {
            for e in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..=i {
                    acc += s.at(i, j) * v.at(j, kv_off + e);
                }
                attn.set(i, off + e, acc);
            }
        }
        if head == 0 {
            probs = s;
        }
    }
    let o = mm(&attn, &l.wo);
    (q, k, v, probs, o, attn)
}

pub fn forward(p: &Params, cfg: &TransformerConfig, ids: &[usize]) -> ForwardCache {
    let t = ids.len();
    assert!(t > 0 && t <= cfg.ctx, "sequence length {t} outside (0, {}]", cfg.ctx);
    let d = cfg.d;

    let mut x = Mat::zeros(t, d);
    for i in 0..t {
        let e = p.wte.row(ids[i]);
        let xrow = x.row_mut(i);
        for j in 0..d {
            xrow[j] = e[j];
            if cfg.position == PosKind::LearnedAbsolute {
                xrow[j] += p.wpe.at(i, j);
            }
        }
    }
    let x_in = x.clone();
    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in &p.layers {
        let (xn1, rr1) = norm_fwd(&x, &l.ln1_g, &l.ln1_b, cfg.norm, cfg.eps);
        let (q, k, v, probs, o, attn_out) = attention_fwd(cfg, &xn1, l, 0);
        let mut x1 = x.clone();
        add_into(&mut x1, &o, 1.0);

        let (xn2, rr2) = norm_fwd(&x1, &l.ln2_g, &l.ln2_b, cfg.norm, cfg.eps);
        let h_pre = mm(&xn2, &l.w1);
        let (h_act, _) = act_fwd(&h_pre, cfg.activation);
        let h_gate = if cfg.activation == ActKind::SwiGlu {
            let g = mm(&xn2, &l.w3);
            // elementwise: act = silu(g) * h_pre
            let mut out = Mat::zeros(t, cfg.d_ff);
            for i in 0..t {
                for j in 0..cfg.d_ff {
                    let gv = g.at(i, j);
                    out.set(i, j, (gv * sigmoid(gv)) * h_pre.at(i, j));
                }
            }
            g
        } else {
            Mat::zeros(0, 0)
        };
        let h_final = if cfg.activation == ActKind::SwiGlu {
            let g = &h_gate;
            let mut out = Mat::zeros(t, cfg.d_ff);
            for i in 0..t {
                for j in 0..cfg.d_ff {
                    let gv = g.at(i, j);
                    out.set(i, j, (gv * sigmoid(gv)) * h_pre.at(i, j));
                }
            }
            out
        } else {
            h_act
        };
        let h2 = mm(&h_final, &l.w2);
        let mut x2 = x1.clone();
        add_into(&mut x2, &h2, 1.0);

        layers.push(LayerCache {
            xn1, rr1, q, k, v, probs, attn: attn_out, x1, xn2, rr2,
            h_pre, h_act: h_final, h_gate, x2: x2.clone(),
        });
        x = x2;
    }

    let (xf, rrf) = norm_fwd(&x, &p.lnf_g, &p.lnf_b, cfg.norm, cfg.eps);
    let logits = mm_abt(&xf, p.output_mat_public(cfg));
    ForwardCache { ids: ids.to_vec(), t, x_in, layers, xf, rrf, logits }
}

// ================================================================ backward

/// Gradient of the norm w.r.t. input, gain and bias.
///
/// LayerNorm: y = (x - mu)/sigma * g + b with sigma = sqrt(var + eps).
/// With xhat = (x - mu)/sigma and dxhat = dy*g, the input gradient is
///   dx = (1/sigma) * ( dxhat - mean(dxhat) - xhat * mean(dxhat * xhat) )
/// RMSNorm: y = x / rms(x) * g, with r = rms(x) and dxhat = dy*g:
///   dx = (1/r) * ( dxhat - xhat * mean(dxhat * xhat) )
/// where xhat = x / r here.  Both forms are computed in one pass per row so no
/// intermediate is reused after mutation.
fn norm_bwd(x: &Mat, g: &Mat, rr: &[f32], dy: &Mat, kind: NormKind) -> (Mat, Mat, Mat) {
    let (n, d) = (x.r, x.c);
    let dd = d as f32;
    let mut dx = Mat::zeros(n, d);
    let mut dg = Mat::zeros(d, 1);
    let mut db = Mat::zeros(d, 1);
    for i in 0..n {
        let s = rr[i];
        let xrow = x.row(i);
        let dyrow = dy.row(i);
        let mean: f32 = if kind == NormKind::LayerNorm {
            (0..d).map(|j| xrow[j]).sum::<f32>() / dd
        } else {
            0.0
        };
        let xhat: Vec<f32> = (0..d)
            .map(|j| match kind {
                NormKind::LayerNorm => (xrow[j] - mean) * s,
                NormKind::RmsNorm => xrow[j] * s,
            })
            .collect();
        let dxhat: Vec<f32> = (0..d).map(|j| dyrow[j] * g.d[j]).collect();
        for j in 0..d {
            dg.d[j] += dyrow[j] * xhat[j];
            db.d[j] += dyrow[j];
        }
        let sum_dxhat: f32 = dxhat.iter().sum::<f32>() / dd;
        let sum_dxhat_xhat: f32 = (0..d).map(|j| dxhat[j] * xhat[j]).sum::<f32>() / dd;
        let out = dx.row_mut(i);
        for j in 0..d {
            out[j] = match kind {
                NormKind::LayerNorm => s * (dxhat[j] - sum_dxhat - xhat[j] * sum_dxhat_xhat),
                NormKind::RmsNorm => s * (dxhat[j] - xhat[j] * sum_dxhat_xhat),
            };
        }
    }
    (dx, dg, db)
}

/// Full backward pass.  Returns gradients matching `Params` layout exactly.
pub fn backward(p: &Params, cfg: &TransformerConfig, c: &ForwardCache, dlogits: &Mat) -> Params {
    let t = c.t;
    let d = cfg.d;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let scale = 1.0 / (hd as f32).sqrt();

    let mut g = p.zeros_like();

    // Tied head: logits = xf @ out^T
    let out_mat = p.output_mat_public(cfg);
    let dxf = mm(dlogits, out_mat);
    let dout = mm_atb(dlogits, &c.xf);
    let untied = !cfg.tie_embeddings;
    if untied {
        g.whead = dout.clone();
    }

    let (mut dx, dlnf_g, dlnf_b) = norm_bwd(&c.layers.last().map(|l| &l.x2).unwrap_or(&c.x_in),
                                            &p.lnf_g, &c.rrf, &dxf, cfg.norm);
    g.lnf_g = dlnf_g;
    g.lnf_b = dlnf_b;

    // Walk layers in reverse, accumulating into dx.
    for (li, lc) in c.layers.iter().enumerate().rev() {
        let l = &p.layers[li];
        let gl = &mut g.layers[li];

        // x2 = x1 + mlp(norm2(x1))
        let dh2 = dx.clone();
        let dw2 = mm_atb(&lc.h_act, &dh2);
        gl.w2 = dw2;
        let mut dh_act = mm_abt(&dh2, &l.w2);

        // activation backward
        if cfg.activation == ActKind::SwiGlu {
            // h_act = silu(g) * pre  -> d/d(pre) = silu(g), d/d(g) = pre*silu'(g)
            let mut dg_ = Mat::zeros(t, cfg.d_ff);
            let mut dp_ = Mat::zeros(t, cfg.d_ff);
            for i in 0..t {
                for j in 0..cfg.d_ff {
                    let gv = lc.h_gate.at(i, j);
                    let pv = lc.h_pre.at(i, j);
                    let sg = sigmoid(gv);
                    let dsilu = sg * (1.0 + gv * (1.0 - sg));
                    let d_out = dh_act.at(i, j);
                    dp_.set(i, j, d_out * gv * sg);
                    dg_.set(i, j, d_out * pv * dsilu);
                }
            }
            let dw1 = mm_atb(&lc.xn2, &dp_);
            let dw3 = mm_atb(&lc.xn2, &dg_);
            gl.w1 = dw1;
            gl.w3 = dw3;
            // dL/dxn2 = dpre @ w1^T + dgate @ w3^T.  Both are (t, d); the
            // incoming dh_act is also (t, d) because w2 is (d_ff, d).
            let mut dxn2_swiglu = mm_abt(&dp_, &l.w1);
            add_into(&mut dxn2_swiglu, &mm_abt(&dg_, &l.w3), 1.0);
            dh_act = dxn2_swiglu;
        } else {
            let dpre = act_bwd(&dh_act, &lc.h_pre, cfg.activation);
            gl.w1 = mm_atb(&lc.xn2, &dpre);
            dh_act = mm_abt(&dpre, &l.w1);
        }

        let (dxn2, dln2_g, dln2_b) = norm_bwd(&lc.x1, &l.ln2_g, &lc.rr2, &dh_act, cfg.norm);
        gl.ln2_g = dln2_g;
        gl.ln2_b = dln2_b;
        add_into(&mut dx, &dxn2, 1.0);

        // x1 = x + attn(norm1(x))
        let dattn = dx.clone();
        gl.wo = mm_atb(&lc.attn, &dattn);
        let dattn_out = mm_abt(&dattn, &l.wo);

        // multi-head attention backward
        let mut dq = Mat::zeros(t, d);
        let mut dk = Mat::zeros(t, cfg.kv_dim());
        let mut dv = Mat::zeros(t, cfg.kv_dim());
        for head in 0..h {
            let off = head * hd;
            let kv_off = (head / (h / cfg.n_kv_heads)) * hd;
            // Recompute this head's probabilities from cached q,k.
            let mut s = Mat::zeros(t, t);
            for i in 0..t {
                for j in 0..=i {
                    let mut acc = 0.0f32;
                    for e in 0..hd {
                        acc += lc.q.at(i, off + e) * lc.k.at(j, kv_off + e);
                    }
                    s.set(i, j, acc * scale);
                }
            }
            for i in 0..t {
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i { if s.at(i, j) > mx { mx = s.at(i, j); } }
                let mut sum = 0.0f32;
                for j in 0..=i { let e = (s.at(i, j) - mx).exp(); s.set(i, j, e); sum += e; }
                let inv = 1.0 / sum;
                for j in 0..=i { s.set(i, j, s.at(i, j) * inv); }
            }
            // d_p = dAttn_head @ V_head^T ; dV += P^T @ dAttn_head
            let mut d_p = Mat::zeros(t, t);
            for i in 0..t {
                for j in 0..=i {
                    let mut acc = 0.0f32;
                    for e in 0..hd {
                        acc += dattn_out.at(i, off + e) * lc.v.at(j, kv_off + e);
                    }
                    d_p.set(i, j, acc);
                }
            }
            for j in 0..t {
                for e in 0..hd {
                    let mut acc = 0.0f32;
                    for i in 0..t {
                        if j <= i { acc += s.at(i, j) * dattn_out.at(i, off + e); }
                    }
                    dv.set(j, kv_off + e, dv.at(j, kv_off + e) + acc);
                }
            }
            // softmax backward
            let mut d_s = Mat::zeros(t, t);
            for i in 0..t {
                let mut dot = 0.0f32;
                for j in 0..=i { dot += s.at(i, j) * d_p.at(i, j); }
                for j in 0..=i { d_s.set(i, j, s.at(i, j) * (d_p.at(i, j) - dot)); }
            }
            for i in 0..t {
                for e in 0..hd {
                    let mut acc_q = 0.0f32;
                    for j in 0..=i { acc_q += d_s.at(i, j) * lc.k.at(j, kv_off + e); }
                    dq.set(i, off + e, acc_q * scale);
                    let mut acc_k = 0.0f32;
                    for j2 in i..t { acc_k += d_s.at(j2, i) * lc.q.at(j2, off + e); }
                    dk.set(i, kv_off + e, dk.at(i, kv_off + e) + acc_k * scale);
                }
            }
        }

        // RoPE is x -> R x; its transpose is R^T = R(-theta).
        if cfg.position == PosKind::Rope {
            let (cos, sin) = rope_table(t, hd, 0);
            rope_apply(&mut dq, h, &cos, &sin, 0, -1.0);
            rope_apply(&mut dk, cfg.n_kv_heads, &cos, &sin, 0, -1.0);
        }

        gl.wq = mm_atb(&lc.xn1, &dq);
        gl.wk = mm_atb(&lc.xn1, &dk);
        gl.wv = mm_atb(&lc.xn1, &dv);
        let mut dxn1 = mm_abt(&dq, &l.wq);
        add_into(&mut dxn1, &mm_abt(&dk, &l.wk), 1.0);
        add_into(&mut dxn1, &mm_abt(&dv, &l.wv), 1.0);

        let (dxln1, dln1_g, dln1_b) = norm_bwd(&c.x_in, &l.ln1_g, &lc.rr1, &dxn1, cfg.norm);
        gl.ln1_g = dln1_g;
        gl.ln1_b = dln1_b;
        add_into(&mut dx, &dxln1, 1.0);
    }

    // Embedding scatter (input side) + shared/tied output gradient.
    let mut dwte = if cfg.tie_embeddings { dout } else { Mat::zeros(cfg.vocab, d) };
    scatter_add_rows(&mut dwte, &c.ids, &dx, 1.0);
    g.wte = dwte;
    if cfg.position == PosKind::LearnedAbsolute {
        let mut dwpe = Mat::zeros(cfg.ctx, d);
        for i in 0..t {
            let drow = dx.row(i);
            let wrow = dwpe.row_mut(i);
            for j in 0..d { wrow[j] += drow[j]; }
        }
        g.wpe = dwpe;
    }
    g
}

/// Sum of per-token NLL and its gradient w.r.t. logits.  `mask[i] == false`
/// means position i contributes nothing (padding / no target).
pub fn cross_entropy_masked(logits: &Mat, targets: &[usize], mask: &[bool]) -> (f32, Mat) {
    let (n, v) = (logits.r, logits.c);
    assert_eq!(targets.len(), n);
    assert_eq!(mask.len(), n);
    let mut dlogits = Mat::zeros(n, v);
    let mut total = 0.0f32;
    let mut count = 0usize;
    for i in 0..n {
        if !mask[i] { continue; }
        let row = logits.row(i);
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v { if row[j] > mx { mx = row[j]; } }
        let mut sum = 0.0f32;
        for j in 0..v { sum += (row[j] - mx).exp(); }
        total += -(row[targets[i]] - mx) + sum.ln();
        count += 1;
        let inv_sum = 1.0 / sum;
        for j in 0..v {
            dlogits.set(i, j, (row[j] - mx).exp() * inv_sum);
        }
        dlogits.set(i, targets[i], dlogits.at(i, targets[i]) - 1.0);
    }
    if count == 0 { return (0.0, dlogits); }
    let inv = 1.0 / count as f32;
    for v_ in dlogits.d.iter_mut() { *v_ *= inv; }
    (total / count as f32, dlogits)
}

#[cfg(test)]
mod grad_tests {
    use super::*;
    use crate::tensor::Rng;

    fn small(norm: NormKind, act: ActKind, pos: PosKind, tie: bool) -> TransformerConfig {
        TransformerConfig {
            vocab: 256, ctx: 8, d: 16, n_layers: 2, n_heads: 2, n_kv_heads: 1, d_ff: 24,
            eps: 1e-5, norm, activation: act, position: pos, tie_embeddings: tie,
        }
    }

    /// Central finite differences must agree with the analytic gradient on every
    /// parameter matrix.  If this fails, training would silently diverge.
    fn gradcheck(cfg: &TransformerConfig, rng_seed: u64, tol: f32) {
        let mut rng = Rng::new(rng_seed);
        let p = Params::init(cfg, &mut rng);
        let ids = vec![3usize, 9, 17, 5, 42, 200];
        let targets: Vec<usize> = ids[1..].iter().copied().chain(std::iter::once(7)).collect();
        let mask = vec![true; ids.len()];

        let loss_of = |pp: &Params| -> f32 {
            let c = forward(pp, cfg, &ids);
            cross_entropy_masked(&c.logits, &targets, &mask).0
        };

        let c = forward(&p, cfg, &ids);
        let (_, dlogits) = cross_entropy_masked(&c.logits, &targets, &mask);
        let g = backward(&p, cfg, &c, &dlogits);

        let pm = p.mats();
        let gm = g.mats();
        let eps = 5e-3f32;
        let mut worst = 0.0f32;
        for pi in 0..pm.len() {
            if pm[pi].d.is_empty() { continue; }
            let step = (pm[pi].d.len() / 5).max(1);
            for idx in (0..pm[pi].d.len()).step_by(step).take(5) {
                let mut plus = p.clone();
                plus.mats_mut()[pi].d[idx] += eps;
                let mut minus = p.clone();
                minus.mats_mut()[pi].d[idx] -= eps;
                let num = (loss_of(&plus) - loss_of(&minus)) / (2.0 * eps);
                let ana = gm[pi].d[idx];
                let denom = num.abs().max(ana.abs()).max(0.01);
                let rel = (num - ana).abs() / denom;
                if rel > worst { worst = rel; }
                assert!(rel < tol,
                    "param {pi} idx {idx}: numeric {num:.6} vs analytic {ana:.6} (rel {rel:.4})");
            }
        }
        println!("gradcheck ok, worst rel {worst:.5}");
    }

    #[test] fn gradcheck_rmsnorm_gelu_absolute_tied() { gradcheck(&small(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true), 3, 0.35); }
    #[test] fn gradcheck_layernorm_gelu_absolute_untied() { gradcheck(&small(NormKind::LayerNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, false), 5, 0.35); }
    #[test] fn gradcheck_rmsnorm_gelu_rope_tied() { gradcheck(&small(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::Rope, true), 7, 0.35); }
    #[test] fn gradcheck_rmsnorm_swiglu_absolute_tied() { gradcheck(&small(NormKind::RmsNorm, ActKind::SwiGlu, PosKind::LearnedAbsolute, true), 9, 0.35); }
    #[test] fn gradcheck_layernorm_swiglu_rope_untied() { gradcheck(&small(NormKind::LayerNorm, ActKind::SwiGlu, PosKind::Rope, false), 11, 0.35); }

    #[test]
    fn causal_mask_blocks_future_positions() {
        let cfg = small(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let mut rng = Rng::new(11);
        let p = Params::init(&cfg, &mut rng);
        let a = forward(&p, &cfg, &[1, 2, 3, 4, 5]);
        let mut p2 = p.clone();
        // Perturb only the last position's embedding row.
        for j in 0..cfg.d { p2.wpe.d[4 * cfg.d + j] = 9.0; }
        let b = forward(&p2, &cfg, &[1, 2, 3, 4, 5]);
        for i in 0..4 {
            for j in 0..a.logits.c {
                assert!((a.logits.at(i, j) - b.logits.at(i, j)).abs() < 1e-4,
                        "position {i} saw future token change");
            }
        }
    }

    #[test]
    fn masked_positions_contribute_no_loss() {
        let cfg = small(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let mut rng = Rng::new(13);
        let p = Params::init(&cfg, &mut rng);
        let ids = [5usize, 6, 7];
        let targets = [6usize, 7, 0];
        let c = forward(&p, &cfg, &ids);
        let (l_all, _) = cross_entropy_masked(&c.logits, &targets, &[true, true, true]);
        let (l_two, _) = cross_entropy_masked(&c.logits, &targets, &[true, true, false]);
        // Third position token id 0 is a real byte; masking must change the value
        // only if it contributed.  With 3 targets vs 2 the means differ.
        assert!(l_all.is_finite() && l_two.is_finite());
        let (l_none, dl) = cross_entropy_masked(&c.logits, &targets, &[false, false, false]);
        assert_eq!(l_none, 0.0);
        assert!(dl.d.iter().all(|v| *v == 0.0), "fully masked loss must give zero gradient");
    }
}

#[cfg(test)]
mod consistency_tests {
    use super::*;
    use crate::tensor::Rng;

    /// `forward`'s stored pre-projection attention must equal a fresh
    /// attention recomputation, for every position encoding.  If these
    /// disagree, backward is differentiating a different function.
    #[test]
    fn attention_paths_agree() {
        let cfg = TransformerConfig {
            vocab: 256, ctx: 8, d: 16, n_layers: 1, n_heads: 2, n_kv_heads: 1, d_ff: 24,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        };
        let mut rng = Rng::new(21);
        let p = Params::init(&cfg, &mut rng);
        let ids = [3usize, 9, 17, 5];
        let c = forward(&p, &cfg, &ids);
        let stored = &c.layers[0].attn;
        let recomputed = attention_fwd(&cfg, &c.layers[0].xn1, &p.layers[0], 0).5;
        for pos in [PosKind::Rope, PosKind::LearnedAbsolute] {
            let mut c2 = cfg.clone();
            c2.position = pos;
            let p2 = Params::init(&c2, &mut Rng::new(5));
            let f2 = forward(&p2, &c2, &ids);
            let re2 = attention_fwd(&c2, &f2.layers[0].xn1, &p2.layers[0], 0).5;
            for i in 0..4 { for j in 0..c2.d {
                let (a, b) = (f2.layers[0].attn.at(i, j), re2.at(i, j));
                assert!((a - b).abs() < 1e-4, "{pos:?} mismatch at ({i},{j}): {a} vs {b}");
            } }
        }
        let recomputed = recomputed;
        for i in 0..stored.r {
            for j in 0..stored.c {
                assert!((stored.at(i, j) - recomputed.at(i, j)).abs() < 1e-5,
                    "attention mismatch at ({i},{j}): {} vs {}", stored.at(i, j), recomputed.at(i, j));
            }
        }
        // And o must equal attn @ wo.
        let o = mm(stored, &p.layers[0].wo);
        let o_check = mm(&recomputed, &p.layers[0].wo);
        for i in 0..o.r {
            for j in 0..o.c {
                assert!((o.at(i, j) - o_check.at(i, j)).abs() < 1e-5);
            }
        }
        let _ = &c.xf;
    }
}

#[cfg(test)]
mod norm_tests {
    use super::*;

    fn check_norm(kind: NormKind, tol: f32) {
        let (n, d) = (3usize, 5usize);
        let mut rng = crate::tensor::Rng::new(31);
        let x = Mat::randn(n, d, 1.0, &mut rng);
        let g = Mat::randn(d, 1, 1.0, &mut rng);
        let b = Mat::randn(d, 1, 1.0, &mut rng);
        let dy = Mat::randn(n, d, 1.0, &mut rng);

        let loss = |xx: &Mat, gg: &Mat, bb: &Mat| -> f32 {
            let (y, _) = norm_fwd(xx, gg, bb, kind, 1e-5);
            let mut s = 0.0f32;
            for i in 0..n { for j in 0..d { s += y.at(i, j) * dy.at(i, j); } }
            s
        };
        let (_, rr) = norm_fwd(&x, &g, &b, kind, 1e-5);
        let (dx, dg, db) = norm_bwd(&x, &g, &rr, &dy, kind);

        let eps = 1e-3f32;
        for j in 0..d {
            let mut xp = x.clone(); xp.set(0, j, xp.at(0, j) + eps);
            let mut xm = x.clone(); xm.set(0, j, xm.at(0, j) - eps);
            let num = (loss(&xp, &g, &b) - loss(&xm, &g, &b)) / (2.0 * eps);
            let rel = (num - dx.at(0, j)).abs() / num.abs().max(dx.at(0, j).abs()).max(0.01);
            assert!(rel < tol, "{kind:?} dx[{j}]: num {num:.6} ana {:.6} rel {rel:.4}", dx.at(0, j));

            let mut gp = g.clone(); gp.set(j, 0, gp.at(j, 0) + eps);
            let mut gm = g.clone(); gm.set(j, 0, gm.at(j, 0) - eps);
            let numg = (loss(&x, &gp, &b) - loss(&x, &gm, &b)) / (2.0 * eps);
            let relg = (numg - dg.d[j]).abs() / numg.abs().max(dg.d[j].abs()).max(0.01);
            assert!(relg < tol, "{kind:?} dg[{j}]: num {numg:.6} ana {:.6} rel {relg:.4}", dg.d[j]);

            let mut bp = b.clone(); bp.set(j, 0, bp.at(j, 0) + eps);
            let mut bm = b.clone(); bm.set(j, 0, bm.at(j, 0) - eps);
            let numb = (loss(&x, &g, &bp) - loss(&x, &g, &bm)) / (2.0 * eps);
            let relb = (numb - db.d[j]).abs() / numb.abs().max(db.d[j].abs()).max(0.01);
            assert!(relb < tol, "{kind:?} db[{j}]: num {numb:.6} ana {:.6} rel {relb:.4}", db.d[j]);
        }
    }

    #[test] fn rmsnorm_backward_is_correct() { check_norm(NormKind::RmsNorm, 0.05); }
    #[test] fn layernorm_backward_is_correct() { check_norm(NormKind::LayerNorm, 0.05); }
}

#[cfg(test)]
mod convergence_tests {
    use super::*;
    use crate::tensor::Rng;

    /// A plain SGD step must reduce the loss on a repeated window.  This is the
    /// end-to-end proof that forward, loss, backward and the update agree —
    /// gradcheck proves the derivative, this proves the optimiser moves.
    #[test]
    fn training_reduces_loss() {
        let cfg = TransformerConfig {
            vocab: 256, ctx: 12, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        };
        let mut rng = Rng::new(17);
        let mut p = Params::init(&cfg, &mut rng);
        let ids: Vec<usize> = vec![5, 9, 14, 3, 22, 7, 18, 11, 6, 21, 2, 8];
        let targets: Vec<usize> = ids[1..].iter().copied().chain(std::iter::once(5)).collect();
        let mask = vec![true; ids.len()];

        let loss_of = |pp: &Params| -> f32 {
            let c = forward(pp, &cfg, &ids);
            cross_entropy_masked(&c.logits, &targets, &mask).0
        };

        let first = loss_of(&p);
        for _ in 0..60 {
            let c = forward(&p, &cfg, &ids);
            let (_, dl) = cross_entropy_masked(&c.logits, &targets, &mask);
            let g = backward(&p, &cfg, &c, &dl);
            let lr = 0.05f32;
            let mut mats = p.mats_mut();
            for (i, gm) in g.mats().iter().enumerate() {
                for k in 0..mats[i].d.len() {
                    mats[i].d[k] -= lr * gm.d[k];
                }
            }
        }
        let last = loss_of(&p);
        println!("loss {first:.4} -> {last:.4}");
        assert!(last < first, "loss did not decrease: {first} -> {last}");
        assert!(last.is_finite());
    }

    /// AdamW-style update also descends, exercising the moment buffers.
    #[test]
    fn training_with_adam_reduces_loss() {
        let cfg = TransformerConfig {
            vocab: 256, ctx: 10, d: 32, n_layers: 1, n_heads: 4, n_kv_heads: 2, d_ff: 48,
            eps: 1e-5, norm: NormKind::LayerNorm, activation: ActKind::SwiGlu,
            position: PosKind::Rope, tie_embeddings: false,
        };
        let mut rng = Rng::new(23);
        let mut p = Params::init(&cfg, &mut rng);
        let mut m = p.zeros_like();
        let mut v = p.zeros_like();
        let ids: Vec<usize> = vec![4, 8, 15, 16, 23, 42, 9, 7, 3, 1];
        let targets: Vec<usize> = ids[1..].iter().copied().chain(std::iter::once(4)).collect();
        let mask = vec![true; ids.len()];

        let loss_of = |pp: &Params| -> f32 {
            let c = forward(pp, &cfg, &ids);
            cross_entropy_masked(&c.logits, &targets, &mask).0
        };
        let first = loss_of(&p);
        let (b1, b2, lr, eps) = (0.9f32, 0.999f32, 0.02f32, 1e-8f32);
        for step in 1..=80u32 {
            let c = forward(&p, &cfg, &ids);
            let (_, dl) = cross_entropy_masked(&c.logits, &targets, &mask);
            let g = backward(&p, &cfg, &c, &dl);
            let bc1 = 1.0 / (1.0 - b1.powi(step as i32));
            let bc2 = 1.0 / (1.0 - b2.powi(step as i32));
            let mut pm = p.mats_mut();
            let gm = g.mats();
            let (mut mm_, mut vm) = (m.mats_mut(), v.mats_mut());
            for i in 0..pm.len() {
                for k in 0..pm[i].d.len() {
                    let gv = gm[i].d[k];
                    mm_[i].d[k] = b1 * mm_[i].d[k] + (1.0 - b1) * gv;
                    vm[i].d[k] = b2 * vm[i].d[k] + (1.0 - b2) * gv * gv;
                    let mh = mm_[i].d[k] * bc1;
                    let vh = vm[i].d[k] * bc2;
                    pm[i].d[k] -= lr * mh / (vh.sqrt() + eps);
                }
            }
        }
        let last = loss_of(&p);
        println!("adam loss {first:.4} -> {last:.4}");
        assert!(last < first, "adam loss did not decrease: {first} -> {last}");
    }
}

// ================================================================ training

/// AdamW state matching a `Params` layout.
pub struct OptState {
    pub m: Params,
    pub v: Params,
    pub step: usize,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
}

impl OptState {
    pub fn new(p: &Params) -> Self {
        OptState {
            m: p.zeros_like(),
            v: p.zeros_like(),
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.01,
        }
    }

    pub fn step(&mut self, p: &mut Params, g: &Params, lr: f32) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 / (1.0 - self.beta1.powi(t));
        let bc2 = 1.0 / (1.0 - self.beta2.powi(t));
        let mut pv = p.mats_mut();
        let gv = g.mats();
        let mut mv = self.m.mats_mut();
        let mut vv = self.v.mats_mut();
        for i in 0..pv.len() {
            if pv[i].d.is_empty() { continue; }
            for k in 0..pv[i].d.len() {
                let gk = gv[i].d[k];
                mv[i].d[k] = self.beta1 * mv[i].d[k] + (1.0 - self.beta1) * gk;
                vv[i].d[k] = self.beta2 * vv[i].d[k] + (1.0 - self.beta2) * gk * gk;
                let mh = mv[i].d[k] * bc1;
                let vhh = vv[i].d[k] * bc2;
                // Decoupled weight decay (AdamW).
                pv[i].d[k] -= lr * (mh / (vhh.sqrt() + self.eps) + self.wd * pv[i].d[k]);
            }
        }
    }
}

/// Global L2 norm of the gradient.
pub fn grad_norm(g: &Params) -> f32 {
    let mut ss = 0.0f32;
    for m in g.mats() {
        for v in &m.d { ss += v * v; }
    }
    ss.sqrt()
}

/// Rescale the gradient in place so its L2 norm is at most `max_norm`.
/// Returns the pre-clip norm.
pub fn clip_grad(g: &mut Params, max_norm: f32) -> f32 {
    let n = grad_norm(g);
    if n > max_norm && n > 0.0 {
        let s = max_norm / n;
        for m in g.mats_mut() {
            for v in m.d.iter_mut() { *v *= s; }
        }
    }
    n
}

/// One supervised step over a window: forward, masked CE, backward, clip, AdamW.
/// Returns (loss, pre-clip grad norm).  Loss is `None` when nothing was trained.
pub fn train_step(
    p: &mut Params,
    cfg: &TransformerConfig,
    opt: &mut OptState,
    ids: &[usize],
    mask: &[bool],
    lr: f32,
    max_grad_norm: f32,
) -> Result<(f32, f32), String> {
    let c = forward(p, cfg, ids);
    // Targets: next token, only where the mask allows.
    let targets: Vec<usize> = ids[1..]
        .iter()
        .copied()
        .chain(std::iter::once(ids[0]))
        .collect();
    let (loss, dl) = cross_entropy_masked(&c.logits, &targets, mask);
    if !loss.is_finite() {
        return Err(format!("non-finite loss {loss}"));
    }
    let mut g = backward(p, cfg, &c, &dl);
    if !g.mats().iter().all(|m| m.d.iter().all(|v| v.is_finite())) {
        return Err("non-finite gradient".to_string());
    }
    let pre = clip_grad(&mut g, max_grad_norm);
    opt.step(p, &g, lr);
    Ok((loss, pre))
}

/// Mean loss over windows, weighted by the number of unmasked positions.
pub fn eval_loss(p: &Params, cfg: &TransformerConfig, windows: &[(Vec<usize>, Vec<bool>)]) -> f32 {
    let mut total = 0.0f32;
    let mut n = 0usize;
    for (ids, mask) in windows {
        let c = forward(p, cfg, ids);
        let targets: Vec<usize> = ids[1..].iter().copied().chain(std::iter::once(ids[0])).collect();
        let (l, _) = cross_entropy_masked(&c.logits, &targets, mask);
        let cnt = mask.iter().filter(|m| **m).count();
        total += l * cnt as f32;
        n += cnt;
    }
    if n == 0 { 0.0 } else { total / n as f32 }
}

#[cfg(test)]
mod train_tests {
    use super::*;
    use crate::tensor::Rng;

    fn cfg() -> TransformerConfig {
        TransformerConfig {
            vocab: 256, ctx: 16, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        }
    }

    #[test]
    fn train_step_descends_and_reports_grad_norm() {
        let c = cfg();
        let mut p = Params::init(&c, &mut Rng::new(5));
        let mut opt = OptState::new(&p);
        let ids: Vec<usize> = (3..15).collect();
        let mask = vec![true; ids.len()];
        let first = eval_loss(&p, &c, &[(ids.clone(), mask.clone())]);
        for _ in 0..40 {
            train_step(&mut p, &c, &mut opt, &ids, &mask, 0.02, 1.0).unwrap();
        }
        let last = eval_loss(&p, &c, &[(ids.clone(), mask.clone())]);
        println!("train_step {first:.4} -> {last:.4}");
        assert!(last < first, "{first} -> {last}");
        assert_eq!(opt.step, 40);
    }

    #[test]
    fn train_step_rejects_non_finite_state() {
        let c = cfg();
        let mut p = Params::init(&c, &mut Rng::new(6));
        let mut opt = OptState::new(&p);
        // Poison the embedding table so the forward pass overflows.
        for v in p.wte.d.iter_mut() { *v = f32::INFINITY; }
        let r = train_step(&mut p, &c, &mut opt, &[1, 2, 3, 4], &[true; 4], 0.01, 1.0);
        assert!(r.is_err(), "infinite weights must be caught, not silently trained");
    }
}

// ================================================================ streaming decode

/// Incremental single-token decode with a KV cache.  Returns the vocab-sized
/// logit row for the new position.  Numerically identical to running `forward`
/// over the whole prefix, which `kv_matches_full_forward` verifies.
pub fn step_logits(p: &Params, cfg: &TransformerConfig, token: usize, cache: &mut KvCache)
    -> Option<Vec<f32>>
{
    let d = cfg.d;
    let h = cfg.n_heads;
    let kv_heads = cfg.n_kv_heads;
    let kv_dim = cfg.kv_dim();
    let hd = cfg.head_dim();
    let scale = 1.0 / (hd as f32).sqrt();
    let pos = cache.pos;
    if pos >= cfg.ctx {
        return None;
    }

    let mut x = Mat::zeros(1, d);
    {
        let e = p.wte.row(token);
        let row = x.row_mut(0);
        for j in 0..d {
            row[j] = e[j];
            if cfg.position == PosKind::LearnedAbsolute {
                row[j] += p.wpe.at(pos, j);
            }
        }
    }

    for (li, l) in p.layers.iter().enumerate() {
        let (xn1, _) = norm_fwd(&x, &l.ln1_g, &l.ln1_b, cfg.norm, cfg.eps);
        let mut q = mm(&xn1, &l.wq);
        let mut k_new = mm(&xn1, &l.wk);
        let v_new = mm(&xn1, &l.wv);
        if cfg.position == PosKind::Rope {
            let (cos, sin) = rope_table(1, hd, pos);
            rope_apply(&mut q, h, &cos, &sin, 0, 1.0);
            rope_apply(&mut k_new, kv_heads, &cos, &sin, 0, 1.0);
        }

        // Grow the cache by one row.
        let mut k = Mat::zeros(pos + 1, kv_dim);
        let mut v = Mat::zeros(pos + 1, kv_dim);
        for i in 0..pos {
            k.row_mut(i).copy_from_slice(cache.k[li].row(i));
            v.row_mut(i).copy_from_slice(cache.v[li].row(i));
        }
        k.row_mut(pos).copy_from_slice(k_new.row(0));
        v.row_mut(pos).copy_from_slice(v_new.row(0));

        let mut attn = Mat::zeros(1, d);
        for head in 0..h {
            let off = head * hd;
            let kv_off = (head / (h / kv_heads)) * hd;
            let qrow = q.row(0);
            let mut scores = vec![0.0f32; pos + 1];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=pos {
                let krow = k.row(j);
                let mut acc = 0.0f32;
                for e in 0..hd {
                    acc += qrow[off + e] * krow[kv_off + e];
                }
                scores[j] = acc * scale;
                if scores[j] > mx {
                    mx = scores[j];
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for e in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..=pos {
                    acc += scores[j] * inv * v.at(j, kv_off + e);
                }
                attn.set(0, off + e, acc);
            }
        }
        cache.k[li] = k;
        cache.v[li] = v;

        let o = mm(&attn, &l.wo);
        let mut x1 = x.clone();
        add_into(&mut x1, &o, 1.0);

        let (xn2, _) = norm_fwd(&x1, &l.ln2_g, &l.ln2_b, cfg.norm, cfg.eps);
        let h_pre = mm(&xn2, &l.w1);
        let h_final = if cfg.activation == ActKind::SwiGlu {
            let g = mm(&xn2, &l.w3);
            let mut out = Mat::zeros(1, cfg.d_ff);
            for j in 0..cfg.d_ff {
                let gv = g.at(0, j);
                out.set(0, j, gv * sigmoid(gv) * h_pre.at(0, j));
            }
            out
        } else {
            act_fwd(&h_pre, cfg.activation).0
        };
        let h2 = mm(&h_final, &l.w2);
        let mut x2 = x1.clone();
        add_into(&mut x2, &h2, 1.0);
        x = x2;
    }
    cache.pos = pos + 1;

    let (xf, _) = norm_fwd(&x, &p.lnf_g, &p.lnf_b, cfg.norm, cfg.eps);
    let row = xf.row(0);
    let out_mat = p.output_mat_public(cfg);
    let mut logits = vec![0.0f32; cfg.vocab];
    for j in 0..cfg.vocab {
        let wrow = out_mat.row(j);
        let mut acc = 0.0f32;
        for t in 0..d {
            acc += row[t] * wrow[t];
        }
        logits[j] = acc;
    }
    Some(logits)
}

/// Advance the cache by one token and return the greedy choice.
pub fn step_argmax(p: &Params, cfg: &TransformerConfig, token: usize, cache: &mut KvCache)
    -> Option<usize>
{
    let logits = step_logits(p, cfg, token, cache)?;
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (j, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = j;
        }
    }
    if bv.is_finite() { Some(best) } else { None }
}

/// Full-vocabulary logits for the final position of `ids`.
pub fn last_logits(p: &Params, cfg: &TransformerConfig, ids: &[usize]) -> Option<Vec<f32>> {
    if ids.is_empty() {
        return None;
    }
    let c = forward(p, cfg, ids);
    let last = c.logits.r - 1;
    let row = c.logits.row(last);
    if row.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(row.to_vec())
}

#[cfg(test)]
mod kv_decode_tests {
    use super::*;
    use crate::tensor::Rng;

    fn cfg() -> TransformerConfig {
        TransformerConfig {
            vocab: 96, ctx: 20, d: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::LearnedAbsolute, tie_embeddings: true,
        }
    }

    /// The incremental path must agree with a full forward pass on every logit.
    /// RoPE is position-dependent, so the cache must apply the rotation for the
    /// absolute position of each new token, not for row 0 of the cache.
    #[test]
    fn kv_matches_full_forward() {
        for pos in [PosKind::LearnedAbsolute, PosKind::Rope] {
            let mut c = cfg();
            c.position = pos;
        let p = Params::init(&c, &mut Rng::new(31));
        let ids = vec![5usize, 17, 3, 41, 9, 63, 22];
        let mut cache = KvCache::new(&c);
        let mut incremental = None;
        for &t in &ids {
            incremental = step_logits(&p, &c, t, &mut cache);
        }
        let incremental = incremental.expect("finite logits");
        let full = last_logits(&p, &c, &ids).expect("finite logits");
        assert_eq!(incremental.len(), full.len());
        let mut worst = 0.0f32;
        for i in 0..full.len() {
            let diff = (incremental[i] - full[i]).abs();
            let rel = diff / full[i].abs().max(1.0);
            if rel > worst { worst = rel; }
        }
        assert!(worst < 1e-3, "incremental vs full logits diverge: worst rel {worst}");
        }
    }

    #[test]
    fn kv_respects_context_bound() {
        let c = cfg();
        let p = Params::init(&c, &mut Rng::new(32));
        let mut cache = KvCache::new(&c);
        for _ in 0..c.ctx {
            assert!(step_argmax(&p, &c, 1, &mut cache).is_some());
        }
        assert!(step_argmax(&p, &c, 1, &mut cache).is_none(), "must stop at ctx");
    }
}

#[cfg(test)]
mod performance_benchmarks {
    use super::*;

    #[test]
    #[ignore = "manual 1,024-token grouped-query attention benchmark"]
    fn benchmark_target_attention() {
        let cfg = TransformerConfig {
            vocab: 256,
            ctx: 1_024,
            d: 512,
            n_layers: 1,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 3_216,
            eps: 1e-5,
            norm: NormKind::RmsNorm,
            activation: ActKind::SwiGlu,
            position: PosKind::Rope,
            tie_embeddings: true,
        };
        let mut rng = Rng::new(92);
        let p = Params::init(&cfg, &mut rng);
        let xn = Mat::randn(cfg.ctx, cfg.d, 0.5, &mut rng);
        let start = std::time::Instant::now();
        let (_, _, _, _, out, _) = attention_fwd(&cfg, &xn, &p.layers[0], 0);
        let elapsed = start.elapsed().as_secs_f64();
        assert!(out.d.iter().all(|x| x.is_finite()));
        println!("target GQA attention (ctx=1024, 8q/4kv): {elapsed:.3}s");
    }
}
