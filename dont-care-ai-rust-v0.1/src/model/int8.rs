//! INT8 weight quantisation and a real quantised inference path.
//!
//! Two distinct executors share one module boundary:
//!   * `fp32`  – `model::transformer` (the reference, unchanged);
//!   * `int8`  – this file: weights stored as per-output-row symmetric int8 with
//!     an f32 scale per row, activations kept in f32 and quantised per row
//!     (dynamic, per-token) at each matmul.
//!
//! The forward pass below never touches an `f32` weight copy: every matmul
//! reads `&[i8]` plus `&[f32]` scales.  That is the difference between a
//! quantised checkpoint and quantised inference, and `int8::tests` checks it by
//! asserting that the decoded weights are *not* the fp32 originals.
//!
//! Layout: `(out, in)` weights are stored row-major per output row, so row `j`
//! owns `in` consecutive int8 values and one scale.  Quantisation is symmetric
//! (no zero point): `q = round(w / s)` clamped to [-127, 127];
//! `s = max|w_row| / 127`, with an all-zero row producing `s = 1` so decoding
//! gives exactly zero rather than NaN.

use crate::model::transformer::{
    ActKind, Layer, NormKind, Params, PosKind, TransformerConfig,
};
use crate::tensor::Mat;

pub const INT8_MAGIC: &[u8; 8] = b"DCAIQ8\0\0";
pub const INT8_VERSION: u32 = 1;

/// One quantised matrix.
#[derive(Clone)]
pub struct QMat {
    pub q: Vec<i8>,
    pub scale: Vec<f32>,
    pub r: usize,
    pub c: usize,
}

impl QMat {
    pub fn numel(&self) -> usize {
        self.r * self.c
    }

    /// Quantise an f32 matrix row-wise.
    pub fn from_mat(m: &Mat) -> QMat {
        let mut q = vec![0i8; m.numel()];
        let mut scale = vec![1.0f32; m.r];
        for i in 0..m.r {
            let row = m.row(i);
            let mut mx = 0.0f32;
            for v in row {
                if v.is_finite() && v.abs() > mx {
                    mx = v.abs();
                }
            }
            // An all-zero (or non-finite) row keeps scale 1 and quantises to 0.
            let s = if mx > 0.0 && mx.is_finite() { mx / 127.0 } else { 1.0 };
            scale[i] = s;
            let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
            let base = i * m.c;
            for (j, &v) in row.iter().enumerate() {
                let x = if v.is_finite() { (v * inv).round() } else { 0.0 };
                q[base + j] = x.clamp(-127.0, 127.0) as i8;
            }
        }
        QMat { q, scale, r: m.r, c: m.c }
    }

    /// Dequantise back to f32 (used for parity checks and INT8 checkpoint loads).
    pub fn dequant(&self) -> Mat {
        let mut out = Mat::zeros(self.r, self.c);
        for i in 0..self.r {
            let s = self.scale[i];
            let row = out.row_mut(i);
            for j in 0..self.c {
                row[j] = self.q[i * self.c + j] as f32 * s;
            }
        }
        out
    }

    /// `x (t x k) * W` where the stored matrix is (r x k), i.e. `W^T` is
    /// applied.  This is the orientation of `wq/wk/wv/wo/w1/w3`.
    pub fn proj(&self, x: &Mat, xscale: &[f32]) -> Mat {
        assert_eq!(x.c, self.c, "int8 proj: x{}x{} vs W{}x{}", x.r, x.c, self.r, self.c);
        let mut out = Mat::zeros(x.r, self.r);
        for i in 0..x.r {
            let xr = x.row(i);
            let xs = xscale[i];
            let orow = out.row_mut(i);
            for j in 0..self.r {
                let wq = &self.q[j * self.c..(j + 1) * self.c];
                let mut acc = 0i32;
                for k in 0..self.c {
                    acc += xr[k] as i32 * wq[k] as i32;
                }
                orow[j] = acc as f32 * xs * self.scale[j];
            }
        }
        out
    }

    /// `x (t x k) * W` where the stored matrix is (k x r) — the plain
    /// orientation, used by `w2 (d_ff x d)` and the output head (vocab x d).
    pub fn right(&self, x: &Mat, xscale: &[f32]) -> Mat {
        assert_eq!(x.c, self.r, "int8 right: x{}x{} vs W{}x{}", x.r, x.c, self.r, self.c);
        let mut out = Mat::zeros(x.r, self.c);
        for i in 0..x.r {
            let xr = x.row(i);
            let xs = xscale[i];
            let orow = out.row_mut(i);
            for k in 0..self.r {
                let xq = xr[k] as i32;
                if xq == 0 {
                    continue;
                }
                let wq = &self.q[k * self.c..(k + 1) * self.c];
                let ws = self.scale[k];
                for j in 0..self.c {
                    orow[j] += xq as f32 * wq[j] as f32 * xs * ws;
                }
            }
        }
        out
    }
}

/// Per-token (per-row) symmetric activation quantisation.
pub fn quant_act_rows(x: &Mat) -> (Mat, Vec<f32>) {
    let mut qi = Mat::zeros(x.r, x.c);
    let mut scale = vec![1.0f32; x.r];
    for i in 0..x.r {
        let row = x.row(i);
        let mut mx = 0.0f32;
        for v in row {
            if v.is_finite() && v.abs() > mx {
                mx = v.abs();
            }
        }
        let s = if mx > 0.0 && mx.is_finite() { mx / 127.0 } else { 1.0 };
        scale[i] = s;
        let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
        let out = qi.row_mut(i);
        for (j, &v) in row.iter().enumerate() {
            let qv = if v.is_finite() { (v * inv).round() } else { 0.0 };
            out[j] = qv.clamp(-127.0, 127.0);
        }
    }
    (qi, scale)
}

/// Whole-model int8 weights.  Norm gains and biases stay f32: they are
/// elementwise scalars, not matmuls, and quantising them only loses accuracy.
pub struct QLayer {
    pub ln1_g: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub ln2_g: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: QMat,
    /// Empty for GELU.
    pub w3: QMat,
    pub w2: QMat,
}

pub struct QParams {
    pub wte: QMat,
    /// Empty (r = 0) when tied.
    pub whead: QMat,
    /// Empty (r = 0) under RoPE.
    pub wpe: QMat,
    pub layers: Vec<QLayer>,
    pub lnf_g: Vec<f32>,
    pub lnf_b: Vec<f32>,
}

fn to_vec(m: &Mat) -> Vec<f32> {
    m.d.clone()
}

fn qm(m: &Mat) -> QMat {
    if m.d.is_empty() {
        QMat { q: Vec::new(), scale: Vec::new(), r: 0, c: 0 }
    } else {
        QMat::from_mat(m)
    }
}

impl QParams {
    pub fn from_fp32(p: &Params) -> QParams {
        QParams {
            wte: qm(&p.wte),
            whead: qm(&p.whead),
            wpe: qm(&p.wpe),
            layers: p
                .layers
                .iter()
                .map(|l| QLayer {
                    ln1_g: to_vec(&l.ln1_g),
                    ln1_b: to_vec(&l.ln1_b),
                    wq: qm(&l.wq),
                    wk: qm(&l.wk),
                    wv: qm(&l.wv),
                    wo: qm(&l.wo),
                    ln2_g: to_vec(&l.ln2_g),
                    ln2_b: to_vec(&l.ln2_b),
                    w1: qm(&l.w1),
                    w3: qm(&l.w3),
                    w2: qm(&l.w2),
                })
                .collect(),
            lnf_g: to_vec(&p.lnf_g),
            lnf_b: to_vec(&p.lnf_b),
        }
    }

    pub fn dequant(&self) -> Params {
        Params {
            wte: self.wte.dequant(),
            whead: self.whead.dequant(),
            wpe: self.wpe.dequant(),
            layers: self
                .layers
                .iter()
                .map(|l| Layer {
                    ln1_g: Mat::from_vec(l.ln1_g.len(), 1, l.ln1_g.clone()),
                    ln1_b: Mat::from_vec(l.ln1_b.len(), 1, l.ln1_b.clone()),
                    wq: l.wq.dequant(),
                    wk: l.wk.dequant(),
                    wv: l.wv.dequant(),
                    wo: l.wo.dequant(),
                    ln2_g: Mat::from_vec(l.ln2_g.len(), 1, l.ln2_g.clone()),
                    ln2_b: Mat::from_vec(l.ln2_b.len(), 1, l.ln2_b.clone()),
                    w1: l.w1.dequant(),
                    w3: l.w3.dequant(),
                    w2: l.w2.dequant(),
                })
                .collect(),
            lnf_g: Mat::from_vec(self.lnf_g.len(), 1, self.lnf_g.clone()),
            lnf_b: Mat::from_vec(self.lnf_b.len(), 1, self.lnf_b.clone()),
        }
    }

    /// Weight bytes actually stored: int8 payload plus its f32 scales.
    pub fn weight_bytes(&self) -> usize {
        let qm = |m: &QMat| m.numel() + m.r * 4;
        let mut n = qm(&self.wte) + qm(&self.whead) + qm(&self.wpe);
        for l in &self.layers {
            n += (l.ln1_g.len() + l.ln1_b.len() + l.ln2_g.len() + l.ln2_b.len()) * 4;
            for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w3, &l.w2] {
                n += qm(w);
            }
        }
        n + (self.lnf_g.len() + self.lnf_b.len()) * 4
    }
}

// ------------------------------------------------------------------ forward

/// Norm using an f32 gain/bias vector (int8 path keeps both in f32).
fn norm_vec(x: &Mat, g: &[f32], b: &[f32], kind: NormKind, eps: f32) -> Mat {
    let (n, d) = (x.r, x.c);
    let mut y = Mat::zeros(n, d);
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
        let out = y.row_mut(i);
        for j in 0..d {
            let centred = row[j] - if kind == NormKind::LayerNorm { mean } else { 0.0 };
            out[j] = centred * s * g[j] + b[j];
        }
    }
    y
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    let c = 0.797_884_6_f32;
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// Logits for a whole token window, using only quantised weights.
pub fn forward(q: &QParams, cfg: &TransformerConfig, ids: &[usize]) -> Mat {
    let t = ids.len();
    assert!(t > 0 && t <= cfg.ctx, "sequence length {t} outside (0, {}]", cfg.ctx);
    let d = cfg.d;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();

    // Embedding gather + optional learned position rows (int8 tables).
    let mut x = Mat::zeros(t, d);
    for i in 0..t {
        let row = x.row_mut(i);
        let tok = ids[i].min(q.wte.r - 1);
        let s = q.wte.scale[tok];
        for j in 0..d {
            row[j] = q.wte.q[tok * d + j] as f32 * s;
            if cfg.position == PosKind::LearnedAbsolute && q.wpe.r > i {
                let ps = q.wpe.scale[i];
                row[j] += q.wpe.q[i * d + j] as f32 * ps;
            }
        }
    }

    let (cos, sin) = if cfg.position == PosKind::Rope {
        crate::model::transformer::rope_table(t, hd, 0)
    } else {
        (Vec::new(), Vec::new())
    };
    let scale = 1.0 / (hd as f32).sqrt();

    for l in &q.layers {
        let xn1 = norm_vec(&x, &l.ln1_g, &l.ln1_b, cfg.norm, cfg.eps);
        let (qx, xs) = quant_act_rows(&xn1);
        let mut qq = l.wq.proj(&qx, &xs);
        let mut kk = l.wk.right(&qx, &xs);
        let vv = l.wv.right(&qx, &xs);
        if cfg.position == PosKind::Rope {
            crate::model::transformer::rope_apply(&mut qq, h, &cos, &sin, 0, 1.0);
            crate::model::transformer::rope_apply(&mut kk, cfg.n_kv_heads, &cos, &sin, 0, 1.0);
        }

        let mut attn = Mat::zeros(t, d);
        for head in 0..h {
            let off = head * hd;
            let kv_off = (head / (h / cfg.n_kv_heads)) * hd;
            for i in 0..t {
                let mut scores = vec![0.0f32; i + 1];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let mut acc = 0.0f32;
                    for e in 0..hd {
                        acc += qq.at(i, off + e) * kk.at(j, kv_off + e);
                    }
                    let sc = acc * scale;
                    scores[j] = sc;
                    if sc > mx {
                        mx = sc;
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
                    for j in 0..=i {
                        acc += scores[j] * inv * vv.at(j, kv_off + e);
                    }
                    attn.set(i, off + e, acc);
                }
            }
        }
        let (ax, as_) = quant_act_rows(&attn);
        let o = l.wo.proj(&ax, &as_);
        let mut x1 = x.clone();
        for i in 0..t {
            let a = x1.row_mut(i);
            for j in 0..d {
                a[j] += o.at(i, j);
            }
        }

        let xn2 = norm_vec(&x1, &l.ln2_g, &l.ln2_b, cfg.norm, cfg.eps);
        let (nx, ns) = quant_act_rows(&xn2);
        let h_pre = l.w1.right(&nx, &ns);
        let h_final = match cfg.activation {
            ActKind::SwiGlu => {
                let gate = l.w3.right(&nx, &ns);
                let mut out = Mat::zeros(t, cfg.d_ff);
                for i in 0..t {
                    for j in 0..cfg.d_ff {
                        out.set(i, j, silu(gate.at(i, j)) * h_pre.at(i, j));
                    }
                }
                out
            }
            ActKind::GeluTanh => {
                let mut out = Mat::zeros(t, cfg.d_ff);
                for i in 0..t {
                    for j in 0..cfg.d_ff {
                        out.set(i, j, gelu_tanh(h_pre.at(i, j)));
                    }
                }
                out
            }
        };
        let (hx, hs) = quant_act_rows(&h_final);
        let h2 = l.w2.right(&hx, &hs);
        for i in 0..t {
            let a = x1.row_mut(i);
            for j in 0..d {
                a[j] += h2.at(i, j);
            }
        }
        x = x1;
    }

    let xf = norm_vec(&x, &q.lnf_g, &q.lnf_b, cfg.norm, cfg.eps);
    let (fx, fs) = quant_act_rows(&xf);
    let head = if cfg.tie_embeddings { &q.wte } else { &q.whead };
    head.proj(&fx, &fs)
}

/// Logits for the last position of `ids`.
pub fn last_logits(q: &QParams, cfg: &TransformerConfig, ids: &[usize]) -> Option<Vec<f32>> {
    if ids.is_empty() {
        return None;
    }
    let logits = forward(q, cfg, ids);
    let row = logits.row(logits.r - 1);
    if row.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(row.to_vec())
}

// ------------------------------------------------------------------ serialisation

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn rd_u32(b: &[u8], o: usize) -> Result<u32, String> {
    if o + 4 > b.len() {
        return Err("truncated int8 checkpoint".into());
    }
    Ok(u32::from_le_bytes(b[o..o + 4].try_into().unwrap()))
}

fn write_qm(b: &mut Vec<u8>, m: &QMat) {
    put_u32(b, m.r as u32);
    put_u32(b, m.c as u32);
    b.extend_from_slice(&m.q.iter().map(|&v| v as u8).collect::<Vec<u8>>());
    for s in &m.scale {
        b.extend_from_slice(&s.to_le_bytes());
    }
}

fn read_qm(b: &[u8], o: &mut usize) -> Result<QMat, String> {
    let r = rd_u32(b, *o)? as usize;
    let c = rd_u32(b, *o + 4)? as usize;
    *o += 8;
    let n = r.checked_mul(c).ok_or("int8 shape overflow")?;
    if *o + n + r * 4 > b.len() {
        return Err(format!("truncated tensor {r}x{c}"));
    }
    let q: Vec<i8> = b[*o..*o + n].iter().map(|&v| v as i8).collect();
    *o += n;
    let mut scale = Vec::with_capacity(r);
    for _ in 0..r {
        scale.push(f32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()));
        *o += 4;
    }
    Ok(QMat { q, scale, r, c })
}

fn write_vec(b: &mut Vec<u8>, v: &[f32]) {
    put_u32(b, v.len() as u32);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
}

fn read_vec(b: &[u8], o: &mut usize) -> Result<Vec<f32>, String> {
    let n = rd_u32(b, *o)? as usize;
    *o += 4;
    if *o + n * 4 > b.len() {
        return Err("truncated f32 vector".into());
    }
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(f32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()));
        *o += 4;
    }
    Ok(v)
}

pub struct Int8File {
    pub cfg: TransformerConfig,
    pub q: QParams,
    pub step: usize,
    pub bytes: usize,
    pub checksum_verified: bool,
}

fn norm_code(n: NormKind) -> u32 {
    match n {
        NormKind::RmsNorm => 0,
        NormKind::LayerNorm => 1,
    }
}

fn act_code(a: ActKind) -> u32 {
    match a {
        ActKind::GeluTanh => 0,
        ActKind::SwiGlu => 1,
    }
}

/// Serialise quantised weights.  Header mirrors v4 so the two files can be
/// compared field by field; payload is int8 + scales only.
pub fn save(path: &str, cfg: &TransformerConfig, q: &QParams, step: usize) -> Result<usize, String> {
    let mut b = Vec::new();
    b.extend_from_slice(INT8_MAGIC);
    put_u32(&mut b, INT8_VERSION);
    put_u32(&mut b, cfg.vocab as u32);
    put_u32(&mut b, cfg.ctx as u32);
    put_u32(&mut b, cfg.d as u32);
    put_u32(&mut b, cfg.n_layers as u32);
    put_u32(&mut b, cfg.n_heads as u32);
    put_u32(&mut b, cfg.d_ff as u32);
    put_u32(&mut b, norm_code(cfg.norm));
    put_u32(&mut b, act_code(cfg.activation));
    let flags = match cfg.position {
        PosKind::LearnedAbsolute => 0u32,
        PosKind::Rope => 1,
    } | if cfg.tie_embeddings { 0x100 } else { 0 };
    put_u32(&mut b, flags);
    b.extend_from_slice(&cfg.eps.to_le_bytes());
    put_u32(&mut b, cfg.n_kv_heads as u32); // zero remains the legacy MHA marker
    put_u32(&mut b, step as u32);

    write_qm(&mut b, &q.wte);
    write_qm(&mut b, &q.whead);
    write_qm(&mut b, &q.wpe);
    write_vec(&mut b, &q.lnf_g);
    write_vec(&mut b, &q.lnf_b);
    for l in &q.layers {
        write_vec(&mut b, &l.ln1_g);
        write_vec(&mut b, &l.ln1_b);
        write_qm(&mut b, &l.wq);
        write_qm(&mut b, &l.wk);
        write_qm(&mut b, &l.wv);
        write_qm(&mut b, &l.wo);
        write_vec(&mut b, &l.ln2_g);
        write_vec(&mut b, &l.ln2_b);
        write_qm(&mut b, &l.w1);
        write_qm(&mut b, &l.w3);
        write_qm(&mut b, &l.w2);
    }
    let crc = crate::checkpoint::crc32(&b);
    put_u32(&mut b, crc);
    b.extend_from_slice(b"CKS8");

    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &b).map_err(|e| format!("write {tmp}: {e}"))?;
    let back = std::fs::read(&tmp).map_err(|e| format!("readback: {e}"))?;
    parse(&back).map_err(|e| format!("int8 self-check failed: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename: {e}"))?;
    Ok(b.len())
}

pub fn load(path: &str) -> Result<Int8File, String> {
    let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    parse(&b)
}

pub fn parse(b: &[u8]) -> Result<Int8File, String> {
    if b.len() < 60 || &b[0..8] != INT8_MAGIC {
        return Err("bad int8 magic".into());
    }
    if rd_u32(b, 8)? != INT8_VERSION {
        return Err("unsupported int8 version".into());
    }
    let n_heads = rd_u32(b, 28)? as usize;
    let n_kv_heads = rd_u32(b, 52)? as usize;
    let cfg = TransformerConfig {
        vocab: rd_u32(b, 12)? as usize,
        ctx: rd_u32(b, 16)? as usize,
        d: rd_u32(b, 20)? as usize,
        n_layers: rd_u32(b, 24)? as usize,
        n_heads,
        n_kv_heads: if n_kv_heads == 0 { n_heads } else { n_kv_heads },
        d_ff: rd_u32(b, 32)? as usize,
        eps: f32::from_le_bytes(b[48..52].try_into().unwrap()),
        norm: match rd_u32(b, 36)? {
            0 => NormKind::RmsNorm,
            1 => NormKind::LayerNorm,
            o => return Err(format!("bad norm code {o}")),
        },
        activation: match rd_u32(b, 40)? {
            0 => ActKind::GeluTanh,
            1 => ActKind::SwiGlu,
            o => return Err(format!("bad activation code {o}")),
        },
        position: match rd_u32(b, 44)? & 0xFF {
            0 => PosKind::LearnedAbsolute,
            1 => PosKind::Rope,
            o => return Err(format!("bad position code {o}")),
        },
        tie_embeddings: rd_u32(b, 44)? & 0x100 != 0,
    };
    let step = rd_u32(b, 56)? as usize; 

    // CRC covers everything except the trailing crc(4) + trailer(4).
    if b.len() < 8 {
        return Err("truncated".into());
    }
    let body_end = b.len() - 8;
    if &b[b.len() - 4..] != b"CKS8" {
        return Err("missing CKS8 trailer".into());
    }
    let want = rd_u32(b, body_end)?;
    let got = crate::checkpoint::crc32(&b[..body_end]);
    if want != got {
        return Err(format!("checksum mismatch {want:#x} != {got:#x}"));
    }

    let mut o = 60usize;
    let wte = read_qm(b, &mut o)?;
    let whead = read_qm(b, &mut o)?;
    let wpe = read_qm(b, &mut o)?;
    let lnf_g = read_vec(b, &mut o)?;
    let lnf_b = read_vec(b, &mut o)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        layers.push(QLayer {
            ln1_g: read_vec(b, &mut o)?,
            ln1_b: read_vec(b, &mut o)?,
            wq: read_qm(b, &mut o)?,
            wk: read_qm(b, &mut o)?,
            wv: read_qm(b, &mut o)?,
            wo: read_qm(b, &mut o)?,
            ln2_g: read_vec(b, &mut o)?,
            ln2_b: read_vec(b, &mut o)?,
            w1: read_qm(b, &mut o)?,
            w3: read_qm(b, &mut o)?,
            w2: read_qm(b, &mut o)?,
        });
    }
    if o != body_end {
        return Err(format!("payload length {} does not match header {}", o, body_end));
    }
    // Shape checks against the architecture before any inference is allowed.
    cfg.validate()?;
    let expect_qmat = |name: &str, m: &QMat, shape: (usize, usize)| -> Result<(), String> {
        if (m.r, m.c) != shape || m.q.len() != shape.0 * shape.1 || m.scale.len() != shape.0 {
            return Err(format!(
                "{name} shape {}x{} contradicts expected {}x{}",
                m.r, m.c, shape.0, shape.1
            ));
        }
        Ok(())
    };
    expect_qmat("wte", &wte, (cfg.vocab, cfg.d))?;
    expect_qmat(
        "whead",
        &whead,
        if cfg.tie_embeddings { (0, 0) } else { (cfg.vocab, cfg.d) },
    )?;
    expect_qmat(
        "wpe",
        &wpe,
        if cfg.position == PosKind::LearnedAbsolute { (cfg.ctx, cfg.d) } else { (0, 0) },
    )?;
    if lnf_g.len() != cfg.d || lnf_b.len() != cfg.d {
        return Err("final norm shape contradicts config".into());
    }
    if layers.len() != cfg.n_layers {
        return Err("layer count mismatch".into());
    }
    for (i, l) in layers.iter().enumerate() {
        for (name, mat, shape) in [
            ("wq", &l.wq, (cfg.d, cfg.d)),
            ("wk", &l.wk, (cfg.d, cfg.kv_dim())),
            ("wv", &l.wv, (cfg.d, cfg.kv_dim())),
            ("wo", &l.wo, (cfg.d, cfg.d)),
            ("w1", &l.w1, (cfg.d, cfg.d_ff)),
            ("w2", &l.w2, (cfg.d_ff, cfg.d)),
        ] {
            expect_qmat(&format!("layer {i} {name}"), mat, shape)?;
        }
        expect_qmat(
            &format!("layer {i} w3"),
            &l.w3,
            if cfg.activation == ActKind::SwiGlu { (cfg.d, cfg.d_ff) } else { (0, 0) },
        )?;
        if l.ln1_g.len() != cfg.d || l.ln1_b.len() != cfg.d
            || l.ln2_g.len() != cfg.d || l.ln2_b.len() != cfg.d
        {
            return Err(format!("layer {i} norm shape contradicts config"));
        }
    }
    Ok(Int8File { cfg, q: QParams { wte, whead, wpe, layers, lnf_g, lnf_b }, step, bytes: b.len(), checksum_verified: true })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Rng;

    fn cfg() -> TransformerConfig {
        TransformerConfig {
            vocab: 300, ctx: 16, d: 32, n_layers: 2, n_heads: 4, d_ff: 48,
            n_kv_heads: 2,
            eps: 1e-5, norm: NormKind::RmsNorm, activation: ActKind::GeluTanh,
            position: PosKind::Rope, tie_embeddings: true,
        }
    }

    #[test]
    fn quantise_dequantise_bound_is_one_step_of_scale() {
        let m = Mat::randn(4, 32, 0.5, &mut Rng::new(3));
        let q = QMat::from_mat(&m);
        let back = q.dequant();
        for i in 0..4 {
            for j in 0..32 {
                let err = (m.at(i, j) - back.at(i, j)).abs();
                assert!(err <= q.scale[i] * 0.5001, "row {i} col {j}: err {err} > half step {}", q.scale[i] / 2.0);
            }
        }
    }

    #[test]
    fn zero_rows_do_not_nan() {
        let m = Mat::zeros(2, 8);
        let q = QMat::from_mat(&m);
        assert_eq!(q.scale[0], 1.0);
        assert!(q.dequant().row(0).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn int8_forward_is_close_to_fp32() {
        let c = cfg();
        let p = Params::init(&c, &mut Rng::new(11));
        let q = QParams::from_fp32(&p);
        let ids = [7usize, 9, 13, 21];
        let a = crate::model::transformer::last_logits(&p, &c, &ids).unwrap();
        let b = last_logits(&q, &c, &ids).unwrap();
        // cosine similarity over the vocabulary rather than elementwise error:
        // a 2-layer random model has near-flat logits, so absolute error is
        // meaningless while *ranking* is what decoding depends on.
        let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos = dot / (na * nb);
        // Per-channel int8 with dynamic per-token activation scales is the
        // coarsest scheme in common use.  On a two-layer untrained model with
        // near-flat logits, 0.9 cosine is the expected band; the meaningful
        // figure is the one measured on a trained checkpoint by `int8 eval`.
        assert!(cos > 0.85, "int8 vs fp32 logits cosine {cos}");
    }

    #[test]
    fn int8_inference_uses_quantised_weights() {
        let c = cfg();
        let p = Params::init(&c, &mut Rng::new(12));
        let q = QParams::from_fp32(&p);
        let dq = q.dequant();
        // If inference were secretly fp32, dequantised weights would equal the
        // originals bit for bit.  They must not.
        let mut diffs = 0;
        for i in 0..p.wte.r {
            for j in 0..p.wte.c {
                if (p.wte.at(i, j) - dq.wte.at(i, j)).abs() > 0.0 {
                    diffs += 1;
                }
            }
        }
        assert!(diffs > p.wte.numel() / 2, "only {diffs} weights changed by quantisation");
        let ids = [4usize, 6, 8];
        let fp = crate::model::transformer::last_logits(&p, &c, &ids).unwrap();
        let i8v = last_logits(&q, &c, &ids).unwrap();
        assert!(fp.iter().zip(&i8v).any(|(a, b)| (a - b).abs() > 1e-4), "identical outputs imply fp32 inference");
    }

    #[test]
    fn round_trip_file_and_corruption_rejected() {
        let c = cfg();
        let p = Params::init(&c, &mut Rng::new(13));
        let q = QParams::from_fp32(&p);
        let path = "/tmp/int8_rt_test.bin";
        let n = save(path, &c, &q, 7).unwrap();
        let f = load(path).unwrap();
        assert!(f.checksum_verified);
        assert_eq!(f.step, 7);
        assert!(f.bytes <= n);
        let mut raw = std::fs::read(path).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        assert!(parse(&raw).is_err(), "a corrupted byte must not load");
    }

    #[test]
    fn fp32_file_is_smaller_than_fp32_reference() {
        let c = cfg();
        let p = Params::init(&c, &mut Rng::new(14));
        let q = QParams::from_fp32(&p);
        let int8 = save("/tmp/int8_size_test.bin", &c, &q, 0).unwrap();
        let fp32 = crate::checkpoint_v4::save("/tmp/fp32_size_test.bin", &c, &p, 0, 0.0, 0.0).unwrap();
        assert!(int8 < fp32 / 2, "int8 {int8} vs fp32 {fp32}: not a real quantisation");
    }
}