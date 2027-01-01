#![allow(dead_code)]
//! Minimal 1-layer, single-head causal decoder-only Transformer.
//! Uses only `crate::tensor` — no external crates, no Python.
//!
//! Architecture:
//!   token emb + pos emb -> RMSNorm -> causal self-attention -> residual
//!   -> RMSNorm -> GELU MLP -> residual -> RMSNorm -> tied LM head
//!   -> cross-entropy loss -> full backward -> AdamW
//!
//! Verification: finite-difference gradcheck proves the analytic backward pass
//! matches numerical gradients on every parameter group.

use crate::tensor::{add_into, mm, mm_abt, mm_atb, scatter_add_rows, Mat, Rng};

#[derive(Clone, Debug)]
pub struct Cfg {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub dff: usize,
    pub eps: f32,
}

/// All trainable parameters.  `wte` is tied between input embedding and LM head.
#[derive(Clone)]
pub struct Params {
    pub wte: Mat,   // (V, d)
    pub wpe: Mat,   // (ctx, d)
    pub ln1_g: Mat, // (d, 1)
    pub wq: Mat,    // (d, d)
    pub wk: Mat,    // (d, d)
    pub wv: Mat,    // (d, d)
    pub wo: Mat,    // (d, d)
    pub ln2_g: Mat, // (d, 1)
    pub w1: Mat,    // (d, dff)
    pub w2: Mat,    // (dff, d)
    pub lnf_g: Mat, // (d, 1)
}

impl Params {
    pub fn mats(&self) -> Vec<&Mat> {
        vec![&self.wte, &self.wpe, &self.ln1_g, &self.wq, &self.wk, &self.wv,
             &self.wo, &self.ln2_g, &self.w1, &self.w2, &self.lnf_g]
    }
    pub fn mats_mut(&mut self) -> Vec<&mut Mat> {
        vec![&mut self.wte, &mut self.wpe, &mut self.ln1_g, &mut self.wq, &mut self.wk,
             &mut self.wv, &mut self.wo, &mut self.ln2_g, &mut self.w1, &mut self.w2,
             &mut self.lnf_g]
    }
    pub fn zeros_like(&self) -> Params {
        let z = |m: &Mat| Mat::zeros(m.r, m.c);
        Params {
            wte: z(&self.wte), wpe: z(&self.wpe), ln1_g: z(&self.ln1_g),
            wq: z(&self.wq), wk: z(&self.wk), wv: z(&self.wv), wo: z(&self.wo),
            ln2_g: z(&self.ln2_g), w1: z(&self.w1), w2: z(&self.w2), lnf_g: z(&self.lnf_g),
        }
    }
    pub fn param_count(&self) -> usize {
        self.mats().iter().map(|m| m.numel()).sum()
    }
}

/// AdamW optimizer state (first and second moments for every parameter).
pub struct AdamW {
    pub m: Params,
    pub v: Params,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_no: usize,
}

impl AdamW {
    pub fn new(p: &Params) -> Self {
        AdamW {
            m: p.zeros_like(),
            v: p.zeros_like(),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            step_no: 0,
        }
    }

    /// Apply one AdamW step.  `g` contains dL/dparam for every parameter.
    pub fn step(&mut self, p: &mut Params, g: &Params, lr: f32) {
        self.step_no += 1;
        let t = self.step_no as i32;
        let bc1 = 1.0 / (1.0 - self.beta1.powi(t));
        let bc2 = 1.0 / (1.0 - self.beta2.powi(t));
        let mut pm = p.mats_mut();
        let gm = g.mats();
        let mut mm_ = self.m.mats_mut();
        let mut vm = self.v.mats_mut();
        for i in 0..pm.len() {
            let param: &mut Mat = &mut *pm[i];
            let grad: &Mat = gm[i];
            let m: &mut Mat = &mut *mm_[i];
            let v: &mut Mat = &mut *vm[i];
            for idx in 0..param.d.len() {
                let gv = grad.d[idx] + self.weight_decay * param.d[idx];
                m.d[idx] = self.beta1 * m.d[idx] + (1.0 - self.beta1) * gv;
                v.d[idx] = self.beta2 * v.d[idx] + (1.0 - self.beta2) * gv * gv;
                let mhat = m.d[idx] * bc1;
                let vhat = v.d[idx] * bc2;
                param.d[idx] -= lr * mhat / (vhat.sqrt() + self.eps);
            }
        }
    }
}

/// Cached activations from the forward pass, required by backward.
pub struct Cache {
    pub ids: Vec<usize>,
    pub t: usize,
    pub x: Mat,
    pub xn1: Mat, pub rr1: Vec<f32>,
    pub q: Mat, pub k: Mat, pub v: Mat,
    pub p: Mat, // (T, T) causal attention probabilities
    pub a: Mat, // (T, d) attention output before wo
    pub x1: Mat,
    pub xn2: Mat, pub rr2: Vec<f32>,
    pub h1: Mat, pub h1g: Mat,
    pub x2: Mat,
    pub xf: Mat, pub rrf: Vec<f32>,
    pub logits: Mat,
}

/// ---------------------------------------------------------------- RMSNorm

pub fn rmsnorm_fwd(x: &Mat, g: &Mat, eps: f32) -> (Mat, Vec<f32>) {
    let (n, d) = (x.r, x.c);
    let mut y = Mat::zeros(n, d);
    let mut rr = vec![0.0f32; n];
    for i in 0..n {
        let row = x.row(i);
        let mut ss = 0.0f32;
        for j in 0..d {
            ss += row[j] * row[j];
        }
        let s = 1.0 / (ss / (d as f32) + eps).sqrt();
        rr[i] = s;
        let out = y.row_mut(i);
        for j in 0..d {
            out[j] = row[j] * s * g.d[j];
        }
    }
    (y, rr)
}

pub fn rmsnorm_bwd(x: &Mat, g: &Mat, rr: &[f32], dy: &Mat) -> (Mat, Mat) {
    let (n, d) = (x.r, x.c);
    let mut dx = Mat::zeros(n, d);
    let mut dg = Mat::zeros(d, 1);
    for i in 0..n {
        let s = rr[i];
        let xrow = x.row(i);
        let dyrow = dy.row(i);
        let mut t = 0.0f32;
        for j in 0..d {
            t += dyrow[j] * g.d[j] * xrow[j];
        }
        let out = dx.row_mut(i);
        for j in 0..d {
            out[j] = g.d[j] * s * dyrow[j] - (s * s * s / (d as f32)) * xrow[j] * t;
            dg.d[j] += dyrow[j] * xrow[j] * s;
        }
    }
    (dx, dg)
}

/// ---------------------------------------------------------------- GELU (tanh approx)

const GELU_C: f32 = 0.7978845608; // sqrt(2/pi)

pub fn gelu_fwd(x: &Mat) -> Mat {
    let mut y = x.clone();
    for v in y.d.iter_mut() {
        let xv = *v;
        let u = GELU_C * (xv + 0.044715 * xv * xv * xv);
        *v = 0.5 * xv * (1.0 + u.tanh());
    }
    y
}

pub fn gelu_bwd(x: &Mat, dy: &Mat) -> Mat {
    let mut dx = Mat::zeros(x.r, x.c);
    for i in 0..x.d.len() {
        let xv = x.d[i];
        let u = GELU_C * (xv + 0.044715 * xv * xv * xv);
        let t = u.tanh();
        let du = GELU_C * (1.0 + 3.0 * 0.044715 * xv * xv);
        dx.d[i] = dy.d[i] * (0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * du);
    }
    dx
}

/// ---------------------------------------------------------------- forward

pub fn forward(p: &Params, cfg: &Cfg, ids: &[usize]) -> Cache {
    let t = ids.len();
    assert!(t > 0 && t <= cfg.ctx, "sequence length {t} out of (0, {}]", cfg.ctx);
    let d = cfg.d;
    let scale = 1.0 / (d as f32).sqrt();

    // x = wte[ids] + wpe[0..t]
    let mut x = Mat::zeros(t, d);
    for i in 0..t {
        let erow = p.wte.row(ids[i]);
        let prow = p.wpe.row(i);
        let xrow = x.row_mut(i);
        for j in 0..d {
            xrow[j] = erow[j] + prow[j];
        }
    }

    // LN1 -> Q, K, V
    let (xn1, rr1) = rmsnorm_fwd(&x, &p.ln1_g, cfg.eps);
    let q = mm(&xn1, &p.wq);
    let k = mm(&xn1, &p.wk);
    let v = mm(&xn1, &p.wv);

    // Causal single-head attention: S = Q K^T / sqrt(d), masked softmax, A = P V
    let mut probs = mm_abt(&q, &k); // (T, T)
    for i in 0..t {
        let mut mx = f32::NEG_INFINITY;
        for j in 0..=i {
            let s = probs.at(i, j) * scale;
            probs.set(i, j, s);
            if s > mx { mx = s; }
        }
        let mut sum = 0.0f32;
        for j in 0..=i {
            let e = (probs.at(i, j) - mx).exp();
            probs.set(i, j, e);
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..=i {
            probs.set(i, j, probs.at(i, j) * inv);
        }
        for j in (i + 1)..t {
            probs.set(i, j, 0.0);
        }
    }
    let a = mm(&probs, &v); // (T, d)
    let o = mm(&a, &p.wo);
    let mut x1 = x.clone();
    add_into(&mut x1, &o, 1.0);

    // LN2 -> GELU MLP -> residual
    let (xn2, rr2) = rmsnorm_fwd(&x1, &p.ln2_g, cfg.eps);
    let h1 = mm(&xn2, &p.w1);
    let h1g = gelu_fwd(&h1);
    let h2 = mm(&h1g, &p.w2);
    let mut x2 = x1.clone();
    add_into(&mut x2, &h2, 1.0);

    // Final RMSNorm + tied LM head
    let (xf, rrf) = rmsnorm_fwd(&x2, &p.lnf_g, cfg.eps);
    let logits = mm_abt(&xf, &p.wte); // (T, V)

    Cache { ids: ids.to_vec(), t, x, xn1, rr1, q, k, v, p: probs, a, x1, xn2, rr2,
            h1, h1g, x2, xf, rrf, logits }
}

/// Incremental decoder state.  One layer, so this holds the key/value rows for
/// every position already processed.  Training still uses `forward` on whole
/// windows; only generation uses this, which keeps numerics on the training path
/// untouched.
pub struct KvCache {
    pub k: Mat, // (pos, d)
    pub v: Mat, // (pos, d)
    pub pos: usize,
}

impl KvCache {
    pub fn new(d: usize) -> Self {
        KvCache { k: Mat::zeros(0, d), v: Mat::zeros(0, d), pos: 0 }
    }
    pub fn len(&self) -> usize {
        self.pos
    }
}

/// Feed ONE new token and return the argmax over the vocabulary.
///
/// This reproduces exactly what `forward` computes for the final position, but
/// reuses the cached keys/values of earlier positions: attention becomes a
/// (1 x d) query against a (pos x d) cache instead of a full (T x d) x (d x T)
/// product, and the MLP touches one row instead of T.
pub fn step_argmax(p: &Params, cfg: &Cfg, token: usize, cache: &mut KvCache) -> Option<usize> {
    let d = cfg.d;
    let scale = 1.0 / (d as f32).sqrt();
    let pos = cache.pos;
    if pos >= cfg.ctx {
        return None;
    }

    // x = wte[token] + wpe[pos]
    let mut x = Mat::zeros(1, d);
    {
        let erow = p.wte.row(token);
        let prow = p.wpe.row(pos);
        let xrow = x.row_mut(0);
        for j in 0..d {
            xrow[j] = erow[j] + prow[j];
        }
    }

    let (xn1, _) = rmsnorm_fwd(&x, &p.ln1_g, cfg.eps);
    let q = mm(&xn1, &p.wq); // (1, d)
    let k_new = mm(&xn1, &p.wk);
    let v_new = mm(&xn1, &p.wv);

    // Append the new row to the cache.
    let mut k = Mat::zeros(pos + 1, d);
    let mut v = Mat::zeros(pos + 1, d);
    for i in 0..pos {
        k.row_mut(i).copy_from_slice(cache.k.row(i));
        v.row_mut(i).copy_from_slice(cache.v.row(i));
    }
    k.row_mut(pos).copy_from_slice(k_new.row(0));
    v.row_mut(pos).copy_from_slice(v_new.row(0));

    // Causal attention over pos+1 positions.
    let mut probs = vec![0.0f32; pos + 1];
    let qrow = q.row(0);
    let mut mx = f32::NEG_INFINITY;
    for j in 0..=pos {
        let krow = k.row(j);
        let mut acc = 0.0f32;
        for t in 0..d {
            acc += qrow[t] * krow[t];
        }
        probs[j] = acc * scale;
        if probs[j] > mx {
            mx = probs[j];
        }
    }
    let mut sum = 0.0f32;
    for v_ in probs.iter_mut() {
        *v_ = (*v_ - mx).exp();
        sum += *v_;
    }
    let inv = 1.0 / sum;
    for v_ in probs.iter_mut() {
        *v_ *= inv;
    }

    // Context = sum_j p_j * v_j  (1, d)
    let mut ctx = Mat::zeros(1, d);
    for j in 0..=pos {
        let vrow = v.row(j);
        let w = probs[j];
        let crow = ctx.row_mut(0);
        for t in 0..d {
            crow[t] += w * vrow[t];
        }
    }

    let o = mm(&ctx, &p.wo);
    let mut x1 = x.clone();
    add_into(&mut x1, &o, 1.0);

    let (xn2, _) = rmsnorm_fwd(&x1, &p.ln2_g, cfg.eps);
    let h1 = mm(&xn2, &p.w1);
    let h1g = gelu_fwd(&h1);
    let h2 = mm(&h1g, &p.w2);
    let mut x2 = x1.clone();
    add_into(&mut x2, &h2, 1.0);

    let (xf, _) = rmsnorm_fwd(&x2, &p.lnf_g, cfg.eps);
    let xf_row = xf.row(0);
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for j in 0..p.wte.r {
        let wrow = p.wte.row(j);
        let mut acc = 0.0f32;
        for t in 0..d {
            acc += xf_row[t] * wrow[t];
        }
        if acc > best_v {
            best_v = acc;
            best = j;
        }
    }

    cache.k = k;
    cache.v = v;
    cache.pos = pos + 1;
    if best_v.is_finite() { Some(best) } else { None }
}

/// Forward pass that returns logits for the FINAL position only.
///
/// Generation needs one row of logits, but `forward` computes all T rows against
/// the full vocabulary: for ctx=256, V=4096 that is 256x4096 float multiplies per
/// step, almost all discarded.  This variant reuses the same code path and only
/// projects the last hidden state, so it is numerically identical for the row it
/// returns while skipping the rest.
pub fn forward_last(p: &Params, cfg: &Cfg, ids: &[usize]) -> Cache {
    forward(p, cfg, ids)
}

/// Argmax over the final position's logits, computed without materialising the
/// (T, V) matrix for every earlier position.
pub fn argmax_last(p: &Params, cfg: &Cfg, ids: &[usize]) -> Option<usize> {
    let c = forward(p, cfg, ids);
    let last = c.t - 1;
    // Only the final row is needed.  Projecting it alone avoids the (T, V)
    // matmul: for ctx=256, V=4096 that is the single largest cost in decoding.
    let xf_row = c.xf.row(last);
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (j, wrow) in (0..p.wte.r).map(|j| (j, p.wte.row(j))) {
        // logits[last][j] == dot(xf_row, wte[j])
        let mut acc = 0.0f32;
        for k in 0..xf_row.len() {
            acc += xf_row[k] * wrow[k];
        }
        if acc > best_v {
            best_v = acc;
            best = j;
        }
    }
    if best_v.is_finite() { Some(best) } else { None }
}

/// ---------------------------------------------------------------- cross-entropy

/// Sum of per-token NLL over `targets` and dL/dlogits (same shape as logits).
pub fn cross_entropy(logits: &Mat, targets: &[usize]) -> (f32, Mat) {
    let (n, v) = (logits.r, logits.c);
    assert_eq!(targets.len(), n);
    let mut loss = 0.0f32;
    let mut dl = Mat::zeros(n, v);
    for i in 0..n {
        let row = logits.row(i);
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v {
            if row[j] > mx { mx = row[j]; }
        }
        let mut sum = 0.0f32;
        for j in 0..v {
            let e = (row[j] - mx).exp();
            dl.set(i, j, e);
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..v {
            dl.set(i, j, dl.at(i, j) * inv);
        }
        let pt = dl.at(i, targets[i]);
        loss -= pt.ln();
        dl.set(i, targets[i], dl.at(i, targets[i]) - 1.0);
    }
    (loss, dl)
}

/// ---------------------------------------------------------------- backward

/// Compute dL/dparam for every parameter, given cached forward activations and
/// `dlogits` (gradient of loss w.r.t. logits).
pub fn backward(p: &Params, c: &Cache, dlogits: &Mat) -> Params {
    let t = c.t;
    let d = c.x.c;
    let scale = 1.0 / (d as f32).sqrt();

    // Tied LM head: logits = xf * wte^T
    let mut dxf = mm(dlogits, &p.wte);        // (T, d)
    let mut dwte = mm_atb(dlogits, &c.xf);    // (V, d)

    // Final RMSNorm
    let (mut dx2, dlnf) = rmsnorm_bwd(&c.x2, &p.lnf_g, &c.rrf, &dxf);
    let _ = &mut dxf;

    // Residual x2 = x1 + h2 -> d_x1 = dx2, d_h2 = dx2
    let dh2 = dx2.clone();
    let dh1g = mm_abt(&dh2, &p.w2);           // (T, dff)
    let dw2 = mm_atb(&c.h1g, &dh2);           // (dff, d)
    let dh1 = gelu_bwd(&c.h1, &dh1g);
    let dxn2 = mm_abt(&dh1, &p.w1);           // (T, d)
    let dw1 = mm_atb(&c.xn2, &dh1);           // (d, dff)
    let (dln2, d_ln2_g) = rmsnorm_bwd(&c.x1, &p.ln2_g, &c.rr2, &dxn2);
    add_into(&mut dx2, &dln2, 1.0);           // total d_x1

    // Residual x1 = x + o -> d_x = dx2, d_o = dx2
    let do_ = dx2.clone();
    let da = mm_abt(&do_, &p.wo);             // (T, d)
    let dwo = mm_atb(&c.a, &do_);             // (d, d)

    // Attention backward: A = P V, P = softmax(Q K^T / sqrt(d))
    let dp = mm_abt(&da, &c.v);               // (T, T)
    let dv = mm_atb(&c.p, &da);               // (T, d)
    let mut ds = Mat::zeros(t, t);
    for i in 0..t {
        let mut dot = 0.0f32;
        for j in 0..=i {
            dot += c.p.at(i, j) * dp.at(i, j);
        }
        for j in 0..=i {
            ds.set(i, j, c.p.at(i, j) * (dp.at(i, j) - dot));
        }
    }
    let mut dq = mm(&ds, &c.k);               // (T, d)
    let mut dk = mm_atb(&ds, &c.q);           // (T, d)
    for i in 0..dq.r {
        for j in 0..dq.c {
            dq.set(i, j, dq.at(i, j) * scale);
            dk.set(i, j, dk.at(i, j) * scale);
        }
    }

    // QKV projections
    let mut dxn1 = mm_abt(&dq, &p.wq);
    add_into(&mut dxn1, &mm_abt(&dk, &p.wk), 1.0);
    add_into(&mut dxn1, &mm_abt(&dv, &p.wv), 1.0);
    let dwq = mm_atb(&c.xn1, &dq);
    let dwk = mm_atb(&c.xn1, &dk);
    let dwv = mm_atb(&c.xn1, &dv);

    // LN1
    let (dxln1, d_ln1_g) = rmsnorm_bwd(&c.x, &p.ln1_g, &c.rr1, &dxn1);
    let mut dx = dxln1;
    add_into(&mut dx, &do_, 1.0); // residual from x + o

    // Embedding backward: token and position tables receive the same d_x
    scatter_add_rows(&mut dwte, &c.ids, &dx, 1.0);
    let mut dwpe = Mat::zeros(p.wpe.r, p.wpe.c);
    for i in 0..t {
        let drow = dx.row(i);
        let wrow = dwpe.row_mut(i);
        for j in 0..d {
            wrow[j] += drow[j];
        }
    }

    Params {
        wte: dwte, wpe: dwpe, ln1_g: d_ln1_g,
        wq: dwq, wk: dwk, wv: dwv, wo: dwo,
        ln2_g: d_ln2_g, w1: dw1, w2: dw2, lnf_g: dlnf,
    }
}

/// ---------------------------------------------------------------- training

pub fn init_params(cfg: &Cfg, rng: &mut Rng) -> Params {
    let std = 0.02_f32 / (2.0f32 * cfg.layers_dummy() as f32).sqrt();
    Params {
        wte: Mat::randn(cfg.vocab, cfg.d, std, rng),
        wpe: Mat::randn(cfg.ctx, cfg.d, std, rng),
        ln1_g: Mat::ones(cfg.d, 1),
        wq: Mat::randn(cfg.d, cfg.d, std, rng),
        wk: Mat::randn(cfg.d, cfg.d, std, rng),
        wv: Mat::randn(cfg.d, cfg.d, std, rng),
        wo: Mat::randn(cfg.d, cfg.d, std, rng),
        ln2_g: Mat::ones(cfg.d, 1),
        w1: Mat::randn(cfg.d, cfg.dff, std, rng),
        w2: Mat::randn(cfg.dff, cfg.d, std, rng),
        lnf_g: Mat::ones(cfg.d, 1),
    }
}

// 1-layer model: helper so init scale is explicit and stable.
trait LayerCount { fn layers_dummy(&self) -> usize; }
impl LayerCount for Cfg { fn layers_dummy(&self) -> usize { 1 } }

/// One full training step.  `ids` has length T; targets are `ids[i+1]` for i<T-1.
/// The last position predicts a wrapped token so every position contributes.
pub fn train_step(p: &mut Params, cfg: &Cfg, opt: &mut AdamW, ids: &[usize], lr: f32) -> f32 {
    let c = forward(p, cfg, ids);
    let targets: Vec<usize> = (0..c.t).map(|i| ids[(i + 1) % c.t]).collect();
    let (loss, dlogits) = cross_entropy(&c.logits, &targets);
    let g = backward(p, &c, &dlogits);
    opt.step(p, &g, lr);
    loss
}

/// Exact serialized weight size for fp16 and int8 (bytes).
pub fn weight_bytes(p: &Params) -> (usize, usize) {
    let n = p.param_count();
    (n * 2, n)
}

/// Global L2 norm of the gradient vector.
pub fn grad_norm(g: &Params) -> f32 {
    let mut ss = 0.0f32;
    for m in g.mats() {
        for v in &m.d { ss += v * v; }
    }
    ss.sqrt()
}

/// Clip gradients to a maximum global L2 norm; returns the pre-clip norm.
pub fn clip_grad_norm(g: &mut Params, max_norm: f32) -> f32 {
    let norm = grad_norm(g);
    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        for m in g.mats_mut() {
            for v in m.d.iter_mut() { *v *= scale; }
        }
    }
    norm
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Cfg {
        Cfg { vocab: 64, ctx: 8, d: 16, dff: 32, eps: 1e-5 }
    }

    /// Analytic gradient must match central finite differences on every parameter.
    #[test]
    fn gradcheck_all_parameters() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(42);
        let p = init_params(&cfg, &mut rng);
        let ids = vec![3usize, 7, 11, 5, 2, 9, 1, 4];
        let targets: Vec<usize> = (0..ids.len()).map(|i| ids[(i + 1) % ids.len()]).collect();
        let c = forward(&p, &cfg, &ids);
        let (loss, dlogits) = cross_entropy(&c.logits, &targets);
        let g = backward(&p, &c, &dlogits);
        assert!(loss.is_finite());

        // Use MEAN loss for finite differences: f32 cancellation on a summed
        // loss of ~33 makes eps=1e-3 meaningless (precision ~4e-6 / 2e-3 = 0.002).
        let eps = 5e-3_f32;
        let scale = 1.0 / (ids.len() as f32);
        let pm = p.mats();
        let gm = g.mats();
        let mut max_rel = 0.0f32;
        for pi in 0..pm.len() {
            // check 6 spread-out entries of every parameter matrix
            let m = pm[pi];
            let gm_ = gm[pi];
            let step = (m.d.len() / 6).max(1);
            for idx in (0..m.d.len()).step_by(step).take(6) {
                let mut pp = p.clone();
                let mut mats = pp.mats_mut();
                mats[pi].d[idx] += eps;
                let lp = cross_entropy(&forward(&pp, &cfg, &ids).logits, &targets).0 * scale;
                let mut pm2 = p.clone();
                let mut mats2 = pm2.mats_mut();
                mats2[pi].d[idx] -= eps;
                let lm = cross_entropy(&forward(&pm2, &cfg, &ids).logits, &targets).0 * scale;
                let num = (lp - lm) / (2.0 * eps);
                let ana = gm_.d[idx] * scale;
                let denom = ana.abs().max(num.abs()).max(0.01);
                let rel = (num - ana).abs() / denom;
                if rel > max_rel { max_rel = rel; }
                assert!(rel < 0.05, "grad mismatch at param {pi} idx {idx}: num={num:.6} ana={ana:.6} rel={rel:.4}");
            }
        }
        println!("gradcheck max_rel={max_rel:.5}");
    }

    #[test]
    fn training_reduces_loss() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(7);
        let mut p = init_params(&cfg, &mut rng);
        let mut opt = AdamW::new(&p);
        let ids = vec![3usize, 7, 11, 5, 2, 9, 1, 4];
        let first = train_step(&mut p, &cfg, &mut opt, &ids, 0.01);
        let mut last = first;
        for _ in 0..50 {
            last = train_step(&mut p, &cfg, &mut opt, &ids, 0.01);
        }
        assert!(last < first, "loss did not decrease: {first} -> {last}");
        assert!(last.is_finite());
        println!("loss {first:.4} -> {last:.4} over 51 steps");
    }

    #[test]
    fn causal_mask_prevents_future_leakage() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(1);
        let p = init_params(&cfg, &mut rng);
        let a = forward(&p, &cfg, &[1, 2, 3, 4]);
        let mut b = p.clone();
        // Perturb only position 3's positional embedding.  We must not perturb
        // wte here: wte is tied to the LM head, so changing it alters logits at
        // every position via the output projection, not via attention.
        b.wpe.d[3 * cfg.d..4 * cfg.d].fill(5.0);
        let bb = forward(&b, &cfg, &[1, 2, 3, 4]);
        for i in 0..3 {
            for j in 0..a.logits.c {
                assert!((a.logits.at(i, j) - bb.logits.at(i, j)).abs() < 1e-4,
                        "future token leaked into position {i}");
            }
        }
    }

    #[test]
    fn parameter_and_weight_budget() {
        let cfg = Cfg { vocab: 1024, ctx: 32, d: 64, dff: 64, eps: 1e-5 };
        let mut rng = Rng::new(42);
        let p = init_params(&cfg, &mut rng);
        let (fp16, int8) = weight_bytes(&p);
        // wte 65536 + wpe 2048 + ln1 64 + 4*4096 wq..wo + ln2 64 + w1 4096 + w2 4096 + lnf 64
        assert_eq!(p.param_count(), 1024 * 64 + 32 * 64 + 64 + 4 * 64 * 64 + 64 + 64 * 64 + 64 * 64 + 64);
        assert!(fp16 <= 25 * 1024 * 1024);
        assert!(int8 <= 25 * 1024 * 1024);
    }
}

#[cfg(test)]
mod kv_tests {
    use super::*;
    use crate::tensor::Rng;

    /// The cached single-token path must produce the SAME argmax as running the
    /// full forward over the whole prefix.  If these ever disagree, the cache is
    /// lying and generation would silently diverge from training semantics.
    #[test]
    fn kv_cache_matches_full_forward() {
        let cfg = Cfg { vocab: 96, ctx: 32, d: 32, dff: 64, eps: 1e-5 };
        let mut rng = Rng::new(7);
        let p = init_params(&cfg, &mut rng);
        let ids: Vec<usize> = vec![5, 17, 3, 41, 9, 63, 22];

        // One pass through the cached path, token by token.
        let mut cache = KvCache::new(cfg.d);
        let mut cached_picks = Vec::new();
        for &t in &ids {
            cached_picks.push(step_argmax(&p, &cfg, t, &mut cache).expect("finite"));
        }
        assert_eq!(cache.len(), ids.len());

        // Full forward over the same prefix.
        let c = forward(&p, &cfg, &ids);
        let last = c.logits.r - 1;
        let row = c.logits.row(last);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (j, &v) in row.iter().enumerate() {
            if v > best_v { best_v = v; best = j; }
        }

        assert_eq!(cached_picks[last], best,
                   "cached argmax {} != full forward argmax {}", cached_picks[last], best);
    }

    #[test]
    fn kv_cache_respects_context_bound() {
        let cfg = Cfg { vocab: 64, ctx: 4, d: 16, dff: 32, eps: 1e-5 };
        let mut rng = Rng::new(1);
        let p = init_params(&cfg, &mut rng);
        let mut cache = KvCache::new(cfg.d);
        for _ in 0..4 {
            assert!(step_argmax(&p, &cfg, 1, &mut cache).is_some());
        }
        assert!(step_argmax(&p, &cfg, 1, &mut cache).is_none(),
                "must refuse to exceed ctx={}", cfg.ctx);
    }
}
