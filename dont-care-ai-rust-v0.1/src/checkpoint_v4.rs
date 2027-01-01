#![allow(dead_code)]
//! Checkpoint format v4 for the config-driven Transformer.
//!
//! The v3 format hardcodes 11 matrices for a single-layer model, so it cannot
//! represent a variable-depth network.  v4 stores the full architecture
//! description and a flat, self-describing sequence of named tensors:
//!
//! ```text
//! magic "DCAICKP4"(8) | version=4(u32) | cfg(9 x u32 + f32) |
//! step(u32) | train_loss(f32) | val_loss(f32) | n_tensors(u32) |
//! per tensor: name_len(u32) name r(u32) c(u32) data(r*c*f32) |
//! crc32(u32) | "CKS4"(4)
//! ```
//!
//! Every shape is validated against the architecture read from the header
//! before a single float is trusted, and the checksum covers the whole body so
//! truncation and corruption are both rejected.

use crate::model::transformer::{self, ActKind, Layer, NormKind, Params, PosKind, TransformerConfig};
use crate::tensor::Mat;
use std::io::{BufReader, BufWriter, Read, Write};

const MAGIC: &[u8; 8] = b"DCAICKP4";
const VERSION: u32 = 4;
const TRAILER: &[u8; 4] = b"CKS4";
const HEADER: usize = 68;
const OPT_MAGIC: &[u8; 8] = b"DCAIOPT1";
const OPT_VERSION: u32 = 1;
const OPT_TRAILER: &[u8; 4] = b"OPS1";

pub struct LoadedV4 {
    pub cfg: TransformerConfig,
    pub p: Params,
    pub step: usize,
    pub train_loss: f32,
    pub val_loss: f32,
    pub bytes: usize,
    pub checksum_verified: bool,
}

/// Compact manual Debug: the tensor payload is large and a panic message only
/// needs the shape and provenance, not every float.
impl std::fmt::Debug for LoadedV4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedV4")
            .field("cfg", &self.cfg)
            .field("params", &self.p.param_count())
            .field("step", &self.step)
            .field("train_loss", &self.train_loss)
            .field("val_loss", &self.val_loss)
            .field("bytes", &self.bytes)
            .field("checksum_verified", &self.checksum_verified)
            .finish_non_exhaustive()
    }
}

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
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

fn pos_code(p: PosKind) -> u32 {
    match p {
        PosKind::LearnedAbsolute => 0,
        PosKind::Rope => 1,
    }
}

fn code_norm(c: u32) -> Result<NormKind, String> {
    match c {
        0 => Ok(NormKind::RmsNorm),
        1 => Ok(NormKind::LayerNorm),
        o => Err(format!("bad norm code {o}")),
    }
}

fn code_act(c: u32) -> Result<ActKind, String> {
    match c {
        0 => Ok(ActKind::GeluTanh),
        1 => Ok(ActKind::SwiGlu),
        o => Err(format!("bad activation code {o}")),
    }
}

fn code_pos(c: u32) -> Result<PosKind, String> {
    match c {
        0 => Ok(PosKind::LearnedAbsolute),
        1 => Ok(PosKind::Rope),
        o => Err(format!("bad position code {o}")),
    }
}

/// Named tensors in a fixed, deterministic order.  Empty slots (an unused
/// GELU gate, a tied head, a RoPE position table) are skipped at write time.
fn named_tensors(p: &Params) -> Vec<(String, &Mat)> {
    let mut v: Vec<(String, &Mat)> = vec![
        ("wte".into(), &p.wte),
        ("whead".into(), &p.whead),
        ("wpe".into(), &p.wpe),
        ("lnf_g".into(), &p.lnf_g),
        ("lnf_b".into(), &p.lnf_b),
    ];
    for (i, l) in p.layers.iter().enumerate() {
        v.push((format!("l{i}.ln1_g"), &l.ln1_g));
        v.push((format!("l{i}.ln1_b"), &l.ln1_b));
        v.push((format!("l{i}.wq"), &l.wq));
        v.push((format!("l{i}.wk"), &l.wk));
        v.push((format!("l{i}.wv"), &l.wv));
        v.push((format!("l{i}.wo"), &l.wo));
        v.push((format!("l{i}.ln2_g"), &l.ln2_g));
        v.push((format!("l{i}.ln2_b"), &l.ln2_b));
        v.push((format!("l{i}.w1"), &l.w1));
        v.push((format!("l{i}.w3"), &l.w3));
        v.push((format!("l{i}.w2"), &l.w2));
    }
    v
}

pub fn save(
    path: &str,
    cfg: &TransformerConfig,
    p: &Params,
    step: usize,
    train_loss: f32,
    val_loss: f32,
) -> Result<usize, String> {
    cfg.validate()?;
    if p.param_count() != cfg.param_count() {
        return Err(format!(
            "parameter layout {} does not match config {}",
            p.param_count(),
            cfg.param_count()
        ));
    }
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    put_u32(&mut b, VERSION);
    put_u32(&mut b, cfg.vocab as u32);
    put_u32(&mut b, cfg.ctx as u32);
    put_u32(&mut b, cfg.d as u32);
    put_u32(&mut b, cfg.n_layers as u32);
    put_u32(&mut b, cfg.n_heads as u32);
    put_u32(&mut b, cfg.d_ff as u32);
    put_u32(&mut b, norm_code(cfg.norm));
    put_u32(&mut b, act_code(cfg.activation));
    let flags = pos_code(cfg.position)
        | if cfg.tie_embeddings { 0x100 } else { 0 }
        | ((cfg.n_kv_heads as u32) << 16);
    put_u32(&mut b, flags);
    b.extend_from_slice(&cfg.eps.to_le_bytes());
    put_u32(&mut b, step as u32);
    b.extend_from_slice(&train_loss.to_le_bytes());
    b.extend_from_slice(&val_loss.to_le_bytes());

    let named = named_tensors(p);
    let present: Vec<&(String, &Mat)> = named.iter().filter(|(_, m)| !m.d.is_empty()).collect();
    put_u32(&mut b, present.len() as u32);
    for (name, m) in present {
        put_u32(&mut b, name.len() as u32);
        b.extend_from_slice(name.as_bytes());
        put_u32(&mut b, m.r as u32);
        put_u32(&mut b, m.c as u32);
        for v in &m.d {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let crc = crate::checkpoint::crc32(&b);
    put_u32(&mut b, crc);
    b.extend_from_slice(TRAILER);

    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    let tmp = format!("{path}.tmp");
    {
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create {tmp}: {e}"))?;
        f.write_all(&b).map_err(|e| format!("write: {e}"))?;
        f.sync_all().map_err(|e| format!("sync: {e}"))?;
    }
    // Verify what landed on disk before promoting over the target.
    let back = std::fs::read(&tmp).map_err(|e| format!("readback: {e}"))?;
    parse(&back).map_err(|e| format!("self-check failed: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename: {e}"))?;
    Ok(b.len())
}

fn crc_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    crc
}

fn write_checked(w: &mut BufWriter<std::fs::File>, crc: &mut u32, bytes: &[u8])
    -> Result<(), String>
{
    w.write_all(bytes).map_err(|e| format!("write optimizer checkpoint: {e}"))?;
    *crc = crc_update(*crc, bytes);
    Ok(())
}

fn write_u32_checked(w: &mut BufWriter<std::fs::File>, crc: &mut u32, value: u32)
    -> Result<(), String>
{
    write_checked(w, crc, &value.to_le_bytes())
}

fn write_optimizer_mats(
    w: &mut BufWriter<std::fs::File>,
    crc: &mut u32,
    mats: &[&Mat],
) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(64 * 1024);
    for m in mats {
        write_u32_checked(w, crc, m.r as u32)?;
        write_u32_checked(w, crc, m.c as u32)?;
        for chunk in m.d.chunks(16 * 1024) {
            bytes.clear();
            for value in chunk {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            write_checked(w, crc, &bytes)?;
        }
    }
    Ok(())
}

/// Persist AdamW moments separately from model weights so large optimizer
/// states can be written without constructing a second 400 MB byte buffer.
pub fn save_optimizer(path: &str, cfg: &TransformerConfig, opt: &transformer::OptState)
    -> Result<usize, String>
{
    cfg.validate()?;
    if opt.m.param_count() != cfg.param_count() || opt.v.param_count() != cfg.param_count() {
        return Err("optimizer parameter layout does not match config".into());
    }
    if !opt.beta1.is_finite() || !opt.beta2.is_finite()
        || !opt.eps.is_finite() || !opt.wd.is_finite()
    {
        return Err("non-finite AdamW hyperparameter".into());
    }
    let mut total = 0usize;
    let mut crc = u32::MAX;
    let tmp = format!("{path}.tmp");
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    let file = std::fs::File::create(&tmp).map_err(|e| format!("create {tmp}: {e}"))?;
    let mut w = BufWriter::new(file);
    let mut header = Vec::with_capacity(84);
    header.extend_from_slice(OPT_MAGIC);
    put_u32(&mut header, OPT_VERSION);
    for value in [
        cfg.vocab as u32,
        cfg.ctx as u32,
        cfg.d as u32,
        cfg.n_layers as u32,
        cfg.n_heads as u32,
        cfg.n_kv_heads as u32,
        cfg.d_ff as u32,
        norm_code(cfg.norm),
        act_code(cfg.activation),
        pos_code(cfg.position) | if cfg.tie_embeddings { 0x100 } else { 0 },
    ] {
        put_u32(&mut header, value);
    }
    header.extend_from_slice(&cfg.eps.to_le_bytes());
    header.extend_from_slice(&(opt.step as u64).to_le_bytes());
    header.extend_from_slice(&opt.beta1.to_le_bytes());
    header.extend_from_slice(&opt.beta2.to_le_bytes());
    header.extend_from_slice(&opt.eps.to_le_bytes());
    header.extend_from_slice(&opt.wd.to_le_bytes());
    put_u32(&mut header, opt.m.mats().len() as u32);
    write_checked(&mut w, &mut crc, &header)?;
    total += header.len();
    let m = opt.m.mats();
    let v = opt.v.mats();
    write_optimizer_mats(&mut w, &mut crc, &m)?;
    write_optimizer_mats(&mut w, &mut crc, &v)?;
    total += m.iter().chain(v.iter()).map(|m| 8 + m.numel() * 4).sum::<usize>();
    let trailer = (!crc).to_le_bytes();
    w.write_all(&trailer).map_err(|e| format!("write optimizer checksum: {e}"))?;
    w.write_all(OPT_TRAILER).map_err(|e| format!("write optimizer trailer: {e}"))?;
    total += 8;
    w.flush().map_err(|e| format!("flush optimizer checkpoint: {e}"))?;
    w.get_ref().sync_all().map_err(|e| format!("sync optimizer checkpoint: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename optimizer checkpoint: {e}"))?;
    Ok(total)
}

fn read_checked<R: Read>(r: &mut R, crc: &mut u32, bytes: &mut [u8])
    -> Result<(), String>
{
    r.read_exact(bytes).map_err(|e| format!("read optimizer checkpoint: {e}"))?;
    *crc = crc_update(*crc, bytes);
    Ok(())
}

fn read_u32_checked<R: Read>(r: &mut R, crc: &mut u32) -> Result<u32, String> {
    let mut bytes = [0; 4];
    read_checked(r, crc, &mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_optimizer_mats<R: Read>(
    r: &mut R,
    crc: &mut u32,
    mats: &mut [&mut Mat],
) -> Result<(), String> {
    let mut bytes = vec![0u8; 64 * 1024];
    for m in mats {
        let shape = (read_u32_checked(r, crc)? as usize, read_u32_checked(r, crc)? as usize);
        if shape != (m.r, m.c) {
            return Err(format!(
                "optimizer matrix shape {}x{} does not match {}x{}",
                shape.0, shape.1, m.r, m.c
            ));
        }
        for chunk in m.d.chunks_mut(bytes.len() / 4) {
            let len = chunk.len() * 4;
            read_checked(r, crc, &mut bytes[..len])?;
            for (value, raw) in chunk.iter_mut().zip(bytes[..len].chunks_exact(4)) {
                *value = f32::from_le_bytes(raw.try_into().unwrap());
            }
        }
    }
    Ok(())
}

/// Restore AdamW state associated with a model checkpoint. The sidecar header
/// binds it to the exact architecture and records moments and hyperparameters.
pub fn load_optimizer(
    path: &str,
    cfg: &TransformerConfig,
    p: &Params,
) -> Result<transformer::OptState, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open optimizer state {path}: {e}"))?;
    let mut r = BufReader::new(file);
    let mut crc = u32::MAX;
    let mut magic = [0; 8];
    read_checked(&mut r, &mut crc, &mut magic)?;
    if &magic != OPT_MAGIC {
        return Err("bad optimizer checkpoint magic".into());
    }
    if read_u32_checked(&mut r, &mut crc)? != OPT_VERSION {
        return Err("unsupported optimizer checkpoint version".into());
    }
    let mut got = Vec::with_capacity(10);
    for _ in 0..10 {
        got.push(read_u32_checked(&mut r, &mut crc)?);
    }
    let flags = pos_code(cfg.position) | if cfg.tie_embeddings { 0x100 } else { 0 };
    let expected = [
        cfg.vocab as u32, cfg.ctx as u32, cfg.d as u32, cfg.n_layers as u32,
        cfg.n_heads as u32, cfg.n_kv_heads as u32, cfg.d_ff as u32,
        norm_code(cfg.norm), act_code(cfg.activation), flags,
    ];
    if got.as_slice() != expected {
        return Err("optimizer checkpoint architecture mismatch".into());
    }
    let mut raw = [0; 8];
    read_checked(&mut r, &mut crc, &mut raw[..4])?;
    if f32::from_le_bytes(raw[..4].try_into().unwrap()).to_bits() != cfg.eps.to_bits() {
        return Err("optimizer checkpoint epsilon mismatch".into());
    }
    read_checked(&mut r, &mut crc, &mut raw)?;
    let step = u64::from_le_bytes(raw) as usize;
    let mut hyper = [0.0f32; 4];
    for value in &mut hyper {
        read_checked(&mut r, &mut crc, &mut raw[..4])?;
        *value = f32::from_le_bytes(raw[..4].try_into().unwrap());
    }
    let count = read_u32_checked(&mut r, &mut crc)? as usize;
    if count != p.mats().len() {
        return Err(format!("optimizer tensor count {count} does not match model"));
    }
    let mut opt = transformer::OptState::new(p);
    read_optimizer_mats(&mut r, &mut crc, &mut opt.m.mats_mut())?;
    read_optimizer_mats(&mut r, &mut crc, &mut opt.v.mats_mut())?;
    let mut stored_crc = [0; 4];
    r.read_exact(&mut stored_crc).map_err(|e| format!("read optimizer checksum: {e}"))?;
    if u32::from_le_bytes(stored_crc) != !crc {
        return Err("optimizer checkpoint checksum mismatch".into());
    }
    let mut trailer = [0; 4];
    r.read_exact(&mut trailer).map_err(|e| format!("read optimizer trailer: {e}"))?;
    if &trailer != OPT_TRAILER {
        return Err("bad optimizer checkpoint trailer".into());
    }
    let mut extra = [0; 1];
    if r.read(&mut extra).map_err(|e| format!("read optimizer trailer: {e}"))? != 0 {
        return Err("trailing data in optimizer checkpoint".into());
    }
    if !(0.0..1.0).contains(&hyper[0]) || !(0.0..1.0).contains(&hyper[1])
        || !(hyper[2] > 0.0) || !hyper.iter().all(|x| x.is_finite())
    {
        return Err("invalid AdamW hyperparameters in optimizer checkpoint".into());
    }
    opt.step = step;
    opt.beta1 = hyper[0];
    opt.beta2 = hyper[1];
    opt.eps = hyper[2];
    opt.wd = hyper[3];
    Ok(opt)
}

pub fn load(path: &str) -> Result<LoadedV4, String> {
    let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    parse(&b)
}

fn rd_u32(b: &[u8], o: usize) -> Result<u32, String> {
    if o + 4 > b.len() {
        return Err("truncated header".into());
    }
    Ok(u32::from_le_bytes(b[o..o + 4].try_into().unwrap()))
}

pub fn parse(b: &[u8]) -> Result<LoadedV4, String> {
    if b.len() < HEADER + 8 {
        return Err(format!("only {} bytes, need at least {}", b.len(), HEADER + 8));
    }
    if &b[0..8] != MAGIC {
        return Err("bad checkpoint magic (not a v4 file)".into());
    }
    let version = rd_u32(b, 8)?;
    if version != VERSION {
        return Err(format!("incompatible version {version}; this reader expects {VERSION}"));
    }
    let flags = rd_u32(b, 44)?;
    let n_heads = rd_u32(b, 28)? as usize;
    let encoded_kv_heads = (flags >> 16) as usize;
    let cfg = TransformerConfig {
        vocab: rd_u32(b, 12)? as usize,
        ctx: rd_u32(b, 16)? as usize,
        d: rd_u32(b, 20)? as usize,
        n_layers: rd_u32(b, 24)? as usize,
        n_heads,
        n_kv_heads: if encoded_kv_heads == 0 { n_heads } else { encoded_kv_heads },
        d_ff: rd_u32(b, 32)? as usize,
        norm: code_norm(rd_u32(b, 36)?)?,
        activation: code_act(rd_u32(b, 40)?)?,
        position: code_pos(flags & 0xFF)?,
        eps: f32::from_le_bytes(b[48..52].try_into().unwrap()),
        tie_embeddings: flags & 0x100 != 0,
    };
    cfg.validate()?;
    let step = rd_u32(b, 52)? as usize;
    let train_loss = f32::from_le_bytes(b[56..60].try_into().unwrap());
    let val_loss = f32::from_le_bytes(b[60..64].try_into().unwrap());
    if !train_loss.is_finite() || !val_loss.is_finite() {
        return Err("non-finite loss in header".into());
    }

    if &b[b.len() - 4..] != TRAILER {
        return Err("bad trailer magic".into());
    }
    let stored = rd_u32(b, b.len() - 8)?;
    if crate::checkpoint::crc32(&b[..b.len() - 8]) != stored {
        return Err("checksum mismatch: checkpoint corrupted".into());
    }

    let n_tensors = rd_u32(b, 64)? as usize;
    if n_tensors > 4_096 {
        return Err(format!("implausible tensor count {n_tensors}"));
    }

    let mut o = 68usize;
    let mut got: Vec<(String, Mat)> = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len = rd_u32(b, o)? as usize;
        o += 4;
        if name_len > 64 {
            return Err(format!("name length {name_len} too long"));
        }
        if o + name_len > b.len() {
            return Err("truncated tensor name".into());
        }
        let name = String::from_utf8(b[o..o + name_len].to_vec())
            .map_err(|_| "non-utf8 tensor name".to_string())?;
        o += name_len;
        let r = rd_u32(b, o)? as usize;
        o += 4;
        let c = rd_u32(b, o)? as usize;
        o += 4;
        let numel = r.checked_mul(c).ok_or("shape overflow")?;
        if numel > 64 * 1024 * 1024 {
            return Err(format!("tensor {name} too large"));
        }
        let need = numel.checked_mul(4).ok_or("byte overflow")?;
        if o + need > b.len() {
            return Err(format!("truncated tensor {name}"));
        }
        let mut d = Vec::with_capacity(numel);
        for i in 0..numel {
            d.push(f32::from_le_bytes(b[o + i * 4..o + i * 4 + 4].try_into().unwrap()));
        }
        o += need;
        got.push((name, Mat { r, c, d }));
    }
    if o != b.len() - 8 {
        return Err(format!("trailing bytes: {} unexpected", b.len() - 8 - o));
    }

    let p = rebuild(&cfg, &got)?;
    if p.param_count() != cfg.param_count() {
        return Err(format!(
            "reconstructed {} params, config expects {}",
            p.param_count(),
            cfg.param_count()
        ));
    }
    Ok(LoadedV4 {
        cfg,
        p,
        step,
        train_loss,
        val_loss,
        bytes: b.len(),
        checksum_verified: true,
    })
}

fn take(got: &[(String, Mat)], name: &str, want: (usize, usize)) -> Result<Mat, String> {
    let (_, m) = got
        .iter()
        .find(|(n, _)| n == name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    if (m.r, m.c) != want {
        return Err(format!(
            "tensor {name} has shape {}x{}, expected {}x{}",
            m.r, m.c, want.0, want.1
        ));
    }
    Ok(m.clone())
}

fn rebuild(cfg: &TransformerConfig, got: &[(String, Mat)]) -> Result<Params, String> {
    let d = cfg.d;
    let empty = Mat::zeros(0, 0);
    let has = |n: &str| got.iter().any(|(k, _)| k == n);

    let wte = take(got, "wte", (cfg.vocab, d))?;
    let whead = if cfg.tie_embeddings {
        if has("whead") {
            return Err("tied config must not store whead".into());
        }
        empty.clone()
    } else {
        take(got, "whead", (cfg.vocab, d))?
    };
    let wpe = if cfg.position == PosKind::LearnedAbsolute {
        take(got, "wpe", (cfg.ctx, d))?
    } else {
        if has("wpe") {
            return Err("RoPE config must not store wpe".into());
        }
        empty.clone()
    };
    let lnf_g = take(got, "lnf_g", (d, 1))?;
    let lnf_b = take(got, "lnf_b", (d, 1))?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for i in 0..cfg.n_layers {
        let g = |s: &str| format!("l{i}.{s}");
        let w3 = if cfg.activation == ActKind::SwiGlu {
            take(got, &g("w3"), (d, cfg.d_ff))?
        } else {
            if has(&g("w3")) {
                return Err(format!("GELU layer {i} must not store w3"));
            }
            empty.clone()
        };
        layers.push(Layer {
            ln1_g: take(got, &g("ln1_g"), (d, 1))?,
            ln1_b: take(got, &g("ln1_b"), (d, 1))?,
            wq: take(got, &g("wq"), (d, d))?,
            wk: take(got, &g("wk"), (d, cfg.kv_dim()))?,
            wv: take(got, &g("wv"), (d, cfg.kv_dim()))?,
            wo: take(got, &g("wo"), (d, d))?,
            ln2_g: take(got, &g("ln2_g"), (d, 1))?,
            ln2_b: take(got, &g("ln2_b"), (d, 1))?,
            w1: take(got, &g("w1"), (d, cfg.d_ff))?,
            w3,
            w2: take(got, &g("w2"), (cfg.d_ff, d))?,
        });
    }
    Ok(Params { wte, whead, wpe, layers, lnf_g, lnf_b })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transformer;
    use crate::tensor::Rng;

    fn cfg(norm: NormKind, act: ActKind, pos: PosKind, tie: bool) -> TransformerConfig {
        TransformerConfig {
            vocab: 256,
            ctx: 8,
            d: 16,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 24,
            eps: 1e-5,
            norm,
            activation: act,
            position: pos,
            tie_embeddings: tie,
        }
    }

    fn roundtrip(c: TransformerConfig, tag: &str) {
        let p = Params::init(&c, &mut Rng::new(3));
        let path = format!("/tmp/dcai_v4_{tag}.bin");
        let bytes = save(&path, &c, &p, 7, 1.25, 1.75).unwrap();
        let l = load(&path).unwrap();
        assert_eq!(l.bytes, bytes);
        assert!(l.checksum_verified);
        assert_eq!(l.step, 7);
        assert_eq!(l.train_loss, 1.25);
        assert_eq!(l.cfg, c, "config must survive round-trip");
        assert_eq!(l.p.param_count(), p.param_count());
        let (a, b) = (p.mats(), l.p.mats());
        for i in 0..a.len() {
            assert_eq!(a[i].r, b[i].r, "matrix {i} rows");
            assert_eq!(a[i].c, b[i].c, "matrix {i} cols");
            for k in 0..a[i].d.len() {
                assert_eq!(a[i].d[k].to_bits(), b[i].d[k].to_bits(), "matrix {i} elem {k}");
            }
        }
    }

    #[test]
    fn roundtrip_gelu_tied_absolute() {
        roundtrip(cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true), "a");
    }

    #[test]
    fn roundtrip_swiglu_untied_rope() {
        roundtrip(cfg(NormKind::LayerNorm, ActKind::SwiGlu, PosKind::Rope, false), "b");
    }

    #[test]
    fn optimizer_state_roundtrip_resumes_identically() {
        let c = cfg(NormKind::RmsNorm, ActKind::SwiGlu, PosKind::Rope, true);
        let mut p = Params::init(&c, &mut Rng::new(27));
        let mut opt = transformer::OptState::new(&p);
        let ids = [3usize, 9, 17, 5];
        let mask = [true; 4];
        let before = p.clone();
        transformer::train_step(&mut p, &c, &mut opt, &ids, &mask, 0.01, 1.0).unwrap();
        assert!(opt.m.mats().iter().any(|m| m.d.iter().any(|v| *v != 0.0)));
        assert!(p.mats().iter().zip(before.mats()).any(|(a, b)| a.d != b.d));

        let model_path = "/tmp/dcai_v4_resume.bin";
        let opt_path = "/tmp/dcai_v4_resume.bin.adamw";
        save(model_path, &c, &p, 1, 1.0, 1.0).unwrap();
        save_optimizer(opt_path, &c, &opt).unwrap();
        let mut loaded = load(model_path).unwrap();
        let mut restored_opt = load_optimizer(opt_path, &loaded.cfg, &loaded.p).unwrap();
        assert_eq!(restored_opt.step, opt.step);
        assert_eq!(restored_opt.beta1, opt.beta1);
        for (a, b) in restored_opt.m.mats().iter().zip(opt.m.mats()) {
            assert_eq!(a.d, b.d);
        }
        for (a, b) in restored_opt.v.mats().iter().zip(opt.v.mats()) {
            assert_eq!(a.d, b.d);
        }

        transformer::train_step(&mut p, &c, &mut opt, &ids, &mask, 0.01, 1.0).unwrap();
        transformer::train_step(
            &mut loaded.p, &loaded.cfg, &mut restored_opt, &ids, &mask, 0.01, 1.0
        ).unwrap();
        for (a, b) in p.mats().iter().zip(loaded.p.mats()) {
            assert_eq!(a.d, b.d, "model update must continue identically");
        }
        for (a, b) in opt.m.mats().iter().zip(restored_opt.m.mats()) {
            assert_eq!(a.d, b.d, "Adam first moment must continue identically");
        }
        for (a, b) in opt.v.mats().iter().zip(restored_opt.v.mats()) {
            assert_eq!(a.d, b.d, "Adam second moment must continue identically");
        }
    }

    #[test]
    fn legacy_v4_checkpoint_defaults_to_full_attention_heads() {
        let mut c = cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::Rope, true);
        c.n_kv_heads = c.n_heads;
        let p = Params::init(&c, &mut Rng::new(28));
        let path = "/tmp/dcai_v4_legacy_mha.bin";
        save(path, &c, &p, 2, 1.0, 1.0).unwrap();
        let mut raw = std::fs::read(path).unwrap();
        let flags = u32::from_le_bytes(raw[44..48].try_into().unwrap()) & 0xFFFF;
        raw[44..48].copy_from_slice(&flags.to_le_bytes());
        let crc = crate::checkpoint::crc32(&raw[..raw.len() - 8]);
        let crc_at = raw.len() - 8;
        raw[crc_at..crc_at + 4].copy_from_slice(&crc.to_le_bytes());
        let loaded = parse(&raw).unwrap();
        assert_eq!(loaded.cfg.n_kv_heads, loaded.cfg.n_heads);
        assert_eq!(loaded.p.param_count(), c.param_count());
    }

    #[test]
    fn rejects_corruption() {
        let c = cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let p = Params::init(&c, &mut Rng::new(4));
        let path = "/tmp/dcai_v4_corrupt.bin";
        save(path, &c, &p, 1, 1.0, 1.0).unwrap();
        let mut raw = std::fs::read(path).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0x01;
        let e = parse(&raw).unwrap_err();
        assert!(e.contains("checksum"), "got: {e}");
    }

    #[test]
    fn rejects_truncation_and_trailing_bytes() {
        let c = cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let p = Params::init(&c, &mut Rng::new(5));
        let path = "/tmp/dcai_v4_trunc.bin";
        save(path, &c, &p, 1, 1.0, 1.0).unwrap();
        let raw = std::fs::read(path).unwrap();
        assert!(parse(&raw[..raw.len() - 10]).is_err());
        let mut extra = raw.clone();
        extra.push(0);
        assert!(parse(&extra).is_err(), "trailing byte must be rejected");
    }

    #[test]
    fn rejects_wrong_version_and_magic() {
        let c = cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let p = Params::init(&c, &mut Rng::new(6));
        let path = "/tmp/dcai_v4_ver.bin";
        save(path, &c, &p, 1, 1.0, 1.0).unwrap();
        let mut raw = std::fs::read(path).unwrap();
        raw[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse(&raw).unwrap_err().contains("incompatible version"));
        let mut raw2 = std::fs::read(path).unwrap();
        raw2[0] = b'X';
        assert!(parse(&raw2).unwrap_err().contains("magic"));
    }

    #[test]
    fn save_refuses_mismatched_layout() {
        let c = cfg(NormKind::RmsNorm, ActKind::GeluTanh, PosKind::LearnedAbsolute, true);
        let mut p = Params::init(&c, &mut Rng::new(7));
        p.layers.pop();
        let e = save("/tmp/dcai_v4_bad.bin", &c, &p, 1, 1.0, 1.0).unwrap_err();
        assert!(e.contains("does not match config"), "got: {e}");
    }
}