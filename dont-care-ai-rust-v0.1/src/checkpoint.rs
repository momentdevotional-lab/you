#![allow(dead_code)]
//! Hardened versioned binary checkpoint save/restore.
//!
//! v2 format (read-only, preserved for compatibility):
//!   magic(8) | version=2(u32) | cfg(4xu32 + f32) | step(u32) |
//!   train_loss(f32) | val_loss(f32) | params(11 mats) | m(11 mats) | v(11 mats)
//!
//! v3 format (written; versioned migration adds checksum-based corruption detection):
//!   <identical v2 body> | crc32(u32) | trailer_magic "CKS1"(4)
//!
//! Each mat is r(u32) | c(u32) | r*c little-endian f32.
//! All shapes are derived strictly from validated cfg dimensions; no length is
//! ever taken from untrusted file data without exact-shape and overflow checks.
//!
//! Quantization helpers in this module report ESTIMATES unless an actual
//! quantized file has been written and measured.

use crate::model::nn::{AdamW, Cfg, Params};
use crate::tensor::Mat;
use std::fs;
use std::io::Write;

const MAGIC: &[u8; 8] = b"DCAICKP2";
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;
const VERSION: u32 = VERSION_V3;
const TRAILER_MAGIC: &[u8; 4] = b"CKS1";
const TRAILER_LEN: usize = 8; // crc32 (4) + TRAILER_MAGIC (4)
const HEADER_LEN: usize = 44;
const N_MATS: usize = 11;
const MAX_CHECKPOINT_BYTES: usize = 512 * 1024 * 1024;

const MIN_VOCAB: usize = 16;
const MAX_VOCAB: usize = 65_536; // BPE token ids are u16
const MAX_CTX: usize = 8_192;
const MAX_D: usize = 1_024;
const MAX_DFF: usize = 8_192;

/// Exact shapes of the 11 parameter matrices for a validated config.
pub fn expected_shapes(cfg: &Cfg) -> [(usize, usize); N_MATS] {
    let (v, t, d, ff) = (cfg.vocab, cfg.ctx, cfg.d, cfg.dff);
    [(v, d), (t, d), (d, 1), (d, d), (d, d), (d, d), (d, d),
     (d, 1), (d, ff), (ff, d), (d, 1)]
}

/// Validate all configuration dimensions before any allocation or shape check.
pub fn validate_cfg(cfg: &Cfg) -> Result<(), String> {
    if cfg.vocab < MIN_VOCAB || cfg.vocab > MAX_VOCAB {
        return Err(format!("vocab {} outside [{}, {}]", cfg.vocab, MIN_VOCAB, MAX_VOCAB));
    }
    if cfg.ctx == 0 || cfg.ctx > MAX_CTX {
        return Err(format!("ctx {} outside [1, {}]", cfg.ctx, MAX_CTX));
    }
    if cfg.d == 0 || cfg.d > MAX_D {
        return Err(format!("d {} outside [1, {}]", cfg.d, MAX_D));
    }
    if cfg.dff == 0 || cfg.dff > MAX_DFF {
        return Err(format!("dff {} outside [1, {}]", cfg.dff, MAX_DFF));
    }
    if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(format!("invalid eps {}", cfg.eps));
    }
    Ok(())
}

/// Exact byte length of a checkpoint with the given config and version.
fn expected_len(cfg: &Cfg, version: u32) -> Result<usize, String> {
    validate_cfg(cfg)?;
    let shapes = expected_shapes(cfg);
    let mut total = HEADER_LEN + version_trailer_len(version);
    // 33 matrices are serialized: parameters, Adam m, Adam v (N_MATS each).
    for _set in 0..3 {
        for (r, c) in shapes {
            let numel = r.checked_mul(c).ok_or("tensor numel overflow")?;
            let bytes = numel.checked_mul(4).ok_or("tensor byte overflow")?;
            total = total.checked_add(8).and_then(|x| x.checked_add(bytes))
                .ok_or("checkpoint size overflow")?;
        }
    }
    if total > MAX_CHECKPOINT_BYTES {
        return Err(format!("checkpoint would be {total} bytes, above {MAX_CHECKPOINT_BYTES} cap"));
    }
    Ok(total)
}

fn version_trailer_len(version: u32) -> usize {
    match version { VERSION_V2 => 0, VERSION_V3 => TRAILER_LEN, _ => 0 }
}

/// IEEE CRC32, used only for corruption detection (not cryptography).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut c: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

fn put_u32(b: &mut Vec<u8>, v: u32) { b.extend_from_slice(&v.to_le_bytes()); }
fn put_f32(b: &mut Vec<u8>, v: f32) { b.extend_from_slice(&v.to_le_bytes()); }

fn write_mats(b: &mut Vec<u8>, p: &Params) {
    for m in p.mats() {
        put_u32(b, m.r as u32);
        put_u32(b, m.c as u32);
        for v in &m.d { put_f32(b, *v); }
    }
}

/// Serialize to bytes. Never writes to disk.
pub fn encode(cfg: &Cfg, p: &Params, opt: &AdamW, train_loss: f32, val_loss: f32) -> Result<Vec<u8>, String> {
    validate_cfg(cfg)?;
    let shapes = expected_shapes(cfg);
    // Verify live parameter shapes match cfg exactly before writing.
    for (i, (m, expected)) in p.mats().iter().zip(shapes.iter()).enumerate() {
        if (m.r, m.c) != *expected {
            return Err(format!("param matrix {i} has shape {}x{}, expected {}x{}", m.r, m.c, expected.0, expected.1));
        }
    }
    for (i, (m, expected)) in opt.m.mats().iter().zip(shapes.iter()).enumerate() {
        if (m.r, m.c) != *expected { return Err(format!("Adam m matrix {i} shape mismatch")); }
    }
    for (i, (m, expected)) in opt.v.mats().iter().zip(shapes.iter()).enumerate() {
        if (m.r, m.c) != *expected { return Err(format!("Adam v matrix {i} shape mismatch")); }
    }
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    put_u32(&mut b, VERSION);
    put_u32(&mut b, cfg.vocab as u32);
    put_u32(&mut b, cfg.ctx as u32);
    put_u32(&mut b, cfg.d as u32);
    put_u32(&mut b, cfg.dff as u32);
    put_f32(&mut b, cfg.eps);
    put_u32(&mut b, opt.step_no as u32);
    put_f32(&mut b, train_loss);
    put_f32(&mut b, val_loss);
    write_mats(&mut b, p);
    write_mats(&mut b, &opt.m);
    write_mats(&mut b, &opt.v);
    let sum = crc32(&b);
    put_u32(&mut b, sum);
    b.extend_from_slice(TRAILER_MAGIC);
    if b.len() != expected_len(cfg, VERSION)? {
        return Err("internal: encoded length mismatch".into());
    }
    Ok(b)
}

struct Reader<'a> { b: &'a [u8], o: usize }
impl<'a> Reader<'a> {
    fn u32(&mut self) -> Result<u32, String> {
        if self.o + 4 > self.b.len() { return Err("truncated checkpoint: expected u32".into()); }
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    /// Read a matrix whose exact shape is supplied from validated cfg;
    /// refuses any other shape before allocating.
    fn exact_mat(&mut self, expected: (usize, usize)) -> Result<Mat, String> {
        let r = self.u32()? as usize;
        let c = self.u32()? as usize;
        if (r, c) != expected {
            return Err(format!("invalid tensor shape {}x{}, expected {}x{}", r, c, expected.0, expected.1));
        }
        let numel = r.checked_mul(c).ok_or("tensor numel overflow")?;
        let bytes = numel.checked_mul(4).ok_or("tensor byte overflow")?;
        if self.o.checked_add(bytes).ok_or("offset overflow")? > self.b.len() {
            return Err("truncated checkpoint: tensor data incomplete".into());
        }
        let mut d = Vec::with_capacity(numel);
        for i in 0..numel {
            d.push(f32::from_le_bytes(self.b[self.o + i * 4..self.o + i * 4 + 4].try_into().unwrap()));
        }
        self.o += bytes;
        Ok(Mat { r, c, d })
    }
}

pub struct Loaded {
    pub cfg: Cfg,
    pub p: Params,
    pub opt: AdamW,
    pub step_no: usize,
    pub train_loss: f32,
    pub val_loss: f32,
    pub file_bytes: usize,
    pub version: u32,
    pub checksum_verified: bool,
}

/// Compact manual Debug: the tensor payloads are large and the assertion
/// helpers only need the Ok type to be Debug so `unwrap_err` can be used.
impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded")
            .field("cfg", &self.cfg)
            .field("step_no", &self.step_no)
            .field("train_loss", &self.train_loss)
            .field("val_loss", &self.val_loss)
            .field("file_bytes", &self.file_bytes)
            .field("version", &self.version)
            .field("checksum_verified", &self.checksum_verified)
            .finish_non_exhaustive()
    }
}

/// Validate and parse a checkpoint byte buffer.  Fails on truncation, trailing
/// bytes, bad checksum, incompatible version, invalid cfg or wrong tensor shape.
pub fn parse(b: &[u8]) -> Result<Loaded, String> {
    if b.len() < HEADER_LEN { return Err("truncated checkpoint: shorter than header".into()); }
    if b.len() > MAX_CHECKPOINT_BYTES { return Err("checkpoint exceeds size cap".into()); }
    if &b[0..8] != MAGIC { return Err("bad checkpoint magic".into()); }
    let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let cfg = Cfg {
        vocab: u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize,
        ctx: u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize,
        d: u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize,
        dff: u32::from_le_bytes(b[24..28].try_into().unwrap()) as usize,
        eps: f32::from_bits(u32::from_le_bytes(b[28..32].try_into().unwrap())),
    };
    if version != VERSION_V2 && version != VERSION_V3 {
        return Err(format!("incompatible version {version} (checkpoint); supported: {VERSION_V2}, {VERSION_V3}"));
    }
    validate_cfg(&cfg)?;
    let want = expected_len(&cfg, version)?;
    if b.len() < want {
        return Err(format!("truncated checkpoint: {} bytes, expected {}", b.len(), want));
    }
    if b.len() > want {
        return Err(format!("unexpected trailing bytes: {} bytes, expected {}", b.len() - want, 0));
    }
    let checksum_verified = if version == VERSION_V3 {
        let body = &b[..b.len() - TRAILER_LEN];
        let stored = u32::from_le_bytes(b[b.len() - TRAILER_LEN..b.len() - 4].try_into().unwrap());
        if &b[b.len() - 4..] != TRAILER_MAGIC { return Err("bad checksum trailer magic".into()); }
        if crc32(body) != stored { return Err("checksum mismatch: checkpoint corrupted".into()); }
        true
    } else {
        false // v2 predates checksums; structure is still fully validated
    };

    // Header fields live at fixed offsets; the tensor reader starts after them.
    // Reading these through `Reader` would restart at HEADER_LEN and consume
    // the first matrix record as header data.
    let step_no = u32::from_le_bytes(b[32..36].try_into().unwrap()) as usize;
    let train_loss = f32::from_bits(u32::from_le_bytes(b[36..40].try_into().unwrap()));
    let val_loss = f32::from_bits(u32::from_le_bytes(b[40..44].try_into().unwrap()));
    let mut r = Reader { b, o: HEADER_LEN };
    if !train_loss.is_finite() || !val_loss.is_finite() {
        return Err("non-finite loss in checkpoint header".into());
    }
    let shapes = expected_shapes(&cfg);
    let mut ms = Vec::with_capacity(N_MATS);
    for &shape in &shapes { ms.push(r.exact_mat(shape)?); }
    let p = params_from_mats(&ms);
    let m = params_from_mats(&shapes.iter().map(|&s| r.exact_mat(s)).collect::<Result<Vec<_>, _>>()?);
    let v = params_from_mats(&shapes.iter().map(|&s| r.exact_mat(s)).collect::<Result<Vec<_>, _>>()?);
    if r.o != b.len() - version_trailer_len(version) {
        return Err("unexpected trailing bytes in tensor section".into());
    }
    let mut opt = AdamW::new(&p);
    opt.m = m;
    opt.v = v;
    opt.step_no = step_no;
    Ok(Loaded { cfg, p, opt, step_no, train_loss, val_loss,
                file_bytes: b.len(), version, checksum_verified })
}

fn params_from_mats(ms: &[Mat]) -> Params {
    Params {
        wte: ms[0].clone(), wpe: ms[1].clone(), ln1_g: ms[2].clone(),
        wq: ms[3].clone(), wk: ms[4].clone(), wv: ms[5].clone(), wo: ms[6].clone(),
        ln2_g: ms[7].clone(), w1: ms[8].clone(), w2: ms[9].clone(), lnf_g: ms[10].clone(),
    }
}

/// Safely write a checkpoint.  Writes to a unique temp file, syncs, re-parses
/// and verifies the temp file, backs up any existing valid target, then renames.
/// On any failure the existing checkpoint is untouched.
pub fn save(path: &str, cfg: &Cfg, p: &Params, opt: &AdamW,
            train_loss: f32, val_loss: f32) -> Result<usize, String> {
    let bytes = encode(cfg, p, opt, train_loss, val_loss)?;
    if let Some(dir) = std::path::Path::new(path).parent() {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    let tmp = format!("{path}.tmp.{}", std::process::id());
    let result = (|| -> Result<(), String> {
        {
            let mut f = fs::File::create(&tmp).map_err(|e| format!("create {tmp}: {e}"))?;
            f.write_all(&bytes).map_err(|e| format!("write {tmp}: {e}"))?;
            f.sync_all().map_err(|e| format!("sync {tmp}: {e}"))?;
        }
        // Verify the bytes actually on disk before promoting them.
        let on_disk = fs::read(&tmp).map_err(|e| format!("readback {tmp}: {e}"))?;
        parse(&on_disk).map_err(|e| format!("temp checkpoint invalid: {e}"))?;
        if std::path::Path::new(path).exists() {
            // Preserve the previous checkpoint as a backup before promotion.
            fs::copy(path, format!("{path}.bak")).map_err(|e| format!("backup {path}: {e}"))?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("rename {tmp} -> {path}: {e}"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp); // only our own temp file; target untouched
        return result.map(|_| 0);
    }
    Ok(bytes.len())
}

pub fn load(path: &str) -> Result<Loaded, String> {
    let b = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    parse(&b)
}

/// ESTIMATED serialized weight sizes — no quantized file is written here.
/// `int8` matches the exact layout produced by `write_actual_int8`
/// (1 byte/param + f32 scale per row + 8-byte r/c header per matrix, excluding
/// the 8-byte file magic); `q4` assumes 4-bit weights + f16 scale per group of
/// 64 and remains an upper-bound estimate, NOT a measured artifact size.
#[derive(Clone, Copy, Debug)]
pub struct SizeEstimate {
    pub params: usize,
    pub estimated_fp16_bytes: usize,
    pub estimated_int8_bytes: usize,
    pub estimated_q4_bytes: usize,
    pub is_estimate: bool,
}

pub fn estimated_quantization_sizes(p: &Params) -> SizeEstimate {
    let n = p.param_count();
    let mats = p.mats();
    let rows: usize = mats.iter().map(|m| m.r).sum();
    let groups = (n + 63) / 64;
    // int8 mirrors write_actual_int8: f32 scale per row + (r,c) per matrix, and
    // excludes only the file magic, which the writer adds on top.
    let int8_payload = n + rows * 4 + mats.len() * 8;
    SizeEstimate {
        params: n,
        estimated_fp16_bytes: n * 2,
        estimated_int8_bytes: int8_payload,
        estimated_q4_bytes: n / 2 + groups * 2,
        is_estimate: true,
    }
}

/// Backwards-compatible alias; returns (fp16, int8, q4) ESTIMATES.
pub fn quantization_report(p: &Params) -> (usize, usize, usize) {
    let e = estimated_quantization_sizes(p);
    (e.estimated_fp16_bytes, e.estimated_int8_bytes, e.estimated_q4_bytes)
}

/// Write an ACTUAL per-row symmetric INT8 quantized weight file and return its
/// measured byte size. Format: magic(8) | for each mat:
/// r(u32) c(u32) [f32 scale per row] [i8 quantized values row-major].
pub fn write_actual_int8(path: &str, p: &Params) -> Result<usize, String> {
    let mut b: Vec<u8> = b"DCAIQ8B1".to_vec();
    for m in p.mats() {
        put_u32(&mut b, m.r as u32);
        put_u32(&mut b, m.c as u32);
        for i in 0..m.r {
            let row = m.row(i);
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = (max_abs / 127.0).max(1e-12);
            put_f32(&mut b, scale);
            for &v in row {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                b.push(q as u8);
            }
        }
    }
    if let Some(dir) = std::path::Path::new(path).parent() {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    fs::write(path, &b).map_err(|e| format!("write {path}: {e}"))?;
    Ok(b.len())
}

/// Measured byte size of an ACTUAL quantized model file on disk.
pub fn actual_quantized_file_bytes(path: &str) -> Result<usize, String> {
    let m = fs::metadata(path).map_err(|e| format!("metadata {path}: {e}"))?;
    Ok(m.len() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::nn;
    use crate::tensor::Rng;

    fn cfg() -> Cfg { Cfg { vocab: 64, ctx: 8, d: 16, dff: 32, eps: 1e-5 } }

    fn setup() -> (Cfg, Params, AdamW) {
        let c = cfg();
        let mut rng = Rng::new(9);
        let mut p = nn::init_params(&c, &mut rng);
        let mut opt = AdamW::new(&p);
        nn::train_step(&mut p, &c, &mut opt, &[1, 2, 3, 4, 5, 6, 7, 8], 0.01);
        (c, p, opt)
    }

    #[test]
    fn checkpoint_round_trip_preserves_weights_and_optimizer() {
        let (c, p, opt) = setup();
        let path = "/tmp/dcai_ckpt_test.bin";
        save(path, &c, &p, &opt, 1.234, 1.567).unwrap();
        let l = load(path).unwrap();
        assert_eq!(l.step_no, 1);
        assert!((l.train_loss - 1.234).abs() < 1e-5);
        assert_eq!(l.cfg.vocab, 64);
        assert_eq!(l.p.param_count(), p.param_count());
        assert!(l.checksum_verified);
        assert_eq!(l.version, VERSION_V3);
        for (a, b) in l.p.wte.d.iter().zip(p.wte.d.iter()) {
            assert!((a - b).abs() < 1e-7);
        }
        assert_eq!(l.opt.step_no, opt.step_no);
    }

    #[test]
    fn exact_restoration_of_every_matrix_and_every_moment() {
        let (c, p, opt) = setup();
        let bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        let l = parse(&bytes).unwrap();
        let (lp, lm, lv) = (l.p.mats(), l.opt.m.mats(), l.opt.v.mats());
        for i in 0..N_MATS {
            let (a, am, av) = (p.mats()[i], opt.m.mats()[i], opt.v.mats()[i]);
            assert_eq!(lp[i].r, a.r);
            assert_eq!(lp[i].c, a.c);
            assert_eq!(lm[i].r, am.r);
            assert_eq!(lv[i].c, av.c);
            for k in 0..a.d.len() {
                assert_eq!(lp[i].d[k].to_bits(), a.d[k].to_bits(), "param {i} elem {k}");
                assert_eq!(lm[i].d[k].to_bits(), am.d[k].to_bits(), "m {i} elem {k}");
                assert_eq!(lv[i].d[k].to_bits(), av.d[k].to_bits(), "v {i} elem {k}");
            }
        }
    }

    #[test]
    fn rejects_corruption_via_checksum() {
        let (c, p, opt) = setup();
        let mut bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        let i = HEADER_LEN + 40; // inside tensor payload
        bytes[i] ^= 0x01;
        assert!(parse(&bytes).unwrap_err().contains("checksum"));
    }

    #[test]
    fn rejects_truncation_and_trailing_bytes() {
        let (c, p, opt) = setup();
        let bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        assert!(parse(&bytes[..bytes.len() - 1]).unwrap_err().contains("truncated"));
        assert!(parse(&bytes[..10]).unwrap_err().contains("truncated"));
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(parse(&extra).unwrap_err().contains("trailing"));
    }

    #[test]
    fn rejects_incompatible_version() {
        let (c, p, opt) = setup();
        let mut bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse(&bytes).unwrap_err().contains("incompatible version"));
    }

    #[test]
    fn rejects_invalid_cfg_and_shape() {
        let (c, p, opt) = setup();
        let mut bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        // invalid cfg: vocab = 0
        bytes[12..16].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse(&bytes).unwrap_err().contains("vocab"));
        // valid cfg but wrong tensor shape in first matrix record
        let bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        let mut bad = bytes.clone();
        bad[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&999u32.to_le_bytes());
        // checksum will fire first in v3; ensure failure regardless
        assert!(parse(&bad).is_err());
        // v2 body has no checksum, so shape check is exercised directly
        let mut v2 = bytes[..bytes.len() - TRAILER_LEN].to_vec();
        v2[8..12].copy_from_slice(&VERSION_V2.to_le_bytes());
        v2[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&999u32.to_le_bytes());
        assert!(parse(&v2).unwrap_err().contains("invalid tensor shape"));
    }

    #[test]
    fn reads_v2_format_without_checksum() {
        let (c, p, opt) = setup();
        let bytes = encode(&c, &p, &opt, 2.0, 3.0).unwrap();
        let mut v2 = bytes[..bytes.len() - TRAILER_LEN].to_vec();
        v2[8..12].copy_from_slice(&VERSION_V2.to_le_bytes());
        let l = parse(&v2).unwrap();
        assert_eq!(l.version, VERSION_V2);
        assert!(!l.checksum_verified);
        assert_eq!(l.p.wte.d.len(), p.wte.d.len());
    }

    #[test]
    fn training_resumes_from_restored_checkpoint() {
        let (c, p, opt) = setup();
        let bytes = encode(&c, &p, &opt, 1.0, 1.0).unwrap();
        let mut l = parse(&bytes).unwrap();
        let ids = [3usize, 7, 11, 5, 2, 9, 1, 4];
        // Continue updating the restored model + optimizer state.
        let loss_after = nn::train_step(&mut l.p, &l.cfg, &mut l.opt, &ids, 0.01);
        assert_eq!(l.opt.step_no, 2);
        assert!(loss_after.is_finite());
        // Compare against a fresh model that received both steps from scratch.
        let mut rng = Rng::new(9);
        let mut p2 = nn::init_params(&c, &mut rng);
        let mut o2 = AdamW::new(&p2);
        nn::train_step(&mut p2, &c, &mut o2, &[1, 2, 3, 4, 5, 6, 7, 8], 0.01);
        let loss_ref = nn::train_step(&mut p2, &c, &mut o2, &ids, 0.01);
        assert!((loss_after - loss_ref).abs() < 1e-5,
                "resumed training diverged: {loss_after} vs {loss_ref}");
    }

    #[test]
    fn failed_write_does_not_destroy_existing_checkpoint() {
        let (c, p, opt) = setup();
        let path = "/tmp/dcai_ckpt_keep.bin";
        let good = encode(&c, &p, &opt, 1.0, 2.0).unwrap();
        fs::write(path, &good).unwrap();
        // Attempt to save with an invalid config -> encode fails before touching disk.
        let bad_cfg = Cfg { vocab: 0, ..c.clone() };
        assert!(save(path, &bad_cfg, &p, &opt, 1.0, 2.0).is_err());
        assert_eq!(fs::read(path).unwrap(), good, "existing checkpoint was modified");
        // Attempt to save with mismatched parameter shape -> also fails cleanly.
        let mut wrong = p.clone();
        wrong.wte = Mat::zeros(4, 4);
        assert!(save(path, &c, &wrong, &opt, 1.0, 2.0).is_err());
        assert_eq!(fs::read(path).unwrap(), good, "existing checkpoint was modified");
        // Successful promotion preserves a .bak of the previous checkpoint.
        save(path, &c, &p, &opt, 3.0, 4.0).unwrap();
        assert_eq!(fs::read(format!("{path}.bak")).unwrap(), good);
    }

    #[test]
    fn estimates_are_distinct_from_actual_quantized_file() {
        let (_, p, _) = setup();
        let est = estimated_quantization_sizes(&p);
        assert!(est.is_estimate);
        let qpath = "/tmp/dcai_actual_int8.bin";
        let actual = write_actual_int8(qpath, &p).unwrap();
        assert_eq!(actual_quantized_file_bytes(qpath).unwrap(), actual);
        // Actual INT8 file must differ from estimate because it has a file magic header.
        assert_eq!(actual, est.estimated_int8_bytes + 8);
    }

    #[test]
    fn quantization_sizes_are_monotone() {
        let c = Cfg { vocab: 1024, ctx: 32, d: 64, dff: 64, eps: 1e-5 };
        let mut rng = Rng::new(1);
        let p = nn::init_params(&c, &mut rng);
        let (fp16, int8, q4) = quantization_report(&p);
        assert!(q4 < int8 && int8 < fp16);
    }
}
