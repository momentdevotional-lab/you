#![allow(dead_code)]
//! Byte-level BPE tokenizer. Pure Rust, no crates.
//!
//! `pieces[id]` holds the raw bytes a token expands to, so decoding is a
//! concat and needs no recursion. Ids below 256 are single bytes.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};

pub struct Bpe {
    pub merges: Vec<(u32, u32)>,
    pub pieces: Vec<Vec<u8>>,
    /// Split into words before merging (tokenizers imported from Python).
    pub split: bool,
}

impl Bpe {
    pub fn empty() -> Self {
        let mut pieces = Vec::with_capacity(256);
        for b in 0..256u32 {
            pieces.push(vec![b as u8]);
        }
        Bpe { merges: Vec::new(), pieces, split: false }
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Greedy pair-count BPE over the raw byte stream. `target_vocab` includes
    /// the 256 base byte tokens.
    pub fn train(data: &[u8], target_vocab: usize) -> Self {
        let mut bpe = Bpe::empty();
        let mut seq: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        while bpe.pieces.len() < target_vocab {
            let mut counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(seq.len() / 2);
            for w in seq.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let mut best = (0u32, 0u32);
            let mut bestc = 1u32;
            for (&p, &c) in counts.iter() {
                if c > bestc || (c == bestc && p < best) {
                    bestc = c;
                    best = p;
                }
            }
            if bestc < 2 {
                break;
            }
            let new_id = bpe.pieces.len() as u32;
            let mut out = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == best.0 && seq[i + 1] == best.1 {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            let mut pc = bpe.pieces[best.0 as usize].clone();
            pc.extend_from_slice(&bpe.pieces[best.1 as usize]);
            bpe.pieces.push(pc);
            bpe.merges.push(best);
            seq = out;
        }
        bpe
    }

    /// Apply merges in learned rank order — the inverse of `train`.
    pub fn encode(&self, data: &[u8]) -> Vec<u16> {
        if !self.split {
            return self.encode_chunk(data);
        }
        let text = String::from_utf8_lossy(data);
        words(&text).into_iter().flat_map(|w| self.encode_chunk(w.as_bytes())).collect()
    }

    fn encode_chunk(&self, data: &[u8]) -> Vec<u16> {
        let mut seq: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        for (k, &(a, b)) in self.merges.iter().enumerate() {
            let new_id = 256 + k as u32;
            let mut out = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            seq = out;
        }
        seq.iter().map(|&x| x as u16).collect()
    }

    /// Decode token ids to bytes.
    ///
    /// Ids outside the trained vocabulary cannot be decoded.  This happens
    /// legitimately when the model's embedding table is larger than the
    /// tokenizer's vocabulary (a common and valid configuration), so unknown
    /// ids are skipped rather than panicking.  Use [`decode_checked`] when the
    /// caller needs to know how many were dropped.
    pub fn decode(&self, ids: &[u16]) -> Vec<u8> {
        self.decode_checked(ids).0
    }

    /// Decode and report how many ids fell outside the vocabulary.
    pub fn decode_checked(&self, ids: &[u16]) -> (Vec<u8>, usize) {
        let mut out = Vec::new();
        let mut unknown = 0usize;
        for &i in ids {
            match self.pieces.get(i as usize) {
                Some(p) => out.extend_from_slice(p),
                None => unknown += 1,
            }
        }
        (out, unknown)
    }

    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut f = fs::File::create(path)?;
        f.write_all(if self.split { b"DCBPE2\0\0" } else { b"DCBPE1\0\0" })?;
        f.write_all(&(self.merges.len() as u32).to_le_bytes())?;
        for (a, b) in &self.merges {
            f.write_all(&a.to_le_bytes())?;
            f.write_all(&b.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn load(path: &str) -> io::Result<Self> {
        let mut raw = Vec::new();
        fs::File::open(path)?.read_to_end(&mut raw)?;
        // Minimum is magic(8) + merge count(4) = 12 bytes.  A tokenizer trained
        // on a corpus with no repeated pairs has zero merges and is exactly
        // 12 bytes long, which the previous 16-byte guard wrongly rejected.
        if raw.len() < 12 || (&raw[0..8] != b"DCBPE1\0\0" && &raw[0..8] != b"DCBPE2\0\0") {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad BPE magic"));
        }
        let n_merges = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let expected_len = 12usize
            .checked_add(n_merges.checked_mul(8).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "BPE merge count overflow")
            })?)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "BPE file size overflow")
            })?;
        if raw.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("truncated or corrupt BPE file: expected {} bytes, got {}", expected_len, raw.len()),
            ));
        }
        let mut bpe = Bpe::empty();
        bpe.split = raw[5] == b'2';
        let mut o = 12;
        for _ in 0..n_merges {
            let a = u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            let b = u32::from_le_bytes([raw[o + 4], raw[o + 5], raw[o + 6], raw[o + 7]]);
            o += 8;
            if (a as usize) >= bpe.pieces.len() || (b as usize) >= bpe.pieces.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid BPE merge id ({}, {}) for vocab {}", a, b, bpe.pieces.len()),
                ));
            }
            let mut pc = bpe.pieces[a as usize].clone();
            pc.extend_from_slice(&bpe.pieces[b as usize]);
            bpe.pieces.push(pc);
            bpe.merges.push((a, b));
        }
        Ok(bpe)
    }
}

/// GPT-2 word splitting, as used by the Python ByteLevel pre-tokenizer.
fn words(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let kind = |x: char| if x.is_whitespace() { 0 } else if x.is_alphabetic() { 1 }
        else if x.is_numeric() { 2 } else { 3 };
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let mut j = i;
        let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].iter().find(|s| {
            s.chars().enumerate().all(|(n, ch)| c.get(i + n) == Some(&ch))
        });
        if let Some(s) = contraction {
            j += s.len();
        } else {
            if c[j] == ' ' && j + 1 < c.len() && kind(c[j + 1]) != 0 {
                j += 1;
            }
            let k = kind(c[j]);
            while j < c.len() && kind(c[j]) == k {
                j += 1;
            }
            // leave the last space to start the next word
            if k == 0 && j < c.len() && j - i > 1 {
                j -= 1;
            }
        }
        out.push(c[i..j].iter().collect());
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_is_lossless() {
        let text = "the quick brown fox jumps over the lazy dog. the the the".repeat(40);
        let bpe = Bpe::train(text.as_bytes(), 300);
        assert!(bpe.vocab_size() > 256);
        assert!(bpe.vocab_size() <= 300);
        let ids = bpe.encode(text.as_bytes());
        assert_eq!(bpe.decode(&ids), text.as_bytes());
        // BPE must actually compress repeated text.
        assert!(ids.len() < text.len() / 2, "no compression: {} vs {}", ids.len(), text.len());
    }

    #[test]
    fn save_load_round_trip() {
        let text = "hello hello hello world world world".repeat(30);
        let bpe = Bpe::train(text.as_bytes(), 280);
        let p = "/tmp/_dcai_bpe_test.bin";
        bpe.save(p).unwrap();
        let back = Bpe::load(p).unwrap();
        assert_eq!(back.merges.len(), bpe.merges.len());
        assert_eq!(back.encode(text.as_bytes()), bpe.encode(text.as_bytes()));
        assert_eq!(back.decode(&bpe.encode(text.as_bytes())), text.as_bytes());
    }
}
