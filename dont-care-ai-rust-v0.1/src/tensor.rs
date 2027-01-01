#![allow(dead_code)]
//! Minimal dense f32 matrix library. No external crates.


#[cfg(feature = "cuda")]
mod cuda_backend {
    use std::sync::OnceLock;
    use super::Mat;

    unsafe extern "C" {
        fn dcai_cuda_device_count(count: *mut i32) -> i32;
        fn dcai_cuda_matmul(a: *const f32, b: *const f32, out: *mut f32,
            m: i32, n: i32, k: i32, mode: i32, device: i32) -> i32;
    }

    static DEVICE: OnceLock<Result<i32, String>> = OnceLock::new();

    pub fn active() -> bool {
        // CUDA is the default runtime in CUDA-enabled builds.
        // CPU remains available only when explicitly selected.
        !std::env::var("DCAI_DEVICE")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false)
    }

    fn device() -> Result<i32, String> {
        DEVICE.get_or_init(|| {
            let mut count = 0i32;
            let code = unsafe { dcai_cuda_device_count(&mut count) };
            if code != 0 { return Err(format!("CUDA runtime error {code}; check driver/runtime installation")); }
            if count <= 0 { return Err("CUDA requested but no NVIDIA CUDA device was detected".into()); }
            let idx = std::env::var("DCAI_CUDA_DEVICE").ok()
                .and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
            if idx < 0 || idx >= count { return Err(format!("CUDA device index {idx} outside 0..{count}")); }
            Ok(idx)
        }).clone()
    }

    pub fn mm(a: &Mat, b: &Mat, mode: i32) -> Mat {
        let (m, n, k) = match mode {
            0 => (a.r, b.c, a.c), // A * B
            1 => (a.r, b.r, a.c), // A * B^T
            _ => (a.c, b.c, a.r), // A^T * B
        };
        let dev = device().unwrap_or_else(|e| panic!("DCAI_DEVICE=cuda: {e}"));
        let mut out = Mat::zeros(m, n);
        let code = unsafe { dcai_cuda_matmul(a.d.as_ptr(), b.d.as_ptr(), out.d.as_mut_ptr(),
            m as i32, n as i32, k as i32, mode, dev) };
        assert_eq!(code, 0, "CUDA matmul failed with CUDA error {code}");
        out
    }
}

/// Row-major dense matrix.
#[derive(Clone, Debug)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<f32>,
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Self { r, c, d: vec![0.0; r * c] }
    }
    pub fn ones(r: usize, c: usize) -> Self {
        Self { r, c, d: vec![1.0; r * c] }
    }
    pub fn from_vec(r: usize, c: usize, d: Vec<f32>) -> Self {
        assert_eq!(r * c, d.len(), "shape mismatch: {r}x{c} vs {} elems", d.len());
        Self { r, c, d }
    }
    pub fn numel(&self) -> usize {
        self.r * self.c
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.r, self.c)
    }
    pub fn at(&self, i: usize, j: usize) -> f32 {
        self.d[i * self.c + j]
    }
    pub fn set(&mut self, i: usize, j: usize, v: f32) {
        self.d[i * self.c + j] = v;
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.d[i * self.c..(i + 1) * self.c]
    }
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        let c = self.c;
        &mut self.d[i * c..(i + 1) * c]
    }
    pub fn zero(&mut self) {
        for v in self.d.iter_mut() {
            *v = 0.0;
        }
    }
    pub fn randn(r: usize, c: usize, std: f32, rng: &mut Rng) -> Self {
        let mut m = Mat::zeros(r, c);
        for v in m.d.iter_mut() {
            *v = rng.randn() * std;
        }
        m
    }
}

// ---------------------------------------------------------------- matmul family

/// `a (m x k) * b (k x n) -> (m x n)`
pub fn mm(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.r, "mm: {}x{} * {}x{}", a.r, a.c, b.r, b.c);
    #[cfg(feature = "cuda")]
    if cuda_backend::active() { return cuda_backend::mm(a, b, 0); }
    let mut out = Mat::zeros(a.r, b.c);
    for i in 0..a.r {
        let arow = a.row(i);
        let orow = out.row_mut(i);
        for k in 0..a.c {
            let aik = arow[k];
            if aik == 0.0 {
                continue;
            }
            let brow = b.row(k);
            for j in 0..b.c {
                orow[j] += aik * brow[j];
            }
        }
    }
    out
}

/// `a (m x k) * b^T (n x k) -> (m x n)`
pub fn mm_abt(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.c, "mm_abt: {}x{} needs inner dim == {}x{}", a.r, a.c, b.r, b.c);
    #[cfg(feature = "cuda")]
    if cuda_backend::active() { return cuda_backend::mm(a, b, 1); }
    let mut out = Mat::zeros(a.r, b.r);
    for i in 0..a.r {
        let arow = a.row(i);
        let orow = out.row_mut(i);
        for j in 0..b.r {
            let brow = b.row(j);
            let mut acc = 0.0f32;
            for k in 0..a.c {
                acc += arow[k] * brow[k];
            }
            orow[j] = acc;
        }
    }
    out
}

/// `a^T (k x m) * b (m x n) -> (k x n)`
pub fn mm_atb(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.r, b.r, "mm_atb: {}x{} vs {}x{}", a.r, a.c, b.r, b.c);
    #[cfg(feature = "cuda")]
    if cuda_backend::active() { return cuda_backend::mm(a, b, 2); }
    let mut out = Mat::zeros(a.c, b.c);
    for i in 0..a.r {
        let arow = a.row(i);
        let brow = b.row(i);
        for k in 0..a.c {
            let aik = arow[k];
            if aik == 0.0 {
                continue;
            }
            let orow = out.row_mut(k);
            for j in 0..b.c {
                orow[j] += aik * brow[j];
            }
        }
    }
    out
}

/// `dst += src * scale`
pub fn add_into(dst: &mut Mat, src: &Mat, scale: f32) {
    assert_eq!(dst.numel(), src.numel(), "add_into shape mismatch");
    for i in 0..dst.d.len() {
        dst.d[i] += src.d[i] * scale;
    }
}

/// `dst[i] += src[i] * scale` for the listed row indices.
pub fn scatter_add_rows(dst: &mut Mat, idx: &[usize], src: &Mat, scale: f32) {
    assert_eq!(idx.len(), src.r, "scatter_add_rows: {}/{}", idx.len(), src.r);
    assert_eq!(dst.c, src.c);
    let c = dst.c;
    for (t, &i) in idx.iter().enumerate() {
        let drow = dst.row_mut(i);
        let srow = src.row(t);
        for j in 0..c {
            drow[j] += srow[j] * scale;
        }
    }
}

/// Row gather: build a `(idx.len() x table.c)` matrix from `table` rows.
pub fn gather_rows(table: &Mat, idx: &[usize]) -> Mat {
    let mut out = Mat::zeros(idx.len(), table.c);
    for (t, &i) in idx.iter().enumerate() {
        out.row_mut(t).copy_from_slice(table.row(i));
    }
    out
}

// ------------------------------------------------------------------- xorshift rng

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
    pub fn randn(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mm_matches_naive() {
        let a = Mat::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]);
        let b = Mat::from_vec(3, 2, vec![7., 8., 9., 10., 11., 12.]);
        let c = mm(&a, &b);
        assert_eq!(c.shape(), (2, 2));
        assert!((c.at(0, 0) - 58.0).abs() < 1e-5);
        assert!((c.at(0, 1) - 64.0).abs() < 1e-5);
        assert!((c.at(1, 0) - 139.0).abs() < 1e-5);
        assert!((c.at(1, 1) - 154.0).abs() < 1e-5);
    }

    #[test]
    fn abt_and_atb_agree_with_transpose() {
        let a = Mat::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]);
        let b = Mat::from_vec(2, 3, vec![7., 8., 9., 10., 11., 12.]);
        let x = mm_abt(&a, &b); // (2,2)
        let y = mm_atb(&a, &b); // (3,3)
        assert_eq!(x.shape(), (2, 2));
        assert_eq!(y.shape(), (3, 3));
        assert!((x.at(0, 0) - (1. * 7. + 2. * 8. + 3. * 9.)).abs() < 1e-4);
        assert!((y.at(1, 2) - (2. * 9. + 5. * 12.)).abs() < 1e-4);
    }

    #[test]
    fn scatter_and_gather_round_trip() {
        let table = Mat::from_vec(4, 2, vec![0., 1., 2., 3., 4., 5., 6., 7.]);
        let g = gather_rows(&table, &[2, 0]);
        assert_eq!(g.row(0), &[4., 5.]);
        assert_eq!(g.row(1), &[0., 1.]);
        let mut acc = Mat::zeros(4, 2);
        scatter_add_rows(&mut acc, &[2, 0], &g, 1.0);
        assert_eq!(acc.row(2), &[4., 5.]);
        assert_eq!(acc.row(1), &[0., 0.]);
    }
}
