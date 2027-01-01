//! Parallel, cache-friendly matmul kernels.
//!
//! `mm_kk` / `mm_bt` in `tensor.rs` are correct but row-per-inner-product: each
//! output element re-reads two rows, so throughput stays near 2 GFLOPS.  These
//! kernels are the same arithmetic with the loops ordered so each thread owns a
//! block of output rows, the weight row is reused while advancing down the
//! block, and the inner accumulation writes through a slice pointer taken from
//! the block itself to keep the accumulator in a register.
//!
//! They are checked against the reference kernels by `tests` in this file;
//! nothing else in the project is allowed to assume they were used.
//!
//! # Launch contract
//!
//! A block is owned by exactly one place: a scoped worker, or the calling
//! thread.  If a worker cannot be spawned, or its policy refuses it, the pass
//! stops handing out further blocks; everything already started is joined and
//! the untouched tail `[done .. total)` is computed here, once, in row order.
//! No slice is therefore processed twice, no raw pointer is reconstructed, and
//! a panic inside a worker is propagated instead of swallowed.

use crate::tensor::Mat;
use std::sync::atomic::{AtomicUsize, Ordering};

/// How many worker threads to use. Overridable with `DCAI_THREADS` so the same
/// build can be benchmarked single- and multi-threaded.
pub fn threads() -> usize {
    if let Ok(v) = std::env::var("DCAI_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    n.clamp(1, 8)
}

/// Spawn policy: block index -> whether a worker is available for it.
/// Production passes `&|_| true`; tests pass a policy that refuses the k-th
/// block so the recovery branch is exercised deterministically instead of by
/// exhausting the process thread limit.
pub type SpawnPolicy = dyn Fn(usize) -> bool + Sync;

/// Join a worker, propagating a panic instead of swallowing it.  A failed
/// kernel must be loud rather than leave partly written output behind.
fn join_or_panic(h: std::thread::ScopedJoinHandle<'_, ()>) {
    if let Err(payload) = h.join() {
        std::panic::resume_unwind(payload);
    }
}

/// Run `f(first_row, last_row)` over contiguous blocks of `rows`.
pub fn par_rows<F>(rows: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    par_rows_n(rows, f, threads(), &|_attempt| true);
}

pub fn par_rows_with<F>(rows: usize, f: F, policy: &SpawnPolicy)
where
    F: Fn(usize, usize) + Sync,
{
    par_rows_n(rows, f, threads(), policy);
}

/// Injectable-worker-count body used by tests so they never mutate the process
/// environment.
fn par_rows_n<F>(rows: usize, f: F, workers: usize, policy: &SpawnPolicy)
where
    F: Fn(usize, usize) + Sync,
{
    if rows == 0 {
        return;
    }
    let n = workers.max(1).min(rows);
    if n == 1 {
        f(0, rows);
        return;
    }
    let chunk = rows.div_ceil(n);
    let f = &f;
    let assigned = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let mut handles: Vec<(usize, std::thread::ScopedJoinHandle<'_, ()>)> = Vec::with_capacity(n);
        let mut t = 0usize;
        while t < n {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(rows);
            if lo >= hi {
                break;
            }
            let idx = assigned.fetch_add(1, Ordering::SeqCst);
            if !policy(idx) {
                break;
            }
            match std::thread::Builder::new().spawn_scoped(s, move || f(lo, hi)) {
                Ok(h) => {
                    handles.push((lo, h));
                    done.fetch_add(1, Ordering::SeqCst);
                }
                Err(_) => break,
            }
            t += 1;
        }
        for (_, h) in handles {
            join_or_panic(h);
        }
    });
    // Rows [0, done * chunk) were produced by workers; finish the tail here once.
    let processed = (done.load(Ordering::SeqCst) * chunk).min(rows);
    if processed < rows {
        f(processed, rows);
    }
}

/// Run `f(first_row, &mut block)` over disjoint row blocks of `out`.
pub fn par_rows_mut<F>(out: &mut [f32], row_len: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    par_rows_mut_n(out, row_len, f, threads(), &|_attempt| true);
}

pub fn par_rows_mut_with<F>(out: &mut [f32], row_len: usize, f: F, policy: &SpawnPolicy)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    par_rows_mut_n(out, row_len, f, threads(), policy);
}

/// Injectable-worker-count body used by tests.
///
/// `chunks_mut` hands out disjoint blocks; a block is either moved into a
/// spawned worker or left in the iterator.  Because a refused or unspawnable
/// block is still owned by the iterator, the pass simply stops there and the
/// caller finishes the remaining, still-empty rows.
fn par_rows_mut_n<F>(out: &mut [f32], row_len: usize, f: F, workers: usize, policy: &SpawnPolicy)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if out.is_empty() {
        return;
    }
    let rows = if row_len == 0 || out.len() % row_len != 0 {
        0
    } else {
        out.len() / row_len
    };
    if rows == 0 {
        f(0, out);
        return;
    }
    let n = workers.max(1).min(rows);
    if n == 1 {
        f(0, out);
        return;
    }
    let chunk = rows.div_ceil(n);
    let f = &f;
    let assigned = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let mut handles: Vec<(usize, std::thread::ScopedJoinHandle<'_, ()>)> = Vec::with_capacity(n);
        let mut base = 0usize;
        for part in out.chunks_mut(chunk * row_len) {
            let lo = base;
            let idx = assigned.fetch_add(1, Ordering::SeqCst);
            if !policy(idx) {
                break;
            }
            let rows_in_block = part.len() / row_len;
            match std::thread::Builder::new().spawn_scoped(s, move || f(lo, part)) {
                Ok(h) => {
                    handles.push((lo, h));
                    base += rows_in_block;
                    done.fetch_add(1, Ordering::SeqCst);
                }
                Err(_) => break,
            }
        }
        for (_, h) in handles {
            join_or_panic(h);
        }
    });
    let processed = (done.load(Ordering::SeqCst) * chunk).min(rows);
    if processed < rows {
        let tail = &mut out[processed * row_len..];
        f(processed, tail);
    }
}

/// `out = a * b` for a (m x k) times b (k x n).
pub fn mm(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.r, "mm: {}x{} * {}x{}", a.r, a.c, b.r, b.c);
    let (m, k, n) = (a.r, a.c, b.c);
    if m == 0 || n == 0 {
        return Mat::zeros(m, n);
    }
    let mut buf = vec![0.0f32; m * n];
    par_rows_mut(&mut buf, n, |lo, part| unsafe {
        let (pa, pb) = (a.d.as_ptr(), b.d.as_ptr());
        for (ri, chunk) in part.chunks_mut(n).enumerate() {
            let arow = pa.add((lo + ri) * k);
            let orow = chunk.as_mut_ptr();
            for j in 0..n {
                *orow.add(j) = 0.0;
            }
            for p in 0..k {
                let x = *arow.add(p);
                if x == 0.0 {
                    continue;
                }
                let brow = pb.add(p * n);
                let mut j = 0;
                while j + 4 <= n {
                    *orow.add(j) += x * *brow.add(j);
                    *orow.add(j + 1) += x * *brow.add(j + 1);
                    *orow.add(j + 2) += x * *brow.add(j + 2);
                    *orow.add(j + 3) += x * *brow.add(j + 3);
                    j += 4;
                }
                while j < n {
                    *orow.add(j) += x * *brow.add(j);
                    j += 1;
                }
            }
        }
    });
    Mat::from_vec(m, n, buf)
}

/// `out = a * b^T` for a (m x k) and b (n x k): the orientation of every
/// `wq/wk/wv/wo/w1/w3` projection and of the output head.
pub fn mm_abt(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.c, b.c, "mm_abt: {}x{} vs {}x{}", a.r, a.c, b.r, b.c);
    let (m, k, n) = (a.r, a.c, b.r);
    if m == 0 || n == 0 {
        return Mat::zeros(m, n);
    }
    let mut buf = vec![0.0f32; m * n];
    par_rows_mut(&mut buf, n, |lo, part| unsafe {
        let (pa, pb) = (a.d.as_ptr(), b.d.as_ptr());
        for (ri, chunk) in part.chunks_mut(n).enumerate() {
            let arow = pa.add((lo + ri) * k);
            let orow = chunk.as_mut_ptr();
            let mut j = 0;
            // Four dot products share one pass over the activation row.
            while j + 4 <= n {
                let b0 = pb.add(j * k);
                let b1 = pb.add((j + 1) * k);
                let b2 = pb.add((j + 2) * k);
                let b3 = pb.add((j + 3) * k);
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for p in 0..k {
                    let x = *arow.add(p);
                    s0 += x * *b0.add(p);
                    s1 += x * *b1.add(p);
                    s2 += x * *b2.add(p);
                    s3 += x * *b3.add(p);
                }
                *orow.add(j) = s0;
                *orow.add(j + 1) = s1;
                *orow.add(j + 2) = s2;
                *orow.add(j + 3) = s3;
                j += 4;
            }
            while j < n {
                let bj = pb.add(j * k);
                let mut s = 0.0f32;
                for p in 0..k {
                    s += *arow.add(p) * *bj.add(p);
                }
                *orow.add(j) = s;
                j += 1;
            }
        }
    });
    Mat::from_vec(m, n, buf)
}

/// `out = a^T * b` for a (rows x m) and b (rows x n), matching
/// `tensor::mm_atb`: the output is (m x n) and both inputs are indexed by the
/// same row, which is how `dlogits^T * xf` and `x^T * dA` are laid out here.
///
/// Parallel over the `m` output rows; each block owns one row of `buf`.
pub fn mm_atb(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.r, b.r, "mm_atb: {}x{} vs {}x{}", a.r, a.c, b.r, b.c);
    let (rows, m, n) = (a.r, a.c, b.c);
    if m == 0 || n == 0 {
        return Mat::zeros(m, n);
    }
    let mut buf = vec![0.0f32; m * n];
    par_rows_mut(&mut buf, n, |lo, part| unsafe {
        let (pa, pb) = (a.d.as_ptr(), b.d.as_ptr());
        for (ri, chunk) in part.chunks_mut(n).enumerate() {
            let t = lo + ri;
            let orow = chunk.as_mut_ptr();
            for j in 0..n {
                *orow.add(j) = 0.0;
            }
            for p in 0..rows {
                let x = *pa.add(p * m + t);
                if x == 0.0 {
                    continue;
                }
                let brow = pb.add(p * n);
                let mut j = 0;
                while j + 4 <= n {
                    *orow.add(j) += x * *brow.add(j);
                    *orow.add(j + 1) += x * *brow.add(j + 1);
                    *orow.add(j + 2) += x * *brow.add(j + 2);
                    *orow.add(j + 3) += x * *brow.add(j + 3);
                    j += 4;
                }
                while j < n {
                    *orow.add(j) += x * *brow.add(j);
                    j += 1;
                }
            }
        }
    });
    Mat::from_vec(m, n, buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{mm as ref_mm, mm_abt as ref_abt, mm_atb as ref_atb, Mat, Rng};

    fn mats(r: usize, c: usize, seed: u64) -> Mat {
        Mat::randn(r, c, 0.3, &mut Rng::new(seed))
    }

    fn close(a: &Mat, b: &Mat, tol: f32, what: &str) {
        assert_eq!(a.shape(), b.shape(), "{what}: shape");
        for i in 0..a.r {
            for j in 0..a.c {
                let d = (a.at(i, j) - b.at(i, j)).abs();
                assert!(d <= tol, "{what}: ({i},{j}) {} vs {} (d={d})", a.at(i, j), b.at(i, j));
            }
        }
    }

    fn run_ref(row_len: usize, buf: &mut [f32], workers: usize, policy: &SpawnPolicy) -> usize {
        let rows = buf.len() / row_len;
        let seen = AtomicUsize::new(0);
        let seen_ref = &seen;
        par_rows_mut_n(buf, row_len, |lo, part| {
            for (i, v) in part.iter_mut().enumerate() {
                seen_ref.fetch_add(1, Ordering::SeqCst);
                *v = (lo * row_len + i + 1) as f32;
            }
        }, workers, policy);
        let _ = rows;
        seen.load(Ordering::SeqCst)
    }

    /// Every element is written exactly once for every possible refusal point,
    /// with the worker count injected so no environment variable is touched.
    #[test]
    fn spawn_failure_processes_every_element_exactly_once() {
        for fail_at in 0..6usize {
            for (rows, row_len) in [(37usize, 5usize), (9, 3), (4, 1), (1, 4)] {
                let total = rows * row_len;
                let mut buf = vec![0.0f32; total];
                let policy = move |attempt: usize| attempt != fail_at;
                let seen = run_ref(row_len, &mut buf, 4, &policy);
                assert_eq!(seen, total, "fail_at={fail_at} rows={rows}: processed {seen} of {total}");
                for (i, v) in buf.iter().enumerate() {
                    assert_eq!(*v as usize, i + 1, "fail_at={fail_at}: element {i} out of place");
                }
            }
        }
    }

    #[test]
    fn row_range_spawn_failure_covers_every_row_once() {
        for fail_at in 0..5usize {
            for workers in [2usize, 3, 4, 8] {
                let policy = move |attempt: usize| attempt != fail_at;
                let seen = AtomicUsize::new(0);
                let seen_ref = &seen;
                par_rows_n(10, |lo, hi| {
                    assert!(lo < hi);
                    seen_ref.fetch_add(hi - lo, Ordering::SeqCst);
                }, workers, &policy);
                assert_eq!(seen.load(Ordering::SeqCst), 10, "fail_at={fail_at} workers={workers}");
            }
        }
    }

    #[test]
    fn worker_panic_is_propagated() {
        let policy = |_: usize| true;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = vec![0.0f32; 16 * 4];
            par_rows_mut_n(&mut buf, 4, |_, _part| panic!("worker panic"), 4, &policy);
        }));
        assert!(r.is_err(), "a panicking worker must not be silently ignored");
    }

    #[test]
    fn kernels_match_reference_single_thread() {
        let a = mats(9, 7, 1);
        let b = mats(7, 5, 2);
        close(&mm(&a, &b), &ref_mm(&a, &b), 1e-4, "mm");
        let c = mats(4, 7, 3);
        close(&mm_abt(&a, &c), &ref_abt(&a, &c), 1e-4, "mm_abt");
        let d = mats(9, 5, 4);
        close(&mm_atb(&a, &d), &ref_atb(&a, &d), 1e-4, "mm_atb");
    }

    #[test]
    fn kernels_match_reference_multi_thread() {
        let a = mats(37, 19, 5);
        let b = mats(19, 23, 6);
        close(&mm(&a, &b), &ref_mm(&a, &b), 1e-3, "mm");
        let c = mats(11, 19, 7);
        close(&mm_abt(&a, &c), &ref_abt(&a, &c), 1e-3, "mm_abt");
        let d = mats(37, 11, 8);
        close(&mm_atb(&a, &d), &ref_atb(&a, &d), 1e-3, "mm_atb");
    }

    #[test]
    fn degenerate_dimensions_are_safe() {
        assert_eq!(mm(&Mat::zeros(0, 3), &Mat::zeros(3, 0)).shape(), (0, 0));
        assert_eq!(mm_abt(&Mat::zeros(0, 3), &Mat::zeros(2, 3)).shape(), (0, 2));
        assert_eq!(mm_atb(&Mat::zeros(0, 4), &Mat::zeros(0, 3)).shape(), (4, 3));
        assert_eq!(mm(&Mat::zeros(5, 3), &Mat::zeros(3, 0)).shape(), (5, 0));
        let mut buf: Vec<f32> = Vec::new();
        par_rows_mut(&mut buf, 4, |_, p| assert!(p.is_empty()));
        // ragged buffer: no row split, work runs inline and must still be exact
        let mut ragged = vec![0.0f32; 7];
        par_rows_mut(&mut ragged, 3, |_, p| for v in p.iter_mut() { *v = 1.0 });
        assert!(ragged.iter().all(|v| *v == 1.0));
    }

    #[test]
    fn zero_and_negative_values_match_reference() {
        let a = Mat::zeros(6, 4);
        let b = mats(4, 5, 9);
        close(&mm(&a, &b), &ref_mm(&a, &b), 0.0, "zero mm");
        let neg = Mat::from_vec(3, 3, vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0]);
        // b must have 3 columns for abt; a separate 3x2 matrix exercises mm
        let e3 = Mat::from_vec(2, 3, vec![-2.0, 3.0, 1.0, -4.0, 5.0, -6.0]);
        close(&mm_abt(&neg, &e3), &ref_abt(&neg, &e3), 1e-6, "negative mm_abt");
        let e = Mat::from_vec(3, 2, vec![-2.0, 3.0, 1.0, -4.0, 5.0, -6.0]);
        close(&mm(&neg, &e), &ref_mm(&neg, &e), 1e-6, "negative mm");
    }

    /// Row counts that do not divide evenly across workers (37 over 4 is
    /// 10/10/10/7) and dimensions that are not multiples of four.
    #[test]
    fn non_multiple_of_four_dimensions_match_reference() {
        for (rows, m, n) in [(37usize, 5usize, 3usize), (9, 7, 1), (13, 3, 5), (4, 1, 1)] {
            let a = mats(rows, m, 21 + rows as u64);
            let b = mats(rows, n, 31 + n as u64);
            close(&mm_atb(&a, &b), &ref_atb(&a, &b), 1e-4, "ragged mm_atb");
            let w = mats(n, m, 41 + n as u64);
            close(&mm_abt(&a, &w), &ref_abt(&a, &w), 1e-4, "ragged mm_abt");
            assert_eq!(mm(&mats(rows, 0, 1), &Mat::zeros(0, n)).shape(), (rows, n));
        }
    }

    #[test]
    #[ignore = "manual target-shape matrix multiplication benchmark"]
    fn benchmark_target_mlp_projection() {
        let mut rng = crate::tensor::Rng::new(91);
        let a = Mat::randn(1_024, 512, 0.02, &mut rng);
        let b = Mat::randn(512, 3_216, 0.02, &mut rng);
        let start = std::time::Instant::now();
        let out = mm(&a, &b);
        let elapsed = start.elapsed().as_secs_f64();
        let gflops = 2.0 * 1_024.0 * 512.0 * 3_216.0 / elapsed / 1e9;
        println!(
            "target MLP projection: {elapsed:.3}s ({gflops:.2} GFLOP/s, checksum {:.5})",
            out.d[0]
        );
    }
}