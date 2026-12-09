use super::Row;
use std::arch::aarch64::*;

const MR: usize = 4;
const VECTORS: usize = 4;
const NR: usize = 4 * VECTORS;

// Compute four adjacent 4 x 4 tiles together. A scalar from A feeds all four.
#[expect(
    clippy::needless_range_loop,
    reason = "indices name register rows and vector columns throughout the micro-kernel"
)]
#[inline(always)]
fn tile<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>], col: usize, start: usize) {
    debug_assert!(a.len() >= MR && c.len() >= MR && col + NR <= N && start + b.len() <= N);
    // Panel loops provide four complete rows and NR consecutive columns.
    unsafe {
        let mut sums = [[vdupq_n_f32(0.); VECTORS]; MR];
        for r in 0..MR {
            for v in 0..VECTORS {
                sums[r][v] = vld1q_f32(c[r].as_ptr().add(col + 4 * v));
            }
        }
        for (k, right) in b.iter().enumerate() {
            let rhs = std::array::from_fn::<_, VECTORS, _>(|v| {
                vld1q_f32(right.as_ptr().add(col + 4 * v))
            });
            for r in 0..MR {
                let x = *a[r].get_unchecked(start + k);
                for v in 0..VECTORS {
                    sums[r][v] = vfmaq_n_f32(sums[r][v], rhs[v], x);
                }
            }
        }
        for r in 0..MR {
            for v in 0..VECTORS {
                vst1q_f32(c[r].as_mut_ptr().add(col + 4 * v), sums[r][v]);
            }
        }
    }
}

pub(super) fn neon<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (left, output) in a.chunks_exact(MR).zip(c.chunks_exact_mut(MR)) {
        for col in (0..N).step_by(NR) {
            tile(left, b, output, col, 0);
        }
    }
}

const KC: usize = 256;
const MC: usize = 64;
const NC: usize = 256;

pub(super) fn blocked<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (p, right) in b.as_chunks::<KC>().0.iter().enumerate() {
        for col_base in (0..N).step_by(NC) {
            for (rows, out) in a.chunks(MC).zip(c.chunks_mut(MC)) {
                for (left, output) in rows.chunks_exact(MR).zip(out.chunks_exact_mut(MR)) {
                    for col in (col_base..N.min(col_base + NC)).step_by(NR) {
                        tile(left, right, output, col, p * KC);
                    }
                }
            }
        }
    }
}

const PACK_MR: usize = 8;
const PACK_NR: usize = 8;

// A micro-panel stores eight rows per k. B stores eight columns per k.
// Advancing k consumes two contiguous vectors from each input.
#[inline(always)]
fn packed_tile<const N: usize>(left: &[f32], right: &[f32], out: &mut [Row<N>], col: usize) {
    debug_assert_eq!(left.len(), right.len());
    debug_assert!(out.len() >= PACK_MR && col + PACK_NR <= N);
    unsafe {
        let mut lo = [vdupq_n_f32(0.); PACK_MR];
        let mut hi = lo;
        for (a, b) in left
            .as_chunks::<PACK_MR>()
            .0
            .iter()
            .zip(right.as_chunks::<PACK_NR>().0)
        {
            // Each panel entry has room for both four-lane loads.
            let b0 = vld1q_f32(b.as_ptr());
            let b1 = vld1q_f32(b.as_ptr().add(4));
            for group in 0..2 {
                let x = vld1q_f32(a.as_ptr().add(4 * group));
                macro_rules! accumulate {
                    ($lane:literal) => {{
                        let r = 4 * group + $lane;
                        lo[r] = vfmaq_laneq_f32::<$lane>(lo[r], b0, x);
                        hi[r] = vfmaq_laneq_f32::<$lane>(hi[r], b1, x);
                    }};
                }
                accumulate!(0);
                accumulate!(1);
                accumulate!(2);
                accumulate!(3);
            }
        }
        for r in 0..PACK_MR {
            let dst = out[r].as_mut_ptr().add(col);
            vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), lo[r]));
            vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), hi[r]));
        }
    }
}

pub(super) fn packed<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    let mut pa = vec![0.; MC * KC];
    let mut pb = vec![0.; NC * KC];
    for (p, right) in b.chunks(KC).enumerate() {
        let depth = right.len();
        for j in (0..N).step_by(NC) {
            let cols = NC.min(N - j);
            for (v, dst) in pb[..cols * depth]
                .chunks_exact_mut(PACK_NR * depth)
                .enumerate()
            {
                let col = j + v * PACK_NR;
                for (entry, row) in dst.chunks_exact_mut(PACK_NR).zip(right) {
                    entry.copy_from_slice(&row[col..col + PACK_NR]);
                }
            }
            for (rows, output) in a.chunks(MC).zip(c.chunks_mut(MC)) {
                for (src, dst) in rows
                    .chunks_exact(PACK_MR)
                    .zip(pa.chunks_exact_mut(PACK_MR * depth))
                {
                    for (k, entry) in dst.chunks_exact_mut(PACK_MR).enumerate() {
                        for r in 0..PACK_MR {
                            entry[r] = src[r][p * KC + k];
                        }
                    }
                }
                for (v, bp) in pb[..cols * depth].chunks_exact(PACK_NR * depth).enumerate() {
                    for (out, ap) in output
                        .chunks_exact_mut(PACK_MR)
                        .zip(pa.chunks_exact(PACK_MR * depth))
                    {
                        packed_tile(ap, bp, out, j + v * PACK_NR);
                    }
                }
            }
        }
    }
}

pub(super) fn packed_parallel<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    // Round to whole micro-tiles so each worker owns complete output rows.
    let rows = a.len().div_ceil(PACK_MR).div_ceil(workers) * PACK_MR;
    std::thread::scope(|scope| {
        for (left, output) in a.chunks(rows).zip(c.chunks_mut(rows)) {
            scope.spawn(move || packed(left, b, output));
        }
    });
}
