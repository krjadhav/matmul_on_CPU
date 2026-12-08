use super::{N, Row};
use std::arch::aarch64::*;

const MR: usize = 4;
const VECTORS: usize = 4;
const NR: usize = 4 * VECTORS;

// Compute four adjacent 4 x 4 tiles together. A scalar from A feeds all four.
#[inline(always)]
fn tile(a: &[Row], b: &[Row], c: &mut [Row], col: usize, start: usize) {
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

pub(super) fn neon(a: &[Row], b: &[Row], c: &mut [Row]) {
    for (left, output) in a.chunks_exact(MR).zip(c.chunks_exact_mut(MR)) {
        for col in (0..N).step_by(NR) {
            tile(left, b, output, col, 0);
        }
    }
}
const KC: usize = 256;
const MC: usize = 64;
const NC: usize = 256;

pub(super) fn blocked(a: &[Row], b: &[Row], c: &mut [Row]) {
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
