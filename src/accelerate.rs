use super::Row;
use std::ffi::c_int;

#[repr(C)]
enum Order {
    CblasRowMajor = 101,
}

#[repr(C)]
enum Transpose {
    CblasNoTrans = 111,
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: Order,
        trans_a: Transpose,
        trans_b: Transpose,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
}

pub fn accelerate<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    const { assert!(N > 0 && N <= c_int::MAX as usize) };
    assert_eq!(a.len(), N);
    assert_eq!(b.len(), N);
    assert_eq!(c.len(), N);

    let n = N as c_int;
    // SAFETY: Each slice holds N contiguous rows of N floats. The exclusive
    // output borrow keeps C disjoint from both inputs for the call.
    unsafe {
        cblas_sgemm(
            Order::CblasRowMajor,
            Transpose::CblasNoTrans,
            Transpose::CblasNoTrans,
            n,
            n,
            n,
            1.0,
            a.as_ptr().cast(),
            n,
            b.as_ptr().cast(),
            n,
            0.0,
            c.as_mut_ptr().cast(),
            n,
        );
    }
}
