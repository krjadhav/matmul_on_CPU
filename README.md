# Matrix multiplication on the CPU

This Rust benchmark multiplies two square row-major matrices of single-precision floats. Each stage changes how the CPU reads the inputs, accumulates products, or distributes output tiles among threads.

## M3 Max results

Measured on an Apple M3 Max with 10 performance cores and 4 efficiency cores. Rates count two floating-point operations per multiply-add. Each kernel runs once to warm up. The runner clears the output before timing and checks every element against a scalar dot product afterwards. The deterministic inputs are multiples of 1/8, so their products and sums are exactly representable for these sizes.

| Stage | 1024 × 1024 (GFLOP/s) |
| --- | ---: |
| naive | 2.28 |
| register | 2.44 |
| reordered | 29.83 |
| tiled | 36.70 |
| parallel | 222.67 |
| neon | 100.65 |

Run `cargo run --release -- all 1` to reproduce the table with one timed sample per stage. Replace `all` with a stage name to time one kernel. The single-threaded AArch64 NEON kernel works on four adjacent 4 × 4 tiles, reusing each scalar from A across 16 columns.
