# Matrix multiplication on the CPU

This Rust benchmark multiplies two square row-major matrices of single-precision floats. Each stage changes how the CPU reads the inputs, accumulates products, or distributes output tiles among threads.

## M3 Max results

Measured on an Apple M3 Max with 10 performance cores and 4 efficiency cores. Rates count two floating-point operations per multiply-add. Each kernel runs once to warm up. The runner clears the output before timing and checks every element against a scalar dot product afterwards. The deterministic inputs are multiples of 1/8, so their products and sums are exactly representable for these sizes.

| Stage | 1024 × 1024 (GFLOP/s) |
| --- | ---: |
| naive | 2.21 |
| register | 2.27 |
| reordered | 29.37 |
| tiled | 37.46 |
| parallel | 242.16 |
| neon | 100.93 |
| blocked | 96.58 |
| packed | 110.70 |

Run `cargo run --release -- all 3` to reproduce the table with three timed samples per stage. Replace `all` with a stage name to time one kernel. The single-threaded AArch64 NEON kernel works on four adjacent 4 × 4 tiles, reusing each scalar from A across 16 columns.

The blocked stage reuses the NEON kernel across 256-deep K panels, 64-row A panels, and 256-column B panels. The 64 KiB A panel targets L1 data cache and the 256 KiB B panel targets L2. At 1024 the extra traversals cost more than they save.

The packed stage copies eight A rows and eight B columns into contiguous micro-panels in depth order. Each step of its 8 × 8 kernel loads two vectors from each buffer. Timings include allocation and packing.
