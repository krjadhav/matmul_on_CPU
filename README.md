# Matrix multiplication on the CPU

This Rust benchmark multiplies two square row-major matrices of single-precision floats. Each stage changes how the CPU reads the inputs, accumulates products, or distributes output tiles among threads.

## M3 Max results

Measured on an Apple M3 Max with 10 performance cores and 4 efficiency cores. Rates count two floating-point operations per multiply-add. Each kernel runs once to warm up. The runner clears the output before timing and checks every element against a scalar dot product afterwards. The deterministic inputs are multiples of 1/8, so their products and sums are exactly representable for these sizes.

Median of three timed samples for each square matrix size. Sizes 256, 4096 were measured under machine load. Dashes mark the four scalar stages skipped at 4096.

| Stage (GFLOP/s) | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | 2.94 | 2.83 | 1.81 | 1.35 | — |
| register | 3.38 | 2.96 | 2.35 | 1.46 | — |
| reordered | 38.27 | 28.86 | 28.33 | 28.30 | — |
| tiled | 43.11 | 36.79 | 36.14 | 26.85 | — |
| parallel | 32.43 | 129.24 | 212.43 | 145.53 | 150.33 |
| neon | 94.55 | 104.34 | 86.88 | 18.37 | 11.46 |
| blocked | 94.64 | 98.36 | 91.37 | 47.15 | 58.81 |
| packed | 101.76 | 107.46 | 107.79 | 100.93 | 95.64 |
| packed_parallel | 186.07 | 496.76 | 610.15 | 663.97 | 507.51 |

Run `cargo run --release -- all <size> 3` for each size in the table. Replace `all` with a stage name to time one kernel. The single-threaded AArch64 NEON kernel works on four adjacent 4 × 4 tiles, reusing each scalar from A across 16 columns.

The blocked stage reuses the NEON kernel across 256-deep K panels, 64-row A panels, and 256-column B panels. The 64 KiB A panel targets L1 data cache and the 256 KiB B panel targets L2. At 1024 the extra traversals cost more than they save.

The packed stage copies eight A rows and eight B columns into contiguous micro-panels in depth order. Each step of its 8 × 8 kernel loads two vectors from each buffer. Timings include allocation and packing.

The packed parallel stage splits output rows among scoped threads. Each worker owns its packing buffers and finishes whole 8-row tiles. Its time includes spawning and joining the workers.
