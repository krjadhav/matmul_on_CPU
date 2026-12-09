# Matrix multiplication on the CPU

This Rust benchmark multiplies two square row-major matrices of single-precision floats. Each stage changes how the CPU reads the inputs, accumulates products, or distributes output tiles among threads.

## M3 Max results

Measured on an Apple M3 Max with 10 performance cores and 4 efficiency cores. Rates count two floating-point operations per multiply-add. Each kernel runs once to warm up. The runner clears the output before timing and checks every element against a scalar dot product afterwards. The deterministic inputs are multiples of 1/8, so their products and sums are exactly representable for these sizes.

Median of three timed samples for each square matrix size.

| Stage (GFLOP/s) | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | 2.97 | 2.81 | 2.13 | 1.85 | — |
| register | 3.19 | 2.90 | 2.19 | 1.39 | — |
| reordered | 37.90 | 28.26 | 29.24 | 29.23 | — |
| tiled | 41.91 | 36.16 | 36.22 | 28.63 | — |
| parallel | 33.43 | 68.15 | 199.22 | 206.14 | 157.34 |
| neon | 91.01 | 107.87 | 87.25 | 38.95 | 12.06 |
| blocked | 97.81 | 100.95 | 85.63 | 77.04 | 65.21 |
| packed | 108.68 | 106.42 | 101.38 | 102.23 | 99.75 |
| packed_parallel | 233.08 | 492.84 | 661.37 | 748.45 | 898.18 |
| accelerate | 1333.27 | 2334.22 | 2600.25 | 2778.15 | 2725.26 |

Dashes mark the four scalar stages, which were skipped at 4096 to keep the total sweep time under 10 minutes.

### Accelerate as the ceiling

The accelerate stage calls `cblas_sgemm` from Apple's Accelerate framework, which dispatches to the AMX tile engine built into the M3 Max. AMX is undocumented, but the instruction set has been widely reverse-engineered. Our NEON-only kernels cannot reach it: NEON is a vector unit, while AMX computes on whole tiles in a single instruction. The honest answer to "how close to peak are we?" is the ratio of `packed_parallel` to `accelerate` at each size: 17.5% at 256, 21.1% at 512, 25.4% at 1024, 26.9% at 2048, and 33.0% at 4096. The gap narrows as the matrices grow, but a 3x headroom remains.

Run `cargo run --release --features accelerate -- all <size> 3` for each size in the table. Replace `all` with a stage name to time one kernel. The accelerate stage only registers when built with `--features accelerate`. The single-threaded AArch64 NEON kernel works on four adjacent 4 × 4 tiles, reusing each scalar from A across 16 columns.

The blocked stage reuses the NEON kernel across 256-deep K panels, 64-row A panels, and 256-column B panels. The 64 KiB A panel targets L1 data cache and the 256 KiB B panel targets L2. At 1024 the extra traversals cost more than they save.

The packed stage copies eight A rows and eight B columns into contiguous micro-panels in depth order. Each step of its 8 × 8 kernel loads two vectors from each buffer. Timings include allocation and packing.

The packed parallel stage splits output rows among scoped threads. Each worker owns its packing buffers and finishes whole 8-row tiles. Its time includes spawning and joining the workers.
