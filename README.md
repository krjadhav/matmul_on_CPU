# Matrix multiplication on the CPU in Rust

At 1024 × 1024, the simplest Rust loop took 1.01 seconds to multiply two matrices on an Apple M3 Max. Changing the loop order brought that down to 73 ms. Packing the inputs for ARM NEON and splitting the output rows across threads cut it to 3.25 ms. This benchmark lets you run each kernel on the same single-precision inputs and compare it with Apple's Accelerate library on macOS.

## Run a benchmark

From the repository root, run a small comparison with Cargo and a current stable Rust toolchain.

```sh
cargo run --release -- all 256 3
```

The arguments select the stage, the number of rows in each square matrix, and the number of timed samples. They default to `all 1024 3`. Choose a size of 256, 512, 1024, 2048, or 4096 and a positive sample count. Use `cargo run --release -- --help` to list the stages available on your platform.

On macOS, enable Accelerate to include the library comparison. To collect all five sizes, start with a fresh CSV path. The runner appends one row per stage and size.

```sh
for size in 256 512 1024 2048 4096; do
  MATMUL_CSV=my-sweep.csv cargo run --release --features accelerate -- all "$size" 3
done
```

## What changes in each kernel?

| Stage | How it computes the product |
| --- | --- |
| `naive` | Computes one output element at a time, walking down a column of the row-major right matrix. |
| `register` | Accumulates each dot product in a local variable and writes the result once. |
| `reordered` | Multiplies one value from the left matrix across a contiguous row of the right matrix. |
| `tiled` | Reuses 16 rows of the right matrix across all output rows before advancing. |
| `parallel` | Distributes 256 × 256 output tiles among up to eight workers. |
| `neon` | Uses ARM vector instructions to update four rows and 16 columns together. |
| `blocked` | Reuses the NEON kernel within 256-deep panels spanning 64 left-hand rows and 256 right-hand columns. |
| `packed` | Copies groups of eight rows and eight columns into contiguous buffers so an 8 × 8 NEON kernel can read both inputs sequentially. |
| `packed_parallel` | Divides output rows among scoped threads. Each worker packs its own inputs and finishes whole 8-row tiles. |
| `accelerate` | Calls Apple's single-precision matrix multiply, `cblas_sgemm`, on the same row-major inputs. |

The first five stages run on all supported architectures. The four explicit NEON stages require AArch64. The Accelerate stage requires macOS and the `accelerate` feature. [Portable kernels and benchmark runner](src/main.rs) · [NEON kernels](src/neon.rs) · [Accelerate binding](src/accelerate.rs)

## What changed as the matrices grew?

At 256 rows, all three single-threaded NEON kernels reached at least 91 GFLOP/s. At 4096 rows, the basic NEON kernel fell to 12 GFLOP/s. Blocking recovered throughput to 65 GFLOP/s, and the packed kernel sustained 100 GFLOP/s including the time to allocate and fill its buffers.

![Single-thread throughput across five matrix sizes. Packed stays near 100 GFLOP/s while blocked falls to 65 and neon falls to 12 at 4096 rows.](assets/m3-max-neon.png)

With threads, the packed kernel reached 898 GFLOP/s at 4096 rows, about 33% of Accelerate's 2725 GFLOP/s. The table gives the v0.11.0 measurements on an M3 Max with 10 performance cores and four efficiency cores. Background load varied during the sweep and was higher at 256 rows. [Download the measurements, including elapsed milliseconds](assets/m3-max-v0.11.csv)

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

The runner skips the first four stages at 4096 to keep the sweep practical. Dashes mark those skipped measurements.

## How the runner times and checks each stage

Each stage gets one warm-up followed by three timed samples in the recorded sweep. The runner clears the output before starting the clock and reports the median kernel time. Threaded stages include worker startup and join time. Throughput counts two floating-point operations per multiply-add, or `2 × N³` operations for two square matrices of side `N`.

After every run, the runner checks every output element against an independent scalar dot product. The deterministic inputs are small multiples of 1/8, so their products and sums are exactly representable in `f32` at every supported size. Input generation, reference computation, and result checking all happen outside the timed region.
