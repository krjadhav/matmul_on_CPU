# Matrix multiplication on the CPU in Rust

Multiplying two 1024 × 1024 f32 matrices with the most obvious Rust loop takes about a second on an Apple M3 Max. Ten kernels later, each adding one optimization, the same multiplication takes 3.25 ms: 310× faster, within 26% of Apple's Accelerate library. Every kernel in between is in this repo, timed and verified, so you can see exactly what each idea bought.

Here is the whole journey at 1024 × 1024:

| Stage | What it adds | GFLOP/s | % of Accelerate |
| --- | --- | ---: | ---: |
| `naive` | Three nested loops, one output element at a time | 2.13 | 0.1% |
| `register` | Accumulate the dot product in a local variable | 2.19 | 0.1% |
| `reordered` | Broadcast one value of A across a contiguous row of B | 29.24 | 1.1% |
| `tiled` | Reuse a 16-row panel of B across every output row | 36.22 | 1.4% |
| `parallel` | Distribute 256 × 256 output tiles across threads | 199.22 | 7.7% |
| `neon` | One 4 × 16 register tile, ARM NEON fused multiply-add | 87.25 | 3.4% |
| `blocked` | Block the NEON kernel across L1/L2-sized panels | 85.63 | 3.3% |
| `packed` | Copy micro-panels into contiguous buffers first | 101.38 | 3.9% |
| `packed_parallel` | Split output rows across all cores | 661.37 | 25.4% |
| `accelerate` | Apple's `cblas_sgemm` | 2600.25 | 100.0% |

![GFLOP/s per kernel at 1024 × 1024, log scale.](assets/m3-max-gflops-per-stage.png)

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

## The kernels, one optimization at a time

### 1. `naive`: walk the output in storage order

```rust
fn naive<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (left, output) in a.iter().zip(c) {
        for (col, value) in output.iter_mut().enumerate() {
            for (k, right) in b.iter().enumerate() {
                *value += left[k] * right[col];
            }
        }
    }
}
```

This is the loop everyone writes first: for each row of A, for each column of B, accumulate the dot product. It is also a worst case for the memory system. All matrices are row-major, so the inner loop walks down a column of B with a stride of N floats. Every multiply touches a new cache line, and at 1024 the 4 MiB right matrix evicts itself long before any column finishes. Result: 2.13 GFLOP/s.

### 2. `register`: finish each dot product before writing

```rust
let mut sum = 0.;
for (k, right) in b.iter().enumerate() {
    sum += left[k] * right[col];
}
*value = sum;
```

Holding the accumulator in a local variable removes a read-modify-write of the output element on every iteration. It helps a little (2.19 GFLOP/s), but the inner loop still strides down a column of B, so the memory problem remains.

### 3. `reordered`: make the inner loop contiguous

```rust
fn update(output: &mut [f32], scalar: f32, right: &[f32]) {
    for (value, &x) in output.iter_mut().zip(right) {
        *value = scalar.mul_add(x, *value);
    }
}

fn reordered<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (left, output) in a.iter().zip(c) {
        for (&scalar, right) in left.iter().zip(b) {
            update(output, scalar, right);
        }
    }
}
```

Swap the inner two loops: take one scalar from A and multiply it across an entire contiguous row of B, accumulating into the output row. Now the inner loop reads two dense slices and writes one, so LLVM vectorizes it into fused multiply-adds over full rows and the hardware prefetcher can run ahead. This single change is worth 13×: 29.24 GFLOP/s. Nothing about the arithmetic changed; only the order in which memory is touched.

### 4. `tiled`: keep a panel of B hot

```rust
const DEPTH: usize = 16;

fn tiled<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (panel, right_rows) in b.chunks(DEPTH).enumerate() {
        let start = panel * DEPTH;
        for (left, output) in a.iter().zip(&mut *c) {
            for (&scalar, right) in left[start..].iter().zip(right_rows) {
                update(output, scalar, right);
            }
        }
    }
}
```

In `reordered`, every output row sweeps all of B per panel, so a fresh 16-row slice of B streams through the cache for each row of A. Process a 16-row panel of B against *every* row of A before advancing, and that 64 KiB panel stays hot in L2 while it is reused N times. Throughput rises to 36.22 GFLOP/s.

### 5. `parallel`: hand out independent tiles

```rust
let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
std::thread::scope(|scope| {
    for (group, jobs) in tiles.chunks_mut(batch).enumerate() {
        scope.spawn(move || { /* ...same tiled inner loop... */ });
    }
});
```

Every output tile of 256 × 256 elements is independent, so the kernel splits C into tiles and gives each worker a disjoint set. Scoped threads borrow the inputs directly, with no `Arc` and no cloning. At 1024 there are only 16 tiles for 8 workers, yet throughput still reaches 199.22 GFLOP/s.

### 6. `neon`: one 4 × 16 register tile

```rust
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
```

The scalar `tiled` kernel leaves vectorization to LLVM. This kernel takes charge: it holds a 4 × 16 tile of C entirely in sixteen NEON registers, loads four vectors from a row of B, broadcasts each scalar from four rows of A, and issues one fused multiply-add per (row, vector) pair. Every vector load of B feeds four FMAs, so sixteen FMAs issue for every four vector loads. Single-threaded throughput reaches 87.25 GFLOP/s at 1024.

### 7. `blocked`: match the loops to the cache hierarchy

```rust
const KC: usize = 256;
const MC: usize = 64;
const NC: usize = 256;

for (p, right) in b.as_chunks::<KC>().0.iter().enumerate() {
    for col_base in (0..N).step_by(NC) {
        for (rows, out) in a.chunks(MC).zip(c.chunks_mut(MC)) {
            // ...micro-kernel over the panel...
        }
    }
}
```

The NEON kernel still streams whole rows of B. Blocking partitions the computation into panels sized for the caches: 256-deep K panels, 64 rows of A, 256 columns of B. Each panel is small enough to stay resident while the micro-kernel sweeps it. At 1024 this is a wash (85.63 GFLOP/s), but it buys the kernel a much longer runway as matrices grow.

### 8. `packed`: copy first, compute second

```rust
for (a, b) in left
    .as_chunks::<PACK_MR>().0.iter()
    .zip(right.as_chunks::<PACK_NR>().0)
{
    let b0 = vld1q_f32(b.as_ptr());
    let b1 = vld1q_f32(b.as_ptr().add(4));
    for group in 0..2 {
        let x = vld1q_f32(a.as_ptr().add(4 * group));
        // lo[r] = vfmaq_laneq_f32::<r>(lo[r], b0, x);
        // hi[r] = vfmaq_laneq_f32::<r>(hi[r], b1, x);
    }
}
```

Even blocked, the micro-kernel reads A with a stride and B through row pointers. Packing rewrites both operands first: eight rows of A become one contiguous micro-panel laid out k-major, and eight columns of B become another. The inner loop above then consumes both inputs strictly sequentially, issuing sixteen FMAs for every four vector loads. The packing pass costs memory bandwidth, and at 1024 the net gain looks small (101.38 GFLOP/s). The payoff shows up at 4096, where the unpacked NEON kernel has fallen to 12 GFLOP/s and the packed one still holds 100.

### 9. `packed_parallel`: rows across cores

```rust
let rows = a.len().div_ceil(PACK_MR).div_ceil(workers) * PACK_MR;
std::thread::scope(|scope| {
    for (left, output) in a.chunks(rows).zip(c.chunks_mut(rows)) {
        scope.spawn(move || packed(left, b, output));
    }
});
```

Split the rows of A into contiguous chunks, rounded to whole 8-row micro-tiles, and run the full packed kernel on each chunk. Every worker packs and computes its own slice, so there is no synchronization inside the loop and no shared write buffer. At 4096 rows this reaches 898.18 GFLOP/s across 14 cores.

### 10. `accelerate`: the library ceiling

The final stage calls Apple's single-precision GEMM, `cblas_sgemm`, through a thin FFI binding on the same row-major inputs. On the M3 Max it runs on the AMX matrix coprocessor rather than the NEON units, so it marks the hardware ceiling rather than a better software kernel: 2600.25 GFLOP/s at 1024, and 2725.26 at 4096.

## What changed as the matrices grew?

The full sweep, measured on an M3 Max with 10 performance cores and four efficiency cores:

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

The runner skips the first four stages at 4096 to keep the sweep practical; dashes mark those skipped measurements. [Download the measurements, including elapsed milliseconds](assets/m3-max-v0.11.csv)

![Throughput of every kernel across five matrix sizes, log scale. packed_parallel climbs with size while neon falls off a cliff; accelerate flattens near 2.8 TFLOP/s.](assets/m3-max-gflops-vs-size.png)

![Speedup over the naive loop for every kernel and size.](assets/m3-max-speedup-heatmap.png)

### Single-threaded NEON hits the cache wall

The single-threaded kernels tell the cache story most clearly. At 256 rows the plain NEON kernel already reaches 91 GFLOP/s. As B outgrows the per-core L2, it collapses to 12.06 GFLOP/s at 4096. Blocking recovers most of the loss (65.21), and packing holds a flat ~100 GFLOP/s at every size, including the time to allocate and fill its buffers.

![Single-thread throughput across five matrix sizes. Packed stays near 100 GFLOP/s while blocked falls to 65 and neon falls to 12 at 4096 rows.](assets/m3-max-neon.png)

## Three things that surprised us

**Accelerate plateaus near 2.75 TFLOP/s, not the folklore 3+.** The library climbs from 1333 GFLOP/s at 256 to 2778 at 2048, then stops growing (2725 at 4096). Apple's AMX documentation, reverse-engineered by the community, describes a tile working set of 64 KiB per matrix per core; once each tile is replayed often enough to saturate the unit, more repetitions buy nothing. For `cblas_sgemm` at fp32 on the M3 Max, ~2.8 TFLOP/s is the honest ceiling.

**A 77% "regression" at 4096 was contention, not a cache cliff.** An earlier sweep measured `packed_parallel` at 507 GFLOP/s at 4096 and we nearly blamed the 192 MiB working set. That run happened while five other compiler processes were active. Re-run on a quiet machine, the same kernel reached 898 GFLOP/s. The lesson costs nothing: benchmark on an idle machine, or at least record the load, before believing a cliff.

**Blocking and packing widen the gap as matrices grow.** The distance between the plain NEON kernel and the packed parallel one grows from 2.6× at 256 rows to 74× at 4096. The optimizations that look optional at small sizes, where everything fits in cache, are exactly the ones that decide throughput at large sizes.

![packed_parallel at 4096 against the theoretical 10-core NEON peak and the measured Accelerate ceiling.](assets/m3-max-peak-utilisation.png)

With threads, the packed kernel reached 898 GFLOP/s at 4096 rows, about 33% of Accelerate's 2725 GFLOP/s and 69% of the theoretical 10-core NEON peak of ~1300 GFLOP/s (four FMA lanes × four floats × two FLOPs × 4.05 GHz per core).

## How the runner times and checks each stage

Each stage gets one warm-up followed by three timed samples in the recorded sweep. The runner clears the output before starting the clock and reports the median kernel time. Threaded stages include worker startup and join time. Throughput counts two floating-point operations per multiply-add, or `2 × N³` operations for two square matrices of side `N`.

After every run, the runner checks every output element against an independent scalar dot product. The deterministic inputs are small multiples of 1/8, so their products and sums are exactly representable in `f32` at every supported size. Input generation, reference computation, and result checking all happen outside the timed region.

The first five stages run on all supported architectures. The four explicit NEON stages require AArch64. The Accelerate stage requires macOS and the `accelerate` feature. [Portable kernels and benchmark runner](src/main.rs) · [NEON kernels](src/neon.rs) · [Accelerate binding](src/accelerate.rs)
