# CPU Matrix Multiplication

Apple’s Accelerate library can multiply two 1024 × 1024 matrices of single-precision floats in 0.726 ms on my M3 Max. That’s a little over two billion floating-point operations in less than a millisecond. How hard is it to recreate performance that’s roughly similar using Rust?

I started with three nested loops. They took 1.045 seconds. As of v0.11.0, my fastest version takes **3.27 ms**, about 319 times as fast. I’m still curious about the time I spend copying the inputs. The fastest version actually allocates two extra buffers per worker, which gave me a question to take back to [kjmalloc](https://github.com/krjadhav/kjmalloc), the allocator I’ve been writing in Rust.

### Calculating total FLOPs

For simplicity, let’s assume both matrices are square. For each entry of our N × N result matrix, we have to perform a dot product between a row vector and a column vector, both of length N.

![Row 1 of A and column 3 of B meet at entry C[1, 3].](assets/dot.svg)

For the highlighted entry I start with zero, multiply the first number in the green row by the first number in the orange column and add the result to my running sum. By the time I get to the end of the row I’ve done six multiplications and six additions. I’ve filled in one square.

There are N rows, N columns and N multiply-adds per dot product. Counting a multiplication and an addition as two floating-point operations gives **2N³ FLOPs**. At N = 1024 that works out to 2,147,483,648 FLOPs.

### Running on a physical machine

I ran this on 16 December 2026 on a MacBook Pro with an Apple M3 Max, 36 GiB of unified memory and macOS 15.8.2. I used Rust 1.94.1 (LLVM 21.1.8) and Cargo’s release profile.

```sh
cargo run --release --features accelerate -- all 1024 3
```

The arguments are the kernel, the side length and the number of timed samples. With no arguments the [runner](src/main.rs) uses those same defaults. The first five kernels are portable. The four explicit NEON kernels need AArch64, and the Accelerate comparison needs macOS and the feature flag. I can also run just one kernel, for example `cargo run --release -- tiled 512 5`.

I used the same two matrices for every implementation. Each contains 1,048,576 four-byte floats, so that’s 8 MiB of input and another 4 MiB for the result. Dividing the operation count by Accelerate’s median time of 0.725584 ms gives **2,959.66 GFLOP/s**.

I had to be a little careful about what I timed. The runner clears C, starts the clock, calls the kernel and stops the clock. It checks every entry of C after the warm-up and after each timed call. I took the median of three timed calls. That includes any packing, thread creation and joining the kernel does.

For the check, I transpose B once and compute the dot products separately. The inputs are multiples of 1/8 between −1 and 7/8. Every product is a multiple of 1/64. Even if I added 4,096 ones, the sum in units of 1/64 would only be 262,144. That fits comfortably in the precision of an `f32`. It’s why I can compare the answers exactly here, even when I change the order of the additions.

### How can a single instruction do eight FLOPs?

On my Mac I call the single-precision matrix multiplication function in [Apple’s BLAS library](https://developer.apple.com/documentation/accelerate/blas), `cblas_sgemm`. The [Rust binding](src/accelerate.rs) passes both matrices in row-major order, with neither transposed. BLAS computes αAB + βC. I set α to one and β to zero, which gives me AB.

What I wanted to figure out first was how many operations I could do with one instruction in my own loop. An Arm NEON register holds 128 bits. That’s four 32-bit floats side by side. A vector fused multiply-add can multiply all four by the same number and add the products to four running sums. Four multiplications and four additions give me eight FLOPs in one instruction.

There’s a catch. If I keep adding to the same sum, the next addition has to wait for the result of the previous one. The sum for the next column, though, is independent. I can work on several columns while I’m waiting. This was the first place where I could see what instruction-level parallelism had to do with matrix multiplication.

I was tempted to divide the BLAS result by the core count and clock speed. I don’t know which cores Accelerate used, what frequency they ran at or which instructions did the work. The number I can compare directly is the time it took to produce the same matrix.

### Trying to recreate this performance from scratch

The part I wanted to learn was how much difference it makes where the numbers are in memory. Doubling N gives me four times as much input and eight times as much arithmetic. How often do I have to fetch the same input again?

On this machine, `sysctl hw.cachelinesize hw.perflevel0 hw.perflevel1` reported 128-byte cache lines and two kinds of cores.

| Cores | L1 data cache per core | L2 cache | Cores sharing each L2 |
| --- | ---: | ---: | ---: |
| 10 performance | 128 KiB | 16 MiB | 5 |
| 4 efficiency | 64 KiB | 4 MiB | 4 |

Here’s where I ended up at 1024 × 1024. I’ve separated the single-threaded loops from the ones that start workers because I tried two different ways of splitting up the work.

![Median milliseconds for all ten kernels at 1024, on a logarithmic scale.](assets/times.svg)

### Naive implementation

I started with a basic nested for-loop. The [naive implementation](src/main.rs#L11-L19) takes a row of A, picks a column of B and walks down that column, adding each product to the same entry of C.

I hard-code the matrix dimensions by making N a const generic. The runner picks one of five compiled sizes at runtime. That gives the compiler a little more information than I give BLAS, and it also lets me get away with some convenient assumptions later. For instance, every row divides evenly into groups of 16 floats.

Compiled in release mode, this takes 1,044.99 ms. Another straightforward change was to perform the inner dot product in a local variable and only write out the result once the dot product is finished.

That’s the [register version](src/main.rs#L22-L32). It took 1,004.01 ms. I’d expected a bigger difference from taking so many writes out of the Rust loop. Of course, counting assignments in the source doesn’t tell me how many stores the compiler actually emits. And I was still reading B in exactly the same order.

### Cache-aware implementation

Multidimensional matrices are represented in memory using a strided representation. Here I store each matrix as a vector of rows. Iterating through a single row by incrementing the column results in sequential memory access.

![In a three-by-five row-major matrix the second row starts five floats after the first.](assets/layout.svg)

Normally, the processor loads data from memory using fixed-size cache lines. On this Mac a line holds 32 floats. If I start at the beginning of a line in A, the fetch for the first entry brings in the next 31 floats as well.

However, for matrix B, I walk down the rows. The first two entries I want are B[0, 0] and B[1, 0]. They’re 4,096 bytes apart.

![The first five addresses in column zero of B are separated by a full row each.](assets/stride.svg)

By the time I reach the bottom I’ve touched 1,024 different lines of B. That’s 128 KiB of cache lines to read 4 KiB of numbers. On a performance core that takes up the entire L1 data cache, before I’ve left any room for A or C. And now I want B[0, 1], right next to the very first number I fetched. I can see why that’s awkward even without knowing how many of those accesses missed in L1.

To fix this, I [reordered the two innermost loops](src/main.rs#L36-L48). I pick one entry of A and multiply it by every entry in the corresponding row of B, adding the products to a row of C.

![A single green value multiplies a contiguous orange row and updates the blue row of partial sums.](assets/rows.svg)

The improvement was quite spectacular, bringing runtime down to **76.21 ms**, about 13 times as fast as the register version. The inner loop now walks through B and C sequentially. The large jump comes when I finish an output row and go back to the first row of B. In exchange, I now have a whole row of partial sums to keep track of.

Looking at the compiled output with `otool -tvV target/release/matmul_on_cpu`, I found four consecutive `fmla.4s` instructions between the loads and stores in the reordered loop. Each updates four columns, so the loop handles 16 columns at a time. I hadn’t written any NEON instructions yet.

I’d also changed the expression to [`f32::mul_add`](https://doc.rust-lang.org/std/primitive.f32.html#method.mul_add), which rounds the fused result once. The timing measures both changes together. I can’t put the entire speedup down to the order of the loops.

### Tiling

The jump back to the beginning of B bothered me. I’ve just read 4 MiB to compute one output row. For the next row I need exactly the same 4 MiB, in exactly the same order. Could I use the first few rows again sooner? That’s the idea behind tiling, sometimes also called cache blocking.

I found it easier to picture with two 6 × 6 matrices and a toy cache that fits 36 floats. All of B would fit if I had the cache to myself. But I also need a row of A and a row of C. If I reserve 12 places for those, there’s room for just four rows of B.

![A six-row sweep of B compared with two separate sweeps of three rows each.](assets/reuse.svg)

Suppose I always throw out the oldest row of B when I need room for a new one. After the first sweep I have rows 2, 3, 4 and 5. Reading row 0 evicts row 2. Reading row 1 evicts row 3. By the time I want row 2 again, I’ve just thrown it out!

What if I stop halfway down B? I can use the first three rows to compute half of every dot product in C. Only when I’ve done that for all six output rows do I fetch the last three rows of B.

![The first three columns of A multiply the top half of B. The remaining columns and bottom half finish all 36 sums.](assets/passes.svg)

I still do all six multiplications for each entry. I’ve just split the middle loop into two parts and moved the choice of which half to use outside the row loop. Now the same three rows of B fit in the space I set aside for four.

In the [Rust implementation](src/main.rs#L51-L62) I use 16 rows at a time. At N = 1024, the numbers I need for one output row in one pass are

- 16 entries of A, or 64 bytes
- 16 rows of B, or 64 KiB
- one row of C, or 4 KiB.

I reuse those 64 KiB of B across 1,024 output rows. Then I move down another 16 rows and start at the top of C again. That’s 64 passes over C. I hadn’t appreciated that the price of reusing B sooner was coming back to C so often.

Picking the tile size turned out to be less straightforward than the toy example suggests. I don’t control which cache lines get evicted or even which kind of core I run on. At 1024 the runtime went from 76.21 to 59.10 ms. At 2048, those same 16 rows of B alone take up 128 KiB. The two versions took 583.71 and 585.08 ms respectively. I couldn’t see a benefit there.

### Tiling on multiple dimensions

Just as we tiled the inner dimension, we can also tile the rows and columns. Each new dimension that we tile on allows us to make the working set of our inner loops smaller while introducing extra overhead.

I started with a much smaller question. Once I have four consecutive values from B in a register, how many times can I use them before I load another four?

In [`neon`](src/neon.rs#L14-L49), I take four rows of A at a time. I can multiply the same vector from B by one number from each of those four rows. That gives me four vectors of partial sums. I do this for four neighbouring vectors of B, so I’m working on a 4 × 16 rectangle of C.

![The 4 by 16 and 8 by 8 kernels each keep sixteen groups of four partial sums. Each group is one vector.](assets/vectors.svg)

For each step along the inner dimension I load 16 values from B and four from A. With [`vfmaq_n_f32`](https://doc.rust-lang.org/stable/core/arch/aarch64/fn.vfmaq_n_f32.html) I can update all 64 sums in 16 vector multiply-adds. I keep the sums in registers until I’ve gone all the way down B. This took 26.24 ms on one thread.

That sounds like a good deal until I look at the addresses again. At 1024 I’m using 64 bytes from a row of B and then stepping forward 4,096 bytes to get the next 64. When I get back to the top to do the next 16 columns I’d quite like the other half of the first cache line to still be there.

The [blocked version](src/neon.rs#L51-L67) stops after 256 steps. It takes 64 rows of A and 256 columns of B at a time. A 64 × 256 piece of A takes 64 KiB, a 256 × 256 piece of B takes 256 KiB and the corresponding piece of C takes 64 KiB. Inside that rectangle I use the same 4 × 16 calculation. At 1024 this shaved about two milliseconds off the runtime.

Then I tried something that seemed a little backwards. What if I copied both inputs first?

The [packed version](src/neon.rs#L75-L151) takes eight values from the same column of A and puts them next to one another. It follows those with eight values from the next column. For B it takes eight consecutive values from a row, immediately followed by eight from the next row. Now I can walk forward eight floats at a time in both buffers.

Each group of eight from A multiplies every one of the eight from B. That gives me the 8 × 8 square on the right in the picture. It still takes 16 vectors to hold the sums. I’ve changed both the layout and the shape of the calculation. Including the time to allocate and fill the buffers, it took 20.16 ms.

![Single-thread GFLOP/s for the plain, blocked and packed NEON loops as N doubles from 256 to 4096.](assets/scaling.svg)

### Multithreaded matrix multiplication

One way to divide the work among threads without the need to communicate partial sums is by partitioning the rows and columns. It took me a moment to see why the dimension I’d tiled first was the one I didn’t want to split between workers.

If I gave one thread the first three rows of B in the 6 × 6 example and another thread the last three, they’d both produce half of every answer. Someone would have to add the two matrices together. If I give them three rows of C each, they can both read all of B and finish their own answers independently.

![At 1024, the tiled version gives two 256 by 256 tiles to each worker. The packed version divides C into thirteen horizontal strips.](assets/workers.svg)

In [`parallel`](src/main.rs#L64-L98) I split both the rows and columns into chunks of 256, giving me 16 pieces of work at 1024. I divide those among eight [scoped threads](https://doc.rust-lang.org/std/thread/fn.scope.html). Each gets its own mutable slices of C and uses the 16-row panels from the tiled loop. The runtime went from 59.10 to 11.85 ms.

At 256 × 256 there’s only one tile to hand out. I still build the list of slices, start a thread and wait for it. That version took 1.27 ms against 0.83 ms for the tiled loop on its own.

In [`packed_parallel`](src/neon.rs#L153-L162) I split only the rows. With 14 available threads and 128 groups of eight rows, rounding up gives me ten groups per worker. Twelve workers take 80 rows apiece and the thirteenth takes the remaining 64. I’d assumed I was starting 14 threads until I did that division.

Every worker packs its own inputs. Even the worker with just 64 rows to do has to pack all of B. The runtime of the final implementation at 1024 was **3.27 ms**. Accelerate still managed about 4.5 times the throughput.

I ran the same comparison at all five sizes. These are GFLOP/s, so higher is faster. The runner skips the first four kernels at 4096.

| Kernel | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive` | 2.90 | 2.60 | 2.06 | 1.56 | — |
| `register` | 3.19 | 2.95 | 2.14 | 1.58 | — |
| `reordered` | 37.02 | 28.75 | 28.18 | 29.43 | — |
| `tiled` | 40.63 | 35.69 | 36.33 | 29.36 | — |
| `parallel` | 26.37 | 109.60 | 181.26 | 206.93 | 158.41 |
| `neon` | 94.68 | 101.90 | 81.84 | 43.49 | 11.80 |
| `blocked` | 97.67 | 101.95 | 88.79 | 80.25 | 65.90 |
| `packed` | 103.98 | 107.85 | 106.55 | 107.71 | 96.94 |
| `packed_parallel` | 45.99 | 526.43 | 656.30 | 733.42 | 944.98 |
| `accelerate` | 1274.19 | 2421.96 | 2959.66 | 2738.68 | 2793.91 |

I saved the [median times and throughput](assets/m3-max-v0.11.csv) with this loop. The runner appends to the file, so I used a fresh filename.

```sh
for size in 256 512 1024 2048 4096; do
  MATMUL_CSV=sweep.csv cargo run --release --features accelerate -- all "$size" 3
done
```

### Conclusion

Optimizing matrix multiplication is a fun exercise. What surprised me most was how much my answer to “Was it worth copying the inputs?” depended on which matrix I tried. At 256 the plain NEON loop took 0.354 ms and the packed loop took 0.323 ms. At 4096 the same two loops took 11.65 seconds and 1.42 seconds. Even after blocking, I was still at 2.09 seconds.

While writing this code it became apparent to me how easy it is to get lost while optimizing even a simple algorithm like matrix multiplication. I kept going back to one question. When I use a number for the second time, how much other data have I read since the first time?

I still wanted to know how much of the packed loop I spent making the copies. In a separate run of `target/release/matmul_on_cpu packed 1024 300`, I let the process run for two seconds, then used macOS `sample` for three seconds at a 1 ms interval. Of 2,569 stack samples, 2,529 landed in `neon::packed`. That includes filling the buffers and multiplying the numbers in them. The profile couldn’t separate the two. Timing the packing loops on their own would tell me more.

There’s a related question I can answer just by counting allocations. Each worker asks for 64 KiB for A and 256 KiB for B. At 1024 that’s 26 buffers totalling just over 4 MiB. The worker reuses them for every panel, then drops both when it finishes. What happens to that memory between one multiplication and the next?

That’s where I’ve got to with [kjmalloc v0.2.3](https://github.com/krjadhav/kjmalloc/tree/80a85ed751a6df4ac3048568668e18634ffe3d65), too. I started by forwarding allocations to the system allocator. Now [my arena](https://github.com/krjadhav/kjmalloc/blob/80a85ed751a6df4ac3048568668e18634ffe3d65/src/arena.rs) maps memory with `mmap` and keeps a linked list of freed blocks. It takes the first block that fits. Freeing a buffer puts it back on the list, and the arena keeps the mapping until the process exits.

I can now use kjmalloc as a Rust global allocator or load it into a C program, and I’ve added a benchmark runner for macOS and Linux. The part I’m curious about here is the single lock protecting that list. I went to some trouble to give each worker its own rows of C. With kjmalloc, those same workers would still have to take turns getting their buffers. The measurements above use Rust’s default allocator. I haven’t measured that trade-off in this multiplication yet.
