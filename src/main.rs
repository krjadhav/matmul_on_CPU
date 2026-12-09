use std::{env, hint::black_box, io::Write, process::ExitCode, time::Instant};

#[cfg(all(target_os = "macos", feature = "accelerate"))]
mod accelerate;
#[cfg(target_arch = "aarch64")]
mod neon;
type Row<const N: usize> = [f32; N];
type Kernel<const N: usize> = fn(&[Row<N>], &[Row<N>], &mut [Row<N>]);

// Each column traversal of B steps across N floats in memory.
fn naive<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (left, output) in a.iter().zip(c) {
        for (col, value) in output.iter_mut().enumerate() {
            for (k, right) in b.iter().enumerate() {
                *value += left[k] * right[col];
            }
        }
    }
}

// Finish a dot product before writing the output element.
fn register<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    for (left, output) in a.iter().zip(c) {
        for (col, value) in output.iter_mut().enumerate() {
            let mut sum = 0.;
            for (k, right) in b.iter().enumerate() {
                sum += left[k] * right[col];
            }
            *value = sum;
        }
    }
}

// Both slices are contiguous, so LLVM can update several columns per instruction.
#[inline]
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

// Reuse a short panel of B across every output row before advancing.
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

const TILE: usize = 256;

fn parallel<const N: usize>(a: &[Row<N>], b: &[Row<N>], c: &mut [Row<N>]) {
    let across = N / TILE;
    // Split each row into disjoint column slices before handing tiles to workers.
    let mut tiles: Vec<Vec<&mut [f32; TILE]>> = (0..across * across)
        .map(|_| Vec::with_capacity(TILE))
        .collect();
    for (row, output) in c.iter_mut().enumerate() {
        let (parts, _) = output.as_chunks_mut::<TILE>();
        for (column_tile, part) in parts.iter_mut().enumerate() {
            tiles[(row / TILE) * across + column_tile].push(part);
        }
    }
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let batch = tiles.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (group, jobs) in tiles.chunks_mut(batch).enumerate() {
            scope.spawn(move || {
                for (offset, tile) in jobs.iter_mut().enumerate() {
                    let index = group * batch + offset;
                    let row = index / across * TILE;
                    let col = index % across * TILE;
                    for (panel, right_rows) in b.chunks(DEPTH).enumerate() {
                        for (left, output) in a[row..].iter().zip(&mut *tile) {
                            for (&scalar, right) in left[panel * DEPTH..].iter().zip(right_rows) {
                                update(&mut output[..], scalar, &right[col..col + TILE]);
                            }
                        }
                    }
                }
            });
        }
    });
}

fn stages<const N: usize>() -> &'static [(&'static str, Kernel<N>)] {
    &[
        ("naive", naive),
        ("register", register),
        ("reordered", reordered),
        ("tiled", tiled),
        ("parallel", parallel),
        #[cfg(target_arch = "aarch64")]
        ("neon", neon::neon),
        #[cfg(target_arch = "aarch64")]
        ("blocked", neon::blocked),
        #[cfg(target_arch = "aarch64")]
        ("packed", neon::packed),
        #[cfg(target_arch = "aarch64")]
        ("packed_parallel", neon::packed_parallel),
        #[cfg(all(target_os = "macos", feature = "accelerate"))]
        ("accelerate", accelerate::accelerate),
    ]
}

fn input<const N: usize>(mut state: u32) -> Vec<Row<N>> {
    (0..N)
        .map(|_| {
            std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 28) as i32 - 8) as f32 / 8.0
            })
        })
        .collect()
}

// All inputs are multiples of 1/8 and small enough for exact f32 sums.
// Transpose B once so the independent reference uses contiguous dot products.
fn reference<const N: usize>(a: &[Row<N>], b: &[Row<N>]) -> Vec<Row<N>> {
    let columns: Vec<Row<N>> = (0..N).map(|j| std::array::from_fn(|k| b[k][j])).collect();
    a.iter()
        .map(|row| std::array::from_fn(|j| row.iter().zip(&columns[j]).map(|(x, y)| x * y).sum()))
        .collect()
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let stage = args.next().unwrap_or_else(|| "all".into());
    let names = stages::<1024>()
        .iter()
        .map(|s| s.0)
        .collect::<Vec<_>>()
        .join("|");
    let usage = format!(
        "Usage: matmul_on_cpu [all|{names}] [256|512|1024|2048|4096] [positive sample count]"
    );
    if stage == "--help" || stage == "-h" {
        println!("{usage}");
        return Ok(());
    }
    let size = args
        .next()
        .unwrap_or_else(|| "1024".into())
        .parse::<usize>()
        .map_err(|_| usage.clone())?;
    let samples = args
        .next()
        .unwrap_or_else(|| "3".into())
        .parse::<usize>()
        .map_err(|_| usage.clone())?;
    if samples == 0
        || args.next().is_some()
        || (stage != "all" && !stages::<1024>().iter().any(|s| s.0 == stage))
    {
        return Err(usage);
    }
    match size {
        256 => benchmark::<256>(&stage, samples),
        512 => benchmark::<512>(&stage, samples),
        1024 => benchmark::<1024>(&stage, samples),
        2048 => benchmark::<2048>(&stage, samples),
        4096 => benchmark::<4096>(&stage, samples),
        _ => Err(usage),
    }
}

fn benchmark<const N: usize>(stage: &str, samples: usize) -> Result<(), String> {
    const { assert!(N > 0 && N.is_multiple_of(TILE)) };
    let mut selected = stages::<N>()
        .iter()
        .copied()
        .filter(|&(name, _)| {
            if stage != "all" && name != stage {
                return false;
            }
            if N > 2048 && matches!(name, "naive" | "register" | "reordered" | "tiled") {
                println!("Skipping {name} at {N}: scalar stages are capped at 2048.");
                return false;
            }
            true
        })
        .peekable();
    if selected.peek().is_none() {
        return Ok(());
    }
    // Opt in when collecting a sweep so ordinary runs leave the results intact.
    let mut csv = env::var_os("MATMUL_CSV")
        .map(|path| -> std::io::Result<_> {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            if file.metadata()?.len() == 0 {
                writeln!(file, "stage,size,gflops,ms,samples")?;
            }
            Ok(file)
        })
        .transpose()
        .map_err(|e| format!("Opening results CSV: {e}"))?;
    let (a, b) = (input(7), input(19));
    let expected = reference(&a, &b);
    let mut c = vec![[0.; N]; N];
    println!("{N} x {N} f32, median of {samples} timed samples after one warm-up");
    for (name, kernel) in selected {
        let mut times = Vec::new();
        for sample in 0..=samples {
            c.fill([0.; N]);
            let start = Instant::now();
            kernel(black_box(&a), black_box(&b), black_box(&mut c));
            let elapsed = start.elapsed().as_secs_f64();
            if c != expected {
                return Err(format!("Incorrect result from {name}"));
            }
            if sample > 0 {
                times.push(elapsed);
            }
        }
        times.sort_unstable_by(f64::total_cmp);
        let median = (times[(samples - 1) / 2] + times[samples / 2]) / 2.;
        let ms = median * 1000.;
        let gflops = 2. * (N as f64).powi(3) / median / 1e9;
        println!("{name:12} {ms:9.3} ms {gflops:9.2} GFLOP/s");
        if let Some(file) = &mut csv {
            writeln!(file, "{name},{N},{gflops:.2},{ms:.6},{samples}")
                .map_err(|e| format!("Writing results CSV: {e}"))?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
