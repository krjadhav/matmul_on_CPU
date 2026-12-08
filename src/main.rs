use std::{env, hint::black_box, process::ExitCode, time::Instant};

#[cfg(target_arch = "aarch64")]
mod neon;
const N: usize = 1024;
type Row = [f32; N];
type Kernel = fn(&[Row], &[Row], &mut [Row]);

// Each column traversal of B steps across N floats in memory.
fn naive(a: &[Row], b: &[Row], c: &mut [Row]) {
    for (left, output) in a.iter().zip(c) {
        for (col, value) in output.iter_mut().enumerate() {
            for (k, right) in b.iter().enumerate() {
                *value += left[k] * right[col];
            }
        }
    }
}

// Finish a dot product before writing the output element.
fn register(a: &[Row], b: &[Row], c: &mut [Row]) {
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

fn reordered(a: &[Row], b: &[Row], c: &mut [Row]) {
    for (left, output) in a.iter().zip(c) {
        for (&scalar, right) in left.iter().zip(b) {
            update(output, scalar, right);
        }
    }
}

// Reuse a short panel of B across every output row before advancing.
const DEPTH: usize = 16;

fn tiled(a: &[Row], b: &[Row], c: &mut [Row]) {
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

fn parallel(a: &[Row], b: &[Row], c: &mut [Row]) {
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
const _: () = assert!(N.is_multiple_of(TILE));

const STAGES: &[(&str, Kernel)] = &[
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
];

fn input(mut state: u32) -> Vec<Row> {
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
fn reference(a: &[Row], b: &[Row]) -> Vec<Row> {
    let columns: Vec<Row> = (0..N).map(|j| std::array::from_fn(|k| b[k][j])).collect();
    a.iter()
        .map(|row| std::array::from_fn(|j| row.iter().zip(&columns[j]).map(|(x, y)| x * y).sum()))
        .collect()
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let stage = args.next().unwrap_or_else(|| "all".into());
    let names = STAGES.iter().map(|s| s.0).collect::<Vec<_>>().join("|");
    let usage = format!("Usage: matmul_on_cpu [all|{names}] [positive sample count]");
    if stage == "--help" || stage == "-h" {
        println!("{usage}");
        return Ok(());
    }
    let samples: usize = args
        .next()
        .unwrap_or_else(|| "3".into())
        .parse()
        .map_err(|_| usage.clone())?;
    if samples == 0
        || args.next().is_some()
        || (stage != "all" && !STAGES.iter().any(|s| s.0 == stage))
    {
        return Err(usage);
    }
    let (a, b) = (input(7), input(19));
    let expected = reference(&a, &b);
    let mut c = vec![[0.; N]; N];
    println!("{N} x {N} f32, median of {samples} timed samples after one warm-up");
    for &(name, kernel) in STAGES {
        if stage != "all" && name != stage {
            continue;
        }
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
        println!(
            "{name:12} {:9.3} ms {:9.2} GFLOP/s",
            median * 1000.,
            2. * (N as f64).powi(3) / median / 1e9
        );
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
