//! Fixed sparse events in two packings. Width changes where the features
//! land, not the values, labels, number of stored entries or arrival order.
use super::{SEED, StdRng};
use anyhow::{Error, Result, ensure};
use rand::{Rng, SeedableRng};
use sklearn_rust::{Vector, csr::CsrMatrix};

pub const WIDTHS: [usize; 3] = [64, 4096, 65536];
pub const STORED: usize = 16;
pub const BATCH: usize = 64;
pub const ROWS: usize = 2048;
pub type Block = (CsrMatrix, Vector);

pub fn events(width: usize, size: usize) -> Result<Vec<Block>> {
    ensure!(
        WIDTHS.contains(&width) && matches!(size, 1 | BATCH),
        "unsupported sparse workload"
    );
    let span = width / STORED;
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut blocks = Vec::new();
    for _ in 0..(BATCH + ROWS) / size {
        let mut indices = Vec::with_capacity(size * STORED);
        let mut values = Vec::with_capacity(size * STORED);
        let mut labels = Vector::zeros(size);
        for label in &mut labels {
            let start = values.len();
            for band in 0..STORED {
                // The span is a power of two. One draw per band gives
                // distinct, ordered coordinates with no rejection sampling.
                indices.push(band * span + (rng.random::<u32>() as usize & (span - 1)));
                values.push(rng.random_range(-1.0..1.));
            }
            *label = 0.25 + values[start] - 0.5 * values[start + 1] + rng.random_range(-0.02..0.02);
        }
        let offsets = (0..=size).map(|i| i * STORED).collect();
        let x = CsrMatrix::new((size, width), offsets, indices, values).map_err(Error::msg)?;
        blocks.push((x, labels));
    }
    Ok(blocks)
}
