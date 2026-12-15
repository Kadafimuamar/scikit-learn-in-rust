//! Compare kernel evaluation with exact small-integer dot products, using
//! the same values in dense, CSR and mixed storage. Includes zero rows.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{Matrix, csr::Features, metrics::pairwise::Kernel};
use std::collections::BTreeMap;

mod paired;

#[derive(Parser)]
#[command(about = "Compare dense, CSR and mixed cosine kernels on matched inputs.")]
struct Args {
    /// Rows on the left. The right side has twice as many rows.
    #[arg(long, default_value_t = 256)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

const WIDTH: usize = 128;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    sparse_data: bool,
    sparse_left: bool,
    sparse_right: bool,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    kernel: Phase,
    max_abs_error: f64,
    expected_sha256: String,
}

fn data(rows: usize, sparse: bool, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((rows, WIDTH), |(i, _)| {
        if i % 251 == 0 || (sparse && rng.random_range(0..16) != 0) {
            0.
        } else {
            rng.random_range(-8..=8) as f64
        }
    })
}

fn worker(job: Job) -> Result<Trial> {
    let left = data(job.rows, job.sparse_data, 42);
    let right = data(2 * job.rows, job.sparse_data, 43);
    let to_csr = |a: &Matrix| Features::from(a).to_csr().map_err(Error::msg);
    let x = job.sparse_left.then(|| to_csr(&left)).transpose()?;
    let y = job.sparse_right.then(|| to_csr(&right)).transpose()?;
    let a = x
        .as_ref()
        .map_or_else(|| Features::from(&left), Features::from);
    let b = y
        .as_ref()
        .map_or_else(|| Features::from(&right), Features::from);
    let (kernel, k) = measure(left.nrows() * right.nrows(), job.repeats, || {
        Kernel::Cosine.matrix(a, b).map_err(Error::msg)
    })?;
    // With 128 coordinates of magnitude at most eight, the sums are
    // exact in f64. Compute this independent reference after profiling.
    let lengths = |x: &Matrix| {
        x.rows()
            .into_iter()
            .map(|row| row.dot(&row).sqrt())
            .collect::<Vec<_>>()
    };
    let u = lengths(&left);
    let v = lengths(&right);
    let mut digest = Sha256::new();
    let mut max_abs_error = 0_f64;
    ensure!(k.dim() == (u.len(), v.len()));
    for ((i, j), &dot) in left.dot(&right.t()).indexed_iter() {
        let norm = u[i] * v[j];
        let expected = if norm == 0. { 0. } else { dot / norm };
        let error = (k[[i, j]] - expected).abs();
        ensure!(error <= 1e-12, "cosine error {error} at ({i},{j})");
        max_abs_error = max_abs_error.max(error);
        digest.update(expected.to_le_bytes());
    }
    Ok(Trial {
        kernel,
        max_abs_error,
        expected_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (16..=2_048).contains(&args.rows),
        "expected 16–2048 query rows"
    );
    let dense = Job {
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
        sparse_data: false,
        sparse_left: false,
        sparse_right: false,
    };
    let mut cases = vec![dense];
    for sparse_left in [false, true] {
        for sparse_right in [false, true] {
            cases.push(Job {
                sparse_data: true,
                sparse_left,
                sparse_right,
                ..dense
            });
        }
    }
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &cases,
        serde_json::json!({"width":WIDTH, "seeds":[42,43]}),
        |build, round, job, result: &Trial| {
            let layout = (job.sparse_left, job.sparse_right);
            let first = digests
                .entry(job.sparse_data)
                .or_insert_with(|| result.expected_sha256.clone());
            ensure!(*first == result.expected_sha256, "reference matrix changed");
            println!(
                "{build} round {round} sparse data={} CSR {layout:?}: {:.3} ms, max error {:.3e}",
                job.sparse_data, result.kernel.median_ms, result.max_abs_error
            );
            Ok(())
        },
    )
}
