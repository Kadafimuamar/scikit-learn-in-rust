//! Matched Lasso and weighted ElasticNet fits. Check the same problem at
//! two origins, using exactly representable shifts and independent queries.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Matrix, Vector,
    linear_model::{ElasticNet, Lasso},
};
use std::collections::BTreeMap;

mod paired;

const WIDTH: usize = 8;
const QUERIES: usize = 32_769;
const SEED: u64 = 170;
const SHIFT: f64 = 1e12;
const ALPHA: f64 = 0.01;
const TOL: f64 = 1e-10;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 100_000)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    weighted: bool,
    shifted: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    inputs_sha256: String,
    predictions_sha256: String,
    coefficients: Vec<f64>,
    iterations: usize,
    dual_gap: f64,
    max_slope_change: f64,
    max_prediction_change: f64,
}

fn features(n: usize, rng: &mut StdRng) -> Matrix {
    // One unit in the last place at 10^12 is 1/8192. Both problems
    // therefore contain exactly the same variation, even after shifting.
    Matrix::from_shape_fn((n, WIDTH), |_| rng.random_range(-8192..8192) as f64 / 8192.)
}

fn max_change(a: &Vector, b: &Vector) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn worker(job: Job) -> Result<Trial> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut x = features(job.rows, &mut rng);
    let y = Vector::from_shape_fn(job.rows, |i| {
        7. + x[[i, 0]] + 2. * x[[i, 1]] + 3. * x[[i, 2]] + rng.random_range(-0.1..0.1)
    });
    let w = job.weighted.then(|| {
        Vector::from_shape_fn(job.rows, |i| {
            if i % 5 == 0 {
                0.
            } else {
                rng.random_range(0.1..2.)
            }
        })
    });
    if job.shifted {
        x += SHIFT;
    }
    let train = |a: &Matrix| {
        match &w {
            None => Lasso::new().with_alpha(ALPHA).with_tol(TOL).fit(a, &y),
            Some(w) => ElasticNet::new()
                .with_alpha(ALPHA)
                .with_tol(TOL)
                .fit_with_sample_weight(a, &y, w),
        }
        .map_err(Error::msg)
    };
    let (fit, model) = measure(job.rows, job.repeats, || train(&x))?;
    let mut q = features(QUERIES, &mut StdRng::seed_from_u64(SEED + 1));
    if job.shifted {
        q += SHIFT;
    }
    let mut inputs = Sha256::new();
    for &v in x.iter().chain(&y).chain(w.iter().flatten()).chain(&q) {
        inputs.update(v.to_le_bytes());
    }
    let predictions = model.predict(&q).map_err(Error::msg)?;
    // The control is outside both the clock and the memory sampler.
    let shift = if job.shifted { -SHIFT } else { SHIFT };
    x += shift;
    q += shift;
    let control = train(&x)?;
    let other = control.predict(&q).map_err(Error::msg)?;
    ensure!(model.converged && control.converged);
    ensure!(predictions.iter().chain(&other).all(|v| v.is_finite()));
    Ok(Trial {
        fit,
        inputs_sha256: paired::hex(inputs),
        predictions_sha256: sklearn_bench::builds::hash_values(predictions.iter().copied()),
        coefficients: model.coef.to_vec(),
        iterations: model.n_iter,
        dual_gap: model.dual_gap,
        max_slope_change: max_change(&model.coef, &control.coef),
        max_prediction_change: max_change(&predictions, &other),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=2_000_000).contains(&args.rows),
        "expected 1,000–2,000,000 rows"
    );
    let jobs =
        [(false, false), (false, true), (true, false), (true, true)].map(|(weighted, shifted)| {
            Job {
                rows: args.rows,
                weighted,
                shifted,
                repeats: args.pairs.repeats.get(),
            }
        });
    let mut inputs = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    let mut ordinary = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds": [SEED, SEED+1], "queries": QUERIES, "features": WIDTH,
            "shift": SHIFT, "alpha": ALPHA, "tol": TOL, "weighted_l1_ratio": 0.5}),
        |build, round, job, t: &Trial| {
            let case = (job.weighted, job.shifted);
            let input = inputs
                .entry(case)
                .or_insert_with(|| t.inputs_sha256.clone());
            ensure!(input == &t.inputs_sha256, "different inputs");
            let output = (
                t.predictions_sha256.clone(),
                t.coefficients.clone(),
                t.iterations,
            );
            let first = outputs
                .entry((case, build.to_owned()))
                .or_insert_with(|| output.clone());
            ensure!(*first == output, "fit changed between workers");
            if !job.shifted {
                let slopes = ordinary
                    .entry(job.weighted)
                    .or_insert_with(|| t.coefficients.clone());
                ensure!(
                    slopes
                        .iter()
                        .zip(&t.coefficients)
                        .all(|(a, b)| (a - b).abs() < 1e-10),
                    "ordinary fit changed between builds"
                );
            }
            if build == "current" {
                ensure!(
                    t.max_slope_change < 1e-10 && t.max_prediction_change < 0.005,
                    "origin changed the model: slopes {}, predictions {}",
                    t.max_slope_change,
                    t.max_prediction_change
                );
            }
            println!(
                "{build} round {round}, weighted={} shifted={}: {:.2} ms, {:.2} MiB, Δcoef {:.3e}",
                job.weighted, job.shifted, t.fit.median_ms, t.fit.peak_mib, t.max_slope_change
            );
            Ok(())
        },
    )
}
