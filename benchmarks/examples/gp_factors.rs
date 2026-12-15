//! Exact regression with fixed and optimized kernels. Fit once per trial;
//! measure a batch and a single request for posterior uncertainty separately.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Axis, Matrix, Vector,
    gaussian_process::{GaussianProcessRegressor, Kernel},
};
use std::collections::BTreeMap;

mod paired;

const QUERIES: usize = 257;
const SEED: u64 = 171;
const RESTARTS: usize = 2;
const STEPS: usize = 5;

#[derive(Parser)]
#[command(about = "Profile exact Gaussian process regression with three input features.")]
struct Args {
    /// Fixed RBF, a single target. Work grows cubically with row count.
    #[arg(long, default_value_t = 2048)]
    rows: usize,
    /// Two normalized targets, per-row noise, three bounded L-BFGS starts.
    #[arg(long, default_value_t = 384)]
    optimized_rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    optimize: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    batch: Phase,
    single: Phase,
    likelihood: f64,
    theta: Vec<f64>,
    rmse: Vec<f64>,
    inputs_model_predictions_sha256: String,
}

fn samples(rows: usize, targets: usize, seed: u64) -> (Matrix, Matrix) {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = Matrix::from_shape_fn((rows, 3), |_| rng.random_range(-2.0_f64..2.0));
    let y = Matrix::from_shape_fn((rows, targets), |(i, j)| {
        let signal = if j == 0 {
            x[[i, 0]].sin() + x[[i, 1]] * x[[i, 2]] * 0.25
        } else {
            12. + 3. * (x[[i, 1]] - x[[i, 0]]).cos()
        };
        signal + rng.random_range(-0.1..0.1)
    });
    (x, y)
}

fn worker(job: Job) -> Result<Trial> {
    let t = if job.optimize { 2 } else { 1 };
    let (x, y) = samples(job.rows, t, SEED);
    let noise = job
        .optimize
        .then(|| Vector::from_shape_fn(job.rows, |i| 0.005 + 0.01 * x[[i, 2]].abs()));
    let cfg = GaussianProcessRegressor {
        kernel: Some(Kernel::rbf(0.75).with_bounds(0.25, 3.)),
        optimize: job.optimize,
        normalize_y: job.optimize,
        n_restarts: if job.optimize { RESTARTS } else { 0 },
        max_iter: STEPS,
        alpha: 0.01,
        seed: SEED as u32,
        ..Default::default()
    };
    let (fit, model) = measure(job.rows, job.repeats, || {
        cfg.fit_targets(&x, &y, noise.as_ref()).map_err(Error::msg)
    })?;
    let (q, truth) = samples(QUERIES, t, SEED + 1);
    let first = q.select(Axis(0), &[0]);
    let (batch, (mean, std)) = measure(QUERIES, job.repeats, || {
        model.predict_std_targets(&q).map_err(Error::msg)
    })?;
    let (single, (m, s)) = measure(1, job.repeats, || {
        model.predict_std_targets(&first).map_err(Error::msg)
    })?;
    ensure!(mean.dim() == truth.dim() && std.dim() == truth.dim());
    ensure!(std.iter().all(|v| *v >= 0. && v.is_finite()));
    for j in 0..t {
        ensure!((mean[[0, j]] - m[[0, j]]).abs() < 1e-10);
        ensure!((std[[0, j]] - s[[0, j]]).abs() < 1e-10);
    }
    let likelihood = model.log_marginal_likelihood;
    let theta = model.kernel.theta();
    let mut digest = Sha256::new();
    for &value in x
        .iter()
        .chain(&y)
        .chain(noise.iter().flatten())
        .chain(&q)
        .chain(&truth)
        .chain(&theta)
        .chain([&likelihood])
        .chain(&model.alpha)
        .chain(&mean)
        .chain(&std)
        .chain(&m)
        .chain(&s)
    {
        ensure!(value.is_finite());
        digest.update(value.to_le_bytes());
    }
    if t == 1 {
        let (_, cov) = model.predict_cov(&q).map_err(Error::msg)?;
        for (i, &v) in cov.diag().iter().enumerate() {
            ensure!((v - std[[i, 0]].powi(2)).abs() < 1e-10);
        }
        for &v in &cov {
            ensure!(v.is_finite());
            digest.update(v.to_le_bytes());
        }
    }
    let rmse = (&mean - &truth)
        .mapv(|v| v * v)
        .mean_axis(Axis(0))
        .unwrap()
        .mapv(f64::sqrt);
    Ok(Trial {
        fit,
        batch,
        single,
        likelihood,
        theta,
        rmse: rmse.to_vec(),
        inputs_model_predictions_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((32..=8192).contains(&args.rows) && (32..=2048).contains(&args.optimized_rows));
    let jobs = [(args.rows, false), (args.optimized_rows, true)].map(|(rows, optimize)| Job {
        rows,
        optimize,
        repeats: args.pairs.repeats.get(),
    });
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED,SEED+1], "queries":QUERIES, "features":3,
            "rbf":0.75, "bounds":[0.25,3.0], "restarts":RESTARTS, "max_iter":STEPS}),
        |build, round, job, trial: &Trial| {
            let digest = &trial.inputs_model_predictions_sha256;
            let control = digests.entry(job.optimize).or_insert_with(|| digest.clone());
            ensure!(control == digest, "inputs, fit or posterior changed");
            println!(
                "{build} round {round} n={} optimize={}: fit {:.2} ms ({:.2} MiB peak), batch {:.2} ms, single {:.3} ms",
                job.rows, job.optimize, trial.fit.median_ms, trial.fit.peak_mib, trial.batch.median_ms, trial.single.median_ms
            );
            Ok(())
        },
    )
}
