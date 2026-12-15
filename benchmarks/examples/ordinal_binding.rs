//! Compare list and array entry points through the same compiled encoder.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray2};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::Matrix;
use std::{collections::BTreeMap, path::PathBuf};

mod binding;
mod paired;

const WRAPPER: &[u8] = include_bytes!("../../python/sklearn_rust/preprocessing.py");
const WIDTH: usize = 8;
const HOLDOUT: usize = 65_537;
const SEED: u64 = 164;

#[derive(Parser)]
struct Args {
    /// Path to the compiled extension shared by both workers.
    #[arg(long)]
    extension: PathBuf,
    #[arg(long, default_value_t = 262_144)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    missing: bool,
    repeats: usize,
    extension: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    package_sha256: String,
    wrapper_sha256: String,
    inputs_and_codes_sha256: String,
    missing_codes: usize,
    unknown_codes: usize,
}

fn width(j: usize) -> usize {
    1 << (j + 1)
}

fn data(rows: usize, train: bool, missing: bool) -> Matrix {
    let mut rng = StdRng::seed_from_u64(SEED + u64::from(!train));
    Matrix::from_shape_fn((rows, WIDTH), |(i, j)| {
        // Cover the vocabulary once, then sample independently. Held-out
        // queries include one unseen level and NaNs even in complete columns.
        let count = width(j);
        let code = if train && i < count {
            i
        } else {
            if missing && (!train || j % 2 == 0) && rng.random_ratio(1, 8) {
                return f64::NAN;
            }
            rng.random_range(0..count + usize::from(!train))
        };
        code as f64 * 0.25 - 8.
    })
}

fn worker(job: Job) -> Result<Trial> {
    binding::with_module(
        &job.extension,
        "preprocessing.py",
        WRAPPER,
        |py, lib, package_sha256| {
            let x = data(job.rows, true, job.missing);
            let query = data(HOLDOUT, false, job.missing);
            let mut digest = Sha256::new();
            for value in x.iter().chain(&query) {
                digest.update(value.to_le_bytes());
            }
            let x = x.into_pyarray(py);
            let q = query.into_pyarray(py);
            let class = lib.getattr("OrdinalEncoder")?;
            let options = PyDict::new(py);
            options.set_item("handle_unknown", "use_encoded_value")?;
            options.set_item("unknown_value", -1)?;
            let (fit, model) = measure(job.rows, job.repeats, || {
                Ok(class.call((), Some(&options))?.call_method1("fit", (&x,))?)
            })?;
            let (transform, output) = measure(HOLDOUT, job.repeats, || {
                Ok(model.call_method1("transform", (&q,))?)
            })?;
            let codes: PyReadonlyArray2<'_, f64> = output.extract().map_err(PyErr::from)?;
            let codes = codes.as_array();
            let query = q.readonly();
            let query = query.as_array();
            ensure!(codes.dim() == query.dim());
            let (mut missing_codes, mut unknown_codes) = (0, 0);
            for ((i, j), &v) in query.indexed_iter() {
                let code = codes[[i, j]];
                let index = (v + 8.) * 4.;
                if v.is_nan() && j % 2 == 0 {
                    ensure!(code.is_nan(), "lost a missing value");
                    missing_codes += 1;
                } else if v.is_nan() || index == width(j) as f64 {
                    ensure!(code == -1., "lost an unknown category");
                    unknown_codes += 1;
                } else {
                    ensure!(code == index, "wrong ordinal index");
                }
                digest.update(code.to_le_bytes());
            }
            Ok(Trial {
                fit,
                transform,
                package_sha256,
                wrapper_sha256: paired::hex(Sha256::new().chain_update(WRAPPER)),
                inputs_and_codes_sha256: paired::hex(digest),
                missing_codes,
                unknown_codes,
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=1_000_000).contains(&args.rows),
        "expected 1,000–1,000,000 training rows"
    );
    let jobs = [false, true].map(|missing| Job {
        rows: args.rows,
        missing,
        repeats: args.pairs.repeats.get(),
        extension: args.extension.clone(),
    });
    let mut package = None;
    let mut wrappers = BTreeMap::new();
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED, SEED+1], "features":WIDTH, "holdout":HOLDOUT}),
        |build, round, job, t: &Trial| {
            ensure!(*package.get_or_insert_with(|| t.package_sha256.clone()) == t.package_sha256,
                    "shared package changed");
            let wrapper = wrappers.entry(build.to_owned()).or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(*wrapper == t.wrapper_sha256, "wrapper changed within a build");
            if let (Some(a), Some(b)) = (wrappers.get("baseline"), wrappers.get("current")) {
                ensure!(a != b, "identical preprocessing wrappers");
            }
            let first = controls.entry(job.missing).or_insert_with(|| t.inputs_and_codes_sha256.clone());
            ensure!(*first == t.inputs_and_codes_sha256, "inputs or codes changed");
            println!("{build} round {round}, missing={}: fit {:.2} ms ({:.2} MiB peak), transform {:.2} ms",
                     job.missing, t.fit.median_ms, t.fit.peak_mib, t.transform.median_ms);
            Ok(())
        },
    )
}
