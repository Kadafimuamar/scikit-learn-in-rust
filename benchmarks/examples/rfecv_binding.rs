//! Compare two versions of the RFECV wrapper with the same compiled Ridge.
//! Each executable freezes its own selector source at compile time.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure, packages};
use sklearn_rust::{Matrix, Vector};
use std::{fs, path::PathBuf};

mod paired;

const SELECTORS: &[u8] = include_bytes!("../../python/sklearn_rust/feature_selection.py");
const HOLDOUT: usize = 50_000;
const WIDTH: usize = 16;
const SEED: u64 = 180;

#[derive(Parser)]
#[command(about = "Compare RFECV wrappers on 16 features with five folds and step one.")]
struct Args {
    /// Compiled sklearn-rust-python cdylib shared by both workers.
    #[arg(long)]
    extension: PathBuf,
    /// Training rows, from 1,000 to 250,000.
    #[arg(long, default_value_t = 32_768)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    extension: PathBuf,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Control {
    package_sha256: String,
    ranking: Vec<usize>,
    support: Vec<bool>,
    predictions_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    selectors_sha256: String,
    control: Control,
}

fn worker(job: Job) -> Result<Trial> {
    // Isolate the import from installed wheels. Hash all shared sources,
    // including the extension; replace only feature_selection.py.
    let root = tempfile::tempdir_in("target")?;
    let package = root.path().canonicalize()?.join("sklearn_rust");
    fs::create_dir(&package)?;
    let mut shared = Sha256::new();
    let mut sources = fs::read_dir("python/sklearn_rust")?.collect::<std::io::Result<Vec<_>>>()?;
    sources.sort_by_key(|s| s.file_name());
    for source in sources {
        let name = source.file_name();
        if !source.path().extension().is_some_and(|ext| ext == "py")
            || name == "feature_selection.py"
        {
            continue;
        }
        let bytes = fs::read(source.path())?;
        shared.update(name.as_encoded_bytes());
        shared.update(&bytes);
        fs::write(package.join(name), bytes)?;
    }
    fs::write(package.join("feature_selection.py"), SELECTORS)?;
    let extension = fs::read(job.extension)?;
    shared.update(&extension);
    fs::write(
        package.join(if cfg!(windows) {
            "_native.pyd"
        } else {
            "_native.so"
        }),
        extension,
    )?;
    Python::initialize();
    Python::attach(|py| -> Result<Trial> {
        let path = py.import("sys")?.getattr("path")?;
        // The import machinery ignores non-string entries (including pathlib paths).
        for dir in [packages(), root.path().to_owned()] {
            path.call_method1("insert", (0, dir.canonicalize()?.to_string_lossy()))?;
        }
        let lib = py.import("sklearn_rust")?;
        ensure!(
            lib.getattr("__file__")?
                .extract::<PathBuf>()?
                .starts_with(&package)
        );
        let mut rng = StdRng::seed_from_u64(SEED);
        let x = Matrix::from_shape_fn((job.rows, WIDTH), |_| rng.random_range(-1.0..1.0));
        let y = Vector::from_shape_fn(job.rows, |i| {
            3. * x[[i, 0]] - 2. * x[[i, 2]]
                + x[[i, 8]]
                + 0.5 * x[[i, 13]]
                + rng.random_range(-0.25..0.25)
        });
        let (x, y) = (x.into_pyarray(py), y.into_pyarray(py));
        let cv = lib.getattr("RFECV")?;
        let ridge = lib.getattr("Ridge")?;
        let options = PyDict::new(py);
        options.set_item("min_features_to_select", 2)?;
        let (fit, model) = measure(job.rows, job.repeats, || {
            let estimator = cv.call((ridge.call0()?,), Some(&options))?;
            Ok(estimator.call_method1("fit", (&x, &y))?)
        })?;
        let mut rng = StdRng::seed_from_u64(SEED + 1);
        let query = Matrix::from_shape_fn((HOLDOUT, WIDTH), |_| rng.random_range(-1.0..1.0));
        let z = model.call_method1("transform", (query.into_pyarray(py),))?;
        let predictions: Vec<f64> = model
            .getattr("estimator_")?
            .call_method1("predict", (z,))?
            .extract()?;
        ensure!(predictions.len() == HOLDOUT && predictions.iter().all(|v| v.is_finite()));
        let mut digest = Sha256::new();
        for value in predictions {
            digest.update(value.to_le_bytes());
        }
        Ok(Trial {
            fit,
            selectors_sha256: paired::hex(Sha256::new().chain_update(SELECTORS)),
            control: Control {
                package_sha256: paired::hex(shared),
                ranking: model.getattr("ranking_")?.extract()?,
                support: model
                    .getattr("support_")?
                    .call_method0("tolist")?
                    .extract()?,
                predictions_sha256: paired::hex(digest),
            },
        })
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1000..=250_000).contains(&args.rows),
        "expected 1000–250000 rows"
    );
    let job = Job {
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
        extension: args.extension,
    };
    let mut control = None;
    args.pairs.run(
        &[job],
        serde_json::json!({"seed": SEED, "holdout": HOLDOUT, "features": WIDTH, "folds": 5, "min_features": 2, "step": 1}),
        |build, round, _, trial: &Trial| {
            let first = control.get_or_insert_with(|| trial.control.clone());
            ensure!(*first == trial.control, "package, selection or predictions changed");
            println!("{build} round {round}: {:.2} ms, {:.2} MiB extra", trial.fit.median_ms, trial.fit.extra_mib);
            Ok(())
        }
    )
}
