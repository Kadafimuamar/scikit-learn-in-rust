//! Compare frozen DictVectorizer wrappers using one extension. Sparse
//! queries exercise a wide vocabulary; the dense control has 16 columns.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::PyReadonlyArray2;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PyString},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use std::{collections::BTreeMap, path::PathBuf};

mod binding;
mod paired;

const WRAPPER: &[u8] = include_bytes!("../../python/sklearn_rust/feature_extraction.py");
const HOLDOUT: usize = 16_385;
const SEED: u64 = 174;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    extension: PathBuf,
    #[arg(long, default_value_t = 65_536)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    width: usize,
    sparse: bool,
    repeats: usize,
    extension: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    package_sha256: String,
    wrapper_sha256: String,
    inputs_and_values_sha256: String,
    known_entries: usize,
}

#[derive(Default)]
struct Expected {
    offsets: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

fn records<'py>(
    py: Python<'py>,
    rows: usize,
    width: usize,
    train: bool,
    digest: &mut Sha256,
) -> Result<(Bound<'py, PyList>, Expected)> {
    let names: Vec<_> = (0..=width)
        .map(|j| PyString::new(py, &format!("sensor-{j:04}")))
        .collect();
    let mut rng = StdRng::seed_from_u64(SEED + u64::from(!train));
    let data = PyList::empty(py);
    let mut expected = Expected::default();
    expected.offsets.push(0);
    let block = width / 4;
    for i in 0..rows {
        let row = PyDict::new(py);
        // Disjoint ranges mean no collisions. Some queries have no
        // known sensors, and every ninth one names an unseen sensor.
        if train || i % 17 != 0 {
            for group in 0..4 {
                let j = group * block
                    + if train && i < block {
                        i
                    } else {
                        rng.random_range(0..block)
                    };
                let value = rng.random_range(1..=1024) as f64 / 64.;
                row.set_item(&names[j], value)?;
                digest.update(j.to_le_bytes());
                digest.update(value.to_le_bytes());
                if !train {
                    expected.indices.push(j);
                    expected.values.push(value);
                }
            }
        }
        if !train {
            if i % 9 == 0 {
                row.set_item(&names[width], -1.)?;
                digest.update(width.to_le_bytes());
            }
            expected.offsets.push(expected.values.len());
        }
        digest.update(i.to_le_bytes());
        data.append(row)?;
    }
    Ok((data, expected))
}

fn worker(job: Job) -> Result<Trial> {
    binding::with_module(
        &job.extension,
        "feature_extraction.py",
        WRAPPER,
        |py, lib, package_sha256| {
            let mut digest = Sha256::new();
            let (x, _) = records(py, job.rows, job.width, true, &mut digest)?;
            let (q, expected) = records(py, HOLDOUT, job.width, false, &mut digest)?;
            let class = lib.getattr("DictVectorizer")?;
            let opts = PyDict::new(py);
            opts.set_item("sparse", job.sparse)?;
            if job.sparse {
                py.import("scipy.sparse")?;
            }
            let (fit, model) = measure(job.rows, job.repeats, || {
                Ok(class.call((), Some(&opts))?.call_method1("fit", (&x,))?)
            })?;
            let (transform, z) = measure(HOLDOUT, job.repeats, || {
                Ok(model.call_method1("transform", (&q,))?)
            })?;
            let shape: (usize, usize) = z.getattr("shape")?.extract()?;
            ensure!(shape == (HOLDOUT, job.width));
            if job.sparse {
                ensure!(z.getattr("format")?.eq("csr")?);
                ensure!(z.getattr("indptr")?.extract::<Vec<usize>>()? == expected.offsets);
                ensure!(z.getattr("indices")?.extract::<Vec<usize>>()? == expected.indices);
                ensure!(z.getattr("data")?.extract::<Vec<f64>>()? == expected.values);
            } else {
                let z: PyReadonlyArray2<'_, f64> = z.extract().map_err(PyErr::from)?;
                for (i, row) in z.as_array().rows().into_iter().enumerate() {
                    let range = expected.offsets[i]..expected.offsets[i + 1];
                    ensure!(row.iter().filter(|&&v| v != 0.).count() == range.len());
                    for k in range {
                        ensure!(row[expected.indices[k]] == expected.values[k]);
                    }
                }
            }
            Ok(Trial {
                fit,
                transform,
                package_sha256,
                wrapper_sha256: paired::hex(Sha256::new().chain_update(WRAPPER)),
                inputs_and_values_sha256: paired::hex(digest),
                known_entries: expected.values.len(),
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((1_024..=1_000_000).contains(&args.rows));
    let jobs = [(16, false), (4096, true)].map(|(width, sparse)| Job {
        rows: args.rows,
        width,
        sparse,
        repeats: args.pairs.repeats.get(),
        extension: args.extension.clone(),
    });
    let mut package = None;
    let mut wrappers = BTreeMap::new();
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED, SEED+1], "holdout":HOLDOUT}),
        |build, round, job, t: &Trial| {
            ensure!(*package.get_or_insert_with(|| t.package_sha256.clone()) == t.package_sha256);
            let hash = wrappers.entry(build.to_owned()).or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(*hash == t.wrapper_sha256);
            if let (Some(a), Some(b)) = (wrappers.get("baseline"), wrappers.get("current")) {
                ensure!(a != b, "identical dictionary wrappers");
            }
            let control = controls.entry(job.width).or_insert_with(|| t.inputs_and_values_sha256.clone());
            ensure!(*control == t.inputs_and_values_sha256);
            println!("{build} round {round}, width {}: fit {:.2} ms, transform {:.2} ms ({:.2} MiB peak)",
                     job.width, t.fit.median_ms, t.transform.median_ms, t.transform.peak_mib);
            Ok(())
        },
    )
}
