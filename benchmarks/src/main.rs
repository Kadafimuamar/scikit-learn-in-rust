//! Benchmark coordinator. Always launch a new worker for each (experiment, engine).
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use sklearn_bench::{Case, ENVIRONMENT, Job, Request, Worker, digits_path, interpreter, packages};
use std::{
    env, io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

mod cache;
mod native;
mod profile_scaling;
mod quality;
mod real;
mod report;
mod streams;

// Publishing is deliberately limited to the original suite. Newly added
// real-world cases always require an explicit name, even on a warm cache.
const DEFAULT_SUITE: &[Case] = &[
    Case::Ridge,
    Case::Logistic,
    Case::Digits,
    Case::Kmeans,
    Case::Scale,
    Case::Kde,
    Case::Forest,
];

#[derive(Parser)]
#[command(
    name = "cargo xtask benchmark",
    override_usage = "cargo xtask benchmark <all|CASE> [OPTIONS]",
    about = "Compare Rust and scikit-learn. 'all' runs the seven default cases; public datasets require an explicit name and a verified cache."
)]
struct Args {
    #[arg(value_enum)]
    case: Option<Case>,
    /// Timed calls per phase, after one memory-profiled warm-up.
    #[arg(long, default_value = "7")]
    repeats: NonZeroUsize,
    /// Worker budget for Rayon, BLAS, OpenMP and forest jobs.
    #[arg(long, default_value = "1")]
    threads: NonZeroUsize,
    #[arg(long, default_value_t = 42)]
    seed: u32,
    /// Cap synthetic splits at 2,048/256 or use a 1,000-row public training prefix.
    #[arg(long)]
    quick: bool,
    /// Training rows for scale (1,000–2,000,000), covertype, year, online SGD or images. Test rows stay fixed.
    #[arg(long, conflicts_with_all=["quick", "publish"])]
    train_rows: Option<NonZeroUsize>,
    /// Stream updates for online classifiers or Rust Ridge on year or taxi (taxi defaults to 8,192).
    #[arg(long)]
    batch_rows: Option<NonZeroUsize>,
    /// Average HIGGS or SUSY SGD iterates. See the scikit-learn 1.10 intercept caveat in BENCHMARKS.md.
    #[arg(long)]
    average: bool,
    /// Use just the first eight SUSY detector features, without the derived ten.
    #[arg(long)]
    low_level: bool,
    /// Write the HTML, Markdown, CSV and JSON reports here.
    #[arg(long, value_name = "DIR")]
    output: Option<PathBuf>,
    /// Refresh the playbook snapshot from a full run.
    #[arg(long, conflicts_with_all=["case","quick"])]
    publish: bool,
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(status.success(), "{command:?} failed: {status}");
    Ok(())
}

fn environment(needs_digits: bool) -> Result<PathBuf> {
    let python = env::current_dir()?.join(interpreter());
    if !python.is_file() || !Path::new(ENVIRONMENT).join("pyvenv.cfg").is_file() {
        run(Command::new("uv")
            .args([
                "venv",
                "--quiet",
                "--no-project",
                "--allow-existing",
                "--python",
                "3.12",
            ])
            .arg(ENVIRONMENT))?;
    }
    let mut install = Command::new("uv");
    install
        .args(["pip", "install", "--quiet", "--python"])
        .arg(&python)
        .args(["-r", "benchmarks/requirements.txt"]);
    run(&mut install)?;
    if needs_digits && !digits_path().is_file() {
        // A package's version metadata alone cannot tell uv whether a
        // bundled dataset was lost. Repair only the affected wheel.
        run(install.args(["--reinstall-package", "scikit-learn", "--no-cache"]))?;
        ensure!(
            digits_path().is_file(),
            "missing scikit-learn digits dataset after reinstall: {}",
            digits_path().display()
        );
    }
    Ok(python)
}

fn prepare(needs_digits: bool) -> Result<PathBuf> {
    let python = environment(needs_digits)?;
    run(
        Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .env("PYO3_PYTHON", &python)
            .args([
                "build",
                "--release",
                "--quiet",
                "--locked",
                "-p",
                "sklearn-bench",
                "--features",
                "reference",
                "--bin",
                "sklearn-reference",
            ]),
    )?;
    Ok(env::current_exe()?.with_file_name(format!("sklearn-reference{}", env::consts::EXE_SUFFIX)))
}

fn reference_env(cmd: &mut Command) -> Result<()> {
    cmd.env("PYTHONPATH", packages().canonicalize()?)
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONHOME");
    // uv-managed Linux interpreters keep libpython outside the loader's
    // default search path. Resolve the venv symlink to its installation.
    #[cfg(target_os = "linux")]
    {
        let python = interpreter().canonicalize()?;
        let prefix = python.ancestors().nth(2).context("missing Python prefix")?;
        let mut libs = vec![prefix.join("lib")];
        if let Some(paths) = env::var_os("LD_LIBRARY_PATH") {
            libs.extend(env::split_paths(&paths));
        }
        cmd.env("LD_LIBRARY_PATH", env::join_paths(libs)?);
    }
    Ok(())
}

fn limit_threads(command: &mut Command, threads: usize) {
    for key in [
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ] {
        command.env(key, threads.to_string());
    }
}

fn reference_tests() -> Result<()> {
    let mut cmd = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.env("PYO3_PYTHON", environment(false)?).args([
        "test",
        "--locked",
        "-p",
        "sklearn-bench",
        "--features",
        "reference",
    ]);
    if let Some(test) = env::args().nth(2) {
        cmd.args(["--test", &test]);
    }
    reference_env(&mut cmd)?;
    limit_threads(&mut cmd, 1);
    // Some tests temporarily capture upstream warning categories.
    run(cmd.args(["--", "--ignored", "--test-threads=1"]))
}

fn worker(request: &Request, reference: Option<&Path>) -> Result<Worker> {
    let mut command = if let Some(path) = reference {
        let mut cmd = Command::new(path);
        reference_env(&mut cmd)?;
        cmd
    } else {
        let mut cmd = Command::new(env::current_exe()?);
        cmd.arg("__worker");
        cmd
    };
    invoke(&mut command, request)
}

fn invoke<T: serde::de::DeserializeOwned>(command: &mut Command, request: &Request) -> Result<T> {
    limit_threads(command, request.job.threads);
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), request)?;
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "{:?} worker exited with {}",
        request.job.case,
        out.status
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn main() -> Result<()> {
    if env::args().nth(1).as_deref() == Some("streams") {
        return streams::run(env::args().skip(1));
    }
    if env::args().nth(1).as_deref() == Some("profile-neighbors") {
        cache::MNIST.verify()?;
        environment(true)?;
        return real::profile_neighbors::run();
    }
    if env::args().nth(1).as_deref() == Some("profile-histogram") {
        return real::profile_histogram::run();
    }
    if env::args().nth(1).as_deref() == Some("profile-mlp") {
        return real::profile_mlp::run();
    }
    if env::args().nth(1).as_deref() == Some("__mlp") {
        return real::profile_mlp::worker();
    }
    if env::args().nth(1).as_deref() == Some("profile-pca") {
        return real::profile_pca::run();
    }
    if env::args().nth(1).as_deref() == Some("__pca") {
        return real::profile_pca::worker();
    }
    if env::args().nth(1).as_deref() == Some("profile-stacking") {
        return real::profile_stacking::run();
    }
    if env::args().nth(1).as_deref() == Some("profile-scaling") {
        return profile_scaling::run();
    }
    if env::args().nth(1).as_deref() == Some("__scaling") {
        return profile_scaling::worker();
    }
    if env::args().nth(1).as_deref() == Some("__stacking") {
        return real::profile_stacking::worker();
    }
    if env::args().nth(1).as_deref() == Some("reference") {
        return reference_tests();
    }
    if env::args().nth(1).as_deref() == Some("dataset") {
        return cache::command(env::args().skip(2));
    }
    if env::args().nth(1).as_deref() == Some("__worker") {
        let job = serde_json::from_reader(io::stdin())?;
        serde_json::to_writer(io::stdout().lock(), &native::run(&job)?)?;
        return Ok(());
    }
    let args = Args::parse();
    let online = args.case.is_some_and(Case::online);
    ensure!(
        !args.low_level || args.case == Some(Case::Susy),
        "--low-level requires susy"
    );
    ensure!(
        !args.average || matches!(args.case, Some(Case::Higgs | Case::Susy)),
        "--average requires higgs or susy"
    );
    if args.case.is_some_and(Case::criteo) {
        ensure!(
            args.batch_rows
                .is_none_or(|n| n.get() <= sklearn_bench::criteo::MAX_BATCH_ROWS),
            "Criteo batches support up to {} rows",
            sklearn_bench::criteo::MAX_BATCH_ROWS
        );
    }
    let prefix = args.case.is_some_and(Case::prefix);
    ensure!(
        args.batch_rows.is_none()
            || online
            || args.case == Some(Case::Year)
            || args.case.is_some_and(Case::taxi),
        "--batch-rows requires year, taxi or online SGD"
    );
    if let Some(rows) = args.train_rows {
        let max = args
            .case
            .and_then(Case::train_limit)
            .context("--train-rows requires scale, covertype, year, online SGD or images")?;
        ensure!(
            (1000..=max).contains(&rows.get()),
            "expected 1000..={max} training rows"
        );
    }
    if let Some(dataset) = args.case.and_then(real::source) {
        ensure!(
            !args.quick || prefix,
            "{} uses a fixed split; omit --quick",
            dataset.id
        );
        dataset.verify()?;
    }
    let label = args
        .case
        .map(|c| c.to_possible_value().unwrap().get_name().to_string())
        .unwrap_or_else(|| "all".into());
    let out = args
        .output
        .unwrap_or_else(|| Path::new("target/benchmarks").join(label));
    report::prepare_output(&out)?;
    let reference = prepare(matches!(args.case, None | Some(Case::Digits)))?;
    let mut results = Vec::new();
    let mut versions = None;
    let cases = args
        .case
        .as_ref()
        .map_or(DEFAULT_SUITE, std::slice::from_ref);
    for &case in cases {
        let (name, model, _, mut train, mut test, features) = case.spec();
        if let Some(rows) = args.train_rows {
            train = rows.get();
        } else if args.quick && prefix {
            train = 1000;
        } else if args.quick && case != Case::Digits {
            train = train.min(2048);
            test = test.min(256);
        }
        let mut job = Job {
            case,
            train,
            test,
            features: if args.low_level { 8 } else { features },
            seed: args.seed,
            threads: args.threads.get(),
            repeats: args.repeats.get(),
            average: online.then_some(args.average),
            batch_rows: args
                .batch_rows
                .map(NonZeroUsize::get)
                .or_else(|| (online || case.taxi()).then_some(sklearn_bench::BATCH_ROWS)),
        };
        let (prepared, preparation) = if real::source(case).is_some() {
            let ((data, elapsed), baseline, peak) = sklearn_bench::profile(|| {
                let start = std::time::Instant::now();
                let data = real::prepare(&mut job)?.context("missing public dataset inputs")?;
                Ok((data, start.elapsed()))
            })?;
            let stats = report::Preparation::new(&job, &data.targets, elapsed, baseline, peak);
            (Some(data), Some(stats))
        } else {
            (None, None)
        };
        eprintln!(
            "{name} · {model} · {} train / {} test × {}",
            job.train, job.test, job.features
        );
        let request = Request {
            job,
            prepared: prepared.as_ref().map(|p| p.dir.path().to_owned()),
        };
        let (rust, python) = if results.len().is_multiple_of(2) {
            (worker(&request, None)?, worker(&request, Some(&reference))?)
        } else {
            let python = worker(&request, Some(&reference))?;
            (worker(&request, None)?, python)
        };
        let job = request.job;
        versions = python.versions.clone();
        let (scores, comparison) = quality::compare(
            &job,
            prepared.as_ref(),
            &rust.predictions,
            &python.predictions,
        )?;
        results.push(report::Experiment::new(
            job,
            rust,
            python,
            scores,
            comparison,
            preparation,
        ));
    }
    report::write(
        &out,
        args.publish,
        args.quick,
        versions.context("missing reference versions")?,
        results,
    )
}
