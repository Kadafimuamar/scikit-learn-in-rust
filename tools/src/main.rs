//! Native project commands. The library does not depend on this workspace member.
use anyhow::{Context, Result, bail, ensure};
use std::{env, fs, path::Path, process::Command};

mod catalog;
mod chrome;
mod notebooks;
mod playbook;
mod profile_summary;
mod reliability;
mod site;
mod terrain;

const HELP: &str = "\
Usage: cargo xtask <command>

  catalog [--write]                 Compile imports and check or refresh the inventory
  site                              Stage Rust documentation and the Three.js playbook
  serve [PORT]                      Preview target/site on loopback (default 8000)
  lessons                           Run Rust lessons and check the interactive viewer
  notebooks [--write]               Run Rust notebooks and check or refresh saved charts
  live                              Compare the published playbook with this checkout
  figures [--write] [ID ...]        Export PNGs and WebP previews from the staged lab
  cover [--write]                   Render the README banner from the staged playbook
  terrain [--write]                 Check or render the initial wireframe SVG
  reliability [--write]             Check or refresh learner evidence dashboard
  proofs                            Build Lean proofs and check the evidence dashboard
  dataset list                      Show opt-in benchmark datasets and integrity pins
  dataset fetch|verify NAME         Download a dataset or check local files offline
  dataset import NAME ARCHIVE       Verify and cache a local single-file dataset
  reference [TEST]                  Check Rust predictions against pinned scikit-learn
  profile-summary FILE...           Check matched worker reports and print timing and RSS tables
  profile-histogram [OPTIONS]        Compare histogram fits and predictions on cached Adult and Bike
  profile-neighbors                 Time exact distance, selection and voting on digits and MNIST
  profile-mlp [OPTIONS]              Compare ordered MLP training on cached MNIST or Fashion-MNIST
  profile-pca [OPTIONS]              Measure centered CSR PCA on the cached Reuters RCV1 split
  profile-scaling [OPTIONS]          Check held-out sensor reconstruction with new or reused storage
  profile-stacking [OPTIONS]         Measure native stacking on the cached YearPredictionMSD split
  streams bench                     Compare short offline sensor and drift trials
  streams --help                    Capture public feeds or inspect longer experiments
  benchmark [--rows N] [--repeats N]  Time native scaling, ridge and Gaussian KDE
  benchmark all [OPTIONS]           Compare native Rust with Python scikit-learn
  benchmark CASE [OPTIONS]          Run a single comparison (see benchmark --help)";

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(status.success(), "{command:?} failed: {status}");
    Ok(())
}

fn project(name: &str, dependency: &str) -> Result<tempfile::TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("xtask-")
        .tempdir_in("target")?;
    fs::write(
        dir.path().join("Cargo.toml"),
        format!(
            r#"[workspace]
[package]
name="{name}"
version="0.0.0"
edition="2024"
[dependencies]
{dependency}
"#
        ),
    )?;
    fs::copy("Cargo.lock", dir.path().join("Cargo.lock"))?;
    fs::create_dir(dir.path().join("src"))?;
    Ok(dir)
}

// Compile as a downstream crate: a private item or an accidental dependency
// on the bindings will fail here even if the main workspace compiles.
fn external(source: &str, full: bool, test: bool) -> Result<()> {
    let features = if full { "[\"full\"]" } else { "[]" };
    let dir = project(
        "playbook_check",
        &format!(r#"scikit-learn-in-rust={{path="../..",features={features}}}"#),
    )?;
    fs::write(dir.path().join("src/lib.rs"), source)?;
    let mut cmd = cargo();
    cmd.current_dir(dir.path()).args([
        if test { "test" } else { "check" },
        "--quiet",
        "--lib",
        "--offline",
        "--target-dir",
        "..",
    ]);
    run(&mut cmd)
}

fn main() -> Result<()> {
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())?;
    fs::create_dir_all("target")?;
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["help" | "--help" | "-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["catalog"] => catalog::check(false),
        ["catalog", "--write"] => catalog::check(true),
        ["terrain"] | ["terrain", "--write"] => terrain::render(args.len() == 2),
        ["reliability"] | ["reliability", "--write"] => reliability::check(args.len() == 2),
        ["proofs"] => {
            run(Command::new("lake").arg("build"))?;
            reliability::check(false)
        }
        ["lessons"] => playbook::lessons(),
        ["notebooks"] | ["notebooks", "--write"] => {
            // Cache core dependencies before running the offline cell project.
            run(cargo().args(["check", "--quiet", "--locked", "-p", "sklearn_notebooks"]))?;
            notebooks::build(Path::new("target/notebooks"), args.len() == 2)
        }
        ["live"] => playbook::live(),
        ["cover"] | ["cover", "--write"] => playbook::cover(args.len() == 2),
        ["figures", "--write", ids @ ..] => playbook::figures(ids, true),
        ["figures", ids @ ..] => playbook::figures(ids, false),
        ["site"] => site::stage(),
        ["profile-summary", paths @ ..] => profile_summary::show(paths),
        ["serve"] | ["serve", _] => {
            let port = args.get(1).map_or(Ok(8000), |s| s.parse::<u16>())?;
            println!("Preview: {}", site::serve(port)?);
            loop {
                std::thread::park();
            }
        }
        [
            "profile-stacking" | "profile-scaling" | "profile-mlp" | "profile-pca"
            | "profile-histogram",
            ..,
        ]
        | ["dataset" | "streams", ..]
        | ["reference"]
        | ["reference", _]
        | ["profile-neighbors"] => paired(&args),
        ["benchmark", "all", flags @ ..] => paired(flags),
        ["benchmark", mode, ..] if !mode.starts_with('-') || matches!(*mode, "--help" | "-h") => {
            paired(&args[1..])
        }
        ["benchmark", flags @ ..] => run(cargo()
            .args([
                "run",
                "--release",
                "--quiet",
                "--locked",
                "--example",
                "benchmark",
                "--",
            ])
            .args(flags)),
        _ => bail!("invalid arguments\n{HELP}"),
    }
}

fn paired(flags: &[&str]) -> Result<()> {
    run(cargo()
        .args([
            "run",
            "--quiet",
            "--release",
            "--locked",
            "--package",
            "sklearn-bench",
            "--bin",
            "sklearn-bench",
            "--",
        ])
        .args(flags))
}
