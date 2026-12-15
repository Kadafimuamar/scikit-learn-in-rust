//! End-to-end cost of the two ordered CSV commands. Generation, memory
//! sampling, result checks and segmented runs stay outside the timed calls.
use super::{bench::paired::digest, read_bounded, replay, write_new};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

pub(super) mod pairs;
mod workload;

const SIZES: [usize; 3] = [32_768, 262_144, 2_097_152];
const QUICK: [usize; 1] = [8192];
const SAMPLE: Duration = Duration::from_millis(5);
const SOURCE: &[u8] = include_bytes!("../../../cli/examples/traffic.csv");

#[derive(Args)]
pub(super) struct Settings {
    /// Execute a local sklearn-rust binary instead of reading the archive.
    #[arg(long, conflicts_with = "read")]
    cli: Option<PathBuf>,
    /// Exercise all checks on just 8,192 rows.
    #[arg(long, requires = "cli")]
    quick: bool,
    /// Save measurements in a new file.
    #[arg(long, requires = "cli")]
    output: Option<PathBuf>,
    /// Check a saved report. Defaults to docs/streams/csv-scale.json.
    #[arg(long)]
    read: Option<PathBuf>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u32,
    system: String,
    source_sha256: String,
    cli_sha256: String,
    trials: Vec<Trial>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    rows: usize,
    pause: usize,
    csv_bytes: u64,
    csv_sha256: String,
    forecast: Measurement,
    changes: Measurement,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    wall_ns: [u64; 3],
    rss_samples: usize,
    peak_bytes: Option<u64>,
    checkpoint_bytes: usize,
    checkpoint_sha256: String,
    resumed_sha256: String,
    summary: Value,
}

#[derive(Clone, Copy)]
enum Mode {
    Forecast,
    Changes,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Forecast => "forecast",
            Self::Changes => "changes",
        }
    }

    fn command(self, cli: &Path, dir: &Path, input: &str, save: &str) -> Result<Command> {
        let mut cmd = Command::new(cli);
        cmd.current_dir(dir)
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::null())
            // A file also lets the sampler wait for exit without blocking
            // on full pipes. Read all child output after the timer stops.
            .stdout(File::create_new(dir.join(format!("{save}.out")))?)
            .args([self.name(), input])
            .args([
                "--target",
                "flow",
                "--level-scale",
                "6000",
                "--change-scale",
                "120",
                "--time",
                "t",
                "--issued",
                "issued",
                "--max-gap",
                "2",
                "--score-from-row",
                "33",
                "--save",
                save,
            ]);
        match self {
            Self::Forecast => cmd.arg("--bands"),
            Self::Changes => cmd.args(["--recent", "--gaussian"]),
        };
        Ok(cmd)
    }
}

// Keep just the child's resident set. Unavailable or zero readings are
// missing, not samples at zero. Never run the sampler during wall trials.
fn memory(mut cmd: Command) -> Result<(usize, Option<u64>)> {
    let mut system = System::new();
    let mut child = cmd.spawn()?;
    let pid = Pid::from_u32(child.id());
    let mut count = 0;
    let mut peak = None;
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "memory run failed: {status}");
            break;
        }
        system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[pid]),
            true,
            ProcessRefreshKind::new().with_memory(),
        );
        if let Some(bytes) = system.process(pid).map(|p| p.memory()).filter(|&n| n > 0) {
            count += 1;
            peak = peak.max(Some(bytes));
        }
        thread::sleep(SAMPLE);
    }
    Ok((count, peak))
}

#[derive(PartialEq)]
struct Output {
    report: Value,
    state: Vec<u8>,
}

impl Output {
    fn load(dir: &Path, key: &str) -> Result<Self> {
        let summary = read_bounded(&dir.join(format!("{key}.out")), 64 * 1024)?;
        Ok(Self {
            report: serde_json::from_slice(&summary)?,
            state: read_bounded(&dir.join(key), 4 * 1024 * 1024)?,
        })
    }
}

fn measure(cli: &Path, dir: &Path, rows: usize, mode: Mode) -> Result<Measurement> {
    let forecast = matches!(mode, Mode::Forecast);
    let name = mode.name();
    let mut wall_ns = [0; 3];
    let mut full = None;
    for (i, ns) in wall_ns.iter_mut().enumerate() {
        let key = format!("{name}-{i}");
        let mut cmd = mode.command(cli, dir, "full.csv", &key)?;
        let start = Instant::now();
        let result = cmd.status()?;
        *ns = start.elapsed().as_nanos().try_into()?;
        ensure!(result.success(), "{name} trial {} failed: {result}", i + 1);
        let output = Output::load(dir, &key)?;
        if let Some(reference) = &full {
            ensure!(&output == reference, "{name} changed between trials");
        } else {
            full = Some(output);
        }
    }
    let full = full.context("missing CSV trial")?;
    let key = format!("{name}-rss");
    let (rss_samples, peak_bytes) = memory(mode.command(cli, dir, "full.csv", &key)?)?;
    ensure!(
        full == Output::load(dir, &key)?,
        "{name} changed in memory run"
    );
    let split = format!("{name}-split");
    let resumed = format!("{name}-resumed");
    ensure!(
        mode.command(cli, dir, "first.csv", &split)?
            .status()?
            .success(),
        "{name} prefix failed"
    );
    workload::check(&Output::load(dir, &split)?.report, rows / 2 + 1, forecast)?;
    ensure!(
        mode.command(cli, dir, "next.csv", &resumed)?
            .args(["--resume", &split])
            .status()?
            .success(),
        "{name} resume failed"
    );
    let continued = Output::load(dir, &resumed)?;
    ensure!(full == continued, "{name} changed across the file boundary");
    Ok(Measurement {
        wall_ns,
        rss_samples,
        peak_bytes,
        checkpoint_bytes: full.state.len(),
        checkpoint_sha256: replay::digest(&full.state),
        resumed_sha256: replay::digest(&continued.state),
        summary: full.report,
    })
}

fn record(cli: &Path, sizes: &[usize]) -> Result<Study> {
    let cli = cli
        .canonicalize()
        .context("build sklearn-rust with --release first")?;
    let cli_sha256 = digest(&cli)?;
    let mut trials = Vec::new();
    for &rows in sizes {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        workload::generate(dir, rows)?;
        let csv = dir.join("full.csv");
        trials.push(Trial {
            rows,
            pause: rows / 2 + 1,
            csv_bytes: fs::metadata(&csv)?.len(),
            csv_sha256: digest(&csv)?,
            forecast: measure(&cli, dir, rows, Mode::Forecast)?,
            changes: measure(&cli, dir, rows, Mode::Changes)?,
        });
    }
    ensure!(
        cli_sha256 == digest(&cli)?,
        "CLI binary changed during the study"
    );
    Ok(Study {
        version: 1,
        system: crate::report::system()?,
        source_sha256: replay::digest(SOURCE),
        cli_sha256,
        trials,
    })
}

fn sha256(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Measurement {
    fn check(&self, rows: usize, mode: Mode) -> Result<()> {
        ensure!(
            !self.wall_ns.contains(&0)
                && (self.rss_samples == 0) == self.peak_bytes.is_none()
                && self.peak_bytes != Some(0),
            "invalid CSV timing or RSS sample count"
        );
        ensure!(
            (1..=4 * 1024 * 1024).contains(&self.checkpoint_bytes)
                && sha256(&self.checkpoint_sha256)
                && self.checkpoint_sha256 == self.resumed_sha256,
            "inconsistent resumed checkpoint"
        );
        let s = &self.summary;
        ensure!(
            s["latest"]["issue_row"] == rows
                && s["time"] == "t"
                && s["issued"] == "issued"
                && s["target"] == "flow"
                && s["max_gap"] == 2
                && s["level_scale"] == 6000.
                && s["change_scale"] == 120.
                && s["eta"] == 0.05,
            "unexpected CSV policy or pending issue"
        );
        // The same integer checks apply to a new measurement and to the
        // recorded summaries. Neither requires re-running an estimator.
        workload::check(s, rows, matches!(mode, Mode::Forecast))
    }

    fn display(&self, mode: Mode, rows: usize) {
        let mut wall = self.wall_ns;
        wall.sort_unstable();
        let rss = self
            .peak_bytes
            .map_or_else(|| "—".into(), |n| format!("{:.2} MiB", n as f64 / 1048576.));
        println!(
            "{:<8} {:>8} rows · {:>8.2} ms · {:>9.0}/s · RSS {rss} ({} samples) · {} state bytes",
            mode.name(),
            rows,
            wall[1] as f64 / 1e6,
            rows as f64 * 1e9 / wall[1] as f64,
            self.rss_samples,
            self.checkpoint_bytes
        );
    }
}

impl Study {
    fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&read_bounded(path, 128 * 1024)?)?)
    }

    fn check(&self, sizes: &[usize]) -> Result<()> {
        ensure!(
            self.version == 1
                && !self.system.is_empty()
                && self.source_sha256 == replay::digest(SOURCE)
                && sha256(&self.cli_sha256)
                && self.trials.len() == sizes.len(),
            "unexpected CSV recording"
        );
        for (t, &n) in self.trials.iter().zip(sizes) {
            ensure!(
                t.rows == n
                    && t.pause == n / 2 + 1
                    && sha256(&t.csv_sha256)
                    && (6 * n as u64..=24 * n as u64).contains(&t.csv_bytes),
                "incorrect CSV input or pause"
            );
            t.forecast.check(n, Mode::Forecast)?;
            t.changes.check(n, Mode::Changes)?;
        }
        Ok(())
    }
}

pub(super) fn archive(root: &Path) -> Result<()> {
    let study = Study::load(&root.join("csv-scale.json"))?;
    study.check(&SIZES)?;
    let selected = Study::load(&root.join("csv-selected.json"))?;
    selected.check(&SIZES)?;
    let timings = read_bounded(&root.join("timing-fields.txt"), 64 * 1024)?;
    let log = std::str::from_utf8(&timings)?;
    for (name, hash) in [
        ("CLI A", &study.cli_sha256),
        ("CLI B", &selected.cli_sha256),
        ("Source", &study.source_sha256),
    ] {
        let expected = format!("{name} SHA-256 {hash}");
        ensure!(
            log.lines().any(|line| line == expected),
            "different {name} in CSV trials"
        );
    }
    // The paired study includes a second encoding of the middle-sized input.
    // Check both against the saved continuous and resumed runs.
    for (a, b) in study.trials.iter().zip(&selected.trials) {
        ensure!(
            a.csv_sha256 == b.csv_sha256 && a.csv_bytes == b.csv_bytes,
            "different CSV input in scaling trials"
        );
        for (before, after) in [(&a.forecast, &b.forecast), (&a.changes, &b.changes)] {
            ensure!(
                before.summary == after.summary
                    && before.checkpoint_sha256 == after.checkpoint_sha256
                    && before.checkpoint_bytes == after.checkpoint_bytes,
                "selected columns changed an answer"
            );
            if a.rows == SIZES[1] {
                let hash = replay::digest(format!("{}\n", before.summary).as_bytes());
                let expected = format!(
                    "Summary SHA-256 {hash} · checkpoint {} bytes · SHA-256 {}",
                    before.checkpoint_bytes, before.checkpoint_sha256
                );
                ensure!(
                    log.lines().filter(|&line| line == expected).count() == 2,
                    "CSV pairs and scaling runs disagree"
                );
            }
        }
    }
    ensure!(log.contains(&format!("full.csv · {} bytes · SHA-256 {}",
        study.trials[1].csv_bytes, study.trials[1].csv_sha256)) &&
        log.contains("wide.csv · 42434901 bytes · SHA-256 0c96f9e26d8b30e5343ee495cd6fac1687da9553f29274a5d11ff6a74dc2ec78"),
        "unexpected paired CSV inputs");
    // Pin the exact generated inputs without materializing the large CSVs in CI.
    for (t, (bytes, hash)) in study.trials.iter().zip([
        (
            492_994,
            "41f3dc1988837d4683bb48fbdd8bb24f7f4e5ecae7f76c1c9757de7c152abb74",
        ),
        (
            4_423_725,
            "1fa327b196dee1aabdb410a5c74d19bd04fa527130db50d5ece154950c69fa59",
        ),
        (
            39_139_908,
            "6bb756d1bbabda3705f4949f1a165455ce6d60ec8dfdf252dc3d5d5c9c82e5b4",
        ),
    ]) {
        ensure!(
            t.csv_bytes == bytes && t.csv_sha256 == hash,
            "unexpected archived scaling input"
        );
    }
    Ok(())
}

pub(super) fn run(args: Settings) -> Result<()> {
    let report = if let Some(cli) = args.cli {
        if let Some(path) = &args.output {
            ensure!(!path.try_exists()?, "choose a new CSV report path");
        }
        record(&cli, if args.quick { &QUICK } else { &SIZES })?
    } else {
        Study::load(
            args.read
                .as_deref()
                .unwrap_or(Path::new("docs/streams/csv-scale.json")),
        )?
    };
    report.check(if report.trials.len() == 1 {
        &QUICK
    } else {
        &SIZES
    })?;
    if let Some(path) = args.output {
        write_new(&path, &report)?;
    }
    println!(
        "Repeated traffic levels · median of three processes · separate RSS run · checkpoint hashes match"
    );
    for t in report.trials {
        t.forecast.display(Mode::Forecast, t.rows);
        t.changes.display(Mode::Changes, t.rows);
    }
    Ok(())
}

#[test]
fn archived_csv_check_detects_changed_scores_and_restart_bytes() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams");
    archive(&root)?;
    let mut report = Study::load(&root.join("csv-scale.json"))?;
    let t = &mut report.trials[0];
    t.changes.summary["recent"]["scores"]["recent"]["brier"] = 0.into();
    assert!(t.changes.check(t.rows, Mode::Changes).is_err());
    t.forecast.resumed_sha256 = t.changes.checkpoint_sha256.clone();
    assert!(t.forecast.check(t.rows, Mode::Forecast).is_err());
    Ok(())
}
