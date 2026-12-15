//! Compare ten separate commands with one `streams reproduce` process.
//! Both sides include copying the capture and writing the complete archive.
use crate::streams::{bench::paired::digest, read_bounded, replay, timings, trials};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    fmt::Write as _,
    fs::{self, File},
    io::Write as _,
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};
use sysinfo::{CpuRefreshKind, System};

const INPUTS: [(&str, u64); 2] = [("manifest.json", 8192), ("events.jsonl", 4 * 1024 * 1024)];
const REPORTS: [(&str, &str); 8] = [
    ("holdout", "holdout.json"),
    ("traffic", "traffic.json"),
    ("horizon", "horizon.json"),
    ("intervals", "intervals.json"),
    ("intervals", "endpoints.json"),
    ("changes", "changes.json"),
    ("recent", "recent.json"),
    ("gaussian", "gaussian.json"),
];

fn produce(exe: &Path, capture: &Path, dest: &Path, combined: bool) -> Result<()> {
    let command = |name: &str| {
        let mut cmd = Command::new(exe);
        cmd.env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .args(["streams", name])
            .arg(capture);
        cmd
    };
    if combined {
        return crate::run(command("reproduce").arg("--output").arg(dest));
    }

    fs::create_dir(dest)?;
    let copy = dest.join("capture");
    fs::create_dir(&copy)?;
    for (name, limit) in INPUTS {
        let bytes = read_bounded(&capture.join(name), limit)
            .with_context(|| format!("expected {name} in a completed capture"))?;
        File::create_new(copy.join(name))?.write_all(&bytes)?;
    }
    crate::run(
        command("replay")
            .arg("--timeline")
            .arg(dest.join("timeline.json"))
            .stdout(File::create_new(copy.join("report.json"))?),
    )?;
    crate::run(command("series").arg("--output").arg(dest.join("series")))?;
    for (name, file) in REPORTS {
        let mut cmd = command(name);
        if file == "endpoints.json" {
            cmd.arg("--endpoints");
        }
        crate::run(cmd.arg("--output").arg(dest.join(file)))?;
    }
    Ok(())
}

// Like report::system, but don't launch rustc on the measurement host.
fn machine() -> Result<String> {
    let mut host = System::new();
    host.refresh_cpu_list(CpuRefreshKind::default());
    host.refresh_memory();
    Ok(format!(
        "{} {} · {} · {} available CPUs · {:.1} GiB RAM · {}",
        System::long_os_version()
            .as_deref()
            .unwrap_or(env::consts::OS)
            .trim(),
        env::consts::ARCH,
        host.cpus()
            .first()
            .map_or("unknown CPU", |cpu| cpu.brand())
            .trim(),
        std::thread::available_parallelism()?,
        host.total_memory() as f64 / 1073741824.,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ))
}

pub(in crate::streams) fn run(capture: &Path, output: &Path) -> Result<()> {
    ensure!(
        !output.try_exists()?,
        "choose a new reproduction timing file"
    );
    let exe = env::current_exe()?;
    let hash = digest(&exe)?;
    let mut log = format!(
        "{}\nsklearn-bench SHA-256 {hash}\nRAYON_NUM_THREADS=1\n",
        machine()?
    );

    // The untimed replay requires a manifest and verifies the saved predictions.
    let scratch = tempfile::tempdir()?;
    let reference = scratch.path().join("reference");
    produce(&exe, capture, &reference, false)?;
    let saved = reference.join("capture");
    let polls = replay::Snapshot::complete(&saved)?.polls.len();
    let mut expected = Vec::new();
    for name in [
        "capture/manifest.json",
        "capture/events.jsonl",
        "capture/report.json",
        "timeline.json",
        "series/weather.csv",
        "series/traffic.csv",
        "series/bikes.csv",
        "series/sources.json",
    ]
    .into_iter()
    .chain(REPORTS.map(|(_, file)| file))
    {
        let bytes = read_bounded(&reference.join(name), 8 * 1024 * 1024)?;
        ensure!(!bytes.is_empty(), "empty reference file: {name}");
        writeln!(
            log,
            "{name} · {} bytes · SHA-256 {}",
            bytes.len(),
            replay::digest(&bytes)
        )?;
        expected.push((name, bytes));
    }

    let times = trials::collect(
        "separate commands",
        "reproduce",
        true,
        |combined| -> Result<f64> {
            let tmp = tempfile::tempdir()?;
            let dest = tmp.path().join("output");
            let start = Instant::now();
            produce(&exe, capture, &dest, combined)?;
            let ns = start.elapsed().as_nanos();
            ensure!(ns > 0, "invalid reproduction time");
            for (name, bytes) in &expected {
                let actual = read_bounded(&dest.join(name), bytes.len() as u64)
                    .with_context(|| format!("reading reproduction output: {name}"))?;
                ensure!(
                    actual == *bytes,
                    "reproduction differs from reference: {name}"
                );
            }
            for (dir, count) in [("", REPORTS.len() + 3), ("capture", 3), ("series", 4)] {
                ensure!(
                    fs::read_dir(dest.join(dir))?.count() == count,
                    "unexpected files in output/{dir}"
                );
            }
            Ok(ns as f64 / polls as f64)
        },
    )?;
    for (name, limit) in INPUTS {
        ensure!(
            read_bounded(&capture.join(name), limit)? == read_bounded(&saved.join(name), limit)?,
            "{name} changed during trials"
        );
    }
    ensure!(hash == digest(&exe)?, "sklearn-bench changed during trials");
    // The shared timing format calls the denominator a row.
    writeln!(
        log,
        "Reproduce · {polls} polls · ns/poll (one row = one poll)"
    )?;
    log.push_str(&times);
    File::create_new(output)?.write_all(log.as_bytes())?;
    timings::run(Some(output), None)
}
