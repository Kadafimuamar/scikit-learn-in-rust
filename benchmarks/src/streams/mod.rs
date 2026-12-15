//! Explicit live collection, deterministic replay and offline streaming experiments.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime},
};

mod bench;
mod csv_scale;
mod drift;
mod feeds;
mod forecast;
mod recovery;
mod replay;
mod reproduce;
mod series;
mod soak;
mod sparse;
mod timings;
#[path = "../../../examples/online_profile/trials.rs"]
mod trials;
mod verify;
mod view;
use feeds::{FEEDS, Failure, Feed, Reading};
use forecast::{Forecast, Track};

const MAX_MINUTES: u32 = 1440;

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask streams",
    about = "Online learning experiments. Only capture uses the network."
)]
enum Command {
    /// Run short, repeatable offline trials and optionally compare with a saved baseline.
    Bench(bench::Settings),
    /// Compare single-event and 64-row SGD updates on increasingly wide CSR inputs.
    Sparse {
        /// Save the measured study to a new file.
        #[arg(long, conflicts_with = "read")]
        output: Option<PathBuf>,
        /// Review a saved study instead of measuring.
        #[arg(long)]
        read: Option<PathBuf>,
        /// Compare to an earlier study on this machine.
        #[arg(long)]
        compare: Option<PathBuf>,
    },
    /// Alternate local release binaries in A/B and B/A order. Defaults to a same-build control.
    Paired(bench::paired::Settings),
    /// Recompute a paired comparison from saved trials, without running either binary.
    Pairs { file: PathBuf },
    /// Inspect a CSV scaling run or measure a local release build of sklearn-rust.
    CsvScale(csv_scale::Settings),
    /// Compare two local CLI builds on narrow and wide ordered CSV files.
    CsvPairs {
        /// Local release sklearn-rust binary for A.
        #[arg(long)]
        baseline: PathBuf,
        /// Local release sklearn-rust binary for B and both controls.
        #[arg(long)]
        candidate: PathBuf,
        /// Save raw, balanced wall times for `streams timings --read`.
        #[arg(long)]
        output: PathBuf,
    },
    /// Recompute online example timings, including paired controls and trial order.
    Timings {
        /// Review one saved SKLEARN_PROFILE_PAIRS=1 log instead of the archived suite.
        #[arg(long)]
        read: Option<PathBuf>,
        /// Write the checked pairs and summaries to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Choose a rate using just a prefix, then check forecasts issued later.
    Holdout {
        /// A completed capture or immutable preview directory.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// Elapsed schedule minutes reserved for model selection.
        #[arg(long, default_value_t = replay::holdout::PREFIX, value_parser = clap::value_parser!(u32).range(1..1440))]
        prefix_minutes: u32,
        /// Write the split, choices and per-feed scores to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Keep every forecast fixed and leave one half hour of issues out of the score.
    Sensitivity {
        /// A completed capture or immutable preview directory.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// Write the paired scores and omission ranges to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compare a five-minute traffic feature with the original forecasts offline.
    Traffic {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First forecast issue minute to score. Earlier observations still train.
        #[arg(long, default_value_t = replay::traffic::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Save every matched forecast and the 30-minute blocks to a new file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Predict traffic and bike readings measured at least five minutes after issue.
    Horizon {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to score. Earlier observations still train.
        #[arg(long, default_value_t = replay::horizon::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Export each later forecast, including unanswered ones, to a new file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compare fixed and rolling 90% forecast bands using only answers already received.
    Intervals {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to evaluate. Keep earlier answers for calibration.
        #[arg(long, default_value_t = replay::intervals::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Explain each score with the 5% and 95% endpoint losses and directional misses.
        #[arg(long)]
        endpoints: bool,
        /// Save the selected report to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Predict whether the next traffic or bike reading will differ from the current value.
    Changes {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to evaluate. Earlier labels still train both predictors.
        #[arg(long, default_value_t = replay::changes::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Write the probabilities, outcomes and paired scores to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Predict transport changes from the last 32 answers versus the full history.
    Recent {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to score. Keep earlier answers in both histories.
        #[arg(long, default_value_t = replay::changes::recent::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Print confusion counts at each observed recent probability and two decision costs.
        #[arg(long)]
        thresholds: bool,
        /// Write the probabilities, outcomes and half-hour blocks to a new JSON file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Test Gaussian class likelihoods against full history and logistic SGD.
    Gaussian {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to score. Earlier answers still train the models.
        #[arg(long, default_value_t = replay::changes::gaussian::FROM, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Write the forecasts, scores and confident errors to a new file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Learn how much weight to give recent changes versus GaussianNB.
    Blend {
        /// A completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// First issue minute to score. The weight learns from minute 450.
        #[arg(long, default_value_t = replay::changes::blend::FROM, value_parser = clap::value_parser!(u32).range(450..1440))]
        from_minute: u32,
        /// Write the weights at issue, probabilities and paired scores to a new file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Inspect two saved bench reports without rerunning the workloads.
    Compare {
        baseline: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        require_equivalent: bool,
    },
    /// Compare two paced runs, matching whole windows when their schedules overlap.
    CompareLoad {
        baseline: PathBuf,
        candidate: PathBuf,
        /// Save the checked totals and matched-window summary to a new file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Recompute each completed load window's error from the seed, without waiting.
    CheckLoad { directory: PathBuf },
    /// Pace two builds and a copy of the second build concurrently at 1,000 rows/s each.
    Together(soak::together::Settings),
    /// Test 2,000-row bursts with paired builds and controls (32 min) or read saved trials.
    Bursts(soak::bursts::Settings),
    /// Compare one vs two sleeps at the same deadlines, or read saved trials.
    Waits {
        /// Run 32 trials (8 minutes by default) and save them in a new file.
        #[arg(long, required_unless_present = "read", conflicts_with = "read")]
        output: Option<PathBuf>,
        /// Use five-minute trials (160 minutes total) instead of 15 seconds.
        #[arg(long, conflicts_with = "read")]
        long: bool,
        /// Offer 2,000 rows every 20 ms for one minute per trial (32 minutes total).
        #[arg(long, conflicts_with_all = ["read", "long"])]
        burst: bool,
        /// Inspect an existing experiment without waiting.
        #[arg(long)]
        read: Option<PathBuf>,
    },
    /// Sample NOAA, Fintraffic and Oslo City Bike once per minute (NOAA every third minute).
    Capture {
        /// Collection window in minutes (1–1440). One poll per source for a one-minute window.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=1440))]
        minutes: u32,
        /// Continue an interrupted schedule from a checked preview. Minutes is the original total.
        #[arg(long)]
        resume: Option<PathBuf>,
        /// A new directory for the event log, SHA-256 manifest and results.
        #[arg(long)]
        output: PathBuf,
    },
    /// Check a saved stream and reproduce each prediction without network access.
    Replay {
        directory: PathBuf,
        /// Also export comparable forecasts and their targets to a new JSON file.
        #[arg(long)]
        timeline: Option<PathBuf>,
    },
    /// Print a Markdown scorecard of paired losses at the original issue cutoffs.
    Scorecard {
        /// Completed capture or immutable preview. Short recordings show fewer studies.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
    },
    /// Rebuild every observation study and CSV from one checked event log, offline.
    Reproduce {
        /// Completed capture or immutable preview extending through minute 450.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// A new directory for the recording, forecasts and studies.
        #[arg(long)]
        output: PathBuf,
    },
    /// Time ten separate processes vs one reproduction, checking every output file.
    ReproduceCost {
        /// Completed capture extending through minute 450.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// New text file for eight comparison pairs and eight controls.
        #[arg(long)]
        output: PathBuf,
    },
    /// Export accepted readings, source and issue times for `cargo ml forecast`.
    Series {
        /// Completed capture or immutable preview.
        #[arg(default_value = "docs/streams/capture")]
        directory: PathBuf,
        /// Keep observations from this zero-based scheduled minute onward.
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..1440))]
        from_minute: u32,
        /// Last scheduled minute to include, for example the minute of a checkpoint.
        #[arg(long, value_parser = clap::value_parser!(u32).range(0..1440))]
        through_minute: Option<u32>,
        /// A new directory for three CSVs and their source notes.
        #[arg(long)]
        output: PathBuf,
    },
    /// Build a self-contained local HTML lesson from a verified capture or preview.
    View {
        directory: PathBuf,
        /// A new HTML file. Open it directly in a browser; no server required.
        #[arg(long)]
        output: PathBuf,
    },
    /// Validate the saved forecasts, drift results and load accounting offline.
    Verify {
        #[arg(default_value = "docs/streams")]
        directory: PathBuf,
    },
    /// Check a read-only snapshot of complete minutes and optional paced windows.
    Preview {
        #[arg(long)]
        capture: PathBuf,
        #[arg(long)]
        paced: Option<PathBuf>,
        /// Offered rows/s for the paced run.
        #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u64).range(50..=100000))]
        rate: u64,
        /// New snapshot directory, separate from both running experiments.
        #[arg(long)]
        output: PathBuf,
    },
    /// Measure adaptation after a known coefficient change on a seeded stream.
    Drift {
        /// Compare rates 0.05 and 0.10 on the same 32 seeds (42 through 73).
        #[arg(long)]
        repeat_seeds: bool,
        /// Hold labels until each group is complete. Compare five delivery schedules.
        #[arg(long, conflicts_with = "repeat_seeds")]
        batches: bool,
        /// Compare a single error-triggered reset with continuous learning in four scenarios.
        #[arg(long, conflicts_with_all = ["repeat_seeds", "batches"])]
        alarms: bool,
        /// Save the diagnostic to a new JSON file instead of printing it.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Time a paced synthetic stream, or use --rate 0 for a short saturation run.
    Soak(soak::Settings),
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    match Command::parse_from(args) {
        Command::Bench(settings) => bench::run(settings),
        Command::Sparse {
            output,
            read,
            compare,
        } => sparse::run(output.as_deref(), read.as_deref(), compare.as_deref()),
        Command::Paired(settings) => bench::paired::run(settings),
        Command::Pairs { file } => bench::paired::review(&file),
        Command::CsvScale(settings) => csv_scale::run(settings),
        Command::CsvPairs {
            baseline,
            candidate,
            output,
        } => csv_scale::pairs::run(&baseline, &candidate, &output),
        Command::Timings { read, output } => timings::run(read.as_deref(), output.as_deref()),
        Command::Holdout {
            directory,
            prefix_minutes,
            output,
        } => replay::holdout::run(&directory, prefix_minutes, output.as_deref()),
        Command::Sensitivity { directory, output } => {
            replay::sensitivity::run(&directory, output.as_deref())
        }
        Command::Traffic {
            directory,
            from_minute,
            output,
        } => replay::traffic::run(&directory, from_minute, output.as_deref()),
        Command::Horizon {
            directory,
            from_minute,
            output,
        } => replay::horizon::run(&directory, from_minute, output.as_deref()),
        Command::Intervals {
            directory,
            from_minute,
            endpoints,
            output,
        } => replay::intervals::run(&directory, from_minute, endpoints, output.as_deref()),
        Command::Changes {
            directory,
            from_minute,
            output,
        } => replay::changes::run(&directory, from_minute, output.as_deref()),
        Command::Recent {
            directory,
            from_minute,
            thresholds,
            output,
        } => replay::changes::recent::run(&directory, from_minute, thresholds, output.as_deref()),
        Command::Gaussian {
            directory,
            from_minute,
            output,
        } => replay::changes::gaussian::run(&directory, from_minute, output.as_deref()),
        Command::Blend {
            directory,
            from_minute,
            output,
        } => replay::changes::blend::run(&directory, from_minute, output.as_deref()),
        Command::Compare {
            baseline,
            candidate,
            require_equivalent,
        } => bench::compare(&baseline, &candidate, require_equivalent),
        Command::CompareLoad {
            baseline,
            candidate,
            output,
        } => soak::comparison::run(&baseline, &candidate, output.as_deref()),
        Command::CheckLoad { directory } => soak::audit::run(&directory),
        Command::Together(settings) => soak::together::run(settings),
        Command::Bursts(settings) => soak::bursts::run(settings),
        Command::Waits {
            output,
            long,
            burst,
            read,
        } => match read {
            Some(path) => soak::waits::review(&path),
            None => soak::waits::run(&output.unwrap(), long, burst),
        },
        Command::Capture {
            minutes,
            output,
            resume,
        } => capture(minutes, &output, resume.as_deref()),
        Command::Scorecard { directory } => {
            let input = replay::Snapshot::open(&directory)?;
            print!("{}", replay::scorecard::render(&input)?);
            Ok(())
        }
        Command::Reproduce { directory, output } => reproduce::run(&directory, &output),
        Command::ReproduceCost { directory, output } => reproduce::cost::run(&directory, &output),
        Command::Replay {
            directory,
            timeline,
        } => {
            let summary = replay::evaluate(&directory)?;
            if let Some(path) = timeline {
                write_new(&path, &replay::timeline(&summary))?;
            }
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Command::Series {
            directory,
            from_minute,
            through_minute,
            output,
        } => series::export(&directory, from_minute, through_minute, &output),
        Command::Verify { directory } => verify::archive(&directory),
        Command::View { directory, output } => view::export(&directory, &output),
        Command::Preview {
            capture,
            paced,
            rate,
            output,
        } => verify::preview(&capture, paced.as_deref(), rate, &output),
        Command::Drift {
            output,
            alarms: true,
            ..
        } => drift::alarms::run(output.as_deref()),
        Command::Drift {
            output,
            batches: true,
            ..
        } => drift::batches::run(output.as_deref()),
        Command::Drift {
            output,
            repeat_seeds: true,
            ..
        } => drift::replicates::run(output.as_deref()),
        Command::Drift { output, .. } => {
            let report = drift::run()?;
            if let Some(path) = output {
                write_new(&path, &report)?;
            } else {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            Ok(())
        }
        Command::Soak(settings) => soak::run(settings),
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    system: String,
    minutes: u32,
    start_ms: i64,
    end_ms: i64,
    polls: usize,
    sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resumed: Option<Restart>,
}

#[derive(Serialize, Deserialize)]
struct Restart {
    through_minute: u32,
    prefix_polls: usize,
    prefix_sha256: String,
    resumed_ms: i64,
    start_estimated_from_first_fetch: bool,
}

#[derive(Serialize, Deserialize)]
struct Poll {
    minute: u32,
    feed: Feed,
    received_ms: i64,
    fetch_us: u64,
    reading: Result<Reading, Failure>,
    forecast: Option<Forecast>,
    rss_bytes: u64,
}

fn now_ms() -> Result<i64> {
    Ok(SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

fn rss() -> Result<u64> {
    Ok(memory_stats::memory_stats()
        .context("RSS unavailable")?
        .physical_mem as u64)
}

fn write_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut file = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer_pretty(&mut file, value)?;
    writeln!(file)?;
    file.flush()?;
    Ok(())
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds size limit",
        path.display()
    );
    Ok(bytes)
}

fn capture(minutes: u32, out: &Path, resume: Option<&Path>) -> Result<()> {
    let system = crate::report::system()?;
    let recovery::Session {
        mut tracks,
        prefix,
        resumed,
        origin,
    } = match resume {
        Some(dir) => recovery::restore(replay::Snapshot::open(dir)?, minutes, now_ms()?)?,
        None => recovery::Session::default(),
    };
    let initial = resumed.as_ref().map_or(0, |r| r.through_minute + 1);
    let mut polls = resumed.as_ref().map_or(0, |r| r.prefix_polls);
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out).context("choose a new output directory")?;
    let mut log = BufWriter::new(File::create_new(out.join("events.jsonl"))?);
    log.write_all(&prefix)?;
    log.flush()?;
    let now = now_ms()?;
    let start_ms = origin.unwrap_or(now);
    let offset = Duration::from_millis((now - start_ms).max(0) as u64);
    let start = Instant::now();
    // Some monotonic clocks stop during system sleep. A resumed laptop must
    // still respect the requested wall-clock collection window.
    let elapsed = || -> Result<Duration> {
        let wall = Duration::from_millis((now_ms()? - start_ms).max(0) as u64);
        Ok((offset + start.elapsed()).max(wall))
    };
    for minute in initial..minutes {
        let due = Duration::from_secs(60 * u64::from(minute));
        // Don't send catch-up bursts if the client is suspended or a request stalls.
        thread::sleep(due.saturating_sub(elapsed()?));
        if elapsed()? > due + Duration::from_secs(30) {
            continue;
        }
        for (track, feed) in tracks.iter_mut().zip(FEEDS) {
            if !feed.due(minute) {
                continue;
            }
            let fetch = Instant::now();
            let reading = feed.fetch();
            let fetch_us = fetch.elapsed().as_micros() as u64;
            let received_ms = now_ms()?;
            let step = track.observe(feed, reading, received_ms, now_ms)?;
            let poll = Poll {
                minute,
                feed,
                received_ms,
                fetch_us,
                reading,
                forecast: step.forecast,
                rss_bytes: rss()?,
            };
            serde_json::to_writer(&mut log, &poll)?;
            writeln!(log)?;
            log.flush()?;
            polls += 1;
            if minute == 0 || minute.is_multiple_of(60) {
                eprintln!(
                    "minute {minute} · {feed:?} · {:?} · {reading:?}",
                    step.status
                );
            }
        }
    }
    let manifest = Manifest {
        version: 1,
        system,
        minutes,
        start_ms,
        end_ms: now_ms()?,
        polls,
        sha256: replay::digest(&replay::events(out)?),
        resumed,
    };
    write_new(&out.join("manifest.json"), &manifest)?;
    let report = replay::evaluate(out)?;
    write_new(&out.join("report.json"), &report)?;
    println!("Verified {polls} polls · {}", out.display());
    ensure!(
        report.iter().all(|r| r.accepted > 0),
        "one or more sources had no usable data; see report.json"
    );
    Ok(())
}
