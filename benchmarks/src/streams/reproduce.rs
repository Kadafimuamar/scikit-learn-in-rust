//! A complete offline rerun of the observation studies. Check input and
//! compute every result before creating the destination directory.
use super::{
    replay::{self, Snapshot, changes, holdout, horizon, intervals, traffic},
    series, write_new,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{fs, io::Write, path::Path};

pub(super) mod cost;

fn json(value: &impl Serialize) -> Result<Vec<u8>> {
    // Keep the field order, indentation and newline of the separate commands.
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub(super) fn reports(
    input: &Snapshot,
    public_archive: bool,
) -> Result<[(&'static str, Vec<u8>); 10]> {
    ensure!(
        input.minutes > changes::gaussian::FROM,
        "need observations through scheduled minute {}",
        changes::gaussian::FROM
    );
    let split = holdout::evaluate(input, holdout::PREFIX)?;
    if public_archive {
        holdout::check_archive(input, &split)?;
    }
    let bands = intervals::evaluate(input, intervals::FROM)?;
    let original = changes::evaluate(input, changes::FROM)?;
    Ok([
        ("capture/report.json", json(&input.reports)?),
        ("timeline.json", json(&replay::timeline(&input.reports))?),
        ("holdout.json", json(&split)?),
        (
            "traffic.json",
            json(&traffic::evaluate(input, traffic::FROM)?)?,
        ),
        (
            "horizon.json",
            json(&horizon::evaluate(input, horizon::FROM)?)?,
        ),
        ("intervals.json", json(&bands)?),
        (
            "endpoints.json",
            json(&intervals::endpoints::study(&bands)?)?,
        ),
        ("changes.json", json(&original)?),
        (
            "recent.json",
            json(&changes::recent::evaluate(
                &original,
                changes::recent::FROM,
            )?)?,
        ),
        (
            "gaussian.json",
            json(&changes::gaussian::evaluate(
                &original,
                changes::gaussian::FROM,
            )?)?,
        ),
    ])
}

pub(super) fn run(directory: &Path, output: &Path) -> Result<()> {
    ensure!(!output.try_exists()?, "choose a new reproduction directory");
    let input = Snapshot::open(directory)?;
    let studies = reports(&input, false)?;
    let csv = series::files(&input, 0, None)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(output).context("choose a new reproduction directory")?;
    let capture = output.join("capture");
    let series = output.join("series");
    fs::create_dir(&capture)?;
    fs::create_dir(&series)?;
    fs::File::create_new(capture.join("events.jsonl"))?.write_all(&input.events)?;
    let kind = if let Some(manifest) = &input.manifest {
        fs::File::create_new(capture.join("manifest.json"))?.write_all(manifest)?;
        "completed capture"
    } else {
        // Only reproduce the observation stream. A separate load experiment
        // in the source preview is not part of this new recording.
        write_new(
            &capture.join("preview.json"),
            &serde_json::json!({
                "partial": true, "events_sha256": input.hash, "polls": input.polls.len()
            }),
        )?;
        "partial preview"
    };
    for (name, bytes) in studies {
        fs::File::create_new(output.join(name))?.write_all(&bytes)?;
    }
    for (name, bytes) in csv {
        fs::File::create_new(series.join(name))?.write_all(&bytes)?;
    }
    println!(
        "Reproduced {kind} · {} minutes · {} polls · SHA-256 {}\nEight studies, timeline, report and three CSVs in {}",
        input.minutes,
        input.polls.len(),
        input.hash,
        output.display()
    );
    Ok(())
}

#[test]
fn reject_short_or_changed_recordings_before_creating_output() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let destination = dir.join("out");
    let log = dir.join("events.jsonl");
    let bytes = include_bytes!("../../fixtures/streams.jsonl");
    fs::write(&log, bytes)?;
    write_new(
        &dir.join("preview.json"),
        &serde_json::json!({
            "partial":true, "polls":126, "events_sha256":super::bench::FIXTURE_SHA256
        }),
    )?;
    assert!(
        run(dir, &destination)
            .unwrap_err()
            .to_string()
            .contains("minute 450")
    );
    assert!(!destination.exists());
    fs::write(&log, &bytes[..bytes.len() - 1])?;
    assert!(
        run(dir, &destination)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
    assert!(!destination.exists());
    Ok(())
}
