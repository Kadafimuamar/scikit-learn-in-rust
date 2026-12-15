//! Cyclic flow readings from Fintraffic / digitraffic.fi, Espoo 20002, sensor 5116.
//! CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
//! Both clocks are synthetic: unit steps, three extra ticks between blocks of
//! 4096 readings, and one issue delayed until the next reading in each block.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

fn flows() -> Result<[u16; 36]> {
    let mut rows = include_str!("../../../../cli/examples/traffic.csv")
        .lines()
        .skip(1);
    let mut values = [0; 36];
    for value in &mut values {
        let row = rows.next().context("missing traffic reading")?;
        let (_, flow) = row.split_once(',').context("missing traffic flow")?;
        *value = flow.parse()?;
    }
    ensure!(rows.next().is_none(), "expected 36 traffic readings");
    Ok(values)
}

pub(super) fn generate(dir: &Path, rows: usize) -> Result<()> {
    let flows = flows()?;
    let create = |name: &str| -> Result<_> {
        let mut file = BufWriter::new(File::create_new(dir.join(name))?);
        writeln!(file, "t,issued,flow")?;
        Ok(file)
    };
    let mut full = create("full.csv")?;
    let split = rows / 2 + 1;
    for (name, range) in [("first.csv", 0..split), ("next.csv", split..rows)] {
        let mut part = create(name)?;
        for i in range {
            let t = i + 3 * (i / 4096);
            let issued = t + usize::from(i % 4096 == 2047);
            let flow = flows[i % flows.len()];
            for file in [&mut full, &mut part] {
                writeln!(file, "{t},{issued},{flow}")?;
            }
        }
        part.flush()?;
    }
    full.flush()?;
    Ok(())
}

pub(super) fn check(summary: &Value, rows: usize, forecast: bool) -> Result<()> {
    let count = |path: &str, expected: usize| -> Result<()> {
        let actual = summary.pointer(path).and_then(Value::as_u64);
        ensure!(
            actual == Some(expected as u64),
            "{path}: expected {expected}, got {actual:?}"
        );
        Ok(())
    };
    let resolved = rows - 1;
    let gaps = resolved / 4096;
    let late = (resolved + 2048) / 4096;
    let updates = resolved - gaps - late;
    // The first 32 issues all receive answers: 12 warm-up, 20 training only.
    let scored = updates - 32;
    count("/rows", rows)?;
    count("/pending", 1)?;
    count("/discarded", gaps)?;
    count("/nonpositive_lead", late)?;
    count("/updates", updates)?;
    count("/score_from_row", 33)?;
    count("/warmup_updates", 12)?;
    count("/warmup", 12)?;
    count("/training_only", 20)?;
    count("/scored", scored)?;

    // Every 2048th transition is skipped, alternating zero lead and gap.
    // Retain the actual neighboring readings even across skipped answers.
    let flows = flows()?;
    let errors = (1..rows)
        .filter(|i| !i.is_multiple_of(2048))
        .map(|i| flows[i % flows.len()].abs_diff(flows[(i - 1) % flows.len()]));
    let (path, expected) = if forecast {
        let mut history = [0; 19];
        let (mut radius, mut fixed, mut rolling) = (0, 0, 0);
        let mut total = 0usize;
        for (n, error) in errors.skip(12).enumerate() {
            if n == 19 {
                let mut sorted = history;
                sorted.sort_unstable();
                radius = sorted[17];
            }
            if n >= 20 {
                total += usize::from(error);
                fixed += usize::from(error <= radius);
                // Rank 18 of 19 covers iff at least two prior errors are as large.
                rolling += usize::from(history.iter().filter(|&&e| e >= error).count() >= 2);
            }
            history[n % 19] = error;
        }
        count("/expired", 0)?;
        count("/distinct_answers", scored)?;
        count("/bands/shared", scored)?;
        count("/bands/scored", scored)?;
        count("/bands/insufficient_history", 0)?;
        count("/latest/bands/available", updates - 12)?;
        count("/bands/persistence/fixed/covered", fixed)?;
        count("/bands/persistence/rolling/covered", rolling)?;
        ("/scores/persistence/mae", total as f64 / scored as f64)
    } else {
        let mut ring = [0; 32];
        let (mut recent, mut changes, mut positives) = (0usize, 0, 0);
        let mut squared = 0usize;
        for (n, error) in errors.enumerate() {
            let y = usize::from(error != 0);
            if n >= 32 {
                // At issue the window is full: p = (recent + 1) / 34.
                squared += (recent + 1).abs_diff(34 * y).pow(2);
                positives += y;
            }
            changes += y;
            recent = recent - ring[n % 32] + y;
            ring[n % 32] = y;
        }
        count("/later/issued", rows - 32)?;
        count("/later/pending", 1)?;
        count("/later/gap", gaps)?;
        count("/later/nonpositive_lead", late)?;
        count("/later/warmup", 0)?;
        count("/later/scored", scored)?;
        count("/latest/answers", updates)?;
        count("/latest/changes", changes)?;
        count("/latest/recent_answers", 32)?;
        count("/latest/recent_changes", recent)?;
        count("/scores/changes", positives)?;
        count("/gaussian/scores/changes", positives)?;
        (
            "/recent/scores/recent/brier",
            squared as f64 / (34 * 34 * scored) as f64,
        )
    };
    let actual = summary
        .pointer(path)
        .and_then(Value::as_f64)
        .with_context(|| format!("missing {path}"))?;
    ensure!(
        (actual - expected).abs() <= 1e-12,
        "{path}: expected {expected}, got {actual}"
    );
    Ok(())
}

#[test]
fn split_preserves_the_gap_and_delayed_issue() -> Result<()> {
    let dir = tempfile::tempdir()?;
    generate(dir.path(), 8192)?;
    let read = |name: &str| std::fs::read_to_string(dir.path().join(name));
    let full = read("full.csv")?;
    let first = read("first.csv")?;
    let next = read("next.csv")?;
    assert_eq!(full.lines().count(), 8193);
    assert!(!full.contains('\r'));
    assert!(first.starts_with("t,issued,flow\n0,0,192\n1,1,264\n"));
    assert!(first.contains("\n2047,2048,108\n2048,2048,96\n"));
    assert!(first.ends_with("\n4095,4095,108\n4099,4099,96\n"));
    assert!(next.starts_with("t,issued,flow\n4100,4100,108\n"));
    assert_eq!(
        full.strip_prefix(&first),
        next.strip_prefix("t,issued,flow\n")
    );
    Ok(())
}
