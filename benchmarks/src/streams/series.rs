//! A portable, chronological input for the separate CSV command. No fitted
//! values, future labels or model timings enter these files.
use super::{FEEDS, Feed, read_bounded, replay};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

pub(super) fn files(
    input: &replay::Snapshot,
    from: u32,
    through: Option<u32>,
) -> Result<BTreeMap<&'static str, Vec<u8>>> {
    let minutes = input.minutes;
    let polls = &input.polls;
    ensure!(from < minutes, "no observations from minute {from}");
    let last = through.unwrap_or(minutes - 1);
    ensure!(
        from <= last && last < minutes,
        "expected from-minute <= through-minute < {minutes}"
    );
    let polls = &polls[..polls.partition_point(|p| p.minute <= last)];
    let mut files = BTreeMap::new();
    let mut sources = json!({});
    for feed in FEEDS {
        let (name, column, credit) = match feed {
            Feed::Weather => (
                "weather.csv",
                "air_temperature_c",
                "NOAA / NOS / CO-OPS, The Battery 8518750. Preliminary US public domain observations, supplied as is. https://tidesandcurrents.noaa.gov/disclaimers.html",
            ),
            Feed::Traffic => (
                "traffic.csv",
                "vehicles_per_hour",
                "Fintraffic / digitraffic.fi, Espoo 20002 sensor 5116. Rolling five-minute flow. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
            ),
            Feed::Bikes => (
                "bikes.csv",
                "available_bikes",
                "Oslo City Bike. Sum across installed stations. Norwegian Licence for Open Government Data 2.0 https://data.norge.no/nlod/no/2.0",
            ),
        };
        let mut csv = csv::Writer::from_writer(Vec::new());
        csv.write_record(["minute", "measured_ms", "received_ms", "issued_ms", column])?;
        let mut count = 0;
        let mut skipped = 0;
        for poll in polls.iter().filter(|p| p.feed == feed) {
            let Some(issue) = poll.forecast else { continue };
            if poll.minute < from {
                skipped += 1;
                continue;
            }
            let reading = poll
                .reading
                .ok()
                .context("no reading for issued forecast")?;
            csv.serialize((
                poll.minute,
                reading.event_s * 1000,
                poll.received_ms,
                issue.issued_ms,
                reading.value,
            ))?;
            count += 1;
        }
        let bytes = csv.into_inner()?;
        sources[name] = json!({
            "source":feed.url(), "credit":credit, "column":column, "unit":feed.unit(),
            "observations":count, "earlier_observations":skipped, "sha256":replay::digest(&bytes)
        });
        files.insert(name, bytes);
    }
    let mut meta = json!({
        "events_sha256":input.hash, "minutes":minutes, "partial":input.manifest.is_none(),
        "from_minute":from,
        "selection":"Accepted observations from the indicated zero-based scheduled minute onward. Measurement, receipt and issue times are Unix milliseconds. Receipt and issue clocks are our own.",
        "files":sources
    });
    if let Some(through) = through {
        // Account for failed and rejected polls too. Keep original whitespace
        // and line endings, even if a JSON parser would discard them.
        let bytes = &input.events;
        let end: usize = bytes
            .split_inclusive(|&b| b == b'\n')
            .take(polls.len())
            .map(<[u8]>::len)
            .sum();
        meta["through_minute"] = json!(through);
        meta["prefix_polls"] = json!(polls.len());
        meta["prefix_events_sha256"] = json!(replay::digest(&bytes[..end]));
        meta["selection"] = json!(
            "Accepted observations between the indicated zero-based scheduled minutes, inclusive. The prefix hash covers every original poll from minute zero through the upper endpoint. Measurement, receipt and issue times are Unix milliseconds. Receipt and issue clocks are our own."
        );
    }
    let mut meta = serde_json::to_vec_pretty(&meta)?;
    meta.push(b'\n');
    files.insert("sources.json", meta);
    Ok(files)
}

pub(super) fn export(dir: &Path, from: u32, through: Option<u32>, output: &Path) -> Result<()> {
    let generated = files(&replay::Snapshot::open(dir)?, from, through)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(output).context("choose a new directory for observations")?;
    for (name, bytes) in generated {
        fs::write(output.join(name), bytes)?;
    }
    println!(
        "Exported weather, traffic and bike observations · see {}",
        output.join("sources.json").display()
    );
    Ok(())
}

pub(super) fn check(input: &replay::Snapshot, output: &Path) -> Result<()> {
    for (name, bytes) in files(input, 0, None)? {
        ensure!(
            read_bounded(&output.join(name), 256 * 1024)? == bytes,
            "stale series file: {name}"
        );
    }
    Ok(())
}

#[test]
fn accepted_rows_retain_clocks_and_ignore_changed_preview_charts() -> Result<()> {
    let input = tempfile::tempdir()?;
    let dir = input.path();
    let out = dir.join("series");
    let bytes = include_bytes!("../../fixtures/streams.jsonl");
    fs::write(dir.join("events.jsonl"), bytes)?;
    super::write_new(
        &dir.join("preview.json"),
        &json!({
            "partial":true,"polls":126,"events_sha256":super::bench::FIXTURE_SHA256
        }),
    )?;
    fs::write(dir.join("timeline.json"), "stale")?;
    export(dir, 0, None, &out)?;
    assert!(export(dir, 0, None, &out).is_err());
    let input = replay::Snapshot::open(dir)?;
    check(&input, &out)?;
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(out.join("sources.json"))?)?;
    assert_eq!(meta["partial"], true);
    for (name, count) in [("traffic.csv", 36), ("weather.csv", 10), ("bikes.csv", 54)] {
        assert_eq!(meta["files"][name]["observations"], count);
    }
    let traffic = out.join("traffic.csv");
    let saved = fs::read_to_string(&traffic)?;
    assert!(saved.starts_with("minute,measured_ms,received_ms,issued_ms,vehicles_per_hour\n0,1797282600000,1797282615858,1797282615858,192.0\n"));
    let tail = dir.join("tail");
    assert!(export(dir, 54, None, &tail).is_err() && !tail.exists());
    export(dir, 1, None, &tail)?;
    let suffix = fs::read_to_string(tail.join("traffic.csv"))?;
    assert_eq!(
        suffix.lines().skip(1).collect::<Vec<_>>(),
        saved.lines().skip(2).collect::<Vec<_>>()
    );
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(tail.join("sources.json"))?)?;
    assert_eq!(meta["from_minute"], 1);
    assert_eq!(meta["files"]["traffic.csv"]["earlier_observations"], 1);
    assert_eq!(meta["files"]["traffic.csv"]["observations"], 35);
    fs::write(traffic, saved.replacen(",192.0", ",193.0", 1))?;
    assert!(check(&input, &out).is_err());
    fs::write(dir.join("events.jsonl"), b"invalid")?;
    let bad = dir.join("bad");
    assert!(export(dir, 1, Some(1), &bad).is_err() && !bad.exists());
    Ok(())
}

#[test]
fn inclusive_slices_reassemble_each_feed_and_hash_the_unsliced_poll_prefix() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bytes = include_bytes!("../../fixtures/streams.jsonl");
    fs::write(dir.join("events.jsonl"), bytes)?;
    super::write_new(
        &dir.join("preview.json"),
        &json!({"partial":true,"polls":126,"events_sha256":super::bench::FIXTURE_SHA256}),
    )?;
    let dest = dir.join("invalid");
    for (from, through) in [(2, 1), (0, 54)] {
        assert!(export(dir, from, Some(through), &dest).is_err());
        assert!(!dest.exists());
    }
    let input = replay::Snapshot::open(dir)?;
    let all = files(&input, 0, None)?;
    let first = files(&input, 0, Some(0))?;
    let next = files(&input, 1, Some(1))?;
    let rest = files(&input, 2, Some(53))?;
    let data = |s: &[u8]| s.iter().position(|&b| b == b'\n').unwrap() + 1;
    // At minute 1 there is no weather poll, and traffic repeats a timestamp.
    for name in ["weather.csv", "traffic.csv", "bikes.csv"] {
        let mut joined = first[name].clone();
        if name != "bikes.csv" {
            assert_eq!(data(&next[name]), next[name].len());
        }
        for file in [&next[name], &rest[name]] {
            joined.extend_from_slice(&file[data(file)..]);
        }
        assert_eq!(joined, all[name]);
    }
    let meta: serde_json::Value = serde_json::from_slice(&next["sources.json"])?;
    assert_eq!(meta["from_minute"], 1);
    assert_eq!(meta["through_minute"], 1);
    assert_eq!(meta["minutes"], 54);
    assert_eq!(meta["prefix_polls"], 5);
    assert_eq!(meta["files"]["traffic.csv"]["earlier_observations"], 1);
    assert_eq!(meta["files"]["traffic.csv"]["observations"], 0);
    let mut prefix = std::str::from_utf8(bytes)?
        .lines()
        .take(5)
        .collect::<Vec<_>>()
        .join("\n");
    prefix.push('\n');
    assert_eq!(
        meta["prefix_events_sha256"],
        replay::digest(prefix.as_bytes())
    );
    let last: serde_json::Value = serde_json::from_slice(&rest["sources.json"])?;
    assert_eq!(last["prefix_events_sha256"], last["events_sha256"]);
    // Even corruption outside the requested slice must invalidate its source.
    fs::write(dir.join("events.jsonl"), &bytes[..bytes.len() - 1])?;
    assert!(export(dir, 0, Some(0), &dest).is_err() && !dest.exists());
    Ok(())
}
