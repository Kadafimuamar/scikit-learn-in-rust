//! Summarize matched native workers. Pair by job and round, never by the
//! order of the file: the runner reverses the build order every round.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
};

pub fn show(paths: &[&str]) -> Result<()> {
    ensure!(
        !paths.is_empty(),
        "usage: cargo xtask profile-summary FILE..."
    );
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
        let report = serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let text = summarize(&report).with_context(|| format!("checking {path}"))?;
        println!("## {path}\n\n{text}");
    }
    Ok(())
}

fn median(mut data: Vec<f64>) -> f64 {
    data.sort_unstable_by(f64::total_cmp);
    let n = data.len();
    f64::midpoint(data[(n - 1) / 2], data[n / 2])
}

// Each worker contributes one median and one independently sampled RSS
// peak. Pooling timed calls would give some rounds disproportionate weight.
fn measurement(phase: &Value) -> Result<[f64; 3]> {
    let number = |key: &str| {
        phase[key]
            .as_f64()
            .with_context(|| format!("missing {key}"))
    };
    let trials: Vec<f64> = serde_json::from_value(phase["trials_ms"].clone())?;
    ensure!(
        !trials.is_empty() && trials.iter().all(|&t| t > 0.),
        "invalid trials"
    );
    let time = median(trials);
    let (start, peak, extra) = (
        number("baseline_mib")?,
        number("peak_mib")?,
        number("extra_mib")?,
    );
    ensure!(
        (time - number("median_ms")?).abs() <= time * 1e-12,
        "inconsistent timing median"
    );
    ensure!(
        start >= 0. && peak >= start && (peak - start - extra).abs() < 1e-9,
        "inconsistent RSS"
    );
    Ok([time, peak, extra])
}

type Pair = [Option<[f64; 3]>; 2];
type Evidence<'a> = BTreeMap<&'a str, &'a Value>;

// Stacking profiles share dataset settings across widths, but each width
// has its own matched pair. A null width denotes the serial API.
const WIDTHS: [&str; 2] = ["parallel_fits", "parallel_predictions"];

#[derive(Default)]
struct Case<'a> {
    workers: BTreeSet<(u64, usize)>,
    phases: BTreeMap<&'a str, BTreeMap<u64, Pair>>,
    evidence: Option<Evidence<'a>>,
    changed: BTreeSet<&'a str>,
}

impl<'a> Case<'a> {
    fn record(&mut self, run: &'a Value, round: u64, job: &Value) -> Result<()> {
        let build = side(run)?;
        ensure!(
            self.workers.insert((round, build)),
            "duplicate worker in round {round} for {job}"
        );
        let result = run
            .get("result")
            .unwrap_or(run)
            .as_object()
            .context("missing result")?;
        let mut evidence = BTreeMap::new();
        let mut measured = false;
        for (key, value) in result {
            if value.get("trials_ms").is_some() {
                let pair = self
                    .phases
                    .entry(key)
                    .or_default()
                    .entry(round)
                    .or_default();
                if let Some(repeats) = job["repeats"].as_u64() {
                    ensure!(
                        value["trials_ms"]
                            .as_array()
                            .is_some_and(|v| v.len() as u64 == repeats),
                        "unexpected number of trials for {key} in round {round}"
                    );
                }
                pair[build] =
                    Some(measurement(value).with_context(|| format!("{key} in round {round}"))?);
                measured = true;
            } else if !matches!(key.as_str(), "round" | "build" | "job")
                && !WIDTHS.contains(&key.as_str())
            {
                evidence.insert(key.as_str(), value);
            }
        }
        ensure!(measured, "no timed phase for {job} in round {round}");
        if let Some(first) = &self.evidence {
            for key in ["inputs_sha256", "input_sha256", "indices_sha256"] {
                ensure!(
                    first.get(key) == evidence.get(key)
                        && first.get("outcome").and_then(|v| v.get(key))
                            == evidence.get("outcome").and_then(|v| v.get(key)),
                    "{key} changed across workers for {job}"
                );
            }
            for &key in first.keys().chain(evidence.keys()) {
                if first.get(key) != evidence.get(key) {
                    self.changed.insert(key);
                }
            }
        } else {
            self.evidence = Some(evidence);
        }
        Ok(())
    }
}

fn side(build: &Value) -> Result<usize> {
    match build["build"].as_str() {
        Some("baseline") => Ok(0),
        Some("current") => Ok(1),
        _ => bail!("expected baseline or current build"),
    }
}

fn worker_hashes(report: &Value) -> Result<[&str; 2]> {
    let mut hashes = ["", ""];
    for build in report["builds"]
        .as_array()
        .context("expected build hashes")?
    {
        let slot = &mut hashes[side(build)?];
        ensure!(slot.is_empty(), "duplicate build");
        let hash = build["sha256"].as_str().context("missing worker SHA-256")?;
        ensure!(
            hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid SHA-256"
        );
        *slot = hash;
    }
    ensure!(
        !hashes.contains(&""),
        "comparison requires both baseline and current workers"
    );
    ensure!(
        !hashes[0].eq_ignore_ascii_case(hashes[1]),
        "identical workers measure repeatability only"
    );

    Ok(hashes)
}

fn summarize(report: &Value) -> Result<String> {
    let hashes = worker_hashes(report)?;
    let mut cases = BTreeMap::<String, Case>::new();
    let runs = report["runs"].as_array().context("expected matched runs")?;
    let mut rounds = 0;
    for run in runs {
        let round = run["round"].as_u64().context("missing round")?;
        ensure!(round > 0, "rounds start at 1");
        rounds = rounds.max(round);
        let mut job = run.get("job").unwrap_or(&report["job"]).clone();
        ensure!(job.is_object(), "missing job settings");
        for key in WIDTHS {
            if let Some(width) = run.get(key) {
                ensure!(job.get(key).is_none_or(|v| v == width), "conflicting {key}");
                job[key] = width.clone();
            }
        }
        cases
            .entry(job.to_string())
            .or_default()
            .record(run, round, &job)?;
    }
    ensure!(!cases.is_empty(), "no measurements");
    let mut text = format!(
        "{} workers · {rounds} rounds · baseline `{}` → current `{}`",
        runs.len(),
        &hashes[0][..12],
        &hashes[1][..12]
    );
    if let Some(threads) = report["threads"].as_u64() {
        write!(text, " · {threads} Rayon threads")?;
    }
    if let Some(holdout) = report["holdout"].as_u64() {
        write!(text, " · {holdout} held-out rows")?;
    }
    text.push_str("\n\n");
    writeln!(text, "### Cases and per-worker evidence\n")?;
    for (index, (job, case)) in cases.iter().enumerate() {
        let check = if !case.changed.is_empty() {
            format!(
                "**changed**: {}",
                case.changed.iter().copied().collect::<Vec<_>>().join(", ")
            )
        } else if case.evidence.as_ref().is_none_or(BTreeMap::is_empty) {
            "no per-worker evidence".to_owned()
        } else {
            "identical non-timing fields".to_owned()
        };
        writeln!(text, "{}. `{job}` — {check}", index + 1)?;
    }
    writeln!(
        text,
        "\nMedians across rounds. Paired change = median(current − baseline). Lower is better."
    )?;
    for (metric, title) in ["Time (ms)", "Peak RSS (MiB)", "Extra RSS (MiB)"]
        .iter()
        .enumerate()
    {
        writeln!(
            text,
            "\n### {title}\n\n| Case | Phase | Baseline | Current | Paired change | Lower / equal / higher |\n|---:|---|---:|---:|---:|---:|"
        )?;
        for (index, case) in cases.values().enumerate() {
            for (phase, pairs) in &case.phases {
                ensure!(
                    pairs.len() as u64 == rounds,
                    "missing round for {phase} in case {}",
                    index + 1
                );
                let (mut before, mut after, mut changes) = (Vec::new(), Vec::new(), Vec::new());
                let (mut lower, mut higher) = (0, 0);
                for (round, pair) in pairs {
                    let [Some(a), Some(b)] = pair else {
                        bail!(
                            "incomplete pair for {phase} in round {round}, case {}",
                            index + 1
                        );
                    };
                    before.push(a[metric]);
                    after.push(b[metric]);
                    changes.push(b[metric] - a[metric]);
                    lower += usize::from(b[metric] < a[metric]);
                    higher += usize::from(b[metric] > a[metric]);
                }
                writeln!(
                    text,
                    "| {} | {phase} | {:.4} | {:.4} | {:+.4} | {lower} / {} / {higher} |",
                    index + 1,
                    median(before),
                    median(after),
                    median(changes),
                    pairs.len() - lower - higher
                )?;
            }
        }
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn report() -> Value {
        let mut runs = vec![];
        for (round, before, after) in [(1, 10, 20), (2, 20, 30), (3, 30, 10)] {
            let mut order = [("baseline", before), ("current", after)];
            if round == 2 {
                order.reverse();
            }
            for (build, time) in order {
                runs.push(json!({
                    "build": build, "round": round, "job": {"repeats": 3, "rows": 100},
                    "result": {
                        "fit": {"trials_ms":[time + 1, time, time - 1], "median_ms": time,
                                "baseline_mib": 2., "peak_mib": 5., "extra_mib": 3.},
                        "outcome":{"input_sha256":"pinned","score":0.75}
                    }
                }));
            }
        }
        json!({
            "builds":[{"build":"baseline","sha256":"a".repeat(64)},
                      {"build":"current","sha256":"b".repeat(64)}],
            "runs": runs
        })
    }

    #[test]
    fn equal_medians_can_hide_two_slower_rounds() -> Result<()> {
        let mut data = report();
        let table = summarize(&data)?;
        assert!(table.contains("20.0000 | 20.0000 | +10.0000 | 1 / 0 / 2"));
        assert!(table.contains("5.0000 | 5.0000 | +0.0000 | 0 / 3 / 0"));
        data["runs"][1]["result"]["outcome"]["score"] = json!(0.6);
        assert!(summarize(&data)?.contains("**changed**: outcome"));
        Ok(())
    }

    #[test]
    fn serial_and_bounded_workers_are_separate_cases() -> Result<()> {
        let data: Value =
            serde_json::from_str(include_str!("../../docs/profiles/stacking-kfold.json"))?;
        let text = summarize(&data)?;
        assert!(text.contains("32 workers · 4 rounds"));
        assert_eq!(text.matches("| fit |").count(), 4 * 3);
        assert!(text.contains("\"parallel_fits\":null"));
        assert!(text.contains("\"parallel_fits\":4"));
        Ok(())
    }

    #[test]
    fn refuse_unmatched_inputs_missing_pairs_or_inconsistent_measurements() {
        for (path, value) in [
            ("/builds/1/sha256", json!("a".repeat(64))),
            ("/runs/0/build", json!("current")),
            ("/runs/0/round", json!(4)),
            ("/runs/0/job/rows", json!(101)),
            ("/runs/0/result/outcome/input_sha256", json!("different")),
            ("/runs/0/result/fit/trials_ms", json!([10, 10])),
            ("/runs/0/result/fit/median_ms", json!(11)),
            ("/runs/0/result/fit/extra_mib", json!(4)),
        ] {
            let mut data = report();
            *data.pointer_mut(path).unwrap() = value;
            assert!(summarize(&data).is_err(), "{path}");
        }
    }
}
