//! Reproduce the probability experiment from raw measurement CSVs, including
//! every forecast carried over a process boundary and every empty group.
use super::{close, digest};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[derive(Deserialize)]
struct Answer {
    issue_row: usize,
    answer_row: usize,
    issued: i64,
    measured: i64,
    current: f64,
    observed: f64,
    answers: usize,
    changes: usize,
    online: f64,
    frequency: f64,
    status: String,
    changed: Option<bool>,
    scored: bool,
    #[serde(default)]
    recent_answers: Option<usize>,
    #[serde(default)]
    recent_changes: Option<usize>,
    #[serde(default)]
    recent_bits: Option<u32>,
    #[serde(default)]
    recent: Option<f64>,
    #[serde(default)]
    gaussian: Option<f64>,
    prior_updates: Option<usize>,
    recent_weight: Option<f64>,
    adaptive: Option<f64>,
    equal: Option<f64>,
}

fn compare(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (key, value) in a {
                compare(value, b.get(key).unwrap());
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (left, right) in a.iter().zip(b) {
                compare(left, right);
            }
        }
        (Value::Number(x), _) if x.is_f64() => close(x.as_f64().unwrap(), b),
        _ => assert_eq!(a, b),
    }
}

// The checksum covers the exact floats produced on the recording host.
// The platform sigmoid may differ by a few ulps on another machine.
fn compare_state(a: &[u8], b: &[u8]) {
    let a: Value = serde_json::from_slice(a).unwrap();
    let b: Value = serde_json::from_slice(b).unwrap();
    assert_eq!(a["version"], b["version"]);
    assert_eq!(a["policy"], b["policy"]);
    compare(&a["state"], &b["state"]);
}

// Published independently at the time of each pause, before replaying
// the answers. These cover all bytes, including settings and metadata.
fn posted_digest(name: &str, feed: &str) -> &'static str {
    match (name, feed) {
        ("changes", "traffic") => {
            "a1a62817ca331ce49fa3f334fc3a4c227ce626303a304d581f8bc378dde99300"
        }
        ("changes", "bikes") => "71ab7b14ec7a92ae28ac0c333bc211a276aa9ef0565456a211692e5341d3cbb6",
        ("recent", "traffic") => "6edb33e645e45944f24fb2ed12e974e5dc92fb760ba99442fa6d5a3fe7ca78bd",
        ("recent", "bikes") => "415db86ee002f4abe1b78638755b46ecdb82c3ebf8124efa2f4b588337e6dd19",
        ("gaussian", "traffic") => {
            "bbb84bc628fcd955126ae8cfb735dce908c7cd66912060886ca678889bcf4511"
        }
        ("gaussian", "bikes") => "c3cc7fb78f5c1cd2776269d823f4a97c2e8092da86bd59acb584cb7c144980f5",
        ("blend", "traffic") => "4d38987b6bfd4f8850611574be5199276244e9ad5be765858b9abe0ba34cbb4c",
        ("blend", "bikes") => "0669199d56bdf96a7461f8a5157c84910de875fdfbbd98f36fef939f4bddbdb9",
        _ => panic!("no published checkpoint for {name}/{feed}"),
    }
}

#[test]
fn csv_probabilities_match_the_replay_and_survive_a_pause() {
    check("changes", 300, &[]);
}

#[test]
fn recent_probabilities_and_bounded_ranking_survive_a_pause() {
    check("recent", 420, &["--recent"]);
}

#[test]
fn gaussian_likelihoods_preserve_the_original_answer_schedule_after_restart() {
    check("gaussian", 450, &["--gaussian"]);
}

#[test]
fn learned_blend_continues_both_histories_and_its_earlier_fit() {
    check("blend", 540, &["--recent", "--gaussian"]);
}

const BLEND_KEYS: [&str; 6] = [
    "recent",
    "gaussian",
    "prior_updates",
    "recent_weight",
    "adaptive",
    "equal",
];

// Use the difference of the two cumulative Brier losses instead of the
// learner's cross products (blend_loss_gap). This also checks the training
// period before the first scored question, which the study does not export.
fn check_weights(trace: &[Answer], latest: &Value, train: usize, warmup: usize) {
    let (mut r_loss, mut g_loss, mut disagreement) = (0_f64, 0_f64, 0_f64);
    let mut updates = 0;
    let weight = |r: f64, g: f64, d: f64| (0.5 + (g - r) / (2. * (1. + d))).clamp(0., 1.);
    for a in trace {
        let (r, g) = (a.recent.unwrap(), a.gaussian.unwrap());
        let w = weight(r_loss, g_loss, disagreement);
        assert_eq!(a.prior_updates, Some(updates));
        assert!((a.recent_weight.unwrap() - w).abs() < 1e-12);
        assert!((a.adaptive.unwrap() - (g + w * (r - g))).abs() < 1e-12);
        assert!((a.equal.unwrap() - (r + g) / 2.).abs() < 1e-12);
        if a.issue_row >= train
            && a.answers >= warmup
            && let Some(changed) = a.changed
        {
            let y = f64::from(changed);
            r_loss += (r - y).powi(2);
            g_loss += (g - y).powi(2);
            disagreement += (r - g).powi(2);
            updates += 1;
        }
    }
    assert_eq!(latest["prior_updates"], updates);
    close(
        weight(r_loss, g_loss, disagreement),
        &latest["recent_weight"],
    );
}

fn check(name: &str, cutoff: u64, options: &[&str]) {
    let recent = name == "recent";
    let gaussian = name == "gaussian";
    let blend = name == "blend";
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW");
    let root = preview
        .as_ref()
        .map_or_else(|| repo.join("docs/streams"), |p| repo.join(p));
    let report: Value =
        serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
    let from = report["from_minute"].as_u64().unwrap();
    if preview.is_none() {
        assert_eq!(from, cutoff);
    }
    let stop = from + if blend { 30 } else { 60 };
    for (feed, target, level, change) in [
        ("traffic", "vehicles_per_hour", "6000", "120"),
        ("bikes", "available_bikes", "10000", "10"),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let csv = fs::read_to_string(root.join(format!("series/{feed}.csv"))).unwrap();
        let (header, data) = csv.split_once('\n').unwrap();
        let rows: Vec<_> = data.lines().collect();
        let times: Vec<_> = csv::Reader::from_reader(csv.as_bytes())
            .deserialize::<(u64, i64, i64, i64, f64)>()
            .map(Result::unwrap)
            .collect();
        let first = times.partition_point(|t| t.0 < from) + 1;
        let train = times.partition_point(|t| t.0 < 450) + 1;
        let mut flags = options.to_vec();
        let start = train.to_string();
        if blend {
            assert_eq!(report["train_from_minute"], 450);
            flags.extend(["--blend-from-row", &start]);
        }
        // Match the prespecified stop by issue minute, even when a poll
        // is rejected at the boundary and the feeds have different lengths.
        let pause = times.partition_point(|t| t.0 <= stop);
        assert!(pause >= first);
        let run = |part: &[&str], segment: &[&str]| {
            fs::write(
                dir.join("input.csv"),
                format!("{header}\n{}\n", part.join("\n")),
            )
            .unwrap();
            let output = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
                .current_dir(dir)
                .args([
                    "changes",
                    "input.csv",
                    "--target",
                    target,
                    "--level-scale",
                    level,
                    "--change-scale",
                    change,
                    "--time",
                    "measured_ms",
                    "--issued",
                    "issued_ms",
                    "--max-gap",
                    "180000",
                    "--score-from-row",
                    &first.to_string(),
                ])
                .args(&flags)
                .args(segment)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{feed}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            serde_json::from_slice::<Value>(&output.stdout).unwrap()
        };
        let full = run(&rows, &["--trace", "all.csv"]);
        let expected = &report["feeds"][feed];
        assert_eq!(full["later"], expected["later"]);
        if blend {
            assert_eq!(full["blend"]["from_row"], train);
            let mut scores = expected["scores"].clone();
            if let Some(s) = scores.as_object_mut() {
                for method in ["recent", "gaussian"] {
                    compare(
                        &full[method]["scores"][method]["brier"],
                        &s.remove(method).unwrap(),
                    );
                }
            }
            compare(&full["blend"]["scores"], &scores);
        } else if gaussian {
            compare(&full["gaussian"]["scores"], &expected["scores"]);
        } else if recent {
            assert_eq!(full["recent"]["window"], report["window"]);
            let mut scores = expected["scores"].clone();
            if let Some(object) = scores.as_object_mut() {
                for k in ["changes", "prevalence"] {
                    compare(&full["scores"][k], &object.remove(k).unwrap());
                }
                // Only the 32-answer model has a bounded alphabet for exact AP.
                for method in ["frequency", "online"] {
                    object[method]
                        .as_object_mut()
                        .unwrap()
                        .remove("average_precision");
                }
            }
            compare(&full["recent"]["scores"], &scores);
        } else {
            assert_eq!(full["updates"], expected["updates"]);
            // The replay also explains how grouping changes each score.
            // The CSV summary keeps the original ungrouped probabilities.
            let mut scores = expected["scores"].clone();
            if !scores.is_null() {
                for name in ["online", "frequency", "no_change"] {
                    let m = scores[name].as_object_mut().unwrap();
                    let d = m.remove("decomposition").unwrap();
                    close(
                        d["grouped_brier"].as_f64().unwrap() + d["within_bin"].as_f64().unwrap(),
                        &full["scores"][name]["brier"],
                    );
                }
            }
            compare(&full["scores"], &scores);
        }
        let mut csv = csv::Reader::from_path(dir.join("all.csv")).unwrap();
        let trace: Vec<Answer> = csv.deserialize().map(Result::unwrap).collect();
        assert_eq!(trace.len(), rows.len() - 1);
        if blend {
            check_weights(
                &trace,
                &full["latest"],
                train,
                full["warmup_updates"].as_u64().unwrap() as usize,
            );
        }
        let issued = expected["forecasts"].as_array().unwrap();
        assert_eq!(issued.len(), rows.len() + 1 - first);
        for (index, p) in issued.iter().enumerate() {
            let i = first + index - 1;
            assert_eq!(p["issue_minute"], times[i].0);
            if i == trace.len() {
                assert_eq!(p["status"], "pending");
                for key in ["current", "online", "frequency", "answers", "changes"] {
                    compare(&full["latest"][key], &p[key]);
                }
                if blend {
                    for key in BLEND_KEYS {
                        compare(&full["latest"][key], &p[key]);
                    }
                } else if recent {
                    for key in ["recent", "recent_bits", "recent_changes", "recent_answers"] {
                        compare(&full["latest"][key], &p[key]);
                    }
                } else if gaussian {
                    compare(&full["latest"]["gaussian"], &p["gaussian"]);
                }
                continue;
            }
            let a = &trace[i];
            assert_eq!((a.issue_row, a.answer_row), (i + 1, i + 2));
            assert_eq!(p["issued_ms"], a.issued);
            assert_eq!(p["current"], a.current);
            assert_eq!(p["answers"], a.answers);
            assert_eq!(p["changes"], a.changes);
            close(a.online, &p["online"]);
            close(a.frequency, &p["frequency"]);
            assert_eq!(p["status"], a.status);
            assert_eq!(p["changed"].as_bool(), a.changed);
            assert_eq!(a.scored, a.changed.is_some() && a.answers >= 12);
            if recent || gaussian || blend {
                assert_eq!(p["scored"], a.scored);
            }
            assert_eq!(a.gaussian.is_some(), gaussian || blend);
            assert_eq!(a.recent.is_some(), recent || blend);
            assert_eq!(a.adaptive.is_some(), blend);
            if blend {
                assert_eq!(p["prior_updates"], a.prior_updates.unwrap());
                close(a.recent.unwrap(), &p["recent"]);
                close(a.gaussian.unwrap(), &p["gaussian"]);
                close(a.recent_weight.unwrap(), &p["recent_weight"]);
                close(a.equal.unwrap(), &p["equal"]);
                close(a.adaptive.unwrap(), &p["adaptive"]);
            } else if gaussian {
                close(a.gaussian.unwrap(), &p["gaussian"]);
                if let Some(changed) = a.changed {
                    close(
                        (a.gaussian.unwrap() - f64::from(changed)).powi(2),
                        &p["gaussian_loss"],
                    );
                } else {
                    assert!(p["gaussian_loss"].is_null());
                }
            } else if recent {
                assert_eq!(p["recent_answers"], a.recent_answers.unwrap());
                assert_eq!(p["recent_changes"], a.recent_changes.unwrap());
                assert_eq!(p["recent_bits"], a.recent_bits.unwrap());
                close(a.recent.unwrap(), &p["recent"]);
                if let Some(changed) = a.changed {
                    close(
                        (a.recent.unwrap() - f64::from(changed)).powi(2),
                        &p["recent_loss"],
                    );
                }
            }
            if a.changed.is_some() {
                assert_eq!(p["observed"], a.observed);
                assert_eq!(p["event_s"].as_i64().unwrap() * 1000, a.measured);
            }
        }
        let saved = run(&rows[..pause], &["--save", "pause"]);
        assert_eq!(saved["latest"]["issue_row"], pause);
        let archived = repo.join(format!("docs/streams/checkpoints/{feed}-{name}.json"));
        let local = fs::read(dir.join("pause")).unwrap();
        assert_eq!(saved["pending"], 1);
        let pending = &issued[pause - first];
        assert_eq!(pending["issue_minute"], times[pause - 1].0);
        if blend {
            for key in BLEND_KEYS {
                compare(&saved["latest"][key], &pending[key]);
            }
        } else if recent {
            let state: Value = serde_json::from_slice(&local).unwrap();
            if saved["scored"] != 0 {
                assert_eq!(
                    state["state"]["recent"]["ranking"]["levels"]
                        .as_array()
                        .unwrap()
                        .len(),
                    33
                );
            }
            for key in ["recent", "recent_answers", "recent_changes", "recent_bits"] {
                compare(&saved["latest"][key], &pending[key]);
            }
        } else if gaussian {
            compare(&saved["latest"]["gaussian"], &pending["gaussian"]);
        } else {
            assert_eq!(pending["issue_minute"], 360);
            assert_eq!(saved["scored"], if feed == "traffic" { 40 } else { 60 });
        }
        for key in ["current", "answers", "changes", "online", "frequency"] {
            compare(&saved["latest"][key], &pending[key]);
        }
        let next = &rows[pause..];
        if next.is_empty() {
            assert!(preview.is_some());
            assert_eq!(saved, full);
            println!(
                "{feed}: {} scored, no observations after the pause yet",
                full["scored"]
            );
            continue;
        }
        // Check exact restart on this host, even if a different libm
        // produced the public checkpoint. Also load the published bytes.
        assert_eq!(
            run(next, &["--resume", "pause", "--trace", "suffix.csv"]),
            full
        );
        let csv_text = |name| fs::read_to_string(dir.join(name)).unwrap();
        assert!(
            csv_text("all.csv")
                .lines()
                .skip(pause)
                .eq(csv_text("suffix.csv").lines().skip(1))
        );
        for report in [
            run(&rows, &["--save", "full"]),
            run(next, &["--resume", "pause", "--save", "resumed"]),
        ] {
            assert_eq!(report, full);
        }
        let final_bytes = fs::read(dir.join("full")).unwrap();
        assert_eq!(final_bytes, fs::read(dir.join("resumed")).unwrap());
        if from == cutoff {
            let bytes = fs::read(&archived).unwrap();
            assert_eq!(digest(&bytes), posted_digest(name, feed));
            compare_state(&local, &bytes);
            let restored = run(
                next,
                &[
                    "--resume",
                    archived.to_str().unwrap(),
                    "--save",
                    "published",
                ],
            );
            compare(&restored, &full);
            let published = fs::read(dir.join("published")).unwrap();
            if bytes == local {
                assert_eq!(published, final_bytes);
            } else {
                compare_state(&published, &final_bytes);
            }
        }
        println!(
            "{feed}: score from row {first}, pause at {pause} of {}. {} scored, {}-byte final state and all suffix probabilities identical.",
            rows.len(),
            full["scored"],
            final_bytes.len()
        );
    }
}
