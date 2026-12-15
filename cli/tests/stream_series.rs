//! Exercise the CSV CLI in its own process. The capture's recorded update
//! markers determine which forecasts should have received an answer.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

#[path = "stream_series/bands.rs"]
mod bands;
#[path = "stream_series/changes.rs"]
mod changes;

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn close(actual: f64, saved: &Value) {
    assert!(
        (actual - saved.as_f64().unwrap()).abs() < 1e-9,
        "{actual} vs {saved}"
    );
}

#[test]
fn observation_csvs_reproduce_live_forecasts_without_model_inputs() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW").map(|p| repo.join(p));
    let root = preview
        .as_deref()
        .unwrap_or(&repo.join("docs/streams"))
        .to_owned();
    let capture = if preview.is_some() && root.join("events.jsonl").exists() {
        root.clone()
    } else {
        root.join("capture")
    };
    let events: Vec<Value> = fs::read_to_string(capture.join("events.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reports: Vec<Value> =
        serde_json::from_slice(&fs::read(capture.join("report.json")).unwrap()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    for (name, target, level, change, steps, gap, limit) in [
        (
            "weather",
            "air_temperature_c",
            "50",
            "1",
            3,
            "--interval",
            "360000",
        ),
        (
            "traffic",
            "vehicles_per_hour",
            "6000",
            "120",
            1,
            "--max-gap",
            "180000",
        ),
        (
            "bikes",
            "available_bikes",
            "10000",
            "10",
            1,
            "--max-gap",
            "180000",
        ),
    ] {
        let trace = temp.path().join(format!("{name}-answers.csv"));
        let output = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
            .arg("forecast")
            .arg(root.join(format!("series/{name}.csv")))
            .args([
                "--target",
                target,
                "--time",
                "measured_ms",
                "--issued",
                "issued_ms",
                gap,
                limit,
                "--level-scale",
                level,
                "--change-scale",
                change,
                "--steps",
                &steps.to_string(),
                "--trace",
            ])
            .arg(&trace)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        let saved = reports.iter().find(|r| r["feed"] == name).unwrap();
        for (key, original) in [
            ("rows", "accepted"),
            ("updates", "updates"),
            ("scored", "scored"),
            ("nonpositive_lead", "late_targets"),
        ] {
            assert_eq!(result[key], saved[original], "{name} {key}");
        }
        let total: u64 = [
            "scored",
            "warmup",
            "pending",
            "discarded",
            "nonpositive_lead",
        ]
        .iter()
        .map(|k| result[*k].as_u64().unwrap())
        .sum();
        assert_eq!(result["rows"], total);
        let rows: Vec<_> = events
            .iter()
            .filter(|r| r["feed"] == name && !r["forecast"].is_null())
            .collect();
        let mut csv = csv::Reader::from_path(trace).unwrap();
        let mut answers = csv.deserialize::<(usize, usize, f64, f64, Option<f64>, f64)>();
        for (i, row) in rows.iter().enumerate() {
            if row["forecast"]["update_ns"].is_null() {
                continue;
            }
            let (issue, answer, y, online, frozen, last) = answers.next().unwrap().unwrap();
            assert_eq!((issue, answer), (i + 1 - steps, i + 1));
            let original = rows[i - steps];
            let predicted = &original["forecast"];
            assert!(
                row["reading"]["Ok"]["event_s"].as_i64().unwrap() * 1000
                    > predicted["issued_ms"].as_i64().unwrap()
            );
            close(y, &row["reading"]["Ok"]["value"]);
            close(last, &original["reading"]["Ok"]["value"]);
            close(online, &predicted["online"]);
            assert_eq!(frozen.is_none(), predicted["frozen"].is_null());
            if let Some(v) = frozen {
                close(v, &predicted["frozen"]);
            }
        }
        assert!(answers.next().is_none());
        let final_issue = &rows.last().unwrap()["forecast"];
        close(
            result["latest"]["online"].as_f64().unwrap(),
            &final_issue["online"],
        );
        assert_eq!(
            result["latest"]["frozen"].is_null(),
            final_issue["frozen"].is_null()
        );
        if let Some(frozen) = result["latest"]["frozen"].as_f64() {
            close(frozen, &final_issue["frozen"]);
        }
        if result["scored"] == 0 {
            assert!(result["scores"].is_null());
        } else {
            for model in ["online", "frozen", "persistence"] {
                for metric in ["mae", "rmse"] {
                    close(
                        result["scores"][model][metric].as_f64().unwrap(),
                        &saved["errors"][model][metric],
                    );
                }
            }
        }
    }
}

#[test]
fn warning_window_matches_the_transportation_study_from_observations_alone() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = std::env::var_os("SKLEARN_STREAM_PREVIEW")
        .map_or_else(|| repo.join("docs/streams"), |p| repo.join(p));
    let report: Value =
        serde_json::from_slice(&fs::read(root.join("horizon.json")).unwrap()).unwrap();
    let from = report["from_minute"].as_u64().unwrap();
    let temp = tempfile::tempdir().unwrap();
    for (feed, target, level, change) in [
        ("traffic", "vehicles_per_hour", "6000", "120"),
        ("bikes", "available_bikes", "10000", "10"),
    ] {
        let path = root.join(format!("series/{feed}.csv"));
        let observations: Vec<_> = csv::Reader::from_path(&path)
            .unwrap()
            .deserialize::<(u64, i64, i64, i64, f64)>()
            .map(Result::unwrap)
            .collect();
        let first = observations.partition_point(|r| r.0 < from) + 1;
        let trace = temp.path().join(format!("{feed}.csv"));
        let output = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
            .arg("forecast")
            .arg(path)
            .args([
                "--target",
                target,
                "--time",
                "measured_ms",
                "--issued",
                "issued_ms",
                "--max-gap",
                "180000",
                "--level-scale",
                level,
                "--change-scale",
                change,
                "--lead",
                "300000",
                "390000",
                "--score-from-row",
                &first.to_string(),
                "--trace",
            ])
            .arg(&trace)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{feed}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let actual: Value = serde_json::from_slice(&output.stdout).unwrap();
        let expected = &report["feeds"][feed];
        let all = &expected["all"];
        for (item, key) in [
            ("rows", "issued"),
            ("pending", "pending"),
            ("discarded", "gap"),
            ("expired", "expired"),
            ("warmup", "warmup"),
        ] {
            assert_eq!(actual[item], all[key], "{feed}/{item}");
        }
        assert_eq!(actual["scored"], expected["later"]["comparable"]);
        assert_eq!(actual["distinct_answers"], expected["distinct_answers"]);
        let n = |k: &str| actual[k].as_u64().unwrap();
        assert_eq!(n("scored") + n("training_only"), all["comparable"]);
        assert_eq!(n("updates"), n("scored") + n("training_only") + n("warmup"));
        let mut csv = csv::Reader::from_path(trace).unwrap();
        let mut answers = csv
            .deserialize::<(usize, usize, f64, f64, Option<f64>, f64)>()
            .map(Result::unwrap)
            .filter(|p| p.0 >= first);
        for p in expected["forecasts"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["status"] == "answered")
        {
            let (issue, answer, y, online, frozen, last) = answers.next().unwrap();
            assert_eq!(p["issue_minute"], observations[issue - 1].0);
            assert_eq!(
                p["lead_ms"],
                observations[answer - 1].1 - observations[issue - 1].3
            );
            assert_eq!(p["received_ms"], observations[answer - 1].2);
            close(y, &p["observed"]);
            close(online, &p["online"]);
            close(last, &p["persistence"]);
            assert_eq!(frozen.is_none(), p["frozen"].is_null());
            if let Some(v) = frozen {
                close(v, &p["frozen"]);
            }
        }
        assert!(answers.next().is_none());
        if n("scored") == 0 {
            assert!(actual["scores"].is_null() && expected["scores"].is_null());
        } else {
            for model in ["online", "frozen", "persistence"] {
                for metric in ["mae", "rmse"] {
                    close(
                        actual["scores"][model][metric].as_f64().unwrap(),
                        &expected["scores"][model][metric],
                    );
                }
            }
        }
    }
}

#[test]
fn the_saved_four_hour_states_continue_on_later_observations_alone() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let public = repo.join("docs/streams");
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW").map(|p| repo.join(p));
    let root = preview.as_ref().unwrap_or(&public);
    let capture = preview
        .as_ref()
        .filter(|p| p.join("events.jsonl").exists())
        .map_or_else(|| root.join("capture"), Clone::clone);
    let temp = tempfile::tempdir().unwrap();
    // These prefix and state hashes were posted before a five-minute
    // measurement could qualify. Keep them independent of any later export.
    let log = fs::read_to_string(capture.join("events.jsonl")).unwrap();
    let prefix: String = log.split_inclusive('\n').take(563).collect();
    assert_eq!(
        digest(prefix.as_bytes()),
        "b8742fcbf862e4e4c222c759cee4a381d34407729104597c37103c8f7c032f7d"
    );
    for (name, rows, hash, policy) in [
        (
            "weather",
            40,
            "83c46adbec0f8e3b750ea7114a7f0d40ab876676b3fe66088419ede61726b7c2",
            "--target air_temperature_c --level-scale 50 --change-scale 1 --interval 360000 --steps 3",
        ),
        (
            "traffic",
            161,
            "579c0d74c67796b3a91088454fbcbfbf5698a0ccc8049c178443710c2225314c",
            "--target vehicles_per_hour --level-scale 6000 --change-scale 120 --max-gap 180000 --lead 300000 390000 --score-from-row 161",
        ),
        (
            "bikes",
            241,
            "0bb8f5b6bf792623fd4fbf412e642d883326aa98799f6cce9bac9b9557c31dd7",
            "--target available_bikes --level-scale 10000 --change-scale 10 --max-gap 180000 --lead 300000 390000 --score-from-row 241",
        ),
    ] {
        let archived = public.join(format!("checkpoints/{name}.json"));
        let state = fs::read(&archived).unwrap();
        assert_eq!(
            digest(&state),
            hash,
            "{name}: checkpoint differs from the original"
        );
        let csv = root.join(format!("series/{name}.csv"));
        let observations = fs::read_to_string(&csv).unwrap();
        let (header, lines) = observations.split_once('\n').unwrap();
        let mut first = format!("{header}\n");
        let mut next = first.clone();
        for line in lines.split_inclusive('\n') {
            let minute: u32 = line.split_once(',').unwrap().0.parse().unwrap();
            if minute <= 240 {
                first.push_str(line);
            } else {
                next.push_str(line);
            }
        }
        assert_eq!(first.lines().count(), rows + 1);
        assert!(next.lines().count() > 1, "{name}: no later measurements");
        let run = |file: &Path, resume: bool, output: &str| {
            let save = temp.path().join(format!("{name}-{output}.json"));
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"));
            cmd.arg("forecast")
                .arg(file)
                .args(["--time", "measured_ms", "--issued", "issued_ms"])
                .args(policy.split_ascii_whitespace());
            if resume {
                cmd.arg("--resume").arg(&archived);
            }
            let result = cmd.arg("--save").arg(&save).output().unwrap();
            assert!(
                result.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            (result.stdout, fs::read(save).unwrap())
        };
        let segment = temp.path().join("segment.csv");
        fs::write(&segment, first).unwrap();
        assert_eq!(run(&segment, false, "prefix").1, state, "{name} prefix");
        fs::write(&segment, next).unwrap();
        let (report, resumed) = run(&segment, true, "resumed");
        let (expected, full) = run(&csv, false, "uninterrupted");
        assert_eq!(report, expected, "{name} scores and counts");
        assert_eq!(
            resumed, full,
            "{name} model, pending predictions and scores"
        );
        let result: Value = serde_json::from_slice(&report).unwrap();
        println!(
            "{name}: {rows} → {} rows, {} updates, {} scored, {} pending. Identical {}-byte final state.",
            result["rows"],
            result["updates"],
            result["scored"],
            result["pending"],
            resumed.len()
        );
    }
}
