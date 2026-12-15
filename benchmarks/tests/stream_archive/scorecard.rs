//! Read the printed Markdown as a learner would. Use the separate studies
//! for the issue cutoffs, denominators, baselines and unrounded losses.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

fn check(cells: &[&str], expected: &[f64]) {
    assert_eq!(cells.len(), expected.len());
    for (s, value) in cells.iter().zip(expected) {
        // Six decimal places plus the archive's cross-platform tolerance.
        assert!(
            (s.parse::<f64>().unwrap() - value).abs() <= 5.01e-7,
            "{s} vs {value}"
        );
    }
}

#[test]
fn scorecard_matches_the_individual_studies() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW");
    let root = preview
        .as_ref()
        .map_or_else(|| repo.join("docs/streams"), |p| repo.join(p));
    let capture = if root.join("events.jsonl").exists() {
        root.clone()
    } else {
        root.join("capture")
    };
    let out = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"))
        .args(["streams", "scorecard"])
        .arg(&capture)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rendered = String::from_utf8(out.stdout).unwrap();
    if preview.is_none() {
        assert_eq!(
            rendered,
            fs::read_to_string(root.join("SCORES.md")).unwrap()
        );
        assert!(rendered.contains("Completed capture · minutes 0–599"));
        assert!(rendered.contains("restarted after minute 583"));
        assert!(rendered.contains("19 scheduled polls skipped"));
    } else {
        assert!(rendered.contains("Partial preview"));
    }
    let json = |name: &str| -> Value {
        serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap()
    };
    let sources = json("series/sources");
    assert!(rendered.contains(sources["events_sha256"].as_str().unwrap()));
    let mut rows = rendered
        .lines()
        .filter(|s| s.starts_with("| ") && !s.starts_with("| Feed ") && !s.starts_with("| From "))
        .map(|s| {
            s[1..s.len() - 1]
                .split('|')
                .map(str::trim)
                .collect::<Vec<_>>()
        });
    let timeline = json("timeline");
    let number = |v: &Value| v.as_f64().unwrap();
    for key in ["weather", "traffic", "bikes"] {
        let cells = rows.next().unwrap();
        let file = &sources["files"][format!("{key}.csv")];
        let answers = timeline[key].as_array().unwrap();
        assert_eq!(cells[0].to_lowercase(), key);
        assert_eq!(cells[1], file["unit"]);
        assert_eq!(cells[2].parse::<usize>().unwrap(), file["observations"]);
        assert_eq!(cells[3].parse::<usize>().unwrap(), answers.len());
        let [online, frozen, last] = ["online", "frozen", "persistence"].map(|method| {
            answers
                .iter()
                .map(|q| (number(&q[method]) - number(&q["observed"])).abs())
                .sum::<f64>()
                / answers.len() as f64
        });
        check(&cells[4..], &[online, frozen, last, online - last]);
    }
    let mut pair = |from: u32, feed: &str, metric: &str, n: usize, a: f64, b: f64| {
        let cells = rows.next().unwrap();
        assert_eq!(cells[0], from.to_string());
        assert_eq!(cells[1].to_lowercase(), feed);
        assert_eq!(cells[2], metric);
        assert_eq!(cells[4], n.to_string());
        if n == 0 {
            assert_eq!(cells[5..], ["—"; 3]);
        } else {
            check(&cells[5..], &[a, b, a - b]);
        }
        cells[3]
    };
    let holdout = json("holdout");
    for feed in ["weather", "traffic", "bikes"] {
        let q = &holdout["feeds"][feed];
        let later = &q["later"];
        let chosen = q["rates"]
            .as_array()
            .unwrap()
            .iter()
            .position(|r| r == &q["selected_eta"])
            .unwrap();
        let methods = pair(
            54,
            feed,
            "MAE",
            q["later_targets"].as_u64().unwrap() as usize,
            number(&later["online"][chosen]["mae"]),
            number(&later["persistence"]["mae"]),
        );
        assert!(methods.contains(&format!("η={:.2}", number(&q["selected_eta"]))));
    }
    let traffic = json("traffic");
    let scores = &traffic["total"]["scores"];
    pair(
        180,
        "traffic",
        "MAE",
        traffic["forecasts"].as_array().unwrap().len(),
        number(&scores["lookback"]["mae"]),
        number(&scores["online"]["mae"]),
    );
    let horizon = json("horizon");
    for feed in ["traffic", "bikes"] {
        let q = &horizon["feeds"][feed];
        let n = q["forecasts"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["status"] == "answered" && !r["frozen"].is_null())
            .count();
        pair(
            240,
            feed,
            "MAE",
            n,
            number(&q["scores"]["online"]["mae"]),
            number(&q["scores"]["persistence"]["mae"]),
        );
    }
    let bands = json("intervals");
    for feed in ["weather", "traffic", "bikes"] {
        let q = &bands["feeds"][feed];
        pair(
            300,
            feed,
            "Interval",
            q["forecasts"].as_array().unwrap().len(),
            number(&q["online"]["rolling"]["mean_score"]),
            number(&q["online"]["fixed"]["mean_score"]),
        );
    }
    for (name, a, b) in [
        ("changes", "online", "frequency"),
        ("recent", "recent", "frequency"),
        ("gaussian", "gaussian", "frequency"),
        ("blend", "adaptive", "equal"),
    ] {
        let study = json(name);
        let from = study["from_minute"].as_u64().unwrap() as u32;
        for feed in ["traffic", "bikes"] {
            let queries = study["feeds"][feed]["forecasts"].as_array().unwrap();
            let eligible: Vec<_> = queries
                .iter()
                .filter(|r| r["status"] == "answered" && r["answers"].as_u64().unwrap() >= 12)
                .collect();
            let loss = |key: &str| {
                if eligible.is_empty() {
                    return f64::NAN;
                }
                eligible
                    .iter()
                    .map(|q| (number(&q[key]) - f64::from(q["changed"].as_bool().unwrap())).powi(2))
                    .sum::<f64>()
                    / eligible.len() as f64
            };
            pair(from, feed, "Brier", eligible.len(), loss(a), loss(b));
        }
    }
    assert!(rows.next().is_none());
}
