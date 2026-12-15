//! Cross-check the bounded CLI against both the saved study and a fresh
//! sort of the answered prefix. A warm-up or unanswered row adds no error.
use super::{close, digest};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[derive(Deserialize)]
struct Answer {
    issue_row: usize,
    answer_row: usize,
    observed: f64,
    online: f64,
    frozen: Option<f64>,
    persistence: f64,
    available: usize,
    online_fixed_width: Option<f64>,
    online_rolling_width: Option<f64>,
    persistence_fixed_width: Option<f64>,
    persistence_rolling_width: Option<f64>,
    band_scored: bool,
}

fn widths(past: &[&Answer], model: fn(&Answer) -> f64) -> [Option<f64>; 2] {
    if past.len() < 19 {
        return [None; 2];
    }
    [&past[..19], &past[past.len() - 19..]].map(|group| {
        let mut errors: Vec<_> = group
            .iter()
            .map(|p| ((model(p) - p.observed).abs() * 1e6).round())
            .collect();
        errors.sort_unstable_by(f64::total_cmp);
        Some(errors[17] / 500_000.)
    })
}

#[test]
fn csv_bands_match_every_issued_width_and_the_weather_restart() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let public = repo.join("docs/streams");
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW").map(|p| repo.join(p));
    let root = preview.as_ref().unwrap_or(&public);
    let report: Value =
        serde_json::from_slice(&fs::read(root.join("intervals.json")).unwrap()).unwrap();
    let from = report["from_minute"].as_u64().unwrap();
    for (feed, policy) in [
        (
            "weather",
            "--target air_temperature_c --level-scale 50 --change-scale 1 --steps 3 --interval 360000",
        ),
        (
            "traffic",
            "--target vehicles_per_hour --level-scale 6000 --change-scale 120 --max-gap 180000",
        ),
        (
            "bikes",
            "--target available_bikes --level-scale 10000 --change-scale 10 --max-gap 180000",
        ),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let input = fs::read_to_string(root.join(format!("series/{feed}.csv"))).unwrap();
        let rows: Vec<_> = csv::Reader::from_reader(input.as_bytes())
            .deserialize::<(u64, i64, i64, i64, f64)>()
            .map(Result::unwrap)
            .collect();
        let first = rows.partition_point(|v| v.0 < from) + 1;
        let run = |data: &str, options: &[&str]| {
            fs::write(dir.join("data.csv"), data).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
                .current_dir(dir)
                .args([
                    "forecast",
                    "data.csv",
                    "--time",
                    "measured_ms",
                    "--issued",
                    "issued_ms",
                    "--score-from-row",
                    &first.to_string(),
                    "--bands",
                ])
                .args(policy.split_ascii_whitespace())
                .args(options)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{feed}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        let full = run(&input, &["--trace", "answers.csv"]);
        let trace: Vec<Answer> = csv::Reader::from_path(dir.join("answers.csv"))
            .unwrap()
            .deserialize()
            .map(Result::unwrap)
            .collect();
        let expected = &report["feeds"][feed];
        let saved = expected["forecasts"].as_array().unwrap();
        let mut forecasts = saved.iter();
        let history: Vec<_> = trace.iter().filter(|p| p.frozen.is_some()).collect();
        for p in &trace {
            let n = history.partition_point(|a| a.answer_row <= p.issue_row);
            assert_eq!(p.available, n);
            let online = widths(&history[..n], |a| a.online);
            let last = widths(&history[..n], |a| a.persistence);
            assert_eq!([p.online_fixed_width, p.online_rolling_width], online);
            assert_eq!(
                [p.persistence_fixed_width, p.persistence_rolling_width],
                last
            );
            assert_eq!(p.band_scored, n >= 19 && p.issue_row >= first);
            if !p.band_scored {
                continue;
            }
            let q = forecasts.next().unwrap();
            assert_eq!(q["available"], n);
            assert_eq!(q["issue_minute"], rows[p.issue_row - 1].0);
            assert_eq!(q["issued_ms"], rows[p.issue_row - 1].3);
            assert_eq!(q["received_ms"], rows[p.answer_row - 1].2);
            assert_eq!(q["last_answer_ms"], rows[history[n - 1].answer_row - 1].2);
            close(p.observed, &q["observed"]);
            for (model, center, pair) in [
                ("online", p.online, online),
                ("persistence", p.persistence, last),
            ] {
                close(center, &q[model]["center"]);
                for (mode, width) in ["fixed", "rolling"].into_iter().zip(pair) {
                    close(width.unwrap() / 2., &q[model][mode]);
                }
            }
        }
        assert!(forecasts.next().is_none());
        let summary = &full["bands"];
        assert_eq!(summary["scored"], saved.len());
        assert_eq!(summary["shared"], full["scored"]);
        for key in ["shared", "insufficient_history"] {
            assert_eq!(summary[key], expected[key]);
        }
        for (key, latest) in [
            ("online", widths(&history, |p| p.online)),
            ("persistence", widths(&history, |p| p.persistence)),
        ] {
            let forecast = &full["latest"]["bands"][key];
            assert_eq!(forecast["fixed_width"].as_f64(), latest[0]);
            assert_eq!(forecast["rolling_width"].as_f64(), latest[1]);
            if saved.is_empty() {
                assert!(summary[key].is_null() && expected[key].is_null());
                continue;
            }
            close(
                summary[key]["mean_score_delta"].as_f64().unwrap(),
                &expected[key]["mean_score_delta"],
            );
            for mode in ["fixed", "rolling"] {
                let actual = &summary[key][mode];
                let original = &expected[key][mode];
                assert_eq!(actual["covered"], original["covered"]);
                for metric in ["mean_width", "mean_score"] {
                    close(actual[metric].as_f64().unwrap(), &original[metric]);
                }
            }
        }
        println!(
            "{feed}: {} answers, {} scored bands, all widths and totals matched",
            trace.len(),
            saved.len()
        );
        if feed != "weather" || from != 300 || rows.len() <= 53 {
            if feed == "weather" {
                assert!(preview.is_some());
            }
            continue;
        }
        let state = fs::read(public.join("checkpoints/weather-bands.json")).unwrap();
        assert_eq!(
            digest(&state),
            "871c23c84cc001a3881e4d2f13a1d230afa43cf3fd81c36be16871dc153456fc"
        );
        let split = rows.partition_point(|r| r.0 <= 318);
        assert_eq!((first, split), (51, 53));
        let mut lines = input.split_inclusive('\n');
        let header = lines.next().unwrap();
        let prefix = [header.to_owned(), lines.by_ref().take(split).collect()].concat();
        let suffix = [header.to_owned(), lines.collect()].concat();
        let paused = run(&prefix, &["--save", "prefix"]);
        assert_eq!(paused["bands"]["scored"], 0);
        assert_eq!(paused["pending"], 3);
        assert_eq!(state, fs::read(dir.join("prefix")).unwrap());
        fs::write(dir.join("saved"), state).unwrap();
        let resumed = run(&suffix, &["--resume", "saved", "--save", "resumed"]);
        assert_eq!(full, resumed);
        assert_eq!(full, run(&input, &["--save", "all"]));
        assert_eq!(
            fs::read(dir.join("resumed")).unwrap(),
            fs::read(dir.join("all")).unwrap()
        );
        assert_eq!(
            full,
            run(&suffix, &["--resume", "saved", "--trace", "later.csv"])
        );
        let all = fs::read_to_string(dir.join("answers.csv")).unwrap();
        let tail = fs::read_to_string(dir.join("later.csv")).unwrap();
        let earlier = trace.partition_point(|p| p.answer_row <= split);
        assert!(all.lines().skip(earlier + 1).eq(tail.lines().skip(1)));
    }
}
