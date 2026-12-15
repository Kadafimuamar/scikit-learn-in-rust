use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

#[path = "workflow/blend.rs"]
mod blend;
#[path = "workflow/gaussian.rs"]
mod gaussian;
#[path = "workflow/recent.rs"]
mod recent;

fn run(dir: &Path, args: &[&str], success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.success(), success, "{args:?}: {stderr}");
    if success {
        String::from_utf8(output.stdout).unwrap()
    } else {
        stderr
    }
}

fn report(dir: &Path, args: &[&str]) -> Value {
    serde_json::from_str(&run(dir, args, true)).unwrap()
}

#[test]
fn bands_use_the_history_at_issue_even_across_a_pause_and_a_gap() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let rows: Vec<String> = (1..=33)
        .map(|i| match i {
            26..=28 => format!("{i},{i},{}", (i - 25) * 10),
            29..=33 => format!("{},{},0", i + 11, (i + 11).max(43)),
            _ => format!("{i},{i},0"),
        })
        .collect();
    let input = |part: &[String]| {
        fs::write(dir.join("s.csv"), format!("t,at,v\n{}\n", part.join("\n"))).unwrap();
    };
    let args = [
        "forecast",
        "s.csv",
        "--target",
        "v",
        "--time",
        "t",
        "--issued",
        "at",
        "--interval",
        "1",
        "--level-scale",
        "100",
        "--change-scale",
        "10",
        "--warmup",
        "1",
        "--steps",
        "3",
        "--score-from-row",
        "24",
        "--bands",
    ];
    let run = |extra: &[&str]| report(dir, &[&args[..], extra].concat());
    input(&rows[..24]);
    let early = run(&[]);
    assert_eq!(early["latest"]["bands"]["available"], 18);
    assert!(early["latest"]["bands"]["online"].is_null());
    input(&rows[..25]);
    let ready = run(&[]);
    assert_eq!(ready["latest"]["bands"]["available"], 19);
    assert_eq!(ready["latest"]["bands"]["online"]["rolling_width"], 0.);
    assert!(ready["bands"]["online"].is_null());
    // Issue 25 has 19 previous zero errors. By the time its own answer
    // arrives, two more errors of 10 and 20 have arrived. Neither may
    // widen the band issued at 25.
    input(&rows[..28]);
    let at = run(&[]);
    assert_eq!(at["bands"]["shared"], 2);
    assert_eq!(at["bands"]["insufficient_history"], 1);
    assert_eq!(at["bands"]["scored"], 1);
    for method in ["online", "persistence"] {
        assert_eq!(at["bands"][method]["rolling"]["mean_width"], 0.);
        assert_eq!(at["bands"][method]["rolling"]["mean_score"], 600.);
    }
    assert_eq!(at["latest"]["bands"]["persistence"]["rolling_width"], 40.);
    input(&rows);
    let full = run(&["--save", "full"]);
    // Gap discards three questions but preserves error history. The next
    // answer has zero lead. The one after that hits the fixed radius of 0.
    assert_eq!(full["discarded"], 3);
    assert_eq!(full["nonpositive_lead"], 1);
    let bands = &full["bands"];
    assert_eq!(bands["scored"], 2);
    assert_eq!(bands["persistence"]["fixed"]["covered"], 1);
    assert_eq!(bands["persistence"]["rolling"]["covered"], 1);
    assert_eq!(bands["persistence"]["mean_score_delta"], 20.);
    assert_eq!(full["latest"]["bands"]["available"], 23);
    assert_eq!(run(&["--trace", "trace.csv"]), full);
    let mut csv = csv::Reader::from_path(dir.join("trace.csv")).unwrap();
    let trace: Vec<_> = csv.records().map(Result::unwrap).collect();
    assert_eq!(trace.len(), 26);
    for (i, n) in [(22, "17"), (23, "18")] {
        assert_eq!(&trace[i][6], n);
        assert!(trace[i].iter().skip(7).take(4).all(str::is_empty));
        assert_eq!(&trace[i][11], "false");
    }
    assert_eq!(&trace[24][10], "0.0");
    assert_eq!(&trace[25][0], "30");
    assert_eq!(&trace[25][10], "40.0");
    assert_eq!(&trace[25][11], "true");
    let bytes = fs::read(dir.join("full")).unwrap();
    for split in [1, 4, 24, 25, 27, 28, 29, 32] {
        input(&rows[..split]);
        let before = format!("prefix-{split}");
        let after = format!("end-{split}");
        run(&["--save", &before]);
        input(&rows[split..]);
        assert_eq!(run(&["--resume", &before, "--save", &after]), full);
        assert_eq!(fs::read(dir.join(&after)).unwrap(), bytes);
    }
}

#[test]
fn bands_require_the_original_step_policy_and_reject_oversized_errors() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--target",
        "v",
        "--time",
        "t",
        "--issued",
        "at",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
        "--warmup",
        "1",
    ];
    let input = |data| fs::write(dir.join("s.csv"), format!("t,at,v\n{data}")).unwrap();
    input("1,1,0\n2,2,0\n3,3,0.0000005\n");
    report(dir, &[&args[..], &["--bands", "--save", "banded"]].concat());
    report(dir, &[&args[..], &["--save", "plain"]].concat());
    let saved: Value = serde_json::from_slice(&fs::read(dir.join("banded")).unwrap()).unwrap();
    assert_eq!(saved["state"]["bands"]["recent"][0]["errors"], json!([1.]));
    input("4,4,0\n");
    for flags in [
        &["--bands", "--resume", "plain"][..],
        &["--resume", "banded"],
        &["--bands", "--lead", "1", "2"],
    ] {
        run(dir, &[&args[..], flags].concat(), false);
    }
    input("4,4,1e15\n");
    let failed = run(
        dir,
        &[
            &args[..],
            &["--bands", "--resume", "banded", "--trace", "bad"],
        ]
        .concat(),
        false,
    );
    assert!(failed.contains("rescale the series"));
    assert!(!dir.join("bad").exists());
}

#[test]
fn change_forecasts_use_only_earlier_eligible_answers_and_resume_at_every_split() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let rows = [
        "0,1,0",
        "10,20,0",
        "20,21,1",
        "25,26,1",
        "50,51,2",
        "60,61,3",
        "70,80,3",
        "80,81,4",
        "100,101,4",
        "105,106,4",
    ];
    let input = |part: &[&str]| {
        fs::write(dir.join("s.csv"), format!("t,at,v\n{}\n", part.join("\n"))).unwrap()
    };
    let opts = [
        "changes",
        "s.csv",
        "--target",
        "v",
        "--time",
        "t",
        "--issued",
        "at",
        "--max-gap",
        "10",
        "--level-scale",
        "5",
        "--change-scale",
        "1",
        "--warmup",
        "2",
        "--score-from-row",
        "5",
    ];
    input(&rows);
    let full = report(dir, &[&opts[..], &["--save", "full"]].concat());
    assert_eq!(
        full["later"],
        json!({
            "issued":6, "scored":3, "pending":1, "gap":1, "nonpositive_lead":1, "warmup":0
        })
    );
    // Questions 1 and 3 train before the cutoff. Questions 5, 6 and 9
    // score. Equal issue and measurement clocks invalidate 2 and 7.
    assert_eq!(full["updates"], 5);
    assert_eq!(full["latest"]["frequency"], 2. / 7.);
    assert_eq!(full["scores"]["changes"], 1);
    assert_eq!(full["scores"]["no_change"]["brier"], 1. / 3.);
    assert_eq!(full["scores"]["frequency"]["f1"], 0.);
    let brier = (0.75_f64.powi(2) + 0.4_f64.powi(2) + 1. / 9.) / 3.;
    assert!((full["scores"]["frequency"]["brier"].as_f64().unwrap() - brier).abs() < 1e-15);
    let all = fs::read(dir.join("full")).unwrap();
    for split in 1..rows.len() {
        let first = format!("prefix-{split}");
        let last = format!("end-{split}");
        input(&rows[..split]);
        let prefix = report(dir, &[&opts[..], &["--save", &first]].concat());
        if split <= 5 {
            assert!(prefix["scores"].is_null());
        }
        input(&rows[split..]);
        let args = [&opts[..], &["--resume", &first, "--save", &last]].concat();
        assert_eq!(report(dir, &args), full);
        assert_eq!(fs::read(dir.join(&last)).unwrap(), all);
        if split == 5 {
            report(
                dir,
                &[&opts[..], &["--resume", &first, "--trace", "later.csv"]].concat(),
            );
            let mut trace = csv::Reader::from_path(dir.join("later.csv")).unwrap();
            let entries: Vec<_> = trace.records().map(Result::unwrap).collect();
            assert_eq!(entries.len(), 5);
            assert_eq!(&entries[0][0], "5");
            assert_eq!(&entries[0][6], "2");
            assert_eq!(&entries[0][9], "0.25");
            assert_eq!(&entries[0][11], "true");
            assert_eq!(&entries[2][10], "nonpositive_lead");
            assert_eq!(&entries[2][11], "");
            assert_eq!(&entries[3][10], "gap");
            assert_eq!(&entries[3][12], "false");
        }
    }
}

#[test]
fn change_forecasts_reject_bad_restarts_and_publish_only_complete_outputs() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let opts = [
        "changes",
        "data",
        "--target",
        "v",
        "--time",
        "t",
        "--level-scale",
        "10",
        "--change-scale",
        "2",
    ];
    fs::write(dir.join("data"), "t,v\n1,3\n2,3\n3,1\n").unwrap();
    let prefix = report(dir, &[&opts[..], &["--save", "prefix"]].concat());
    assert_eq!(prefix["latest"]["frequency"], 0.5);
    assert!(prefix["scores"].is_null());
    let before = fs::read(dir.join("prefix")).unwrap();
    let resume = [&opts[..], &["--resume", "prefix"]].concat();
    fs::write(dir.join("data"), "t,v\n4,9\n5,9\n6,nan\n").unwrap();
    for flag in ["--trace", "--save"] {
        run(dir, &[&resume[..], &[flag, "invalid"]].concat(), false);
        assert!(!dir.join("invalid").exists());
    }
    fs::write(dir.join("data"), "t,v\n4,9\n").unwrap();
    for extra in [
        &["--eta", "0.1"][..],
        &["--steps", "2"],
        &["--lead", "1", "3"],
        &["--warmup", "1"],
        &["--save", "prefix"],
        &["--trace", "prefix"],
        &["--save", "checkpoint", "--trace", "trace"],
    ] {
        run(dir, &[&resume[..], extra].concat(), false);
    }
    let mut edited: Value = serde_json::from_slice(&before).unwrap();
    edited["state"]["pending"]["online"] = json!(0.99);
    fs::write(dir.join("edited"), edited.to_string()).unwrap();
    assert!(run(dir, &[&opts[..], &["--resume", "edited"]].concat(), false).contains("SHA-256"));
    let mut other = resume.clone();
    other[0] = "forecast";
    run(dir, &other, false);
    assert_eq!(fs::read(dir.join("prefix")).unwrap(), before);
    assert_eq!(report(dir, &resume)["rows"], 4);
}

#[test]
fn ordered_csv_keeps_identical_traces_and_checkpoints_across_unicode_padding() {
    let prefix = "t,at,v\n10,11,1.5\n";
    let plain = format!("{prefix}20,21,-2\n30,31,-2\n40,41,3\n");
    let padded_suffix = concat!(
        "\"\u{a0}v \",\"unused,\nheader\", at\u{2003},\u{3000}t\t\n",
        "\" \u{2003}-2\u{a0}\",\"unused,\nvalue\",21\u{3000},\u{a0}20\t\n",
        "-2,,31,30\n",
        "3,ignored,41,40\n",
    );
    for command in ["forecast", "changes"] {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let input = dir.join("s.csv");
        let args = [
            command,
            "s.csv",
            "--target",
            "v",
            "--time",
            "t",
            "--issued",
            "at",
            "--level-scale",
            "5",
            "--change-scale",
            "2",
            "--warmup",
            "1",
        ];
        let invoke = |extra: &[&str]| run(dir, &[&args[..], extra].concat(), true);
        let bytes = |name: &str| fs::read(dir.join(name)).unwrap();
        fs::write(&input, &plain).unwrap();
        let full = invoke(&["--save", "full"]);
        assert_eq!(invoke(&["--trace", "full.csv"]), full);
        let state = bytes("full");
        assert_eq!(
            serde_json::from_slice::<Value>(&state).unwrap()["version"],
            1
        );

        // Row one has no answer yet, so the resumed trace covers every answer.
        fs::write(&input, prefix).unwrap();
        invoke(&["--save", "prefix"]);
        fs::write(&input, padded_suffix).unwrap();
        assert_eq!(invoke(&["--resume", "prefix", "--trace", "end.csv"]), full);
        assert_eq!(bytes("end.csv"), bytes("full.csv"));
        assert_eq!(invoke(&["--resume", "prefix", "--save", "end"]), full);
        assert_eq!(bytes("end"), state);
    }
}

#[test]
fn ordered_csv_validates_even_unused_columns() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    for command in ["forecast", "changes"] {
        let args = [
            command,
            "s.csv",
            "--target",
            "v",
            "--level-scale",
            "5",
            "--change-scale",
            "2",
            "--trace",
            "trace.csv",
        ];
        let reject = |csv: &[u8], expected: &str| {
            fs::write(dir.join("s.csv"), csv).unwrap();
            let error = run(dir, &args, false);
            assert!(error.contains(expected), "{error}");
            assert!(!dir.join("trace.csv").exists());
        };
        // csv 1.4's Trim::All stripped the space and tab before validating
        // data (index 0). Both headers and rows now count those bytes.
        let invalid = "invalid UTF-8 in field 1 near byte index 2";
        reject(b"v,extra\n1,ok\n2, \t\xff\n", invalid);
        reject(b"v, \t\xff\n1,ok\n", invalid);
        reject(b"v,x,y\n1,a,b\n2,a\n", "found record with 2 fields");
        reject(
            "v,x,\u{2003}x\u{a0}\n1,a,b\n".as_bytes(),
            "CSV headers must be nonempty and unique",
        );
    }
}

#[test]
fn csv_forecasts_reproduce_the_original_traffic_questions() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::copy("examples/traffic.csv", dir.join("input.csv")).unwrap();
    let result = report(
        dir,
        &[
            "forecast",
            "input.csv",
            "--target",
            "vehicles_per_hour",
            "--time",
            "event_s",
            "--max-gap",
            "180",
            "--level-scale",
            "6000",
            "--change-scale",
            "120",
            "--trace",
            "trace.csv",
        ],
    );
    let traffic = include_str!("../../benchmarks/fixtures/streams.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|p| p["feed"] == "traffic" && !p["forecast"].is_null())
        .collect::<Vec<_>>();
    assert_eq!(result["rows"], traffic.len());
    assert_eq!(result["scored"], 23);
    assert_eq!(result["warmup"], 12);
    assert_eq!(result["pending"], 1);
    let mut trace = csv::Reader::from_path(dir.join("trace.csv")).unwrap();
    let mut absolute = [0.; 3];
    let mut squared = [0.; 3];
    let mut answers = trace.deserialize::<(usize, usize, f64, f64, Option<f64>, f64)>();
    for (i, pair) in traffic.windows(2).enumerate() {
        let (issue, answer, y, online, frozen, last) = answers.next().unwrap().unwrap();
        assert_eq!((issue, answer), (i + 1, i + 2));
        let forecast = &pair[0]["forecast"];
        assert_eq!(pair[0]["reading"]["Ok"]["value"], last);
        assert_eq!(pair[1]["reading"]["Ok"]["value"], y);
        assert!((forecast["online"].as_f64().unwrap() - online).abs() < 1e-9);
        assert_eq!(forecast["frozen"].is_null(), frozen.is_none());
        if let Some(frozen) = frozen {
            assert!((forecast["frozen"].as_f64().unwrap() - frozen).abs() < 1e-9);
            for (k, p) in [online, frozen, last].into_iter().enumerate() {
                absolute[k] += (p - y).abs();
                squared[k] += (p - y).powi(2);
            }
        }
    }
    assert!(answers.next().is_none());
    for (k, name) in ["online", "frozen", "persistence"].into_iter().enumerate() {
        let score = &result["scores"][name];
        assert!((score["mae"].as_f64().unwrap() - absolute[k] / 23.).abs() < 1e-10);
        assert!((score["rmse"].as_f64().unwrap() - (squared[k] / 23.).sqrt()).abs() < 1e-10);
    }
}

#[test]
fn delayed_forecasts_keep_the_issued_model_and_reset_history_at_a_gap() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "series.csv",
        "--time",
        "t",
        "--target",
        "v",
        "--max-gap",
        "1",
        "--steps",
        "2",
        "--warmup",
        "1",
        "--eta",
        "0.5",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    let prefix = "v,t\n0,0\n1,1\n2,2\n1,3\n";
    fs::write(dir.join("series.csv"), prefix).unwrap();
    let early = report(dir, &args);
    // Two labels have arrived, but both issues preceded the frozen model.
    assert_eq!(early["updates"], 2);
    assert_eq!(early["scores"], Value::Null);
    assert_eq!(early["latest"]["online"], 1.5);
    assert_eq!(early["latest"]["frozen"], 2.);
    fs::write(
        dir.join("series.csv"),
        format!("{prefix}4,4\n2,10\n8,11\n4,12\n"),
    )
    .unwrap();
    let full = report(dir, &args);
    assert_eq!(full["scored"], 2);
    assert_eq!(full["warmup"], 2);
    assert_eq!(full["discarded"], 2);
    assert_eq!(full["pending"], 2);
    // Row 3 forecast 3 for row 5. After the gap the retained weights
    // (0.75, 0.75), intercept 1.75 and zero change give 4.5 for row 8.
    assert_eq!(full["scores"]["online"]["mae"], 0.75);
    assert_eq!(full["scores"]["online"]["rmse"], 0.625_f64.sqrt());
    assert_eq!(full["scores"]["frozen"]["mae"], 1.);
    assert_eq!(full["scores"]["persistence"]["mae"], 2.);
}

#[test]
fn issue_clocks_disqualify_answers_already_measured_when_the_forecast_was_made() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--issued",
        "at",
        "--target",
        "v",
        "--steps",
        "2",
        "--warmup",
        "1",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    // The first two issues are answered at exactly the issue time and
    // one unit before it. Row 3 is issued at 49; its target is at 50.
    let rows = "t,at,v\n10,30,2\n20,41,3\n30,49,4\n40,49,7\n50,51,5\n60,60,9\n70,70,8\n";
    fs::write(dir.join("s.csv"), rows).unwrap();
    let result = report(dir, &args);
    assert_eq!(result["nonpositive_lead"], 2);
    assert_eq!(result["updates"], 3);
    assert_eq!(result["pending"], 2);
    assert_eq!(result["warmup"], 2);
    assert_eq!(result["scored"], 1);
    // The first eligible step is on [1,1], target +1. The next issue at
    // row 5 uses [1,-1], so its predicted change is just the 0.05 bias.
    assert!((result["scores"]["online"]["mae"].as_f64().unwrap() - 2.95).abs() < 1e-10);
    for bad in ["10,9,2\n", "10,30,2\n20,29,3\n", "10,bad,2\n"] {
        fs::write(dir.join("s.csv"), format!("t,at,v\n{bad}")).unwrap();
        assert!(run(dir, &args, false).contains("record"));
    }
}

const IRREGULAR: &str = "t,at,v\n0,0,0\n1,1,1\n2,2,2\n3,4,3\n4,4,4\n7,7,7\n8,8,8\n9,9,9\n12,12,12\n13,13,13\n18,18,18\n";

#[test]
fn lead_window_resolves_oldest_first_and_scores_by_issue_row() {
    let dir = tempdir().unwrap();
    let args = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--issued",
        "at",
        "--target",
        "v",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
        "--warmup",
        "1",
        "--eta",
        "0.5",
        "--max-gap",
        "3",
        "--lead",
        "2",
        "3",
        "--score-from-row",
        "4",
        "--trace",
        "trace.csv",
    ];
    fs::write(dir.path().join("s.csv"), IRREGULAR).unwrap();
    let s = report(dir.path(), &args);
    assert_eq!(s["lead"], json!([2, 3]));
    assert!(s["steps"].is_null() && s["latest"]["target_row"].is_null());
    assert_eq!(s["latest"]["issued"], 18);
    assert_eq!(s["rows"], 11);
    assert_eq!(s["updates"], 7);
    assert_eq!(s["warmup"], 2);
    assert_eq!(s["training_only"], 1);
    assert_eq!(s["scored"], 4);
    assert_eq!(s["distinct_answers"], 3);
    assert_eq!(s["expired"], 1);
    assert_eq!(s["discarded"], 2);
    assert_eq!(s["pending"], 1);
    assert_eq!(s["scores"]["persistence"]["mae"], 3.);
    assert_eq!(s["scores"]["frozen"]["mae"], 2.);
    let mut trace = csv::Reader::from_path(dir.path().join("trace.csv")).unwrap();
    let rows: Vec<_> = trace
        .deserialize::<(usize, usize, f64, f64, Option<f64>, f64)>()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        rows.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(),
        [(1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (6, 8), (8, 9)]
    );
    // Row 3 still trains. Both row 4 and row 5 are answered at the upper
    // boundary by row 6. Reversing their updates changes row 6's forecast.
    assert_eq!(rows[4].3, 5.75);
    assert_eq!(rows[5].3, 8.9375);
}

#[test]
fn restarting_at_each_boundary_keeps_pending_questions_and_cumulative_scores() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let options = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--issued",
        "at",
        "--target",
        "v",
        "--level-scale",
        "5",
        "--change-scale",
        "2",
        "--warmup",
        "1",
        "--max-gap",
        "3",
        "--score-from-row",
        "4",
    ];
    for (mode, delay) in [
        ("lead", &["--lead", "2", "3"][..]),
        ("step", &["--steps", "2"]),
    ] {
        let base = [&options[..], delay].concat();
        let all = format!("{mode}.json");
        let file = dir.join("s.csv");
        fs::write(&file, IRREGULAR).unwrap();
        let uninterrupted = report(dir, &[&base[..], &["--save", &all]].concat());
        let rows: Vec<_> = IRREGULAR.lines().skip(1).collect();
        let mut last = String::new();
        let mut result = Value::Null;
        for (i, row) in rows.iter().enumerate() {
            let next = format!("{mode}-{i}.json");
            fs::write(&file, format!("t,at,v\n{row}\n")).unwrap();
            let mut args = base.clone();
            if !last.is_empty() {
                args.extend(["--resume", &last]);
            }
            args.extend(["--save", &next]);
            result = report(dir, &args);
            assert_eq!(result["rows"], i + 1);
            last = next;
        }
        assert_eq!(result, uninterrupted);
        assert_eq!(
            fs::read(dir.join(&last)).unwrap(),
            fs::read(dir.join(&all)).unwrap()
        );
        if mode == "lead" {
            // A trace on the resumed segment contains answers to earlier
            // questions, with row numbers relative to the original input.
            fs::write(&file, "t,at,v\n7,7,7\n").unwrap();
            let resumed = report(
                dir,
                &[
                    &base[..],
                    &["--resume", "lead-4.json", "--trace", "cross.csv"],
                ]
                .concat(),
            );
            assert_eq!(resumed["scored"], 2);
            let trace = fs::read_to_string(dir.join("cross.csv")).unwrap();
            assert!(trace.lines().nth(1).unwrap().starts_with("4,6,"));
            assert!(trace.lines().nth(2).unwrap().starts_with("5,6,"));
        }
    }
}

#[test]
fn a_gap_can_hide_overflow_even_when_every_forecast_is_perfect() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--target",
        "v",
        "--time",
        "t",
        "--max-gap",
        "1",
        "--level-scale",
        "1e200",
        "--change-scale",
        "1",
        "--warmup",
        "1",
    ];
    let input = |rows| fs::write(dir.join("s.csv"), format!("t,v\n{rows}")).unwrap();
    input("1,-1e200\n2,-1e200\n3,-1e200\n");
    let first = report(dir, &[&args[..], &["--save", "before"]].concat());
    assert_eq!(first["scored"], 1);
    let original = fs::read(dir.join("before")).unwrap();
    let resume = [&args[..], &["--resume", "before"]].concat();
    // The gap discards the pending forecast. The next prediction has
    // zero error, but the two scored target levels have infinite scatter.
    input("5,1e200\n6,1e200\n");
    for flag in ["--trace", "--save"] {
        let err = run(dir, &[&resume[..], &[flag, "invalid"]].concat(), false);
        assert!(
            err.contains("record 5") && err.contains("overflow"),
            "{err}"
        );
        assert!(!dir.join("invalid").exists());
    }
    assert_eq!(fs::read(dir.join("before")).unwrap(), original);
    input("5,-1e200\n6,-1e200\n");
    let after = report(dir, &[&resume[..], &["--save", "after"]].concat());
    assert_eq!(after["scored"], 2);
    assert_eq!(after["scores"]["online"]["rmse"], 0.);
}

#[test]
fn failed_continuations_leave_the_saved_forecast_intact() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let opts = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--issued",
        "at",
        "--target",
        "v",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    let file = dir.join("s.csv");
    fs::write(&file, "t,at,v\n10,20,1\n11,21,2\n").unwrap();
    report(dir, &[&opts[..], &["--save", "old.json"]].concat());
    let old = dir.join("old.json");
    let original = fs::read(&old).unwrap();
    let resume = [&opts[..], &["--resume", "old.json", "--save", "new.json"]].concat();
    for rows in ["", "11,22,3\n", "12,20,3\n", "12,22,3\n13,23,nan\n"] {
        fs::write(&file, format!("t,at,v\n{rows}")).unwrap();
        run(dir, &resume, false);
        assert!(!dir.join("new.json").exists());
    }
    fs::write(&file, "t,at,v\n22,23,3\n").unwrap();
    for changed in [
        ["--eta", "0.2"],
        ["--steps", "3"],
        ["--warmup", "1"],
        ["--score-from-row", "3"],
    ] {
        assert!(run(dir, &[&resume[..], &changed].concat(), false).contains("settings differ"));
    }
    run(
        dir,
        &[&opts[..], &["--resume", "old.json", "--save", "old.json"]].concat(),
        false,
    );
    assert_eq!(fs::read(&old).unwrap(), original);
    let mut edited: Value = serde_json::from_slice(&original).unwrap();
    edited["state"]["pending"][0]["persistence"] = json!(0.);
    fs::write(dir.join("bad.json"), edited.to_string()).unwrap();
    let args = [&opts[..], &["--resume", "bad.json", "--save", "new.json"]].concat();
    assert!(run(dir, &args, false).contains("SHA-256"));
    fs::write(dir.join("bad.json"), vec![0u8; 4 * 1024 * 1024 + 1]).unwrap();
    assert!(run(dir, &args, false).contains("4 MiB"));
    assert!(!dir.join("new.json").exists());
    assert_eq!(report(dir, &resume)["rows"], 3);
}

#[test]
fn lead_windows_require_both_clocks_and_cover_the_full_integer_range() {
    let dir = tempdir().unwrap();
    let base = [
        "forecast",
        "s.csv",
        "--target",
        "v",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    let args = [base.as_slice(), &["--time", "t", "--issued", "at"]].concat();
    fs::write(
        dir.path().join("s.csv"),
        format!("t,at,v\n{0},{0},1\n{1},{1},2\n", i64::MIN, i64::MAX),
    )
    .unwrap();
    for bad in [
        &["--lead", "0", "1"][..],
        &["--lead", "3", "2"],
        &["--lead", "2", "3", "--steps", "1"],
        &["--lead", "2", "3", "--lead", "4", "5"],
        &["--lead", "1", "2", "--score-from-row", "0"],
    ] {
        run(dir.path(), &[&args[..], bad].concat(), false);
    }
    run(
        dir.path(),
        &[&base[..], &["--time", "t", "--lead", "2", "3"]].concat(),
        false,
    );
    let max = u64::MAX.to_string();
    let result = report(dir.path(), &[&args[..], &["--lead", &max, &max]].concat());
    assert_eq!(result["updates"], 1);
    assert_eq!(result["pending"], 1);
    assert_eq!(result["scores"], Value::Null);
}

#[test]
fn waiting_for_a_distant_measurement_cannot_grow_the_queue_without_limit() {
    let dir = tempdir().unwrap();
    let args = [
        "forecast",
        "s.csv",
        "--target",
        "v",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
        "--time",
        "t",
        "--issued",
        "at",
        "--lead",
        "20000",
        "20000",
    ];
    let mut csv = String::from("t,at,v\n");
    for t in 0..10_000 {
        csv.push_str(&format!("{t},{t},0\n"));
    }
    let path = dir.path().join("s.csv");
    fs::write(&path, &csv).unwrap();
    assert_eq!(report(dir.path(), &args)["pending"], 10_000);
    csv.push_str("10000,10000,0\n");
    fs::write(path, csv).unwrap();
    let failed = run(
        dir.path(),
        &[&args[..], &["--trace", "partial.csv"]].concat(),
        false,
    );
    assert!(failed.contains("pending forecasts at record 10001"));
    assert!(!dir.path().join("partial.csv").exists());
}

#[test]
fn regular_series_restart_after_both_missing_and_short_ticks() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("s.csv"),
        "t,v\n0,2\n6,4\n9,5\n15,6\n27,9\n33,10\n39,12\n",
    )
    .unwrap();
    let result = report(
        dir,
        &[
            "forecast",
            "s.csv",
            "--time",
            "t",
            "--target",
            "v",
            "--interval",
            "6",
            "--steps",
            "2",
            "--level-scale",
            "10",
            "--change-scale",
            "1",
        ],
    );
    assert_eq!(result["discarded"], 4);
    assert_eq!(result["pending"], 2);
    assert_eq!(result["updates"], 1);
    assert_eq!(result["nonpositive_lead"], 0);
    assert_eq!(result["scores"], Value::Null);
}

#[test]
fn invalid_series_never_publish_a_partial_trace_or_overwrite_a_file() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--target",
        "v",
        "--level-scale",
        "10",
        "--change-scale",
        "2",
        "--trace",
        "trace.csv",
    ];
    for suffix in ["2,7", "1,7", "3,inf", "3,", "3,NaN", "bad,3"] {
        fs::write(dir.join("s.csv"), format!("t,v\n1,1\n2,2\n{suffix}\n")).unwrap();
        assert!(run(dir, &args, false).contains("record 3"));
        assert!(!dir.join("trace.csv").exists());
    }
    fs::write(dir.join("s.csv"), "t,v\n1,1\n2,2\n").unwrap();
    fs::write(dir.join("trace.csv"), "previous trace").unwrap();
    run(dir, &args, false);
    assert_eq!(
        fs::read_to_string(dir.join("trace.csv")).unwrap(),
        "previous trace"
    );
}

#[test]
fn ridge_tutorial_scores_held_out_rows_and_resumes_across_processes() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    for file in ["trips.csv", "held-out.csv", "more-trips.csv"] {
        fs::copy(Path::new("examples").join(file), dir.join(file)).unwrap();
    }
    run(
        dir,
        &[
            "fit",
            "ridge",
            "trips.csv",
            "model.json",
            "--target",
            "minutes",
            "--batch-size",
            "2",
        ],
        true,
    );
    // Balanced design, means (2,1,8), cross products (8,4), Gram = 4I.
    // Alpha 1 gives slopes (1.6,0.8); test columns are in reverse order.
    let scores = report(
        dir,
        &["score", "model.json", "held-out.csv", "--batch-size", "1"],
    );
    assert_eq!(scores["rows"], 3);
    for (metric, expected) in [("mae", 2. / 3.), ("rmse", (2f64 / 3.).sqrt()), ("r2", 0.96)] {
        assert!((scores[metric].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    run(dir, &["update", "model.json", "more-trips.csv"], true);
    let summary = report(dir, &["inspect", "model.json"]);
    assert_eq!(summary["rows"], 6);
    assert_eq!(summary["features"], json!(["km", "stops"]));
    fs::write(dir.join("query.csv"), "stops,km\n1,3\n").unwrap();
    let prediction = run(dir, &["predict", "model.json", "query.csv"], true);
    let mut lines = prediction.lines();
    assert_eq!(lines.next(), Some("prediction"));
    let y: f64 = lines.next().unwrap().parse().unwrap();
    assert!((y - (8. + 24. / 13.)).abs() < 1e-12);
}

#[test]
fn gaussian_nb_keeps_quoted_labels_and_appends_new_probability_columns() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("a.csv"),
        "type,x\n\"red, dark\",0\n\"red, dark\",1\nblue,8\nblue,9\n",
    )
    .unwrap();
    fs::write(dir.join("b.csv"), "x,type\n-9,green\n-8,green\n").unwrap();
    fs::write(
        dir.join("c.csv"),
        "x,type\n8.5,blue\n0.3,\"red, dark\"\n-8.7,green\n",
    )
    .unwrap();
    run(
        dir,
        &[
            "fit",
            "gaussian-nb",
            "a.csv",
            "m",
            "--target",
            "type",
            "--batch-size",
            "1",
        ],
        true,
    );
    run(dir, &["update", "m", "b.csv"], true);
    assert_eq!(
        report(dir, &["inspect", "m"])["classes"],
        json!(["red, dark", "blue", "green"])
    );
    assert_eq!(
        run(dir, &["predict", "m", "c.csv"], true),
        "prediction\nblue\n\"red, dark\"\ngreen\n"
    );
    let csv = run(dir, &["predict", "m", "c.csv", "--proba"], true);
    let mut reader = csv::Reader::from_reader(csv.as_bytes());
    assert_eq!(
        reader.headers().unwrap().iter().collect::<Vec<_>>(),
        ["p:red, dark", "p:blue", "p:green"]
    );
    let rows: Vec<Vec<f64>> = reader.deserialize().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 3);
    for (row, j) in rows.iter().zip([1, 0, 2]) {
        assert!(row[j] > 0.99);
        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    assert_eq!(
        report(dir, &["score", "m", "c.csv"]),
        json!({"rows":3,"accuracy":1.})
    );
}

#[test]
fn cluster_unlabeled_rows_and_resume_with_reordered_headers() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    for file in ["sessions.csv", "new-sessions.csv", "check-sessions.csv"] {
        fs::copy(Path::new("examples").join(file), dir.join(file)).unwrap();
    }
    let fit = [
        "fit",
        "mini-batch-kmeans",
        "sessions.csv",
        "m",
        "--clusters",
        "2",
        "--seed",
        "17",
    ];
    for bad in [
        ["--batch-size", "1"],
        ["--alpha", "1"],
        ["--target", "orders"],
    ] {
        run(dir, &[fit.as_slice(), bad.as_slice()].concat(), false);
        assert!(!dir.join("m").exists());
    }
    run(dir, &fit, true);
    let score = ["score", "m", "check-sessions.csv", "--batch-size", "1"];
    assert_eq!(
        report(dir, &score),
        json!({"rows":4,"inertia":3.,"mean_squared_distance":0.75})
    );
    let pred = run(dir, &["predict", "m", "check-sessions.csv"], true);
    let ids: Vec<_> = pred.lines().collect();
    assert_eq!(ids[0], "cluster");
    assert_eq!(ids[1], ids[3]);
    assert_eq!(ids[2], ids[4]);
    assert_ne!(ids[1], ids[2]);
    run(
        dir,
        &["predict", "m", "check-sessions.csv", "--proba"],
        false,
    );
    run(dir, &["update", "m", "new-sessions.csv"], true);
    assert_eq!(
        report(dir, &["inspect", "m"]),
        json!({"algorithm":"mini-batch-kmeans",
        "features":["visits","orders"],"clusters":2,"steps":2,"rows":6,"version":1,"target":null})
    );
    assert_eq!(
        report(dir, &score),
        json!({"rows":4,"inertia":5.,"mean_squared_distance":1.25})
    );
    let before = fs::read(dir.join("m")).unwrap();
    fs::write(dir.join("bad.csv"), "orders,visits\n2,4\n3,oops\n").unwrap();
    run(dir, &["update", "m", "bad.csv", "--batch-size", "1"], false);
    assert_eq!(fs::read(dir.join("m")).unwrap(), before);
}

#[test]
fn bad_rows_headers_or_checkpoint_versions_do_not_replace_the_last_fit() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let model = dir.join("m");
    let fit = ["fit", "ridge", "data.csv", "m", "--target", "y"];
    fs::write(dir.join("data.csv"), "x,y\n1,2\n2,4\n").unwrap();
    run(dir, &fit, true);
    let saved = fs::read(&model).unwrap();
    fs::write(dir.join("data.csv"), "x,y\n1,3\n").unwrap();
    run(dir, &fit, false);
    for text in [
        "x,y\n3,6\nNaN,8\n",
        "x,x,y\n1,2,3\n",
        "x,y\n",
        "z,y\n1,2\n",
        "x,y,z\n1,2,3\n",
        "x,y\n1,inf\n",
    ] {
        fs::write(dir.join("data.csv"), text).unwrap();
        run(
            dir,
            &["update", "m", "data.csv", "--batch-size", "1"],
            false,
        );
        assert_eq!(fs::read(&model).unwrap(), saved);
    }
    let mut invalid: Value = serde_json::from_slice(&saved).unwrap();
    invalid["version"] = json!(37);
    fs::write(&model, invalid.to_string()).unwrap();
    assert!(run(dir, &["inspect", "m"], false).contains("unsupported checkpoint version"));
}
