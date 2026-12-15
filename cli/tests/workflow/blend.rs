use super::{Path, Value, fs, json, report, run, tempdir};

const ARGS: &[&str] = &[
    "changes",
    "s.csv",
    "--target",
    "v",
    "--level-scale",
    "10",
    "--change-scale",
    "2",
    "--time",
    "t",
    "--issued",
    "at",
    "--max-gap",
    "2",
];
const BOTH: &[&str] = &["--recent", "--gaussian"];
const FIELDS: [&str; 4] = ["prior_updates", "recent_weight", "adaptive", "equal"];

fn input(dir: &Path, rows: &[&str]) {
    fs::write(dir.join("s.csv"), format!("t,at,v\n{}\n", rows.join("\n"))).unwrap();
}

#[test]
fn blend_requires_both_flags_and_waits_for_warmup_even_from_row_one() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    input(dir, &["0,0,0", "1,1,0", "2,2,0"]);
    for flags in [&[][..], &["--recent"], &["--gaussian"]] {
        let args = [ARGS, flags, &["--blend-from-row", "1"]].concat();
        run(dir, &args, false);
    }
    for start in ["0", "2"] {
        let args = [ARGS, BOTH, &["--blend-from-row", start]].concat();
        assert!(run(dir, &args, false).contains("--blend-from-row"));
    }

    let plain = [ARGS, BOTH, &["--warmup", "2"]].concat();
    let blend = [&plain[..], &["--blend-from-row", "1"]].concat();
    let old = report(dir, &[&plain[..], &["--save", "plain"]].concat());
    assert!(old.get("blend").is_none());
    assert!(FIELDS.iter().all(|&key| old["latest"].get(key).is_none()));
    let saved: Value = serde_json::from_slice(&fs::read(dir.join("plain")).unwrap()).unwrap();
    assert!(saved["policy"].get("blend_from_row").is_none());
    assert!(saved["state"].get("blend").is_none());
    let first = report(dir, &[&blend[..], &["--save", "first"]].concat());
    assert_eq!(first["blend"], json!({"from_row": 1, "scores": null}));
    assert_eq!(first["latest"]["prior_updates"], 0);
    assert_eq!(first["latest"]["recent_weight"], 0.5);
    assert_eq!(first["latest"]["adaptive"], 0.125);
    assert_eq!(first["latest"]["equal"], 0.125);

    input(dir, &["3,3,1"]);
    for (args, path) in [(&plain, "first"), (&blend, "plain")] {
        let err = run(dir, &[&args[..], &["--resume", path]].concat(), false);
        assert!(err.contains("settings differ"));
    }
    let next = report(dir, &[&blend[..], &["--resume", "first"]].concat());
    assert_eq!(next["latest"]["prior_updates"], 1);
    assert_eq!(next["blend"]["scores"]["adaptive"], 0.875_f64.powi(2));
    assert_eq!(next["blend"]["scores"]["mean_brier_delta"], 0.);
}

#[test]
fn train_and_score_by_issue_row_across_skips_and_restarts() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    // Only issue 3 trains the weight before scoring. The gap at 4 and
    // nonpositive lead at 5 leave its weight in place for issue 6.
    let rows = [
        "0,0,0", "1,1,0", "2,2,0", "3,3,0", "10,11,1", "11,11,0", "12,12,1", "13,13,1", "20,20,0",
        "21,21,0",
    ];
    let plain = [ARGS, BOTH, &["--warmup", "1", "--score-from-row", "6"]].concat();
    let args = [&plain[..], &["--blend-from-row", "3"]].concat();
    let check = |extra: &[&str]| report(dir, &[&args[..], extra].concat());
    input(dir, &rows);
    let old = report(dir, &[&plain[..], &["--trace", "plain"]].concat());
    let all = check(&["--trace", "trace"]);
    for key in ["scores", "recent", "gaussian", "later"] {
        assert_eq!(all[key], old[key]);
    }
    assert_eq!(all["latest"]["prior_updates"], 4);
    assert_eq!(all["scored"], 3);
    let mut csv = csv::Reader::from_path(dir.join("trace")).unwrap();
    let headers = csv.headers().unwrap();
    assert_eq!(headers.get(17), Some("gaussian"));
    assert_eq!(headers.iter().skip(18).collect::<Vec<_>>(), FIELDS);
    let trace: Vec<_> = csv.records().map(Result::unwrap).collect();
    let plain_trace = fs::read_to_string(dir.join("plain")).unwrap();
    let full_trace = fs::read_to_string(dir.join("trace")).unwrap();
    for (old, new) in plain_trace.lines().zip(full_trace.lines()) {
        assert_eq!(new.rsplitn(5, ',').last().unwrap(), old);
    }
    assert_eq!(&trace[3][10], "gap");
    assert_eq!(&trace[4][10], "nonpositive_lead");
    assert_eq!(&trace[7][10], "gap");
    let p = |row: usize, col: usize| trace[row][col].parse::<f64>().unwrap();
    for (i, updates) in [0, 0, 0, 1, 1, 1, 2, 3, 3].into_iter().enumerate() {
        assert_eq!(trace[i][18].parse::<usize>().unwrap(), updates);
    }
    assert_eq!((p(2, 16), p(2, 17), p(2, 19)), (0.25, 0., 0.5));
    let w = 8. / 17.; // One repeat with recent = 1/4 and Gaussian = 0.
    for i in 3..=5 {
        assert_eq!((p(i, 19), p(i, 20), p(i, 21)), (w, w * 0.2, 0.1));
    }
    let (mut adaptive, mut equal, mut delta) = (0., 0., 0.);
    for (i, y) in [(5, 1.), (6, 0.), (8, 0.)] {
        let a = (p(i, 20) - y).powi(2);
        let e = (p(i, 21) - y).powi(2);
        adaptive += a;
        equal += e;
        delta += a - e;
    }
    assert_eq!(
        all["blend"],
        json!({"from_row": 3, "scores": {
            "changes": 1, "adaptive": adaptive / 3., "equal": equal / 3., "mean_brier_delta": delta / 3.
        }})
    );

    assert_eq!(check(&["--save", "full"]), all);
    let bytes = fs::read(dir.join("full")).unwrap();
    for split in [6, 8] {
        let prefix = format!("prefix-{split}");
        let end = format!("end-{split}");
        input(dir, &rows[..split]);
        let first = check(&["--save", &prefix]);
        for (i, field) in FIELDS.into_iter().enumerate() {
            assert_eq!(
                first["latest"][field].as_f64().unwrap(),
                p(split - 1, 18 + i)
            );
        }
        input(dir, &rows[split..]);
        if split == 6 {
            assert_eq!(first["blend"]["scores"], Value::Null);
            let wrong = [&plain[..], &["--blend-from-row", "4", "--resume", &prefix]].concat();
            assert!(run(dir, &wrong, false).contains("settings differ"));
            assert_eq!(check(&["--resume", &prefix, "--trace", "tail"]), all);
            let tail = csv::Reader::from_path(dir.join("tail")).unwrap();
            let tail: Vec<_> = tail.into_records().map(Result::unwrap).collect();
            assert_eq!(tail, trace[split - 1..]);
        }
        assert_eq!(check(&["--resume", &prefix, "--save", &end]), all);
        assert_eq!(fs::read(dir.join(end)).unwrap(), bytes);
    }
}
