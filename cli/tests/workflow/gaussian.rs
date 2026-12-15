use super::{Path, Value, fs, json, report, run, tempdir};
use sklearn_rust::{array, naive_bayes::GaussianNB};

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

fn input(dir: &Path, rows: &[&str]) {
    fs::write(dir.join("s.csv"), format!("t,at,v\n{}\n", rows.join("\n"))).unwrap();
}

#[test]
fn gaussian_is_opt_in_even_before_the_first_answer() {
    // Version-one checksums for this single question, before --gaussian.
    for (extra, checksum) in [
        (
            &[][..],
            "9617210fb01698f9222b4e946de3d115faaf14161f6df9ab5123d6894e487fbb",
        ),
        (
            &["--recent"][..],
            "05e6ab4a78b562c9c829b989eb072e2a71b9c18fab86940d6272962a9e026f9f",
        ),
    ] {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let old = [ARGS, extra].concat();
        let new = [old.as_slice(), &["--gaussian"]].concat();
        input(dir, &["0,0,0"]);
        let before = report(dir, &[&old[..], &["--save", "old"]].concat());
        let saved: Value = serde_json::from_slice(&fs::read(dir.join("old")).unwrap()).unwrap();
        assert_eq!(saved["sha256"], checksum);
        assert!(before.get("gaussian").is_none());
        assert!(before["latest"].get("gaussian").is_none());
        let now = report(dir, &[&new[..], &["--save", "new"]].concat());
        assert_eq!(now["latest"]["gaussian"], 0.5);
        assert_eq!(now["gaussian"]["scores"], Value::Null);
        input(dir, &["1,1,0"]);
        for (args, path) in [(&new, "old"), (&old, "new")] {
            let err = run(dir, &[&args[..], &["--resume", path]].concat(), false);
            assert!(err.contains("settings differ"));
        }
        let mut edited: Value =
            serde_json::from_slice(&fs::read(dir.join("new")).unwrap()).unwrap();
        assert_eq!(edited["policy"]["gaussian"], true);
        edited["state"]["pending"]["gaussian"] = json!(0.25);
        fs::write(dir.join("edited"), edited.to_string()).unwrap();
        let err = run(dir, &[&new[..], &["--resume", "edited"]].concat(), false);
        assert!(err.contains("SHA-256"));
    }
}

#[test]
fn default_warmup_scores_the_first_surprise_before_learning_it() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let mut rows: Vec<_> = (0..=12).map(|i| format!("{i},{i},0")).collect();
    rows.push("13,13,1".into());
    input(dir, &rows.iter().map(String::as_str).collect::<Vec<_>>());
    let mut full = report(dir, &[ARGS, &["--gaussian", "--trace", "trace"]].concat());
    let mut csv = csv::Reader::from_path(dir.join("trace")).unwrap();
    assert_eq!(csv.headers().unwrap().get(13), Some("gaussian"));
    let trace: Vec<_> = csv.records().map(Result::unwrap).collect();
    assert_eq!(trace.len(), 13);
    assert_eq!(&trace[0][13], "0.5");
    assert!(trace[1..].iter().all(|q| &q[13] == "0.0"));
    assert_eq!(full["warmup"], 12);
    assert_eq!(full["scored"], 1);
    let metrics = |p: f64| {
        json!({
            "brier": (1. - p).powi(2),
            "log_loss": -p.max(f64::EPSILON).ln(),
            "confident_errors": usize::from(p <= 0.05),
        })
    };
    let baseline = 1. / 14.;
    assert_eq!(
        full["gaussian"]["scores"],
        json!({
            "changes": 1, "mean_brier_delta": 1. - (1.0_f64 - baseline).powi(2),
            "gaussian": metrics(0.), "frequency": metrics(baseline),
            "online": metrics(trace[12][8].parse().unwrap()),
        })
    );
    full.as_object_mut().unwrap().remove("gaussian");
    full["latest"].as_object_mut().unwrap().remove("gaussian");
    assert_eq!(full, report(dir, &[ARGS, &["--trace", "old"]].concat()));
    let old = fs::read_to_string(dir.join("old")).unwrap();
    let new = fs::read_to_string(dir.join("trace")).unwrap();
    for (line, extended) in old.lines().zip(new.lines()) {
        assert_eq!(extended.rsplit_once(',').unwrap().0, line);
    }
}

#[test]
fn skips_cutoff_and_new_class_survive_restarts_with_recent() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let rows = [
        "0,0,0", "1,2,1", "2,2,2", "10,10,3", "11,11,4", "12,12,4", "13,13,4", "14,14,2",
        "15,15,3", "16,16,3", "17,17,2",
    ];
    let args = [
        ARGS,
        &[
            "--warmup",
            "1",
            "--score-from-row",
            "5",
            "--recent",
            "--gaussian",
        ],
    ]
    .concat();
    let check = |extra: &[&str]| report(dir, &[&args[..], extra].concat());
    input(dir, &rows);
    let full = check(&["--save", "full"]);
    let bytes = fs::read(dir.join("full")).unwrap();
    assert_eq!(full["training_only"], 1);
    assert_eq!(full["updates"], 8);
    assert_eq!(full["scored"], 6);
    assert_eq!(full["gaussian"]["scores"]["changes"], 3);
    for key in ["frequency", "online"] {
        for metric in ["brier", "log_loss"] {
            assert_eq!(
                full["gaussian"]["scores"][key][metric],
                full["recent"]["scores"][key][metric]
            );
        }
    }
    // Independent batch fit on the eight answered issues. The gap resets
    // the step feature at issue 4. Neither skip contributes a training row.
    let features = array![
        [0., 0., 0.],
        [0.3, 0., 0.],
        [0.4, 0.5, 1.],
        [0.4, 0., 0.],
        [0.4, 0., 0.],
        [0.2, 1., 1.],
        [0.3, 0.5, 1.],
        [0.3, 0., 0.],
    ];
    let labels = array![1, 1, 0, 0, 1, 1, 0, 1];
    let model = GaussianNB::fit(&features, &labels).unwrap();
    let p = model.predict_proba(&array![[0.2, 0.5, 1.]]).unwrap();
    assert!((full["latest"]["gaussian"].as_f64().unwrap() - p[[0, 1]]).abs() < 1e-12);
    assert_eq!(full, check(&["--trace", "trace"]));
    let mut csv = csv::Reader::from_path(dir.join("trace")).unwrap();
    assert_eq!(csv.headers().unwrap().get(17), Some("gaussian"));
    let trace: Vec<_> = csv.records().map(Result::unwrap).collect();
    assert_eq!(&trace[1][10], "nonpositive_lead");
    assert_eq!(&trace[2][10], "gap");
    assert!(trace[1..=4].iter().all(|q| &q[17] == "1.0"));
    let mut delta = 0.;
    for q in &trace[4..] {
        let y = f64::from(q[11].parse::<bool>().unwrap());
        let loss = |i: usize| (q[i].parse::<f64>().unwrap() - y).powi(2);
        delta += loss(17) - loss(9);
    }
    assert_eq!(full["gaussian"]["scores"]["mean_brier_delta"], delta / 6.);
    for split in [1, 2, 4, 5, 6, 9] {
        let prefix = format!("prefix-{split}");
        let end = format!("end-{split}");
        input(dir, &rows[..split]);
        let first = check(&["--save", &prefix]);
        if split <= 5 {
            assert_eq!(first["gaussian"]["scores"], Value::Null);
        } else if split == 6 {
            let scores = &first["gaussian"]["scores"]["gaussian"];
            assert_eq!(scores["brier"], 1.);
            assert_eq!(scores["confident_errors"], 1);
        }
        input(dir, &rows[split..]);
        assert_eq!(check(&["--resume", &prefix, "--save", &end]), full);
        assert_eq!(fs::read(dir.join(end)).unwrap(), bytes);
        if split == 5 {
            assert_eq!(check(&["--resume", &prefix, "--trace", "tail"]), full);
            let tail = csv::Reader::from_path(dir.join("tail")).unwrap();
            let tail: Vec<_> = tail.into_records().map(Result::unwrap).collect();
            assert_eq!(tail, trace[4..]);
        }
    }
}
