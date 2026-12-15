//! Resolve the same history on either side of the 32-answer boundary.
use super::{Value, fs, report, run, tempdir};

#[test]
fn skipped_questions_add_no_bits_and_old_changes_leave_after_32_answers() {
    let temp = tempdir().unwrap();
    let dir = temp.path();
    // The first answer is a change, followed by two unresolved questions,
    // 32 repeats, a change, a repeat and a change.
    let mut rows = vec!["0,0,0".to_string(), "1,2,1".into(), "2,2,2".into()];
    rows.extend(
        (20..=55).map(|t| format!("{t},{t},{}", 3 + i32::from(t >= 53) + i32::from(t == 55))),
    );
    let input = |part: &[String]| {
        fs::write(dir.join("s.csv"), format!("t,at,v\n{}\n", part.join("\n"))).unwrap()
    };
    for first in ["1", "35"] {
        let args = [
            "changes",
            "s.csv",
            "--target",
            "v",
            "--level-scale",
            "10",
            "--change-scale",
            "1",
            "--time",
            "t",
            "--issued",
            "at",
            "--max-gap",
            "2",
            "--warmup",
            "1",
            "--score-from-row",
            first,
            "--recent",
        ];
        input(&rows);
        let trace = format!("trace-{first}");
        let all = report(dir, &[&args[..], &["--trace", &trace]].concat());
        let saved = format!("all-{first}");
        assert_eq!(all, report(dir, &[&args[..], &["--save", &saved]].concat()));
        let full = fs::read(dir.join(&saved)).unwrap();
        let state: Value = serde_json::from_slice(&full).unwrap();
        let levels = &state["state"]["recent"]["ranking"]["levels"];
        assert_eq!(
            levels.as_array().unwrap().len(),
            if first == "35" { 33 } else { 1156 }
        );
        let mut csv = csv::Reader::from_path(dir.join(&trace)).unwrap();
        let trace: Vec<_> = csv.records().map(Result::unwrap).collect();
        assert_eq!(trace.len(), rows.len() - 1);
        assert_eq!(&trace[1][10], "nonpositive_lead");
        assert_eq!(&trace[2][10], "gap");
        // The trace reports the history before each answer enters it.
        assert_eq!(&trace[3][15], "1");
        assert_eq!(&trace[34][15], "2147483648");
        assert_eq!(&trace[35][15], "0");
        assert_eq!(all["latest"]["recent_bits"], 5);
        assert_eq!(all["updates"], 36);
        let mut history = Vec::<usize>::new();
        let mut scored = Vec::new();
        for r in &trace {
            let past = &history[history.len().saturating_sub(32)..];
            let k = past.iter().sum::<usize>();
            let p = (k + 1) as f64 / (past.len() + 2) as f64;
            assert_eq!(r[13].parse::<usize>().unwrap(), past.len());
            assert_eq!(r[14].parse::<usize>().unwrap(), k);
            assert_eq!(r[16].parse::<f64>().unwrap(), p);
            if r[11].is_empty() {
                continue;
            }
            let y = usize::from(r[11].parse::<bool>().unwrap());
            if &r[12] == "true" {
                scored.push((y, p));
            }
            history.push(y);
        }
        // Recount at every positive threshold using the unrounded fractions.
        let hits: Vec<_> = scored.iter().filter(|r| r.0 == 1).collect();
        let precision = |p: f64| {
            let top = scored.iter().filter(|r| r.1 >= p);
            top.clone().map(|r| r.0).sum::<usize>() as f64 / top.count() as f64
        };
        let ap = hits.iter().map(|r| precision(r.1)).sum::<f64>() / hits.len() as f64;
        let metrics = &all["recent"]["scores"]["recent"];
        assert!((metrics["average_precision"].as_f64().unwrap() - ap).abs() < 1e-14);
        if first == "35" {
            assert_eq!(scored.len(), 4);
            assert!((ap - 5. / 12.).abs() < 1e-14);
        }
        for split in [2, 4, 12, 35, 36, 37] {
            let prefix = format!("prefix-{first}-{split}");
            let end = format!("end-{first}-{split}");
            input(&rows[..split]);
            let saved = report(dir, &[&args[..], &["--save", &prefix]].concat());
            if split <= 4 || (first == "35" && split <= 35) {
                assert!(saved["recent"]["scores"].is_null());
            } else if split <= 36 {
                assert!(saved["recent"]["scores"]["recent"]["average_precision"].is_null());
            }
            input(&rows[split..]);
            let next = [&args[..], &["--resume", &prefix, "--save", &end]].concat();
            assert_eq!(report(dir, &next), all);
            assert_eq!(fs::read(dir.join(end)).unwrap(), full);
            if split == 35 {
                let wrong = [&args[..args.len() - 1], &["--resume", &prefix]].concat();
                assert!(run(dir, &wrong, false).contains("settings differ"));
            }
        }
    }
}
