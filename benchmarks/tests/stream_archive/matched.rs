//! Reconstruct pairs by enumerating eligible starts in the two logs.
//! Neither the benchmark's matching algorithm nor its histogram is used.
use serde_json::{Value, json};
use std::{fs, path::Path};

fn n(v: &Value) -> i64 {
    v.as_i64().unwrap()
}

struct Window {
    index: usize,
    start: i64,
    row: Value,
}

impl Window {
    fn side(&self) -> Value {
        json!({
            "window": self.index, "start_ms": self.start,
            "late": self.row["late"], "dropped": self.row["dropped"]
        })
    }

    fn misses(&self) -> i64 {
        n(&self.row["late"]) + n(&self.row["dropped"])
    }

    fn interval(&self, clock: &str) -> Option<(i64, i64)> {
        let completed = n(&self.row["completed"]);
        let latency = &self.row[format!("{clock}_ns")];
        if completed == 0 {
            assert!(latency.is_null());
            return None;
        }
        let high = n(&latency["p99"]);
        // Values below 64 are exact, then the bin width doubles at every
        // power of two. For 1..99 responses the nearest rank is the max.
        let mut width = 1;
        if completed >= 100 {
            while high / width >= 64 {
                width *= 2;
            }
        }
        Some((high - high % width, high))
    }
}

fn summary(samples: &[[i64; 3]]) -> Value {
    let count = samples.len();
    let [low, middle, high] = [0, 1, 2].map(|i| {
        let mut v: Vec<_> = samples.iter().map(|row| row[i]).collect();
        v.sort();
        v.get(count / 2).map(|&b| b + v[(count - 1) / 2])
    });
    json!({
        "samples": count, "lo_x2": low, "median_x2": middle, "hi_x2": high,
        "lower": samples.iter().filter(|r| r[1] < 0).count(),
        "tied": samples.iter().filter(|r| r[1] == 0).count(),
        "higher": samples.iter().filter(|r| r[1] > 0).count()
    })
}

#[test]
fn reconstruct_matched_windows_and_rounding_from_the_two_logs() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = std::env::var_os("SKLEARN_LOAD_PREVIEW")
        .map_or_else(|| repo.join("docs/streams"), |p| repo.join(p));
    let file =
        |name: &str| serde_json::from_slice::<Value>(&fs::read(root.join(name)).unwrap()).unwrap();
    let saved = file("load-comparison.json");
    let matched = &saved["matched"];
    let reports = ["paced/report.json", "optimized/report.json"].map(file);
    assert_eq!(reports[0], saved["baseline"]);
    assert_eq!(reports[1], saved["candidate"]);
    let start = reports.each_ref().map(|r| n(&r["start_ms"]));
    let span = n(&reports[0]["window_seconds"]) * 1000;
    let end = |i: usize| start[i] + n(&reports[i]["total"]["until_s"]) * 1000;
    let windows = |name: &str, i: usize| {
        let bytes = fs::read_to_string(root.join(name).join("windows.jsonl")).unwrap();
        let mut prev = start[i];
        let mut windows = vec![];
        for (j, line) in bytes.lines().enumerate() {
            let row: Value = serde_json::from_str(line).unwrap();
            let until = start[i] + n(&row["until_s"]) * 1000;
            if prev >= start[0].max(start[1]) && until <= end(0).min(end(1)) && until - prev == span
            {
                windows.push(Window {
                    index: j + 1,
                    start: prev,
                    row,
                });
            }
            prev = until;
        }
        assert_eq!(prev, end(i));
        windows
    };
    let left = windows("paced", 0);
    let right = windows("optimized", 1);
    check_pairs(matched, &left, &right, span);
}

#[test]
fn reconstruct_simultaneous_misses_from_all_three_logs() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = std::env::var_os("SKLEARN_TOGETHER_PREVIEW")
        .map_or_else(|| repo.join("docs/streams/together"), |p| repo.join(p));
    let file =
        |name: &str| serde_json::from_slice::<Value>(&fs::read(root.join(name)).unwrap()).unwrap();
    let saved = file("comparison.json");
    assert_eq!(saved["recording"], file("recording.json"));
    let span = n(&saved["recording"]["window_seconds"]) * 1000;
    let mut starts = vec![];
    let [a, b, c] = ["a", "b", "c"].map(|name| {
        let r = file(&format!("{name}/report.json"));
        let index = starts.len();
        assert_eq!(saved["workers"][index]["report"], r);
        let start = n(&r["start_ms"]);
        assert!((n(&r["end_ms"]) - start - 24 * span).abs() <= 1000);
        starts.push(start);
        let data = fs::read_to_string(root.join(name).join("windows.jsonl")).unwrap();
        let windows = data
            .lines()
            .enumerate()
            .map(|(i, s)| Window {
                index: i + 1,
                start: start + span * i as i64,
                row: serde_json::from_str(s).unwrap(),
            })
            .collect::<Vec<_>>();
        assert_eq!(windows.len(), 24);
        // The schedule includes both outer windows even though the paired
        // result does not. Verify the sequence and counts before taking a slice.
        for w in &windows {
            assert_eq!(n(&w.row["until_s"]) * 1000, w.index as i64 * span);
            assert_eq!(n(&w.row["completed"]) + n(&w.row["dropped"]), span);
        }
        for key in ["completed", "dropped", "late", "elapsed_ns"] {
            let total: i64 = windows.iter().map(|w| n(&w.row[key])).sum();
            assert_eq!(r["total"][key], total);
        }
        for (key, group) in [
            ("first_quarter_mib", &windows[..6]),
            ("last_quarter_mib", &windows[18..]),
        ] {
            let mut rss: Vec<_> = group.iter().map(|w| n(&w.row["end_bytes"])).collect();
            rss.sort();
            assert_eq!(
                saved["workers"][index][key],
                (rss[2] + rss[3]) as f64 / 2_097_152.
            );
        }
        windows.into_iter().skip(1).take(22).collect::<Vec<_>>()
    });
    starts.sort();
    assert!(starts[2] - starts[0] <= 2000);
    assert_eq!(
        saved["shared_ms_per_window"],
        span - (starts[2] - starts[0])
    );
    let missed = |v: &[Window]| {
        // At 1,000 offers/s each millisecond accounts for one offered row.
        let on_time = v
            .iter()
            .map(|w| n(&w.row["completed"]) - n(&w.row["late"]))
            .sum::<i64>();
        22 * span - on_time
    };
    assert_eq!(saved["misses_b_minus_a"], missed(&b) - missed(&a));
    assert_eq!(saved["misses_c_minus_b"], missed(&c) - missed(&b));
    let mut widest = (2, 0_i64);
    for (left, right) in b.iter().zip(&c) {
        let gap = right.misses() - left.misses();
        if gap.abs() > widest.1.abs() {
            widest = (left.index, gap);
        }
    }
    assert_eq!(
        saved["widest_control_gap"],
        json!({"window":widest.0,"misses_c_minus_b":widest.1})
    );
    check_pairs(&saved["comparison"], &a, &b, span);
    check_pairs(&saved["control"], &b, &c, span);
}

fn check_pairs(matched: &Value, left: &[Window], right: &[Window], span: i64) {
    let mut pending = matched["rows"].as_array().unwrap().iter();
    let mut last = 0;
    let keys = ["misses", "predict", "update", "response"];
    let mut deltas = keys.map(|_| vec![]);
    let mut sides = [vec![], vec![]];
    for a in left {
        let Some(b) = right
            .iter()
            .filter(|b| b.index > last && (a.start - b.start).abs() * 2 <= span)
            .min_by_key(|b| ((a.start - b.start).abs(), b.start))
        else {
            continue;
        };
        last = b.index;
        let pair = pending.next().unwrap();
        sides[0].push(a);
        sides[1].push(b);
        assert_eq!(pair["baseline"], a.side());
        assert_eq!(pair["candidate"], b.side());
        assert_eq!(matched["offset_ms"], b.start - a.start);
        assert_eq!(
            matched["shared_ms_per_pair"],
            span - (b.start - a.start).abs()
        );
        let misses = b.misses() - a.misses();
        assert_eq!(pair["delta"]["misses"], misses);
        deltas[0].push([misses; 3]);
        for (key, values) in keys.into_iter().zip(&mut deltas).skip(1) {
            let value = &pair["delta"][key];
            if let (Some((al, ah)), Some((bl, bh))) = (a.interval(key), b.interval(key)) {
                let sample = [bl - ah, bh - ah, bh - al];
                assert_eq!(
                    value,
                    &json!({"lo":sample[0], "ns":sample[1], "hi":sample[2]})
                );
                values.push(sample);
            } else {
                assert!(value.is_null());
            }
        }
    }
    assert!(pending.next().is_none());
    assert!(!deltas[0].is_empty());
    assert_eq!(matched["pairs"], deltas[0].len());
    // Check the rates against only the selected log rows. A pooled rate
    // includes stalls in the unmatched part of the longer recording.
    for (name, group) in ["baseline", "candidate"].into_iter().zip(sides) {
        let segment = &matched[name];
        let sum = |key: &str| group.iter().map(|w| n(&w.row[key])).sum::<i64>();
        let offered = group.len() as i64 * span;
        let misses = group.iter().map(|w| w.misses()).sum::<i64>();
        let on_time = 1. - misses as f64 / offered as f64;
        assert_eq!(segment["from_ms"], group[0].start);
        assert_eq!(segment["until_ms"], group.last().unwrap().start + span);
        assert_eq!(segment["completed"], offered - sum("dropped"));
        assert_eq!(segment["late"], sum("late"));
        assert_eq!(segment["dropped"], sum("dropped"));
        assert!((segment["on_time_fraction"].as_f64().unwrap() - on_time).abs() < 1e-12);
        let elapsed_s = sum("elapsed_ns") as f64 / 1e9;
        let rows = segment["rows_per_second"].as_f64().unwrap() * elapsed_s;
        assert!((rows - sum("completed") as f64).abs() < 1e-6);
    }
    for (key, values) in keys.into_iter().zip(deltas) {
        assert_eq!(matched["deltas"][key], summary(&values));
        println!(
            "{key}: {} reconstructed pairs · {}",
            values.len(),
            summary(&values)
        );
    }
}
