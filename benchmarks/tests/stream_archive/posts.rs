//! The linked GitHub comments are external observations. Use the times
//! and values transcribed in the lesson; never request them during tests.
use chrono::{NaiveDate, NaiveTime};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};

fn utc_ms(clock: &str) -> i64 {
    NaiveDate::from_ymd_opt(2026, 12, 15)
        .unwrap()
        .and_time(NaiveTime::parse_from_str(clock, "%H:%M:%S%.f").unwrap())
        .and_utc()
        .timestamp_millis()
}

// A post reported at second s happened somewhere in [s, s + 1).
#[derive(Debug, PartialEq)]
enum Post {
    Before,
    Overlap,
    After,
}

fn order(start: i64, clock: i64) -> Post {
    if start + 1000 <= clock {
        Post::Before
    } else if clock < start {
        Post::After
    } else {
        Post::Overlap
    }
}

#[test]
fn posted_second_cannot_resolve_subsecond_order() {
    assert_eq!(order(1000, 999), Post::After);
    assert_eq!(order(1000, 1000), Post::Overlap);
    assert_eq!(order(1000, 1999), Post::Overlap);
    assert_eq!(order(1000, 2000), Post::Before);
}

#[test]
fn posted_examples_follow_the_recorded_question_and_answer_clocks() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = std::env::var_os("SKLEARN_STREAM_PREVIEW")
        .map_or_else(|| repo.join("docs/streams"), |dir| repo.join(dir));
    let capture = if root.join("events.jsonl").is_file() {
        root.clone()
    } else {
        root.join("capture")
    };
    let log = fs::read_to_string(capture.join("events.jsonl")).unwrap();
    let polls: Vec<Value> = log
        .lines()
        .map(|r| serde_json::from_str(r).unwrap())
        .collect();
    let studies: BTreeMap<_, Value> = [
        "horizon",
        "changes",
        "intervals",
        "recent",
        "gaussian",
        "blend",
    ]
    .into_iter()
    .map(|name| {
        let bytes = fs::read(root.join(format!("{name}.json"))).unwrap();
        (name, serde_json::from_slice(&bytes).unwrap())
    })
    .collect();
    let notes = include_str!("../../../docs/streams/checkpoints/CLOCKS.md");
    let mut rows = notes.lines().filter(|s| s.starts_with("| [#"));
    let mut after_measurement = Vec::new();
    let mut total = 0;
    for (through, name, key) in [
        (240, "horizon", "online"),
        (300, "changes", "online"),
        (318, "intervals", "rolling"),
        (360, "changes", "online"),
        (420, "recent", "recent"),
        (450, "gaussian", "gaussian"),
        (480, "recent", "recent"),
        (510, "gaussian", "gaussian"),
        (540, "blend", "adaptive"),
        (570, "blend", "adaptive"),
    ] {
        let end = polls.partition_point(|p| p["minute"].as_u64().unwrap() <= through);
        let last = &polls[end - 1];
        assert_eq!(last["minute"], through);
        assert_eq!(last["feed"], "bikes");
        let questions: &[(&str, u64)] = if through == 318 {
            &[("weather", 303), ("weather", 309), ("weather", 315)]
        } else {
            &[("traffic", through), ("bikes", through)]
        };
        let mut comment = None;
        for &(feed, minute) in questions {
            let row = rows.next().expect("missing published example");
            let cells: Vec<_> = row.trim_matches('|').split('|').map(str::trim).collect();
            let [
                link,
                cutoff,
                source,
                issue,
                shown,
                issued,
                posted,
                measured,
                received,
            ] = cells.as_slice()
            else {
                panic!("malformed row: {row}")
            };
            assert_eq!(cutoff.parse::<u64>().unwrap(), through);
            assert_eq!(*source, feed);
            assert_eq!(issue.parse::<u64>().unwrap(), minute);
            assert!(link.contains("#issuecomment-"));
            let start = utc_ms(posted);
            assert_eq!(posted.len(), 8);
            assert_eq!(*comment.get_or_insert((*link, start)), (*link, start));
            assert_eq!(
                order(start, last["received_ms"].as_i64().unwrap()),
                Post::After
            );

            let q = studies[name]["feeds"][feed]["forecasts"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["issue_minute"] == minute)
                .unwrap();
            let value = if feed == "weather" {
                &q["online"][key]
            } else {
                &q[key]
            };
            let digits = if through <= 318 { 6 } else { 9 };
            assert_eq!(format!("{:.digits$}", value.as_f64().unwrap()), *shown);
            let question = polls[..end]
                .iter()
                .find(|p| p["minute"] == minute && p["feed"] == feed)
                .unwrap();
            assert_eq!(question["forecast"]["issued_ms"], utc_ms(issued));
            assert_eq!(q["issued_ms"], utc_ms(issued));
            assert_eq!(q["received_ms"], utc_ms(received));
            let answer = polls[end..]
                .iter()
                .find(|p| p["feed"] == feed && p["received_ms"] == q["received_ms"])
                .unwrap();
            assert!(!answer["forecast"].is_null());
            assert_eq!(answer["reading"]["Ok"]["value"], q["observed"]);
            let event = answer["reading"]["Ok"]["event_s"].as_i64().unwrap() * 1000;
            assert_eq!(event, utc_ms(measured));
            assert!(utc_ms(issued) < event);
            assert_eq!(order(start, utc_ms(received)), Post::Before);
            match order(start, event) {
                Post::Before => {}
                Post::After => after_measurement.push((feed, minute)),
                Post::Overlap => panic!("unresolved order: {row}"),
            }
            total += 1;
        }
    }
    assert!(rows.next().is_none());
    assert_eq!(total, 21);
    assert_eq!(after_measurement, [("weather", 303), ("weather", 309)]);
    println!(
        "All 21 recorded issues preceded measurement. Posts: 19 before measurement, 2 after, all 21 before receipt."
    );
}
