//! A one-command replay should give the same results as the individual
//! programs on the same platform. Never use wall time as a test condition.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

// This checks the published files on disk, not a fresh local replay.
// A different platform can round a prediction or sigmoid differently.
#[test]
fn timed_reproduction_used_the_published_bytes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams");
    let log = fs::read_to_string(root.join("timing-reproduce.txt")).unwrap();
    let mut lines = log.lines();
    assert!(lines.next().unwrap().contains("release"));
    let exe = lines
        .next()
        .unwrap()
        .strip_prefix("sklearn-bench SHA-256 ")
        .unwrap();
    assert!(exe.len() == 64 && exe.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(lines.next(), Some("RAYON_NUM_THREADS=1"));
    let mut polls = 0;
    for name in [
        "capture/manifest.json",
        "capture/events.jsonl",
        "capture/report.json",
        "timeline.json",
        "series/weather.csv",
        "series/traffic.csv",
        "series/bikes.csv",
        "series/sources.json",
        "holdout.json",
        "traffic.json",
        "horizon.json",
        "intervals.json",
        "endpoints.json",
        "changes.json",
        "recent.json",
        "gaussian.json",
    ] {
        let data = fs::read(root.join(name)).unwrap();
        if name == "capture/events.jsonl" {
            polls = data.iter().filter(|&&b| b == b'\n').count();
        }
        let hash: String = Sha256::digest(&data)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            lines.next().unwrap(),
            format!("{name} · {} bytes · SHA-256 {hash}", data.len())
        );
    }
    assert_eq!(
        lines.next().unwrap(),
        format!("Reproduce · {polls} polls · ns/poll (one row = one poll)")
    );
}

#[test]
fn one_pass_and_separate_studies_agree_on_every_file() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = std::env::var_os("SKLEARN_STREAM_PREVIEW")
        .map_or_else(|| repo.join("docs/streams"), |p| repo.join(p));
    let capture = if root.join("events.jsonl").exists() {
        root.clone()
    } else {
        root.join("capture")
    };
    let temp = tempfile::tempdir().unwrap();
    let separate = temp.path();
    let together = separate.join("combined");
    let command = |name: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"));
        cmd.args(["streams", name]).arg(&capture);
        cmd
    };
    let run = |cmd: &mut Command| {
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    run(command("reproduce").arg("--output").arg(&together));
    let copy = together.join("capture");
    let read = |p| fs::read(p).unwrap();
    assert_eq!(
        read(copy.join("events.jsonl")),
        read(capture.join("events.jsonl"))
    );
    if capture.join("manifest.json").exists() {
        assert_eq!(
            read(copy.join("manifest.json")),
            read(capture.join("manifest.json"))
        );
        let report = run(command("replay")
            .arg("--timeline")
            .arg(separate.join("timeline.json")));
        assert_eq!(report, read(copy.join("report.json")));
        assert_eq!(
            read(separate.join("timeline.json")),
            read(together.join("timeline.json"))
        );
    } else {
        let preview =
            |dir: &Path| serde_json::from_slice::<Value>(&read(dir.join("preview.json"))).unwrap();
        let (before, after) = (preview(&capture), preview(&copy));
        for key in ["partial", "events_sha256", "polls"] {
            assert_eq!(before[key], after[key]);
        }
        assert_eq!(after["partial"], true);
        assert!(!copy.join("manifest.json").exists());
        assert_eq!(
            read(capture.join("report.json")),
            read(copy.join("report.json"))
        );
        assert_eq!(
            read(root.join("timeline.json")),
            read(together.join("timeline.json"))
        );
    }
    run(command("series")
        .arg("--output")
        .arg(separate.join("series")));
    for name in ["sources.json", "weather.csv", "traffic.csv", "bikes.csv"] {
        let path = Path::new("series").join(name);
        assert_eq!(
            read(together.join(&path)),
            read(separate.join(&path)),
            "{name}"
        );
    }
    for name in [
        "holdout",
        "traffic",
        "horizon",
        "intervals",
        "endpoints",
        "changes",
        "recent",
        "gaussian",
    ] {
        let file = format!("{name}.json");
        let mut cmd = if name == "endpoints" {
            let mut cmd = command("intervals");
            cmd.arg("--endpoints");
            cmd
        } else {
            command(name)
        };
        run(cmd.arg("--output").arg(separate.join(&file)));
        assert!(
            read(together.join(&file)) == read(separate.join(&file)),
            "{name}"
        );
        if name == "recent" {
            let decision = separate.join("decisions.json");
            let printed = run(command(name)
                .arg("--thresholds")
                .arg("--output")
                .arg(&decision));
            let history = read(together.join(&file));
            assert_eq!(read(decision), history, "decisions changed the study");
            check_decisions(
                std::str::from_utf8(&printed).unwrap(),
                &serde_json::from_slice(&history).unwrap(),
            );
        }
    }
    assert!(
        !command("reproduce")
            .arg("--output")
            .arg(&together)
            .output()
            .unwrap()
            .status
            .success()
    );
}

// The CLI derives strict decisions from inclusive confusion matrices.
// Independently charge a penalty on each answered question, using the
// original probabilities and no ranking table.
fn check_decisions(printed: &str, history: &Value) {
    let mut decisions = printed.lines().filter(|line| line.starts_with("p > "));
    for feed in ["traffic", "bikes"] {
        let original = &history["feeds"][feed];
        if original["scores"].is_null() {
            continue;
        }
        for cut in [2, 4] {
            let (mut alarms, mut misses) = (0, 0);
            for q in original["forecasts"].as_array().unwrap() {
                if q["scored"] != true {
                    continue;
                }
                let call = q["recent"].as_f64().unwrap() > 1. / f64::from(cut);
                let change = q["changed"].as_bool().unwrap();
                alarms += i32::from(call && !change);
                misses += i32::from(!call && change);
            }
            let line = decisions.next().unwrap();
            assert!(line.starts_with(&format!(
                "p > 1/{cut}: {alarms} false alarms, {misses} missed changes"
            )));
            assert!(line.ends_with(&format!("= {}", alarms + 3 * misses)));
        }
    }
    assert!(decisions.next().is_none());
}
