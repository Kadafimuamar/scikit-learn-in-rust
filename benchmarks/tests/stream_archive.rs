//! Exercise the public verification command against the checked-in evidence.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[path = "stream_archive/matched.rs"]
mod matched;
#[path = "stream_archive/posts.rs"]
mod posts;
#[path = "stream_archive/reproduce.rs"]
mod reproduce;
#[path = "stream_archive/scorecard.rs"]
mod scorecard;

#[test]
fn published_results_follow_the_recorded_observations_and_windows() {
    let result = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .args(["streams", "verify"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn the_restart_retains_the_interrupted_log_and_skips_missing_times() {
    use sha2::{Digest, Sha256};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams/capture");
    let json = |name: &str| -> Value {
        serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap()
    };
    let manifest = json("manifest.json");
    let stored = &manifest["resumed"];
    assert_eq!(manifest["minutes"], 600);
    assert_eq!(stored["through_minute"], 583);
    assert_eq!(stored["prefix_polls"], 1363);
    assert_eq!(stored["start_estimated_from_first_fetch"], true);
    let log = fs::read_to_string(dir.join("events.jsonl")).unwrap();
    let prefix = log.lines().take(1363).map(|s| s.len() + 1).sum::<usize>();
    let hash = Sha256::digest(&log.as_bytes()[..prefix])
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(
        hash,
        "13f9d774c73a95841dd098719d19c18d156bd18f7888739e71b0077ca3767660"
    );
    assert_eq!(stored["prefix_sha256"], hash);
    let suffix: Vec<Value> = log[prefix..]
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(suffix.first().unwrap()["minute"], 592);
    assert_eq!(suffix.last().unwrap()["minute"], 599);
    let reports = json("report.json");
    for (i, (name, missed)) in [("weather", 3), ("traffic", 8), ("bikes", 8)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(reports[i]["feed"], name);
        assert_eq!(reports[i]["skipped"], missed);
        if name != "weather" {
            let first = suffix.iter().find(|p| p["feed"] == name).unwrap();
            assert_eq!(first["minute"], 592);
            assert!(first["forecast"]["update_ns"].is_null());
            assert!(first["forecast"]["frozen"].is_number());
        }
    }
}

#[test]
fn reexport_the_original_poll_prefixes_without_future_observations() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW").map(|p| repo.join(p));
    let root = preview.clone().unwrap_or_else(|| repo.join("docs/streams"));
    let capture = preview
        .filter(|p| p.join("events.jsonl").exists())
        .unwrap_or_else(|| root.join("capture"));
    let temp = tempfile::tempdir().unwrap();
    for (through, count, hash) in [
        (
            53,
            126,
            "c318c0d076df2cf08153b3450b7cdf5c965a7afc1154c27ed9858a6d57bbc9d9",
        ),
        (
            240,
            563,
            "b8742fcbf862e4e4c222c759cee4a381d34407729104597c37103c8f7c032f7d",
        ),
        (
            300,
            703,
            "449d1c26baf1571fb12e8e1f09a9d853a4d327d56aa2b91c5ad92b7dfb25219c",
        ),
        (
            318,
            745,
            "b1cc9cc57879172ceeab7c2fc618676037e2114520013214da985511ba82a91e",
        ),
        (
            360,
            843,
            "950ff041087a2880c4c44e9e711c7c6a48b730c52aca1479d17fae70b0ce6327",
        ),
        (
            420,
            983,
            "e9d5dc4f1f8dcc5076196ae34b07f64f677d3d3cf01d830c2eec4beace28a0c5",
        ),
        (
            450,
            1053,
            "94e5c916067206f044b7a1474ed910d5c4db8b89188f9b37ef97a071fad11425",
        ),
        (
            480,
            1123,
            "ded8f1ca80b98c21c3501cdf911c17a64b7a13b2b8ac034c3d2280fe5866b24a",
        ),
        (
            510,
            1193,
            "7f3076998d29d5fca47bd3122f6102ac9c3b767c334fe036e800d85b53ccff15",
        ),
        (
            512,
            1197,
            "79dfca253dd847c8d03d7744bd1dec56a4ca28c44aa26709ada557d30ab3c7f6",
        ),
        (
            540,
            1263,
            "bcbd1462facc791e014dd7747b332d380e43e532fa7cbfd575d12e60cf5c3faa",
        ),
        (
            570,
            1333,
            "bf92dc727495b1c58d7e88192c8b8152326b37d03298146ef2328d7dca182820",
        ),
    ] {
        let dest = temp.path().join(through.to_string());
        let result = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"))
            .args(["streams", "series"])
            .arg(&capture)
            .args(["--through-minute", &through.to_string(), "--output"])
            .arg(&dest)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let meta: Value =
            serde_json::from_slice(&fs::read(dest.join("sources.json")).unwrap()).unwrap();
        assert_eq!(meta["prefix_events_sha256"], hash);
        assert_eq!(meta["prefix_polls"], count);
        assert_eq!(meta["through_minute"], through);
        for file in ["weather.csv", "traffic.csv", "bikes.csv"] {
            let total = fs::read_to_string(root.join("series").join(file)).unwrap();
            let mut lines = total.split_inclusive('\n');
            let mut expected = lines.next().unwrap().to_string();
            expected.extend(
                lines.take_while(|r| {
                    r.split_once(',').unwrap().0.parse::<u32>().unwrap() <= through
                }),
            );
            assert_eq!(
                fs::read_to_string(dest.join(file)).unwrap(),
                expected,
                "{through} {file}"
            );
        }
    }
}
