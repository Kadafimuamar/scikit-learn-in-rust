//! Audit the raw, balanced trials printed by examples/online_profile.
//! The producer sorts fixed arrays. Review with the process-pair statistics
//! instead, including separate order diagnostics from the individual rounds.
use super::{bench::paired::quartiles, read_bounded, replay::digest, write_new};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

const HEADER: &str = "round,first_pair,first_side,a_ns,b_ns,control_1_ns,control_2_ns";

#[derive(Serialize)]
struct Recording {
    file: String,
    sha256: String,
    groups: Vec<Group>,
}

#[derive(Serialize)]
struct Group {
    label: String,
    a: String,
    b: String,
    rounds: Vec<Round>,
    comparison: Summary,
    control: Summary,
}

#[derive(Serialize)]
struct Round {
    control_first: bool,
    right_first: bool,
    comparison: Pair,
    control: Pair,
}

#[derive(Serialize)]
struct Pair {
    left_ns: f64,
    right_ns: f64,
    ratio: f64,
}

#[derive(Serialize)]
struct Summary {
    left_ns: f64,
    right_ns: f64,
    ratio_of_medians: f64,
    median: f64,
    q1: f64,
    q3: f64,
    faster: usize,
    left_first: f64,
    right_first: f64,
}

fn pair(left: &str, right: &str) -> Result<Pair> {
    let left_ns = left.parse::<f64>()?;
    let right_ns = right.parse::<f64>()?;
    let ratio = left_ns / right_ns;
    ensure!(
        [left_ns, right_ns, ratio]
            .iter()
            .all(|&v| v > 0. && v <= f64::MAX / 2.),
        "invalid duration or ratio"
    );
    Ok(Pair {
        left_ns,
        right_ns,
        ratio,
    })
}

fn round(line: &str, i: usize) -> Result<Round> {
    let fields: Vec<_> = line.split(',').collect();
    ensure!(fields.len() == 7, "expected seven columns in round {i}");
    let control_first = (i - 1) % 4 < 2;
    let right_first = i.is_multiple_of(2);
    ensure!(
        fields[0] == i.to_string()
            && fields[1]
                == if control_first {
                    "control"
                } else {
                    "comparison"
                }
            && fields[2] == if right_first { "right" } else { "left" },
        "unexpected trial order at round {i}"
    );
    Ok(Round {
        control_first,
        right_first,
        comparison: pair(fields[3], fields[4])?,
        control: pair(fields[5], fields[6])?,
    })
}

fn review(rounds: &[Round], select: fn(&Round) -> &Pair, line: &str) -> Result<Summary> {
    let pairs = || rounds.iter().map(select);
    let left_ns = quartiles(pairs().map(|p| p.left_ns).collect())[1];
    let right_ns = quartiles(pairs().map(|p| p.right_ns).collect())[1];
    let [q1, median, q3] = quartiles(pairs().map(|p| p.ratio).collect());
    let faster = pairs().filter(|p| p.ratio > 1.).count();
    let expected = format!(
        "{left_ns:.2} / {right_ns:.2} ns/row · paired throughput {median:.3}× [{q1:.3}, {q3:.3}] · faster {faster}/8"
    );
    ensure!(
        line == expected,
        "stale timing summary; expected {expected}"
    );
    let by_order = |right| {
        quartiles(
            rounds
                .iter()
                .filter(|r| r.right_first == right)
                .map(|r| select(r).ratio)
                .collect(),
        )[1]
    };
    let ratio_of_medians = left_ns / right_ns;
    ensure!(
        ratio_of_medians.is_finite() && ratio_of_medians > 0.,
        "invalid separate medians"
    );
    Ok(Summary {
        left_ns,
        right_ns,
        ratio_of_medians,
        median,
        q1,
        q3,
        faster,
        left_first: by_order(false),
        right_first: by_order(true),
    })
}

fn parse(text: &str) -> Result<Vec<Group>> {
    let mut groups = Vec::new();
    let mut lines = text.lines();
    let mut label = "";
    while let Some(line) = lines.next() {
        if line != HEADER {
            ensure!(
                !line.starts_with("round,")
                    && !line.contains(",control,")
                    && !line.contains(",comparison,")
                    && !line.contains("paired throughput"),
                "unexpected timing data outside a group"
            );
            label = line.trim();
            continue;
        }
        let rounds = (1..=8)
            .map(|i| round(lines.next().context("missing round")?, i))
            .collect::<Result<Vec<_>>>()?;
        let summary = lines.next().context("missing comparison")?;
        let control = lines.next().context("missing control")?;
        let (names, summary) = summary.rsplit_once(": ").context("missing method names")?;
        let (a, b) = names.split_once(" / ").context("missing candidate")?;
        ensure!(
            !a.trim().is_empty() && !b.trim().is_empty(),
            "empty method name"
        );
        let control = control
            .strip_prefix(&format!("{b} / {b}: "))
            .context("wrong control method")?;
        groups.push(Group {
            label: label.into(),
            a: a.into(),
            b: b.into(),
            comparison: review(&rounds, |r| &r.comparison, summary)?,
            control: review(&rounds, |r| &r.control, control)?,
            rounds,
        });
        label = "";
    }
    ensure!(
        !groups.is_empty(),
        "no raw timings; set SKLEARN_PROFILE_PAIRS=1 when recording"
    );
    Ok(groups)
}

fn read(path: &Path) -> Result<Recording> {
    let bytes = read_bounded(path, 256 * 1024)?;
    Ok(Recording {
        file: path
            .file_name()
            .context("missing log name")?
            .to_string_lossy()
            .into_owned(),
        sha256: digest(&bytes),
        groups: parse(std::str::from_utf8(&bytes)?).with_context(|| path.display().to_string())?,
    })
}

fn suite(root: &Path) -> Result<Vec<Recording>> {
    let mut files = vec![];
    for (name, count) in [
        ("transport", 2),
        ("buffer", 8),
        ("rank", 6),
        ("ap", 2),
        ("log_loss", 1),
        ("levels", 2),
        ("summary", 1),
        ("repeat", 1),
        ("direct", 1),
        ("direct-repeat", 1),
        ("gaussian", 2),
        ("likelihood", 3),
        ("constant", 3),
        ("varying", 3),
        ("fields", 4),
        ("errors", 3),
        ("indexed", 8),
        ("thresholds", 2),
        ("reproduce", 1),
    ] {
        let recording = read(&root.join(format!("timing-{name}.txt")))?;
        ensure!(
            recording.groups.len() == count,
            "expected {count} groups for {name}"
        );
        files.push(recording);
    }
    Ok(files)
}

pub(super) fn verify(root: &Path) -> Result<()> {
    let bytes = read_bounded(&root.join("timings.json"), 512 * 1024)?;
    let mut expected = serde_json::to_vec_pretty(&suite(root)?)?;
    expected.push(b'\n');
    ensure!(bytes == expected, "stale online timing archive");
    Ok(())
}

pub(super) fn run(input: Option<&Path>, output: Option<&Path>) -> Result<()> {
    let files = match input {
        Some(path) => vec![read(path)?],
        None => suite(Path::new("docs/streams"))?,
    };
    for file in &files {
        println!("\n{} · {} groups", file.file, file.groups.len());
        for group in &file.groups {
            println!("{} · {} / {}", group.label, group.a, group.b);
            for (name, s) in [("A/B", &group.comparison), ("B/B", &group.control)] {
                println!(
                    "  {name} {m:.3}× [{q1:.3}, {q3:.3}] · faster {wins}/8 · left first {l:.3}× · right first {r:.3}× · ratio of medians {raw:.3}×",
                    m = s.median,
                    q1 = s.q1,
                    q3 = s.q3,
                    wins = s.faster,
                    l = s.left_first,
                    r = s.right_first,
                    raw = s.ratio_of_medians
                );
            }
        }
    }
    if let Some(path) = output {
        write_new(path, &files)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = include_str!("../../../docs/streams/timing-log_loss.txt");

    #[test]
    fn order_uses_the_recorded_sides_not_the_acquisition_order() -> Result<()> {
        let groups = parse(LOG)?;
        let s = &groups[0].comparison;
        assert_ne!(s.median, s.ratio_of_medians);
        // The four right-first pairs are rounds 2,4,6,8; divide A by B
        // in both orders. Use explicit middle pairs from the recording.
        let ratio = |i: usize| groups[0].rounds[i - 1].comparison.ratio;
        assert_eq!(s.right_first, (ratio(8) + ratio(6)) / 2.);
        Ok(())
    }

    #[test]
    fn corrupt_orders_measurements_and_summaries_are_rejected() {
        for bad in [
            LOG.replace("2,control,right,", "2,control,left,"),
            LOG.replace("4,comparison,right,", "4,control,right,"),
            LOG.replace("14.456748962402344", "NaN"),
            LOG.replace("7.19293212890625", "0"),
            LOG.replace("1.818×", "1.900×"),
            LOG.replace("faster 3/8", "faster 7/8"),
            LOG.lines().take(12).collect::<Vec<_>>().join("\n"),
            format!("{LOG}9,control,left,1,1,1,1\n"),
        ] {
            assert!(parse(&bad).is_err(), "{bad}");
        }
    }
}
