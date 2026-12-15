//! How much does one time period contribute to the recorded comparison?
//! Omit losses, never observations: the predictions and training path stay fixed.
use super::{Feed, Point, RATE, Snapshot};
use crate::streams::write_new;
use anyhow::Result;
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

const WIDTH: u32 = 30;

#[derive(Clone, Copy, Default)]
struct Total {
    targets: usize,
    online: f64,
    frozen: f64,
}

impl Total {
    fn add(&mut self, other: Self) {
        self.targets += other.targets;
        self.online += other.online;
        self.frozen += other.frozen;
    }

    fn means(self) -> Scores {
        let mean = |sum| (self.targets != 0).then(|| sum / self.targets as f64);
        Scores {
            targets: self.targets,
            online: mean(self.online),
            frozen: mean(self.frozen),
        }
    }
}

#[derive(Serialize)]
struct Scores {
    targets: usize,
    online: Option<f64>,
    frozen: Option<f64>,
}

#[derive(Serialize)]
struct Block {
    from_minute: u32,
    until_minute: u32,
    alone: Scores,
    without: Scores,
}

#[derive(Serialize)]
struct Range {
    omissions: usize,
    min: f64,
    max: f64,
    reversals: usize,
}

#[derive(Serialize)]
struct Study {
    all: Scores,
    blocks: Vec<Block>,
    online: Option<Range>,
    frozen: Option<Range>,
}

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    eta: f64,
    block_minutes: u32,
    feeds: BTreeMap<Feed, Study>,
}

fn assess(rows: &[Point], minutes: u32) -> Study {
    let mut totals = vec![Total::default(); minutes.div_ceil(WIDTH) as usize];
    for p in rows {
        let baseline = (p.persistence - p.observed).abs();
        totals[(p.issue_minute / WIDTH) as usize].add(Total {
            targets: 1,
            online: (p.online - p.observed).abs() - baseline,
            frozen: (p.frozen - p.observed).abs() - baseline,
        });
    }
    // Two passes avoid subtracting a potentially dominant block from the
    // grand total. Combine target sums, not equally weighted block means.
    let mut suffix = vec![Total::default(); totals.len() + 1];
    for i in (0..totals.len()).rev() {
        suffix[i] = suffix[i + 1];
        suffix[i].add(totals[i]);
    }
    let mut prefix = Total::default();
    let mut blocks = Vec::with_capacity(totals.len());
    for (i, total) in totals.into_iter().enumerate() {
        let from = i as u32 * WIDTH;
        let mut other = prefix;
        other.add(suffix[i + 1]);
        blocks.push(Block {
            from_minute: from,
            until_minute: (from + WIDTH).min(minutes),
            alone: total.means(),
            without: other.means(),
        });
        prefix.add(total);
    }
    let all = prefix.means();
    let range = |loss: fn(&Scores) -> Option<f64>| {
        let overall = loss(&all)?;
        let mut omissions = blocks
            .iter()
            .filter(|b| b.alone.targets != 0)
            .filter_map(|b| loss(&b.without))
            .peekable();
        let mut min = *omissions.peek()?;
        let mut max = min;
        let mut reversals = 0;
        let mut count = 0;
        for v in omissions {
            min = min.min(v);
            max = max.max(v);
            reversals += usize::from((overall < 0. && v > 0.) || (overall > 0. && v < 0.));
            count += 1;
        }
        Some(Range {
            omissions: count,
            min,
            max,
            reversals,
        })
    };
    Study {
        online: range(|v| v.online),
        frozen: range(|v| v.frozen),
        all,
        blocks,
    }
}

pub(in crate::streams) fn evaluate(input: &Snapshot) -> Report {
    Report {
        events_sha256: input.hash.clone(),
        minutes: input.minutes,
        eta: RATE,
        block_minutes: WIDTH,
        feeds: input
            .reports
            .iter()
            .map(|r| (r.feed, assess(&r.timeline, input.minutes)))
            .collect(),
    }
}

pub(in crate::streams) fn run(directory: &Path, output: Option<&Path>) -> Result<()> {
    let report = evaluate(&Snapshot::open(directory)?);
    println!("Δ MAE versus last reading · omit 30 minutes of issues · no retraining");
    for (feed, s) in &report.feeds {
        println!("{feed:?} · {} targets", s.all.targets);
        for (name, all, range) in [
            ("online", s.all.online, &s.online),
            ("frozen", s.all.frozen, &s.frozen),
        ] {
            let score = all.map_or_else(|| "—".to_owned(), |v| format!("{v:+.6}"));
            match range {
                None => println!("{name}: {score} · no comparable omissions"),
                Some(r) => println!(
                    "{name}: {score} · [{:+.6}, {:+.6}] · {}/{} sign reversals",
                    r.min, r.max, r.reversals, r.omissions
                ),
            }
        }
    }
    if let Some(path) = output {
        write_new(path, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(issue_minute: u32, online: f64) -> Point {
        Point {
            issue_minute,
            issued_ms: i64::from(issue_minute) * 60_000,
            event_s: 10_000,
            received_ms: 10_001_000,
            observed: 0.,
            online,
            frozen: 2.,
            persistence: 2.,
        }
    }

    #[test]
    fn use_issue_blocks_target_weights_and_strict_reversals() {
        let s = assess(
            &[point(28, 1.), point(29, -1.), point(30, 5.), point(91, 2.)],
            93,
        );
        assert_eq!(s.all.online, Some(0.25));
        assert_eq!(s.blocks[0].alone.targets, 2);
        assert_eq!(s.blocks[1].without.online, Some(-2. / 3.));
        assert_eq!(s.blocks[2].alone.online, None);
        assert_eq!(s.blocks[3].until_minute, 93);
        let r = s.online.unwrap();
        assert_eq!(
            (r.omissions, r.reversals, r.min, r.max),
            (3, 1, -2. / 3., 1.5)
        );
        assert_eq!(s.frozen.unwrap().reversals, 0);
    }

    #[test]
    fn no_range_when_all_scores_fall_in_one_block() {
        let s = assess(&[point(59, 4.)], 60);
        assert!(s.online.is_none());
        assert!(s.blocks[1].without.frozen.is_none());
        assert_eq!(s.blocks[0].without.online, Some(2.));
        assert!(assess(&[], 60).all.online.is_none());
    }
}
