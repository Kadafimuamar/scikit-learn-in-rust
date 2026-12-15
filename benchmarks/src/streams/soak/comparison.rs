//! Whole-window comparisons of independent paced processes. Schedules are
//! anchored to UTC once, then advance on each process's monotonic clock.
use super::{Latency, Report, Run, Window, load, trials, write_new};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::path::Path;

#[derive(Serialize)]
struct Comparison<'a> {
    baseline: &'a Report,
    candidate: &'a Report,
    clocks_agree: bool,
    matched: Option<Matched>,
}

#[derive(Serialize)]
pub(super) struct Matched {
    pairs: usize,
    offset_ms: i64,
    shared_ms_per_pair: i64,
    baseline: Value,
    candidate: Value,
    rows: Vec<Row>,
    deltas: Metrics<Summary, Summary>,
}

#[derive(Serialize)]
struct Metrics<M, L> {
    misses: M,
    predict: L,
    update: L,
    response: L,
}

#[derive(Serialize)]
struct Row {
    baseline: Side,
    candidate: Side,
    delta: Metrics<i128, Option<Tail>>,
}

#[derive(Debug, PartialEq, Serialize)]
struct Side {
    window: usize,
    start_ms: i64,
    late: u64,
    dropped: u64,
}

#[derive(Clone, Copy, Serialize)]
struct Tail {
    lo: i128,
    ns: i128,
    hi: i128,
}

fn delta(a: &Window, b: &Window) -> Metrics<i128, Option<Tail>> {
    let misses = |w: &Window| i128::from(w.late) + i128::from(w.dropped);
    let tail = |select: fn(&Window) -> &Option<Latency>| {
        let [lo, ns, hi] = trials::change(
            (select(a).as_ref()?, a.completed),
            (select(b).as_ref()?, b.completed),
        );
        Some(Tail { lo, ns, hi })
    };
    Metrics {
        misses: misses(b) - misses(a),
        predict: tail(|w| &w.predict_ns),
        update: tail(|w| &w.update_ns),
        response: tail(|w| &w.response_ns),
    }
}

#[derive(Serialize)]
struct Summary {
    samples: usize,
    lower: usize,
    tied: usize,
    higher: usize,
    median_x2: Option<i128>,
    lo_x2: Option<i128>,
    hi_x2: Option<i128>,
}

fn summary(changes: Vec<[i128; 3]>) -> Summary {
    let samples = changes.len();
    let lower = changes.iter().filter(|d| d[1] < 0).count();
    let higher = changes.iter().filter(|d| d[1] > 0).count();
    // Bin rounding can change the order, so rank each endpoint independently.
    let [lo_x2, median_x2, hi_x2] = [0, 1, 2].map(|i| {
        (samples > 0).then(|| trials::twice_median(changes.iter().map(|d| d[i]).collect()))
    });
    Summary {
        samples,
        lower,
        tied: samples - lower - higher,
        higher,
        median_x2,
        lo_x2,
        hi_x2,
    }
}

fn summaries(rows: &[Row]) -> Metrics<Summary, Summary> {
    let tail = |select: fn(&Row) -> Option<Tail>| {
        summary(
            rows.iter()
                .filter_map(select)
                .map(|d| [d.lo, d.ns, d.hi])
                .collect(),
        )
    };
    Metrics {
        misses: summary(rows.iter().map(|r| [r.delta.misses; 3]).collect()),
        predict: tail(|r| r.delta.predict),
        update: tail(|r| r.delta.update),
        response: tail(|r| r.delta.response),
    }
}

fn bounds(run: &Run) -> (i64, i64) {
    let start = run.report.start_ms;
    (start, start + run.report.total.until_s as i64 * 1000)
}

// Keep only full windows wholly inside the shared schedule. Choose the
// nearest equal-duration windows, never counting a window more than once.
// A tie at exactly half a window goes to the earlier pair.
fn matched(a: &Run, b: &Run) -> Option<Matched> {
    let (a0, a1) = bounds(a);
    let (b0, b1) = bounds(b);
    let start = a0.max(b0);
    let stop = a1.min(b1);
    let span = a.report.window_seconds as i64 * 1000;
    let first = |origin: i64| origin + (start - origin + span - 1) / span * span;
    let (mut left, mut right) = (first(a0), first(b0));
    if left * 2 + span < right * 2 {
        left += span;
    } else if right * 2 + span < left * 2 {
        right += span;
    }
    let count = (stop - left.max(right)) / span;
    if count <= 0 {
        return None;
    }
    let i = ((left - a0) / span) as usize;
    let j = ((right - b0) / span) as usize;
    Some(block(a, b, i, j, count as usize))
}

fn block(a: &Run, b: &Run, i: usize, j: usize, count: usize) -> Matched {
    let a0 = a.report.start_ms;
    let b0 = b.report.start_ms;
    let span = a.report.window_seconds as i64 * 1000;
    let left = a0 + i as i64 * span;
    let right = b0 + j as i64 * span;
    let baseline = &a.windows[i..i + count];
    let candidate = &b.windows[j..j + count];
    let group = |rows: &[Window], from: i64| {
        let sum = |f: fn(&Window) -> u64| rows.iter().map(f).sum::<u64>();
        let times = |select: fn(&Window) -> &Option<Latency>| {
            let mut v: Vec<_> = rows
                .iter()
                .filter_map(|w| select(w).as_ref().map(|q| q.p99))
                .collect();
            v.sort_unstable();
            let n = v.len();
            let median = (n > 0).then(|| (v[(n - 1) / 2] as f64 + v[n / 2] as f64) / 2.);
            json!({"samples": n, "median_ns": median, "worst_ns": v.last()})
        };
        let completed = sum(|w| w.completed);
        let late = sum(|w| w.late);
        let dropped = sum(|w| w.dropped);
        json!({
            "from_ms": from, "until_ms": from + count as i64 * span,
            "completed": completed, "late": late, "dropped": dropped,
            "on_time_fraction": (completed - late) as f64 / (completed + dropped) as f64,
            "rows_per_second": completed as f64 * 1e9 / sum(|w| w.elapsed_ns) as f64,
            "peak_bytes": rows.iter().map(|w| w.peak_bytes).max(),
            "end_bytes": rows.last().unwrap().end_bytes,
            "window_p99": {
                "predict": times(|w| &w.predict_ns),
                "update": times(|w| &w.update_ns),
                "response": times(|w| &w.response_ns)
            }
        })
    };
    let side = |w: &Window, origin: i64, index: usize| Side {
        window: index + 1,
        start_ms: origin + index as i64 * span,
        late: w.late,
        dropped: w.dropped,
    };
    let rows: Vec<_> = baseline
        .iter()
        .zip(candidate)
        .enumerate()
        .map(|(k, (a, b))| Row {
            baseline: side(a, a0, i + k),
            candidate: side(b, b0, j + k),
            delta: delta(a, b),
        })
        .collect();
    Matched {
        pairs: rows.len(),
        offset_ms: right - left,
        shared_ms_per_pair: span - (right - left).abs(),
        baseline: group(baseline, left),
        candidate: group(candidate, right),
        deltas: summaries(&rows),
        rows,
    }
}

/// All three schedules must pass the shared clock checks before these
/// fixed-position pairs are used. Exclude both outer windows even for
/// identical start timestamps, so A/B and B/C cover the same ordinals.
pub(super) fn interior(a: &Run, b: &Run) -> Matched {
    block(a, b, 1, 1, a.windows.len() - 2)
}

impl Matched {
    pub(super) fn total_miss_change(&self) -> i128 {
        self.rows.iter().map(|r| r.delta.misses).sum()
    }

    pub(super) fn widest_gap(&self) -> (usize, i128) {
        let row = self
            .rows
            .iter()
            .min_by_key(|r| std::cmp::Reverse(r.delta.misses.abs()))
            .expect("nonempty paired windows");
        (row.baseline.window, row.delta.misses)
    }
}

fn compare<'a>(a: &'a Run, b: &'a Run) -> Result<Comparison<'a>> {
    ensure!(
        a.report.target_rows_per_second > 0 && b.report.target_rows_per_second > 0,
        "expected two paced runs"
    );
    ensure!(
        a.report.system == b.report.system
            && a.report.target_rows_per_second == b.report.target_rows_per_second
            && a.report.window_seconds == b.report.window_seconds,
        "different environment, offered rate or window length"
    );
    // A sleep or a wall-clock adjustment can decouple nominal UTC schedules.
    // Do not infer simultaneous windows from a run with a large discrepancy.
    let clocks_agree = [a, b]
        .iter()
        .all(|run| run.report.end_ms.abs_diff(bounds(run).1) <= 1000);
    Ok(Comparison {
        baseline: &a.report,
        candidate: &b.report,
        clocks_agree,
        matched: if clocks_agree { matched(a, b) } else { None },
    })
}

pub(in crate::streams) fn archive(root: &Path) -> Result<Value> {
    let a = load(&root.join("paced"))?;
    let b = load(&root.join("optimized"))?;
    ensure!(
        a.report.total.until_s >= 7200 && b.report.total.until_s >= 7200,
        "expected multi-hour runs"
    );
    let result = compare(&a, &b)?;
    ensure!(result.matched.is_some(), "no matching load windows");
    Ok(serde_json::to_value(result)?)
}

pub(super) fn print_matched(m: &Matched) {
    println!(
        "{} matched pairs · offset {:+} ms · {} ms shared per pair",
        m.pairs, m.offset_ms, m.shared_ms_per_pair
    );
    println!("Median changes (candidate − baseline) · p99 bounds reflect bin rounding only:");
    for (label, d) in [
        ("Misses (late + dropped)", &m.deltas.misses),
        ("Predict p99 ns", &m.deltas.predict),
        ("Update p99 ns", &m.deltas.update),
        ("Response p99 ns", &m.deltas.response),
    ] {
        let (Some(median), Some(lo), Some(hi)) = (d.median_x2, d.lo_x2, d.hi_x2) else {
            println!("  {label}: no paired samples");
            continue;
        };
        let bounds = if lo == hi {
            String::new()
        } else {
            format!(" [{}, {}]", trials::half_ns(lo), trials::half_ns(hi))
        };
        println!(
            "  {label}: {}{bounds} · {} pairs: {} lower, {} tied, {} higher",
            trials::half_ns(median),
            d.samples,
            d.lower,
            d.tied,
            d.higher
        );
    }
}

pub(in crate::streams) fn run(
    baseline: &Path,
    candidate: &Path,
    output: Option<&Path>,
) -> Result<()> {
    let a = load(baseline)?;
    let b = load(candidate)?;
    let result = compare(&a, &b)?;
    println!(
        "Whole runs    rows/s     late   dropped   predict ns   update ns   response ms   peak MiB"
    );
    for (label, w) in [
        ("Baseline", &a.report.total),
        ("Candidate", &b.report.total),
    ] {
        println!(
            "{label:<10} {:>9.2} {:>8} {:>9} {:>12} {:>11} {:>13.3} {:>10.2}",
            w.rows_per_second,
            w.late,
            w.dropped,
            w.predict_ns.as_ref().unwrap().p99,
            w.update_ns.as_ref().unwrap().p99,
            w.response_ns.as_ref().unwrap().p99 as f64 / 1e6,
            w.peak_bytes as f64 / 1048576.
        );
    }
    println!("Whole-run latencies are pooled p99. Dropped rows have no latency.");
    if let Some(m) = &result.matched {
        print_matched(m);
    } else {
        println!(
            "No comparable simultaneous windows. Check start times, duration and clock alignment."
        );
    }
    if let Some(path) = output {
        write_new(path, &result)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn latency(p99: u64) -> Latency {
        Latency {
            p50: 1,
            p95: 2,
            p99,
            max: p99,
        }
    }

    fn example(start_ms: i64, seconds: u64) -> Run {
        let make = |until| {
            serde_json::from_value::<Window>(json!({
                "until_s": until, "elapsed_ns": 10_000_000_000_u64,
                "completed": 9900, "late": 20, "dropped": 100, "rows_per_second": 990.,
                "rss_samples": 10, "peak_bytes": until, "end_bytes": until,
                "predict_ns": latency(10), "update_ns": latency(until),
                "response_ns": {"p50":1, "p95":2, "p99":30, "max":25_000_000}
            }))
            .unwrap()
        };
        Run {
            report: serde_json::from_value(json!({
                "system":"test", "start_ms":start_ms, "end_ms":start_ms + seconds as i64 * 1000,
                "seed":42, "learning_rate":0.05, "flip_every":1024, "warmup":512,
                "target_rows_per_second":1000, "period_ms":20, "window_seconds":10,
                "baseline_bytes":1, "windows_sha256":"test", "total":make(seconds)
            }))
            .unwrap(),
            windows: (10..=seconds).step_by(10).map(make).collect(),
        }
    }

    #[test]
    fn interior_ignores_both_ends_and_uses_earliest_widest_gap() {
        let mut a = example(1000, 240);
        let mut b = example(1000, 240);
        a.windows[0].late += 500;
        b.windows[23].late += 700;
        a.windows[1].late += 200;
        b.windows[22].dropped += 200;
        b.windows[22].completed -= 200;
        b.windows[13].late += 3;
        let m = interior(&a, &b);
        assert_eq!(m.pairs, 22);
        assert_eq!(m.rows[0].candidate.window, 2);
        assert_eq!(m.rows[21].candidate.window, 23);
        assert_eq!(m.total_miss_change(), 3);
        assert_eq!(m.widest_gap(), (2, -200));
        assert_eq!(m.deltas.misses.median_x2, Some(0));
        assert_eq!(interior(&b, &a).total_miss_change(), -3);
    }

    #[test]
    fn use_whole_matched_windows_and_keep_the_two_clocks_separate() -> Result<()> {
        let a = example(1000, 100);
        let mut b = example(24000, 58);
        let pair = serde_json::to_value(compare(&a, &b)?)?;
        let m = &pair["matched"];
        assert_eq!(m["pairs"], 4);
        assert_eq!(m["offset_ms"], 3000);
        assert_eq!(m["shared_ms_per_pair"], 7000);
        assert_eq!(m["baseline"]["from_ms"], 31000);
        assert_eq!(m["candidate"]["from_ms"], 34000);
        assert_eq!(m["baseline"]["window_p99"]["update"]["median_ns"], 55.);
        assert_eq!(m["candidate"]["window_p99"]["update"]["median_ns"], 35.);
        assert_eq!(m["candidate"]["on_time_fraction"], 0.988);
        assert_eq!(m["rows"].as_array().unwrap().len(), 4);
        assert_eq!(
            m["rows"][0]["baseline"],
            json!({
                "window": 4, "start_ms": 31000, "late": 20, "dropped": 100
            })
        );
        assert_eq!(
            m["rows"][3]["candidate"],
            json!({
                "window": 5, "start_ms": 64000, "late": 20, "dropped": 100
            })
        );
        assert_eq!(compare(&b, &a)?.matched.unwrap().offset_ms, -3000);
        assert!(compare(&a, &example(101000, 80))?.matched.is_none());
        b.report.end_ms += 12000;
        assert!(compare(&a, &b)?.matched.is_none());
        b.report.target_rows_per_second = 2000;
        assert!(compare(&a, &b).is_err());
        Ok(())
    }

    #[test]
    fn half_window_ties_choose_the_earlier_pair_without_reuse() -> Result<()> {
        let a = example(1000, 40);
        for (lag, first, offset, pairs) in [
            (4999, 2, 4999_i64, 2),
            (5000, 1, -5000, 3),
            (5001, 1, -4999, 3),
        ] {
            let b = example(1000 + lag, 40);
            let m = compare(&a, &b)?.matched.unwrap();
            assert_eq!(m.offset_ms, offset);
            assert_eq!(m.shared_ms_per_pair, 10_000 - offset.abs());
            assert_eq!(m.rows.len(), pairs);
            let reverse = compare(&b, &a)?.matched.unwrap();
            assert_eq!(reverse.offset_ms, -offset);
            for (k, row) in m.rows.iter().enumerate() {
                assert_eq!(row.baseline.window, k + 2);
                assert_eq!(row.candidate.window, k + first);
                assert_eq!(row.baseline, reverse.rows[k].candidate);
                assert_eq!(row.candidate, reverse.rows[k].baseline);
            }
        }
        assert!(compare(&a, &example(6000, 14))?.matched.is_none());
        Ok(())
    }

    #[test]
    fn all_dropped_windows_still_contribute_misses_on_either_side() -> Result<()> {
        let mut a = example(1000, 20);
        let mut b = example(1000, 20);
        for w in [&mut a.windows[0], &mut b.windows[1]] {
            w.dropped += w.completed;
            w.completed = 0;
            w.rows_per_second = 0.;
            w.late = 0;
            w.predict_ns = None;
            w.update_ns = None;
            w.response_ns = None;
        }
        b.windows[0].late = 19;
        let m = serde_json::to_value(compare(&a, &b)?.matched.unwrap())?;
        for (k, misses) in [-9881, 9880].into_iter().enumerate() {
            assert_eq!(
                m["rows"][k]["delta"],
                json!({
                    "misses": misses, "predict": null, "update": null, "response": null
                })
            );
        }
        assert_eq!(
            m["deltas"]["misses"],
            json!({
                "samples": 2, "lower": 1, "tied": 0, "higher": 1,
                "median_x2": -1, "lo_x2": -1, "hi_x2": -1
            })
        );
        for name in ["predict", "update", "response"] {
            assert_eq!(
                m["deltas"][name],
                json!({
                    "samples": 0, "lower": 0, "tied": 0, "higher": 0,
                    "median_x2": null, "lo_x2": null, "hi_x2": null
                })
            );
        }
        let mixed = compare(&a, &example(1000, 20))?.matched.unwrap();
        assert_eq!(mixed.deltas.misses.samples, 2);
        assert_eq!(mixed.deltas.response.samples, 1);
        Ok(())
    }

    #[test]
    fn equal_separate_medians_can_hide_a_paired_increase() -> Result<()> {
        let a = example(1000, 30);
        let mut b = example(1000, 30);
        for (w, ns) in b.windows.iter_mut().zip([20, 30, 10]) {
            w.update_ns = Some(latency(ns));
        }
        let m = serde_json::to_value(compare(&a, &b)?.matched.unwrap())?;
        for side in ["baseline", "candidate"] {
            assert_eq!(m[side]["window_p99"]["update"]["median_ns"], 20.);
        }
        assert_eq!(
            m["deltas"]["update"],
            json!({
                "samples": 3, "lower": 1, "tied": 0, "higher": 2,
                "median_x2": 20, "lo_x2": 20, "hi_x2": 20
            })
        );
        assert_eq!(m["deltas"]["response"]["tied"], 3);
        Ok(())
    }

    #[test]
    fn opposite_bin_endpoints_and_half_nanoseconds_stay_exact() -> Result<()> {
        let mut a = example(1000, 20);
        let mut b = example(1000, 20);
        a.windows[0].update_ns = Some(latency(131));
        b.windows[0].update_ns = Some(latency(129));
        b.windows[1].update_ns = Some(latency(21));
        for w in &mut a.windows {
            w.predict_ns = Some(latency((1 << 53) + 10));
        }
        b.windows[1].predict_ns = Some(latency(9));
        let m = serde_json::to_value(compare(&a, &b)?.matched.unwrap())?;
        assert_eq!(
            m["rows"][0]["delta"]["update"],
            json!({"lo": -3, "ns": -2, "hi": 1})
        );
        assert_eq!(
            m["deltas"]["update"],
            json!({
                "samples": 2, "lower": 1, "tied": 0, "higher": 1,
                "median_x2": -1, "lo_x2": -2, "hi_x2": 2
            })
        );
        assert_eq!(m["deltas"]["predict"]["median_x2"], -(1_i64 << 54) - 1);
        Ok(())
    }
}
