//! Shared order and summaries for repeated deadline experiments.
use super::{Latency, Window};
use crate::streams::bench::paired::quartiles;

pub(super) const PAIRS: usize = 8;

// One control and one comparison in each round. Balance both which pair
// runs first and which member of a pair runs first.
pub(super) fn design() -> impl Iterator<Item = (bool, bool)> {
    (0..PAIRS).flat_map(|round| {
        let first = round % 2 == 0;
        let control_first = round % 4 < 2;
        [(control_first, first), (!control_first, first)]
    })
}

// The three entries are a lower bound, the reported change, and an
// upper bound. Signed subtraction also works for the full u64 clock range.
pub(super) fn change((a, na): (&Latency, u64), (b, nb): (&Latency, u64)) -> [i128; 3] {
    [
        i128::from(b.p99_floor(nb)) - i128::from(a.p99),
        i128::from(b.p99) - i128::from(a.p99),
        i128::from(b.p99) - i128::from(a.p99_floor(na)),
    ]
}

pub(super) fn twice_median(mut values: Vec<i128>) -> i128 {
    values.sort_unstable();
    values[(values.len() - 1) / 2] + values[values.len() / 2]
}

pub(super) fn half_ns(twice: i128) -> String {
    let sign = if twice < 0 { "-" } else { "" };
    let n = twice.unsigned_abs();
    format!("{sign}{}.{}", n / 2, (n % 2) * 5)
}

// The input windows have all passed the checks for nonempty paced trials.
pub(super) fn print(label: &str, pairs: &[[&Window; 2]], sleeps: Option<[u64; 2]>) {
    let response = |w: &Window| w.response_ns.as_ref().unwrap().p99 as f64 / 1e6;
    let changes: Vec<_> = pairs
        .iter()
        .map(|pair| {
            let [a, b] = pair.map(|w| (w.response_ns.as_ref().unwrap(), w.completed));
            change(a, b)
        })
        .collect();
    let wins = changes.iter().filter(|c| c[1] < 0).count();
    let [q1, median, q3] = quartiles(changes.iter().map(|c| c[1] as f64 / 1e6).collect());
    println!(
        "{label} · Δ response p99 {median:+.3} ms [{q1:+.3}, {q3:+.3}] · lower in {wins}/{PAIRS} pairs"
    );
    let lower = changes.iter().filter(|c| c[2] < 0).count();
    let higher = changes.iter().filter(|c| c[0] > 0).count();
    let unresolved = changes.len() - lower - higher;
    let [lo, hi] = [0, 2].map(|i| half_ns(twice_median(changes.iter().map(|c| c[i]).collect())));
    println!(
        "  Bin rounding only · median Δ in [{lo}, {hi}] ns · {lower} lower · {higher} higher · {unresolved} unresolved"
    );
    for (i, side) in ["A", "B"].iter().enumerate() {
        let median = |f: fn(&Window) -> f64| quartiles(pairs.iter().map(|p| f(p[i])).collect())[1];
        let sum = |f: fn(&Window) -> u64| pairs.iter().map(|p| f(p[i])).sum::<u64>();
        let late = sum(|w| w.late);
        let dropped = sum(|w| w.dropped);
        let offered = sum(|w| w.completed) + dropped;
        let on_time = 100. * (offered - late - dropped) as f64 / offered as f64;
        let extra = sleeps.map_or_else(String::new, |s| format!(" · {} sleeps", s[i]));
        println!(
            "  {side} · median p99: predict {:.0} ns, update {:.0} ns, response {:.3} ms · {on_time:.3}% on time · {late} late · {dropped} dropped{extra}",
            median(|w| w.predict_ns.as_ref().unwrap().p99 as f64),
            median(|w| w.update_ns.as_ref().unwrap().p99 as f64),
            median(response),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::soak::Histogram;
    use std::time::Duration;

    // Retain and sort the actual samples here. The timed harness only
    // keeps bin counts and the maximum.
    fn measure(mut samples: Vec<u64>) -> (Latency, u64, i128) {
        let mut clock = Histogram::default();
        for &ns in &samples {
            clock.record(Duration::from_nanos(ns));
        }
        samples.sort_unstable();
        let count = samples.len();
        let actual = samples[(count * 99).div_ceil(100) - 1];
        let q = clock.summary().unwrap();
        q.check(count as u64).unwrap();
        assert!((q.p99_floor(count as u64)..=q.p99).contains(&actual));
        (q, count as u64, i128::from(actual))
    }

    #[test]
    fn a_reported_win_can_hide_a_loss_in_one_capped_bin() {
        let (a, na, x) = measure([vec![128; 99], vec![150]].concat());
        let (b, nb, y) = measure(vec![129; 100]);
        assert_eq!(change((&a, na), (&b, nb)), [-3, -2, 1]);
        assert_eq!(y - x, 1);
        let (c, nc, _) = measure(vec![130; 99]);
        assert_eq!(c.p99_floor(nc), 130);
        assert_eq!(change((&b, nb), (&c, nc)), [1, 1, 2]);
        let mut bad = a;
        bad.p99 = 130;
        assert!(bad.check(na).is_err());
        let mut bad = c;
        bad.max += 1;
        assert!(bad.check(nc).is_err());
    }

    #[test]
    fn rounding_bounds_survive_ties_extremes_and_reordering_at_the_median() {
        let mut deltas = vec![];
        for (i, n) in [0, 63, 64, 128, 4096, 4_980_735, 4_980_736, u64::MAX]
            .into_iter()
            .enumerate()
        {
            let (a, na, x) = measure(vec![n; 100 + i]);
            let (b, nb, y) = measure((0..211).map(|j| n.saturating_sub(j % 7)).collect());
            let [low, reported, high] = change((&a, na), (&b, nb));
            assert!((low..=high).contains(&(y - x)));
            assert!((low..=high).contains(&reported));
            deltas.push([low, y - x, high]);
        }
        let [lo, exact, hi] =
            [0, 1, 2].map(|i| twice_median(deltas.iter().map(|d| d[i]).collect()));
        assert!((lo..=hi).contains(&exact));
        assert_eq!(half_ns(twice_median(vec![1, -2, 4, -3])), "-0.5");
    }
}
