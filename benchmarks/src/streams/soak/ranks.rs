//! The saved windows give constraints on a pooled percentile, even though
//! they do not retain enough information to reconstruct it.
use super::{Latency, Window, bucket, ceiling};
use anyhow::{Result, ensure};

// Capping a ceiling by the observed maximum preserves the bin. The final
// rank is the exact maximum, even if the bin spans several nanoseconds.
fn floor(rank: u64, count: u64, value: u64) -> u64 {
    let index = bucket(value);
    if rank == count || index == 0 {
        value
    } else {
        ceiling(index - 1) + 1
    }
}

impl Latency {
    fn ranks(&self, n: u64) -> [(u64, u64); 4] {
        // ceil(n * (1 - 1/d)) = n - floor(n/d), without overflow.
        [
            (n - n / 2, self.p50),
            (n - n / 20, self.p95),
            (n - n / 100, self.p99),
            (n, self.max),
        ]
    }

    pub(super) fn check(&self, count: u64) -> Result<()> {
        ensure!(count > 0, "latency without samples");
        let mut previous = (0, 0);
        for (rank, value) in self.ranks(count) {
            ensure!(
                previous.1 <= value && (previous.0 < rank || previous.1 == value),
                "inconsistent latency ranks"
            );
            ensure!(
                value == ceiling(bucket(value)).min(self.max),
                "latency is neither a bin ceiling nor the observed maximum"
            );
            previous = (rank, value);
        }
        Ok(())
    }

    pub(super) fn p99_floor(&self, count: u64) -> u64 {
        floor(count - count / 100, count, self.p99)
    }

    // Bounds on how many samples are <= ns. If the kth sample is certainly
    // <= ns, at least k qualify. If certainly above ns, at most k-1 qualify.
    pub(super) fn through(&self, count: u64, ns: u64) -> (u64, u64) {
        let mut least = 0;
        for (rank, high) in self.ranks(count) {
            if high <= ns {
                least = rank;
            } else if floor(rank, count, high) > ns {
                return (least, rank - 1);
            }
        }
        (least, count)
    }

    fn pooled<'a>(
        &self,
        count: u64,
        windows: impl Iterator<Item = (u64, &'a Self)> + Clone,
    ) -> Result<()> {
        for (rank, high) in self.ranks(count) {
            let low = floor(rank, count, high);
            let (mut below, mut through) = (0_u128, 0_u128);
            for (n, q) in windows.clone() {
                if low > 0 {
                    below += u128::from(q.through(n, low - 1).0);
                }
                through += u128::from(q.through(n, high).1);
            }
            ensure!(
                below < u128::from(rank) && u128::from(rank) <= through,
                "pooled rank {rank} of {count} cannot fall in [{low}, {high}] ns"
            );
        }
        Ok(())
    }
}

// Totals, maxima and per-window rank validity have already been checked.
pub(super) fn check_pooled(windows: &[Window], total: &Window) -> Result<()> {
    type Clock = fn(&Window) -> &Option<Latency>;
    let clocks: [Clock; 3] = [|w| &w.predict_ns, |w| &w.update_ns, |w| &w.response_ns];
    for get in clocks {
        if let Some(q) = get(total) {
            q.pooled(
                total.completed,
                windows
                    .iter()
                    .filter_map(|w| get(w).as_ref().map(|t| (w.completed, t))),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::soak::{Histogram, PERIOD};
    use std::time::Duration;

    fn histogram(ns: &[u64]) -> Histogram {
        let mut hist = Histogram::default();
        for &n in ns {
            hist.record(Duration::from_nanos(n));
        }
        hist
    }

    #[test]
    fn exact_counts_fit_bounds_across_empty_windows_ties_and_capped_bins() -> Result<()> {
        let mut pooled = Histogram::default();
        let mut windows = vec![];
        for n in [0, 1, 2, 19, 20, 99, 100, 101, 2000] {
            let rows: Vec<_> = (0..n)
                .map(|i| [0, 63, 64, 65, 128, 131, 129][i % 7])
                .collect();
            let hist = histogram(&rows);
            pooled.merge(&hist);
            let Some(q) = hist.summary() else { continue };
            q.check(hist.count)?;
            for t in 0..=132 {
                let actual = rows.iter().filter(|&&ns| ns <= t).count() as u64;
                let (lo, hi) = q.through(hist.count, t);
                assert!((lo..=hi).contains(&actual));
            }
            windows.push((hist.count, q));
        }
        pooled
            .summary()
            .unwrap()
            .pooled(pooled.count, windows.iter().map(|(n, q)| (*n, q)))
    }

    #[test]
    fn impossible_pooled_ranks_fail_even_with_good_order_and_maximum() -> Result<()> {
        let small = histogram(&[10; 99]).summary().unwrap();
        let large = histogram(&[40; 101]).summary().unwrap();
        // At most 49+50 samples could be below 10. But even a single
        // 11 in the second window can move the pooled median from 40 to
        // 11 without moving any reported rank in that window.
        for p50 in [9, 10, 11, 40] {
            let q = Latency {
                p50,
                p95: 40,
                p99: 40,
                max: 40,
            };
            q.check(200)?;
            assert_eq!(
                q.pooled(200, [(99, &small), (101, &large)].into_iter())
                    .is_ok(),
                p50 >= 10
            );
        }
        let q = Latency {
            p50: 10,
            p95: 10,
            p99: 40,
            max: 40,
        };
        q.check(200)?;
        assert!(
            q.pooled(200, [(199, &small), (1, &large)].into_iter())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn deadline_bin_straddles_both_sides_but_maximum_is_exact() {
        let deadline = PERIOD.as_nanos() as u64;
        let q = histogram(&[deadline; 100]).summary().unwrap();
        assert_eq!(q.through(100, deadline - 1), (0, 99));
        let q = histogram(&[vec![0; 99], vec![deadline]].concat())
            .summary()
            .unwrap();
        assert_eq!(q.through(100, deadline - 1), (99, 99));
    }
}
