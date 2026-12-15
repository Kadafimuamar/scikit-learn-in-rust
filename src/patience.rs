//! Early-stopping patience shared by estimators that follow the same upstream rule.

/// Counts consecutive epochs whose training loss fails to improve on the best.
///
/// scikit-learn's MLP (`_update_no_improvement_count`) and SGD (`_plain_sgd`)
/// track the training loss the same way: an epoch stalls when
/// `loss > best - tol`, any other epoch resets the count, and `best` keeps the
/// smallest loss. A tie with `tol=0` is therefore not a stall. The limits
/// differ, so callers apply their own: upstream MLP stops when the count
/// exceeds `n_iter_no_change`, SGD when it reaches it.
///
/// Other early-stopping rules keep their own code. Histogram gradient boosting
/// follows `_should_stop`, which compares the last `n_iter_no_change` scores
/// with the one before them rather than with the best. MiniBatchNMF follows
/// `_minibatch_convergence`, which smooths the cost, has no tolerance and
/// counts ties as stalls.
#[derive(Clone)]
pub(crate) struct Patience {
    best: f64,
    stale: usize,
    tol: f64,
}

impl Patience {
    pub(crate) fn new(tol: f64) -> Self {
        Self {
            best: f64::INFINITY,
            stale: 0,
            tol,
        }
    }

    pub(crate) fn observe(&mut self, loss: f64) -> usize {
        self.stale = if loss > self.best - self.tol {
            self.stale + 1
        } else {
            0
        };
        self.best = self.best.min(loss);
        self.stale
    }

    /// Keeps the best loss, as upstream SGD does when it shrinks an adaptive rate.
    pub(crate) fn reset(&mut self) {
        self.stale = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::Patience;

    #[test]
    fn improvement_of_exactly_tol_resets_the_count() {
        let mut p = Patience::new(0.);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(2.), 1);
        let mut p = Patience::new(0.5);
        assert_eq!(p.observe(1.), 0);
        assert_eq!(p.observe(0.75), 1);
        assert_eq!(p.observe(0.25), 0);
    }
}
