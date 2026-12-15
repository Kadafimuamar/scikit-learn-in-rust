use super::{CandidateResult, Direction, GridSearchCV, SelectRows, Split};
use crate::{Result, mt19937::Mt19937};

/// Draw distinct positions from a finite parameter grid in seeded draw order.
///
/// Use this when the configurations themselves are expensive to materialize.
/// Equal values at different positions are distinct. A budget at least as
/// large as the grid visits every position once, in grid order.
pub fn sample_parameter_indices(size: usize, n_iter: usize, seed: u32) -> Result<Vec<usize>> {
    if size == 0 || n_iter == 0 {
        return Err("expected nonempty candidates and positive n_iter");
    }
    Ok(Mt19937::new(seed).subset(size, n_iter.min(size)))
}

/// Search a finite list of complete configurations without replacement.
///
/// Supply configurations in grid order, an explicit optimization direction
/// and at least two disjoint train/test splits as for [`GridSearchCV`].
/// Defaults to ten draws (capped at the list length) and MT19937 seed zero.
/// The seed controls sampling only; seed splits and stochastic fits separately.
/// Equal configurations at different indices are distinct entries. Continuous
/// parameter distributions and parallel search are not supported.
pub struct RandomizedSearchCV<P> {
    pub candidates: Vec<P>,
    pub direction: Direction,
    pub splits: Vec<Split>,
    pub n_iter: usize,
    pub seed: u32,
}

/// Scores in draw order. `sampled_indices[best_index]` indexes the input list.
pub struct RandomizedSearchResult<F> {
    pub sampled_indices: Vec<usize>,
    pub candidates: Vec<CandidateResult>,
    pub best_index: usize,
    pub best_estimator: F,
}

impl<P> RandomizedSearchCV<P> {
    pub fn new(candidates: Vec<P>, direction: Direction, splits: Vec<Split>) -> Self {
        Self {
            candidates,
            direction,
            splits,
            n_iter: 10,
            seed: 0,
        }
    }

    /// Fit a fresh model (including preprocessing) per training fold. Average
    /// finite scores equally across folds; refit the first best draw on all rows.
    pub fn fit<X: SelectRows, Y: SelectRows, F, O>(
        &self,
        x: &X,
        y: &Y,
        fit: impl Fn(&P, &X, &Y) -> Result<F>,
        predict: impl Fn(&F, &X) -> Result<O>,
        score: impl Fn(&Y, &O) -> Result<f64>,
    ) -> Result<RandomizedSearchResult<F>> {
        let sampled_indices =
            sample_parameter_indices(self.candidates.len(), self.n_iter, self.seed)?;
        let sampled = sampled_indices
            .iter()
            .map(|&i| &self.candidates[i])
            .collect();
        let result = GridSearchCV::new(sampled, self.direction, self.splits.clone()).fit(
            x,
            y,
            |p, x, y| fit(*p, x, y),
            predict,
            score,
        )?;
        Ok(RandomizedSearchResult {
            sampled_indices,
            candidates: result.candidates,
            best_index: result.best_index,
            best_estimator: result.best_estimator,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Vector, array};

    #[test]
    fn seeded_draws_fold_losses_and_refit() -> Result<()> {
        let splits = vec![
            Split {
                train: vec![2, 3],
                test: vec![0, 1],
            },
            Split {
                train: vec![0, 1],
                test: vec![2, 3],
            },
        ];
        let mut search =
            RandomizedSearchCV::new(vec![0., 1., 2., 3., 4.], Direction::Minimize, splits);
        search.n_iter = 3;
        let y = array![0., 0., 2., 2.];
        let run = |search: &RandomizedSearchCV<f64>| {
            search.fit(
                &y,
                &y,
                |&p, _, train| Ok((p, train.len())),
                |&(p, size), test| {
                    assert_eq!(size, 2);
                    Ok(Vector::from_elem(test.len(), p))
                },
                |actual, pred| Ok((actual - pred).mapv(|e| e * e).mean().unwrap()),
            )
        };
        let result = run(&search)?;
        assert_eq!(result.sampled_indices, [2, 0, 1]);
        assert_eq!(result.candidates[0].fold_scores, [4., 0.]);
        assert_eq!(result.candidates[1].fold_scores, [0., 4.]);
        assert_eq!(result.candidates[2].mean_score, 1.);
        assert_eq!(result.best_estimator, (1., 4));
        search.direction = Direction::Maximize;
        let tied = run(&search)?;
        assert_eq!(tied.sampled_indices, result.sampled_indices);
        assert_eq!(tied.best_index, 0);
        assert_eq!(tied.best_estimator, (2., 4));
        search.seed = 1;
        assert_eq!(run(&search)?.sampled_indices, [2, 1, 4]);
        search.n_iter = 20;
        assert_eq!(run(&search)?.sampled_indices, [0, 1, 2, 3, 4]);
        search.n_iter = 0;
        assert!(run(&search).is_err());
        Ok(())
    }
}
