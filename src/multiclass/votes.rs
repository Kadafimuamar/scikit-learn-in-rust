use crate::{Matrix, Result, finite_matrix};
use ndarray::ArrayView1;

/// Combine one binary prediction batch at a time, in lexicographic pair
/// order `(0, 1), (0, 2), …, (1, 2), …`. Storage is proportional to rows
/// times classes, even when the binary classifiers live outside Rust.
pub struct PairwiseVotes {
    votes: Matrix,
    sums: Matrix,
    next: (usize, usize),
}

impl PairwiseVotes {
    pub fn new(rows: usize, classes: usize) -> Result<Self> {
        if rows == 0 || classes < 2 || rows > isize::MAX as usize / size_of::<f64>() / classes {
            return Err("expected a nonempty prediction batch with at least two classes");
        }
        Ok(Self {
            votes: Matrix::zeros((rows, classes)),
            sums: Matrix::zeros((rows, classes)),
            next: (0, 1),
        })
    }

    /// `0` votes for the smaller class, `1` for the larger. Supply signed
    /// margins toward the larger class or, if unavailable, its probability.
    /// A nonzero probability need not mean that the larger class won.
    pub fn push(
        &mut self,
        labels: ArrayView1<'_, usize>,
        scores: ArrayView1<'_, f64>,
    ) -> Result<()> {
        let (a, b) = self.next;
        let (rows, classes) = self.votes.dim();
        if b >= classes {
            return Err("too many pairwise responses");
        }
        if labels.len() != rows || scores.len() != rows || labels.iter().any(|&v| v > 1) {
            return Err("expected one binary prediction and score per sample");
        }
        for i in 0..rows {
            self.votes[[i, if labels[i] == 0 { a } else { b }]] += 1.;
            self.sums[[i, a]] -= scores[i];
            self.sums[[i, b]] += scores[i];
        }
        self.next = if b + 1 == classes {
            (a + 1, a + 2)
        } else {
            (a, b + 1)
        };
        Ok(())
    }

    /// Adjust votes by less than a third in either direction. For binary
    /// classification return just the larger class's adjusted vote.
    pub fn finish(mut self) -> Result<Matrix> {
        if self.next.1 < self.votes.ncols() {
            return Err("missing pairwise responses");
        }
        if !finite_matrix(self.sums.view()) {
            return Err("pairwise confidence sums must be finite");
        }
        self.votes
            .zip_mut_with(&self.sums, |v, &s| *v += s / (s.abs() + 1.) / 3.);
        if self.votes.ncols() == 2 {
            Ok(self.votes.slice_move(ndarray::s![.., 1..]))
        } else {
            Ok(self.votes)
        }
    }
}
