//! Principal components, sparse codes and online dictionary updates.
use crate::{Axis, Matrix, Result, check};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

mod coding;
mod dictionary;
mod kernel;
mod latent;
mod nonnegative;
mod projection;
mod sparse_axes;
mod topics;
pub use coding::{CodingAlgorithm, SparseCoding};
pub use dictionary::{DictionaryLearning, DictionaryMethod, LearnedDictionary};
pub use kernel::{KernelPCA, KernelProjection};
pub use latent::{
    FactorAnalysis, FactorModel, FactorRotation, FactorSolver, FastICA, IcaAlgorithm, IcaContrast,
    IcaSolver, IcaWhiten, IndependentSources,
};
pub use nonnegative::{MiniBatchNMF, NMF, NmfInit, NmfModel, NmfOptions, NmfSolver, OnlineNmf};
pub(crate) use projection::decompose;
pub use projection::{IncrementalPCA, PCA, Projection, StreamingPCA, TruncatedSVD};
pub use sparse_axes::{MiniBatchSparsePCA, SparseAxes, SparsePCA, SparseProjection};
pub use topics::{LatentDirichletAllocation, TopicLearning, TopicModel};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;

pub struct SparseCoder {
    pub dictionary: Matrix,
    pub alpha: f64,
}

impl SparseCoder {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        SparseCoding {
            algorithm: CodingAlgorithm::LassoCd,
            alpha: Some(self.alpha),
            ..Default::default()
        }
        .transform(x, &self.dictionary)
    }

    pub fn inverse_transform(&self, codes: &Matrix) -> Result<Matrix> {
        SparseCoding::default().inverse_transform(codes, &self.dictionary)
    }
}

#[derive(Clone, Copy)]
pub struct MiniBatchDictionaryLearning {
    pub n_components: usize,
    pub alpha: f64,
    pub batch_size: usize,
    pub epochs: usize,
    pub seed: u64,
}

impl MiniBatchDictionaryLearning {
    pub fn fit(&self, x: &Matrix) -> Result<SparseCoder> {
        check(x, x.ncols())?;
        let k = self.n_components;
        if k == 0
            || k > x.nrows()
            || self.batch_size == 0
            || self.epochs == 0
            || self.alpha < 0.
            || !self.alpha.is_finite()
        {
            return Err("invalid dictionary dimensions or optimizer settings");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut order: Vec<_> = (0..x.nrows()).collect();
        order.shuffle(&mut rng);
        let mut dictionary = x.select(Axis(0), &order[..k]);
        for mut atom in dictionary.rows_mut() {
            let norm = atom.dot(&atom).sqrt();
            if norm > 0. {
                atom /= norm;
            }
        }
        let mut coder = SparseCoder {
            dictionary,
            alpha: self.alpha,
        };
        let mut gram = Matrix::zeros((k, k));
        let mut rhs = Matrix::zeros((k, x.ncols()));
        for _ in 0..self.epochs {
            order.shuffle(&mut rng);
            for indices in order.chunks(self.batch_size) {
                let batch = x.select(Axis(0), indices);
                let codes = coder.transform(&batch)?;
                gram += &codes.t().dot(&codes);
                rhs += &codes.t().dot(&batch);
                for j in 0..k {
                    let den = gram[[j, j]];
                    if den < 1e-12 {
                        continue;
                    }
                    let update = (&rhs.row(j) - &gram.row(j).dot(&coder.dictionary)) / den;
                    let mut atom = coder.dictionary.row_mut(j);
                    atom += &update;
                    let norm = atom.dot(&atom).sqrt().max(1.);
                    atom /= norm;
                }
            }
        }
        Ok(coder)
    }
}
