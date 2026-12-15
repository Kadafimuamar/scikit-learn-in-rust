//! Variational topic models for dense or CSR document-term counts.
use crate::{Matrix, Result, csr::Features, mt19937::Mt19937};
use std::ops::Range;

mod inference;
use inference::{Topics, initial};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TopicLearning {
    #[default]
    Batch,
    Online,
}

/// Latent Dirichlet allocation by batch or online variational Bayes.
/// Each row is a document and each column must identify the same term
/// across training, subsequent batches and inference.
///
/// ```
/// use sklearn_rust::{decomposition::LatentDirichletAllocation, feature_extraction::CountVectorizer};
/// let docs = ["bass guitar", "guitar drums", "moon stars", "moon orbit"];
/// let words = CountVectorizer::fit(&docs)?;
/// let x = words.transform_sparse(&docs)?;
/// let fit = LatentDirichletAllocation::new(2).fit(&x)?;
/// let probs = fit.transform(&words.transform_sparse(&["moon stars orbit"])?)?;
/// assert!((probs.sum() - 1.).abs() < 1e-12);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LatentDirichletAllocation {
    pub n_components: usize,
    /// Both symmetric priors default to 1 / n_components.
    pub doc_topic_prior: Option<f64>,
    pub topic_word_prior: Option<f64>,
    pub learning_method: TopicLearning,
    pub learning_decay: f64,
    pub learning_offset: f64,
    pub max_iter: usize,
    pub batch_size: usize,
    /// Evaluate training perplexity every N epochs. `None` disables early stopping.
    pub evaluate_every: Option<usize>,
    /// Estimated corpus size for `partial_fit` and subsampled perplexity.
    pub total_samples: f64,
    pub perp_tol: f64,
    pub mean_change_tol: f64,
    pub max_doc_update_iter: usize,
    pub seed: u32,
}

impl Default for LatentDirichletAllocation {
    fn default() -> Self {
        Self {
            n_components: 10,
            doc_topic_prior: None,
            topic_word_prior: None,
            learning_method: TopicLearning::Batch,
            learning_decay: 0.7,
            learning_offset: 10.,
            max_iter: 10,
            batch_size: 128,
            evaluate_every: None,
            total_samples: 1e6,
            perp_tol: 0.1,
            mean_change_tol: 1e-3,
            max_doc_update_iter: 100,
            seed: 0,
        }
    }
}

/// Topic-word posterior, cached expectations and resumable sampler.
/// No document-specific state is retained between calls.
pub struct TopicModel {
    cfg: LatentDirichletAllocation,
    topics: Topics,
    rng: Mt19937,
    batches: usize,
    epochs: usize,
    bound: Option<f64>,
    converged: bool,
}

fn counts(x: Features<'_>, width: usize) -> Result<()> {
    if x.shape().1 != width {
        return Err("document vocabulary size changed");
    }
    x.validate(|&v| v >= 0.)
}

fn blocks(rows: Range<usize>, k: usize) -> impl Iterator<Item = Range<usize>> {
    // Bound temporary document-topic weights even in full-batch EM.
    let size = (32768 / k).clamp(1, 256);
    let end = rows.end;
    rows.step_by(size).map(move |i| i..(i + size).min(end))
}

impl LatentDirichletAllocation {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Default::default()
        }
    }

    fn alpha(&self) -> f64 {
        self.doc_topic_prior
            .unwrap_or(1. / self.n_components as f64)
    }

    fn eta(&self) -> f64 {
        self.topic_word_prior
            .unwrap_or(1. / self.n_components as f64)
    }

    fn validate(&self, p: usize) -> Result<()> {
        let k = self.n_components;
        if k == 0
            || k > (isize::MAX as usize / 8) / p
            || [self.alpha(), self.eta()]
                .iter()
                .any(|&a| !(a > 0. && a <= 1. && a.recip().is_finite()))
            || !(0.0..=1.).contains(&self.learning_decay)
            || !self.learning_offset.is_finite()
            || self.learning_offset < 1.
            || !self.total_samples.is_finite()
            || self.total_samples <= 0.
            || self.batch_size == 0
            || self.evaluate_every == Some(0)
            || [self.perp_tol, self.mean_change_tol]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("invalid topic count, Dirichlet prior or learning schedule");
        }
        Ok(())
    }

    fn start(&self, x: Features<'_>) -> Result<TopicModel> {
        let p = x.shape().1;
        counts(x, p)?;
        self.validate(p)?;
        let k = self.n_components;
        let mut rng = Mt19937::new(self.seed);
        let topics = Topics::new(Matrix::from_shape_fn((k, p), |_| initial(&mut rng)))?;
        Ok(TopicModel {
            cfg: *self,
            topics,
            rng,
            batches: 0,
            epochs: 0,
            bound: None,
            converged: false,
        })
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<TopicModel> {
        let x = x.into();
        let mut model = self.start(x)?;
        let online = self.learning_method == TopicLearning::Online;
        let mut last = None;
        for epoch in 1..=self.max_iter {
            model.pass(x, online, x.shape().0 as f64, self)?;
            model.epochs = epoch;
            if self.evaluate_every.is_some_and(|n| epoch % n == 0) {
                let value = model.perplexity(x)?;
                model.bound = Some(value);
                if last.is_some_and(|prev: f64| (prev - value).abs() < self.perp_tol) {
                    model.converged = true;
                    break;
                }
                last = Some(value);
            }
        }
        if model.bound.is_none() {
            model.bound = Some(model.perplexity(x)?);
        }
        Ok(model)
    }

    /// Start an online fit. Each call may contain several mini-batches.
    pub fn partial_fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<TopicModel> {
        let x = x.into();
        let mut model = self.start(x)?;
        model.pass(x, true, self.total_samples, self)?;
        Ok(model)
    }
}

impl TopicModel {
    pub fn components(&self) -> &Matrix {
        &self.topics.components
    }
    /// exp(E[log β]), not the normalized arithmetic mean of β.
    pub fn exp_dirichlet_component(&self) -> &Matrix {
        &self.topics.expected
    }
    pub fn doc_topic_prior(&self) -> f64 {
        self.cfg.alpha()
    }
    pub fn topic_word_prior(&self) -> f64 {
        self.cfg.eta()
    }
    pub fn n_iter(&self) -> usize {
        self.epochs
    }
    /// One-based index of the next batch in the online learning schedule.
    pub fn n_batch_iter(&self) -> usize {
        self.batches + 1
    }
    pub fn converged(&self) -> bool {
        self.converged
    }
    /// Training perplexity. Cleared when the model receives a new batch.
    pub fn bound(&self) -> Option<f64> {
        self.bound
    }

    fn pass(
        &mut self,
        x: Features<'_>,
        online: bool,
        total: f64,
        cfg: &LatentDirichletAllocation,
    ) -> Result<()> {
        let (n, p) = x.shape();
        let size = if online { cfg.batch_size.min(n) } else { n };
        let k = cfg.n_components;
        let mut rng = self.rng.clone();
        let mut batches = self.batches;
        let mut next = None;
        for start in (0..n).step_by(size) {
            let end = n.min(start + size);
            let topics = next.as_ref().unwrap_or(&self.topics);
            // Store all topics for a term contiguously. Only one copy of
            // the sufficient statistics is needed, regardless of thread count.
            let mut stats = Matrix::zeros((p, k));
            for rows in blocks(start..end, k) {
                let documents = topics.infer(x, rows.clone(), cfg, Some(&mut rng))?;
                topics.accumulate(x, rows.start, &documents, &mut stats);
            }
            batches = batches
                .checked_add(1)
                .ok_or("topic update count overflow")?;
            let mut components = stats.reversed_axes();
            if online {
                let rate = (cfg.learning_offset + batches as f64).powf(-cfg.learning_decay);
                let scale = total / (end - start) as f64;
                components.zip_mut_with(&topics.components, |s, &prev| {
                    *s = prev * (1. - rate) + rate * (cfg.eta() + scale * *s);
                });
            } else {
                components += cfg.eta();
            }
            next = Some(Topics::new(components)?);
        }
        // Only publish a complete pass, including the new random stream.
        self.topics = next.ok_or("empty topic batch")?;
        self.cfg = *cfg;
        self.rng = rng;
        self.batches = batches;
        self.bound = None;
        self.converged = false;
        Ok(())
    }

    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        self.partial_fit_with_config(x, self.cfg)
    }

    /// Change the online schedule and document iteration limits. The
    /// learned priors and random stream belong to the original topic model.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        config: LatentDirichletAllocation,
    ) -> Result<()> {
        let x = x.into();
        counts(x, self.components().ncols())?;
        config.validate(x.shape().1)?;
        if config.n_components != self.cfg.n_components {
            return Err("cannot change the number of topics during an online update");
        }
        let cfg = LatentDirichletAllocation {
            doc_topic_prior: self.cfg.doc_topic_prior,
            topic_word_prior: self.cfg.topic_word_prior,
            seed: self.cfg.seed,
            ..config
        };
        self.pass(x, true, cfg.total_samples, &cfg)
    }

    /// Per-document Dirichlet parameters, including prior mass.
    pub fn unnormalized_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        counts(x, self.components().ncols())?;
        self.topics.infer(x, 0..x.shape().0, &self.cfg, None)
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut out = self.unnormalized_transform(x)?;
        for mut row in out.rows_mut() {
            let sum = row.sum();
            row /= sum;
        }
        Ok(out)
    }

    fn evaluate(&self, x: Features<'_>, subsample: bool) -> Result<(f64, f64)> {
        counts(x, self.components().ncols())?;
        let n = x.shape().0;
        let scale = if subsample {
            self.cfg.total_samples / n as f64
        } else {
            1.
        };
        let mut score = 0.;
        let mut mass = 0.;
        for rows in blocks(0..n, self.cfg.n_components) {
            let docs = self.topics.infer(x, rows.clone(), &self.cfg, None)?;
            let (local, count) = self.topics.evidence(x, rows.start, &docs, self.cfg.alpha());
            score += local;
            mass += count;
        }
        // Only document terms scale with corpus size; count the global
        // topic prior once, even when extrapolating from a sample.
        score = score * scale + inference::prior_term(self.components(), self.cfg.eta());
        if !score.is_finite() || !(mass * scale).is_finite() {
            return Err("nonfinite topic likelihood");
        }
        Ok((score, mass * scale))
    }

    /// Variational lower bound on the corpus log likelihood.
    pub fn score<'a>(&self, x: impl Into<Features<'a>>) -> Result<f64> {
        Ok(self.evaluate(x.into(), false)?.0)
    }

    pub fn perplexity<'a>(&self, x: impl Into<Features<'a>>) -> Result<f64> {
        self.perplexity_with_subsampling(x, false)
    }

    pub fn perplexity_with_subsampling<'a>(
        &self,
        x: impl Into<Features<'a>>,
        subsample: bool,
    ) -> Result<f64> {
        let (score, mass) = self.evaluate(x.into(), subsample)?;
        if mass <= 0. {
            return Err("perplexity needs positive token mass");
        }
        Ok((-score / mass).exp())
    }
}
