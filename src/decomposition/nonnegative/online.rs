use super::{
    Batch, Features, Matrix, NmfOptions, Penalty, Problem, Result, View, Zip, finite, reconstruct,
    s,
};

/// Multiplicative NMF with exponentially discounted dictionary statistics.
/// `fit` cycles over contiguous batches. `partial_fit` processes the given
/// rows once, estimating fresh weights without retaining previous samples.
///
/// ```
/// use sklearn_rust::{array, decomposition::MiniBatchNMF};
/// let mut model = MiniBatchNMF::new(2).partial_fit(&array![[1.,3.,0.],[0.,1.,4.]])?;
/// model.partial_fit(&array![[2.,5.,0.]])?;
/// assert_eq!(model.n_steps(), 2);
/// assert_eq!(model.transform(&array![[0.,0.,2.]])?.dim(), (1,2));
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct MiniBatchNMF {
    pub options: NmfOptions,
    pub batch_size: usize,
    pub forget_factor: f64,
    pub max_no_improvement: Option<usize>,
    pub fresh_restarts: bool,
    pub fresh_restarts_max_iter: usize,
    pub transform_max_iter: Option<usize>,
}

impl Default for MiniBatchNMF {
    fn default() -> Self {
        Self {
            options: NmfOptions::default(),
            batch_size: 1024,
            forget_factor: 0.7,
            max_no_improvement: Some(10),
            fresh_restarts: false,
            fresh_restarts_max_iter: 30,
            transform_max_iter: None,
        }
    }
}

/// Persistent state is three rank × feature arrays, independent of the
/// number of rows seen. Full-data diagnostics apply only to `fit`.
#[derive(Debug)]
pub struct OnlineNmf {
    config: MiniBatchNMF,
    components: Matrix,
    numerator: Matrix,
    denominator: Matrix,
    rho: f64,
    steps: usize,
    pub n_iter: Option<usize>,
    pub reconstruction_err: Option<f64>,
    pub converged: bool,
}

fn relative_change(prev: View<'_>, next: View<'_>) -> f64 {
    let mut delta = 0.;
    let mut norm = 0.;
    for (&a, &b) in prev.iter().zip(next) {
        delta += (a - b).powi(2);
        norm += b * b;
    }
    if norm > 0. {
        (delta / norm).sqrt()
    } else {
        f64::INFINITY
    }
}

impl Penalty {
    // The smoothed batch-cost stopping heuristic uses the full L2 term.
    fn cost(self, a: View<'_>) -> f64 {
        if self.l1 == 0. && self.l2 == 0. {
            return 0.;
        }
        a.iter().map(|v| v * (self.l1 + self.l2 * v)).sum()
    }
}

impl MiniBatchNMF {
    pub fn new(k: usize) -> Self {
        Self {
            options: NmfOptions {
                n_components: Some(k),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn start<'a>(
        &self,
        x: Features<'a>,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<(OnlineNmf, Batch<'a>, Matrix)> {
        self.options.validate()?;
        if self.batch_size == 0
            || self.fresh_restarts_max_iter == 0
            || self.transform_max_iter == Some(0)
            || self.max_no_improvement == Some(0)
            || !(0.0..=1.).contains(&self.forget_factor)
        {
            return Err("invalid mini-batch NMF settings");
        }
        let data = Batch::new(x, self.options.beta_loss)?;
        let (w, ht) = self.options.initialize(data, init)?;
        let fraction = self.batch_size.min(data.len) as f64 / data.len as f64;
        let model = OnlineNmf {
            config: *self,
            numerator: ht.clone(),
            denominator: Matrix::ones(ht.dim()),
            components: ht.reversed_axes(),
            rho: self.forget_factor.powf(fraction),
            steps: 0,
            n_iter: None,
            reconstruction_err: None,
            converged: false,
        };
        Ok((model, data, w))
    }

    pub fn partial_fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<OnlineNmf> {
        self.partial_fit_with_init(x, None)
    }

    pub fn partial_fit_with_init<'a>(
        &self,
        x: impl Into<Features<'a>>,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<OnlineNmf> {
        let (mut model, data, _) = self.start(x.into(), init)?;
        model.append(data, self)?;
        Ok(model)
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<OnlineNmf> {
        self.fit_transform(x).map(|(model, _)| model)
    }

    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<(OnlineNmf, Matrix)> {
        self.fit_transform_with_init(x, None)
    }

    pub fn fit_transform_with_init<'a>(
        &self,
        x: impl Into<Features<'a>>,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<(OnlineNmf, Matrix)> {
        let (mut model, data, mut w) = self.start(x.into(), init)?;
        let cfg = &self.options;
        let size = self.batch_size.min(data.len);
        let per_pass = data.len.div_ceil(size);
        let steps = cfg
            .max_iter
            .checked_mul(per_pass)
            .ok_or("too many NMF steps")?;
        let mut best = f64::INFINITY;
        let mut stalled = 0;
        let mut average = None;
        for i in 0..steps {
            let start = (i % per_pass) * size;
            let len = size.min(data.len - start);
            let batch = Batch { start, len, ..data };
            let fresh;
            let codes = if self.fresh_restarts {
                fresh = model.encode(batch, self.fresh_restarts_max_iter, cfg)?;
                fresh.view()
            } else {
                let rows = s![start..start + len, ..];
                Problem::new(batch, model.components.t(), false, cfg)
                    .multiply(w.slice_mut(rows), cfg.gamma())?;
                w.slice(rows)
            };
            let cost = if i > 0 && self.max_no_improvement.is_some() {
                let ht = model.components.t();
                let value = batch.divergence(codes, ht, cfg.beta_loss)?
                    + cfg.penalty(false, data.width()).cost(codes)
                    + cfg.penalty(true, len).cost(ht);
                Some(value / len as f64)
            } else {
                None
            };
            let change = model.update(batch, codes, cfg.tol > 0. && i > 0, cfg)?;
            if let Some(cost) = cost {
                let rate = len as f64 / (data.len as f64 + 1.);
                let avg = average.unwrap_or(cost) * (1. - rate) + cost * rate;
                average = Some(avg);
                if avg < best {
                    best = avg;
                    stalled = 0;
                } else {
                    stalled += 1;
                }
            }
            if change <= cfg.tol || self.max_no_improvement.is_some_and(|n| stalled >= n) {
                model.converged = true;
                break;
            }
        }
        if self.fresh_restarts {
            w = model.encode(data, self.transform_max_iter.unwrap_or(cfg.max_iter), cfg)?;
        }
        model.n_iter = Some(model.steps.div_ceil(per_pass));
        model.reconstruction_err =
            Some(data.error(w.view(), model.components.t(), cfg.beta_loss)?);
        Ok((model, w))
    }
}

impl OnlineNmf {
    pub fn components(&self) -> &Matrix {
        &self.components
    }

    pub fn n_steps(&self) -> usize {
        self.steps
    }

    fn batch<'a>(&self, x: Features<'a>) -> Result<Batch<'a>> {
        if x.shape().1 != self.components.ncols() {
            return Err("wrong NMF feature count");
        }
        Batch::new(x, self.config.options.beta_loss)
    }

    fn encode(&self, data: Batch<'_>, iterations: usize, cfg: &NmfOptions) -> Result<Matrix> {
        let k = self.components.nrows();
        let mut w = Matrix::from_elem((data.len, k), (data.mean()? / k as f64).sqrt());
        let fixed = Problem::new(data, self.components.t(), false, cfg);
        let mut prev = (cfg.tol > 0.).then(|| w.clone());
        for _ in 0..iterations {
            fixed.multiply(w.view_mut(), cfg.gamma())?;
            if let Some(old) = &mut prev {
                if relative_change(old.view(), w.view()) <= cfg.tol {
                    break;
                }
                old.assign(&w);
            }
        }
        Ok(w)
    }

    fn update(
        &mut self,
        data: Batch<'_>,
        w: View<'_>,
        monitor: bool,
        cfg: &NmfOptions,
    ) -> Result<f64> {
        let gamma = cfg.gamma();
        let ht = self.components.t();
        let right = Problem::new(data, w, true, cfg);
        let (num, mut den) = right.ratio(ht);
        // Accumulate in H^(1/γ) space. Stage all three arrays before
        // publishing any changes so a bad batch cannot poison later steps.
        let mut num = num.into_owned();
        Zip::from(&mut num)
            .and(&self.numerator)
            .and(&ht)
            .for_each(|n, &old, &v| {
                *n = old * self.rho + *n * if gamma == 1. { v } else { v.powf(1. / gamma) };
            });
        den.scaled_add(self.rho, &self.denominator);
        finite(num.view())?;
        finite(den.view())?;
        let mut next = &num / &den;
        next.mapv_inplace(|v| {
            let value = if gamma == 1. { v } else { v.powf(gamma) };
            if cfg.beta_loss <= 1. && value < f64::EPSILON {
                0.
            } else {
                value
            }
        });
        finite(next.view())?;
        let change = if monitor {
            relative_change(ht, next.view())
        } else {
            f64::INFINITY
        };
        self.steps = self.steps.checked_add(1).ok_or("too many NMF updates")?;
        self.components = next.reversed_axes();
        self.numerator = num;
        self.denominator = den;
        Ok(change)
    }

    fn append(&mut self, data: Batch<'_>, config: &MiniBatchNMF) -> Result<()> {
        let w = self.encode(data, config.fresh_restarts_max_iter, &config.options)?;
        self.update(data, w.view(), false, &config.options)?;
        self.config = *config;
        self.n_iter = None;
        self.reconstruction_err = None;
        self.converged = false;
        Ok(())
    }

    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        let config = self.config;
        self.append(self.batch(x.into())?, &config)
    }

    /// Current settings, including the loss and transform limit fixed on
    /// initialization.
    pub fn config(&self) -> MiniBatchNMF {
        self.config
    }

    /// Change the penalties, convergence tolerance and fresh-code iteration
    /// limit. The fitted rank, beta loss, discount and transform iteration
    /// limit were resolved from the first batch and remain in force.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        config: MiniBatchNMF,
    ) -> Result<()> {
        config.options.validate()?;
        if config.fresh_restarts_max_iter == 0 {
            return Err("expected a positive iteration limit for fresh codes");
        }
        let mut next = self.config;
        next.options.alpha_w = config.options.alpha_w;
        next.options.alpha_h = config.options.alpha_h;
        next.options.l1_ratio = config.options.l1_ratio;
        next.options.tol = config.options.tol;
        next.fresh_restarts_max_iter = config.fresh_restarts_max_iter;
        self.append(self.batch(x.into())?, &next)
    }

    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.encode(
            self.batch(x.into())?,
            self.config
                .transform_max_iter
                .unwrap_or(self.config.options.max_iter),
            &self.config.options,
        )
    }

    pub fn inverse_transform(&self, w: &Matrix) -> Result<Matrix> {
        reconstruct(w, &self.components)
    }
}
