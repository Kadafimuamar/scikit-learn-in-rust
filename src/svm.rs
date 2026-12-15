#![doc = include_str!("../docs/svm.md")]
use crate::{
    Labels, Result, Vector,
    csr::Features,
    sample_weight::{self, Rules},
};

#[cfg(feature = "full")]
pub use ferrolearn_linear as backend;

mod linear;
pub use linear::{LinearOptions, LinearSVC, LinearSVCFit, LinearSVR, LinearSVRFit};
mod kernel;
mod nu;
mod smo;
pub use crate::metrics::pairwise::Kernel;
pub use kernel::{
    KernelOptions, OneClassSVM, OneClassSVMFit, SVC, SVCFit, SVR, SVRFit, SupportModel,
};
pub use nu::{NuSVC, NuSVR};

#[derive(Clone, Copy, Debug)]
pub struct SolverStatus {
    /// Completed sweeps for linear models, pair updates for kernel models.
    pub n_iter: usize,
    /// Largest feasible first-order improvement per unit dual step.
    pub violation: f64,
    pub converged: bool,
}

#[derive(Clone, Debug, Default)]
pub enum ClassWeight {
    #[default]
    Uniform,
    /// n_samples / (n_classes * class_count), before sample weighting.
    Balanced,
    /// Multipliers in sorted class order.
    Values(Vec<f64>),
}

fn stopping(max_iter: usize, tol: f64) -> Result<()> {
    if max_iter == 0 || !tol.is_finite() || tol <= 0. {
        return Err("expected positive max_iter and finite positive tolerance");
    }
    Ok(())
}

fn penalties(x: Features<'_>, c: f64, w: Option<&Vector>) -> Result<Vector> {
    x.validate(|_| true)?;
    let n = x.shape().0;
    if !c.is_finite() || c <= 0. {
        return Err("expected finite positive C");
    }
    sample_weight::check(w, n, Rules::POSITIVE)?;
    let costs = Vector::from_shape_fn(n, |i| c * w.map_or(1., |v| v[i]));
    if costs.iter().any(|v| !v.is_finite()) || costs.iter().all(|v| *v == 0.) {
        return Err("expected finite nonnegative penalties with positive mass");
    }
    Ok(costs)
}

fn classification(
    x: Features<'_>,
    y: &Labels,
    c: f64,
    w: Option<&Vector>,
    weight: &ClassWeight,
) -> Result<(Vec<usize>, Vector)> {
    let mut costs = penalties(x, c, w)?;
    let mut classes = y.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let k = classes.len();
    if k < 2 || y.len() != costs.len() {
        return Err("expected one label per row and at least two classes");
    }
    let ids = y.mapv(|label| classes.binary_search(&label).unwrap());
    let mut counts = vec![0; k];
    for &j in &ids {
        counts[j] += 1;
    }
    let mut active = vec![false; k];
    for (cost, &j) in costs.iter_mut().zip(&ids) {
        *cost *= match weight {
            ClassWeight::Uniform => 1.,
            ClassWeight::Balanced => y.len() as f64 / k as f64 / counts[j] as f64,
            ClassWeight::Values(v) if v.len() == k => v[j],
            _ => return Err("expected one multiplier per class"),
        };
        if !cost.is_finite() || *cost < 0. {
            return Err("invalid weighted penalty");
        }
        active[j] |= *cost > 0.;
    }
    if active.contains(&false) {
        return Err("each class needs positive weight");
    }
    Ok((classes, costs))
}

fn regression(x: Features<'_>, y: &Vector, c: f64, w: Option<&Vector>, eps: f64) -> Result<Vector> {
    if !eps.is_finite() || eps < 0. || y.len() != x.shape().0 || y.iter().any(|v| !v.is_finite()) {
        return Err("expected finite nonnegative epsilon and one finite target per row");
    }
    penalties(x, c, w)
}
