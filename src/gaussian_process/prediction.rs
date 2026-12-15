//! Solve once per query, then restore the units of each target.
use super::GaussianProcessFit;
use crate::{Axis, Matrix, Result, Vector, check};
use nalgebra::DMatrixViewMut;
use ndarray::Array3;

impl GaussianProcessFit {
    fn cross(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.x_train.ncols())?;
        Ok(self.kernel.cross(x, &self.x_train))
    }

    fn mean(&self, cross: &Matrix) -> Matrix {
        cross.dot(&self.alpha) * &self.y_std + &self.y_mean
    }

    // Each row of cross is a contiguous column of the transposed right-hand
    // side. After predicting the means, overwrite it with L⁻¹ k in place.
    fn mean_and_solve(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        let mut cross = self.cross(x)?;
        let mean = self.mean(&cross);
        let (queries, n) = cross.dim();
        let mut rhs = DMatrixViewMut::from_slice(
            cross.as_slice_mut().expect("packed kernel rows"),
            n,
            queries,
        );
        if !self.chol_l.solve_lower_triangular_mut(&mut rhs) {
            return Err("singular training factor");
        }
        Ok((mean, cross))
    }

    /// Predictive means, one column per target.
    pub fn predict_targets(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.mean(&self.cross(x)?))
    }

    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        if self.alpha.ncols() != 1 {
            return Err("use predict_targets for multi-output regression");
        }
        Ok(self.predict_targets(x)?.remove_axis(Axis(1)))
    }

    /// Predictive means and standard deviations, one column per target.
    pub fn predict_std_targets(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        let (mean, v) = self.mean_and_solve(x)?;
        let prior = self.kernel.diag(x);
        let var = Vector::from_shape_fn(x.nrows(), |i| {
            (prior[i] - v.row(i).iter().map(|e| e * e).sum::<f64>()).max(0.)
        });
        let std =
            Matrix::from_shape_fn(mean.dim(), |(i, j)| (var[i] * self.y_std[j].powi(2)).sqrt());
        Ok((mean, std))
    }

    pub fn predict_std(&self, x: &Matrix) -> Result<(Vector, Vector)> {
        if self.alpha.ncols() != 1 {
            return Err("use predict_std_targets for multi-output regression");
        }
        let (mean, std) = self.predict_std_targets(x)?;
        Ok((mean.remove_axis(Axis(1)), std.remove_axis(Axis(1))))
    }

    /// Means (queries × targets) and joint covariance per independent target
    /// (queries × queries × targets). Use `predict_std_targets` for just the
    /// diagonal, especially with many queries.
    pub fn predict_cov_targets(&self, x: &Matrix) -> Result<(Matrix, Array3<f64>)> {
        let (mean, v) = self.mean_and_solve(x)?;
        let (prior, _) = self.kernel.gram(x, false);
        let cov = prior - v.dot(&v.t());
        let scales = self.y_std.mapv(|s| s * s);
        let cov = if scales.len() == 1 {
            (cov * scales[0]).insert_axis(Axis(2))
        } else {
            Array3::from_shape_fn((x.nrows(), x.nrows(), scales.len()), |(i, j, t)| {
                cov[[i, j]] * scales[t]
            })
        };
        Ok((mean, cov))
    }

    /// Predictive mean and joint covariance of a single target.
    pub fn predict_cov(&self, x: &Matrix) -> Result<(Vector, Matrix)> {
        if self.alpha.ncols() != 1 {
            return Err("use predict_cov_targets for multi-output regression");
        }
        let (mean, cov) = self.predict_cov_targets(x)?;
        Ok((mean.remove_axis(Axis(1)), cov.remove_axis(Axis(2))))
    }
}
