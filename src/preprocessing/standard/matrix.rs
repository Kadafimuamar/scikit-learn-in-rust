//! Dense changes of units. Check the whole input before replacing any values.
use super::{StandardScaler, safe_delta_limit};
use crate::{Axis, Matrix, Result, check, check_shape, matrix_all};
use ndarray::Zip;
use rayon::prelude::*;

const PARALLEL_ELEMENTS: usize = 16_384;

fn standardize(x: f64, mean: f64, scale: f64) -> f64 {
    (x - mean) / scale
}

fn restore(z: f64, mean: f64, scale: f64) -> f64 {
    z * scale + mean
}

impl StandardScaler {
    /// Center each feature and divide by its fitted scale.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.map_matrix(x, standardize)
    }

    /// Standardize in place. Errors leave the entire matrix untouched.
    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        self.map_matrix_inplace(x, standardize)
    }

    /// Return standardized values to the units of the training data.
    /// Use the same fitted snapshot for both directions: an update can
    /// change the mean and scale used to interpret the scores.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::StandardScaler};
    /// let scaler = StandardScaler::fit(&array![[8., 7.], [12., 7.]])?;
    /// let x = scaler.inverse_transform(&array![[1.5, -2.]])?;
    /// assert_eq!(x, array![[13., 5.]]); // the constant feature uses scale one
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn inverse_transform(&self, scores: &Matrix) -> Result<Matrix> {
        self.map_matrix(scores, restore)
    }

    /// Restore the original units without a second matrix. Invalid input or
    /// overflow leaves `scores` unchanged.
    pub fn inverse_transform_inplace(&self, scores: &mut Matrix) -> Result<()> {
        self.map_matrix_inplace(scores, restore)
    }

    fn check_matrix(&self, x: &Matrix, op: impl Fn(f64, f64, f64) -> f64) -> Result<()> {
        check_shape(x, self.mean.len())?;
        // If both operands fit in half the safe range, x - mean fits in
        // the full range. The inverse is safe too: scale ≤ sqrt(MAX) and
        // the half-range is below 2^486, so even z * scale is below 2^998.
        let limit = safe_delta_limit() / 2.;
        let small = |v: f64| v.abs() <= limit;
        let bounded = if x.len() < 131_072 {
            matrix_all(x.view(), small)
        } else {
            x.axis_chunks_iter(Axis(0), (65_536 / x.ncols()).max(1))
                .into_par_iter()
                .all(|chunk| matrix_all(chunk, small))
        };
        if bounded && self.mean.iter().copied().all(small) {
            return Ok(());
        }

        // Large finite readings may still be valid. Test the actual operation
        // before the first write, including the product in the inverse.
        check(x, self.mean.len())?;
        if !Zip::from(x)
            .and_broadcast(&self.mean)
            .and_broadcast(&self.m2)
            .all(|&v, &m, &m2| op(v, m, self.divisor(m, m2)).is_finite())
        {
            return Err("standardization overflow");
        }
        Ok(())
    }

    fn map_matrix(&self, x: &Matrix, op: impl Fn(f64, f64, f64) -> f64 + Sync) -> Result<Matrix> {
        self.check_matrix(x, &op)?;
        let scale = self.scale();
        let values = Zip::from(x).and_broadcast(&self.mean).and_broadcast(&scale);
        let apply = |&v: &f64, &m: &f64, &s: &f64| op(v, m, s);
        Ok(if x.len() < PARALLEL_ELEMENTS {
            values.map_collect(apply)
        } else {
            values.par_map_collect(apply)
        })
    }

    fn map_matrix_inplace(
        &self,
        x: &mut Matrix,
        op: impl Fn(f64, f64, f64) -> f64 + Sync,
    ) -> Result<()> {
        self.check_matrix(x, &op)?;
        // A streaming caller can reuse a one-row matrix. There is no second
        // row to amortize allocating and filling a separate scale vector.
        if x.nrows() == 1 {
            Zip::from(x.row_mut(0))
                .and(&self.mean)
                .and(&self.m2)
                .for_each(|v, &m, &m2| *v = op(*v, m, self.divisor(m, m2)));
            return Ok(());
        }
        let scale = self.scale();
        let parallel = x.len() >= PARALLEL_ELEMENTS;
        let values = Zip::from(x).and_broadcast(&self.mean).and_broadcast(&scale);
        let apply = |v: &mut f64, &m: &f64, &s: &f64| *v = op(*v, m, s);
        if parallel {
            values.par_for_each(apply);
        } else {
            values.for_each(apply);
        }
        Ok(())
    }
}
