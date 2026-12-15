//! Native covariance expressions, regression and fixed-kernel classification.
use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::gaussian_process::{
    FittedGaussianProcessClassifier, GaussianProcessClassifier, GaussianProcessFit,
    GaussianProcessRegressor, Kernel,
};

type Values<'py> = Bound<'py, PyArray2<f64>>;
type Moments<'py> = (Values<'py>, Values<'py>);
type Joint<'py> = (Values<'py>, Bound<'py, PyArray3<f64>>);

/// Convert kernel parameters once. No Python callbacks inside a kernel evaluation.
#[pyclass(frozen)]
pub struct GpKernel(Kernel);

#[pymethods]
impl GpKernel {
    #[new]
    fn new() -> Self {
        Self(Kernel::default())
    }

    #[staticmethod]
    fn leaf(name: &str, values: Vec<f64>, bounds: Option<(f64, f64)>) -> PyResult<Self> {
        let kernel = match (name, values.as_slice()) {
            ("RBF", [_, ..]) => Kernel::Rbf {
                length_scale: values,
                bounds,
            },
            ("ConstantKernel", &[value]) => Kernel::Constant { value, bounds },
            ("WhiteKernel", &[noise_level]) => Kernel::White {
                noise_level,
                bounds,
            },
            _ => return Err(invalid("expected a constant, white-noise or RBF parameter")),
        };
        Ok(Self(kernel))
    }

    fn __add__(&self, other: &Self) -> Self {
        Self(self.0.clone() + other.0.clone())
    }

    fn __mul__(&self, other: &Self) -> Self {
        Self(self.0.clone() * other.0.clone())
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.theta().into_pyarray(py)
    }

    #[getter]
    fn bounds(&self) -> Vec<(f64, f64)> {
        self.0.bounds()
    }

    #[getter]
    fn n_dims(&self) -> usize {
        self.0.theta().len()
    }

    fn diag<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.prior_variance(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    #[pyo3(signature = (x, y=None))]
    fn __call__<'py>(&self, py: Python<'py>, x: X<'_>, y: Option<X<'_>>) -> PyResult<Values<'py>> {
        let x = x.as_array().to_owned();
        let y = y.map(|y| y.as_array().to_owned());
        let k = py
            .detach(|| match y {
                Some(y) => self.0.matrix(&x, &y),
                None => self.0.covariance(&x),
            })
            .map_err(invalid)?;
        Ok(k.into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct GpRegression(GaussianProcessFit);

#[pymethods]
impl GpRegression {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: X<'_>,
        kernel: &GpKernel,
        settings: (f64, bool, bool, usize, u32),
        noise: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (alpha, normalize_y, optimize, n_restarts, seed) = settings;
        let config = GaussianProcessRegressor {
            kernel: Some(kernel.0.clone()),
            alpha,
            normalize_y,
            optimize,
            n_restarts,
            seed,
            ..Default::default()
        };
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let noise = noise.map(|a| a.as_array().to_owned());
        py.detach(|| config.fit_targets(&x, &y, noise.as_ref()))
            .map(Self)
            .map_err(invalid)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> (GpKernel, f64, Values<'py>) {
        (
            GpKernel(self.0.kernel.clone()),
            self.0.log_marginal_likelihood,
            self.0.alpha.to_pyarray(py),
        )
    }

    fn inputs<'py>(&self, py: Python<'py>) -> Values<'py> {
        self.0.training_inputs().to_pyarray(py)
    }

    fn targets<'py>(&self, py: Python<'py>) -> Values<'py> {
        self.0.training_targets().to_pyarray(py)
    }

    fn factor<'py>(&self, py: Python<'py>) -> Values<'py> {
        self.0.cholesky_factor().to_pyarray(py)
    }

    fn likelihood<'py>(
        &self,
        py: Python<'py>,
        theta: Y<'_>,
        gradient: bool,
    ) -> PyResult<(f64, Option<Bound<'py, PyArray1<f64>>>)> {
        let theta = theta.as_array().to_vec();
        if gradient {
            let (value, g) = py
                .detach(|| self.0.log_marginal_likelihood_at(&theta))
                .map_err(invalid)?;
            Ok((value, Some(g.into_pyarray(py))))
        } else {
            let value = py
                .detach(|| self.0.log_marginal_likelihood_value_at(&theta))
                .map_err(invalid)?;
            Ok((value, None))
        }
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Values<'py>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_targets(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn predict_std<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Moments<'py>> {
        let x = x.as_array().to_owned();
        let (mean, std) = py
            .detach(|| self.0.predict_std_targets(&x))
            .map_err(invalid)?;
        Ok((mean.into_pyarray(py), std.into_pyarray(py)))
    }

    fn predict_cov<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Joint<'py>> {
        let x = x.as_array().to_owned();
        let (mean, cov) = py
            .detach(|| self.0.predict_cov_targets(&x))
            .map_err(invalid)?;
        Ok((mean.into_pyarray(py), cov.into_pyarray(py)))
    }
}

#[pyclass(frozen)]
pub struct GpClassification(FittedGaussianProcessClassifier);

#[pymethods]
impl GpClassification {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        kernel: &GpKernel,
        max_iter_predict: usize,
        tol: f64,
    ) -> PyResult<Self> {
        let config = GaussianProcessClassifier {
            kernel: Some(kernel.0.clone()),
            max_iter_predict,
            tol,
        };
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| config.fit(&x, &y)).map(Self).map_err(invalid)
    }

    fn parameters(&self) -> (GpKernel, f64) {
        (
            GpKernel(self.0.kernel().clone()),
            self.0.log_marginal_likelihood,
        )
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Values<'py>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn latent<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Moments<'py>> {
        let x = x.as_array().to_owned();
        let (mean, var) = py
            .detach(|| self.0.latent_mean_and_variance(&x))
            .map_err(invalid)?;
        Ok((mean.into_pyarray(py), var.into_pyarray(py)))
    }
}
