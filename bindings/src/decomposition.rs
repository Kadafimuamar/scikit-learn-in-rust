use super::{X, features::Input, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::decomposition::{IncrementalPCA, PCA, Projection, StreamingPCA, TruncatedSVD};
use std::ops::Deref;

enum Model {
    Fixed(Projection),
    Streaming(StreamingPCA),
}
impl Deref for Model {
    type Target = Projection;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Fixed(m) => m,
            Self::Streaming(m) => m,
        }
    }
}

#[pyclass]
pub struct Axes(Model);

#[pymethods]
impl Axes {
    #[staticmethod]
    fn pca(
        py: Python<'_>,
        x: &Input,
        count: Option<usize>,
        fraction: Option<f64>,
        whiten: bool,
        seed: u32,
    ) -> PyResult<Self> {
        let cfg = match (count, fraction) {
            (None, None) => PCA::auto(),
            (Some(k), None) => PCA::new(k),
            (None, Some(q)) => PCA::with_variance_ratio(q),
            _ => return Err(invalid("choose a count or a variance fraction")),
        }
        .with_whiten(whiten)
        .with_seed(seed);
        py.detach(|| cfg.fit_matrix(x.view()))
            .map(Model::Fixed)
            .map(Self)
            .map_err(invalid)
    }
    #[staticmethod]
    fn svd(
        py: Python<'_>,
        x: &Input,
        n_components: usize,
        n_iter: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = TruncatedSVD {
            n_components,
            n_iter,
            seed,
        };
        py.detach(|| cfg.fit_matrix(x.view()))
            .map(Model::Fixed)
            .map(Self)
            .map_err(invalid)
    }
    #[staticmethod]
    fn incremental(py: Python<'_>, x: X<'_>, k: usize, whiten: bool) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| IncrementalPCA::new(k).with_whiten(whiten).fit_matrix(&x))
            .map(Model::Streaming)
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>) -> PyResult<()> {
        let Model::Streaming(m) = &mut self.0 else {
            return Err(invalid("expected streaming PCA"));
        };
        let x = x.as_array().to_owned();
        py.detach(|| m.partial_fit(&x)).map_err(invalid)
    }
    fn moments(&self) -> PyResult<(usize, Vec<f64>)> {
        let Model::Streaming(m) = &self.0 else {
            return Err(invalid("expected streaming PCA"));
        };
        Ok((m.n_samples_seen(), m.var().to_vec()))
    }
    fn components<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.components().clone().into_pyarray(py)
    }
    fn mean(&self) -> Vec<f64> {
        self.0.mean().to_vec()
    }
    fn singular_values(&self) -> Vec<f64> {
        self.0.singular_values().to_vec()
    }
    fn variance(&self) -> Vec<f64> {
        self.0.explained_variance().to_vec()
    }
    fn ratio(&self) -> Vec<f64> {
        self.0.explained_variance_ratio().to_vec()
    }
    fn noise(&self) -> f64 {
        self.0.noise_variance()
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        whiten: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.transform_with_whitening(x.view(), whiten))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        z: X<'_>,
        whiten: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = z.as_array().to_owned();
        Ok(py
            .detach(|| self.0.inverse_with_whitening(&z, whiten))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
