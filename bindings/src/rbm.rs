use super::{features::Input, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::neural_network::{BernoulliRBM, RbmFit, RbmOptions};

#[pyclass]
pub struct Rbm(RbmFit);

#[pymethods]
impl Rbm {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        options: (usize, f64, usize, usize, u32),
        partial: bool,
    ) -> PyResult<Self> {
        let (n_components, learning_rate, batch_size, n_iter, seed) = options;
        let cfg = BernoulliRBM {
            options: RbmOptions {
                n_components,
                learning_rate,
                batch_size,
                n_iter,
                seed,
            },
        };
        py.detach(|| {
            if partial {
                cfg.partial_fit(x.view())
            } else {
                let mut fit = cfg.fit(x.view())?;
                // sklearn.fit uses a local RandomState. The first gibbs or
                // partial_fit starts the persistent stream from the seed.
                fit.restart_sampling(seed);
                Ok(fit)
            }
        })
        .map(Self)
        .map_err(invalid)
    }

    fn update(&mut self, py: Python<'_>, x: &Input, rate: f64) -> PyResult<()> {
        py.detach(|| self.0.partial_fit_with_rate(x.view(), rate))
            .map_err(invalid)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.transform(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn gibbs<'py>(&mut self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<bool>>> {
        Ok(py
            .detach(|| self.0.gibbs(x.view()).map(|v| v.mapv(|s| s != 0.)))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        seed: u32,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| self.0.score_samples(x.view(), seed))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    #[getter]
    fn width(&self) -> usize {
        self.0.components().nrows()
    }

    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.components().to_pyarray(py)
    }

    #[getter]
    fn hidden<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.hidden_bias().to_pyarray(py)
    }

    #[getter]
    fn visible<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.visible_bias().to_pyarray(py)
    }

    #[getter]
    fn chain<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.chain().to_pyarray(py)
    }
}
