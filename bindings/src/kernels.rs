use super::{
    X, Y,
    features::{Input, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    csr::Features,
    decomposition::{KernelPCA, KernelProjection},
    kernel_approximation::*,
    kernel_ridge::{KernelFit, KernelRidge},
    preprocessing::KernelCenterer,
};

pub(super) type Options = (String, Option<f64>, u32, f64);

pub(super) fn kernel((name, g, degree, coef0): Options, width: usize) -> PyResult<Kernel> {
    let gamma = g.unwrap_or(1. / width as f64);
    Ok(match name.as_str() {
        "linear" => Kernel::Linear,
        "rbf" => Kernel::Rbf(gamma),
        "laplacian" => Kernel::Laplacian(gamma),
        "cosine" => Kernel::Cosine,
        "poly" | "polynomial" => Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        },
        "sigmoid" => Kernel::Sigmoid { gamma, coef0 },
        "additive_chi2" => Kernel::AdditiveChi2,
        "chi2" => Kernel::Chi2(g.unwrap_or(1.)),
        "precomputed" => Kernel::Precomputed,
        _ => return Err(invalid("unknown kernel")),
    })
}

#[pyfunction]
pub fn pairwise<'py>(
    py: Python<'py>,
    x: &Input,
    y: Option<&Input>,
    options: Options,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let kernel = kernel(options, x.view().shape().1)?;
    let y = y.unwrap_or(x);
    Ok(py
        .detach(|| kernel.matrix(x.view(), y.view()))
        .map_err(invalid)?
        .into_pyarray(py))
}

#[pyclass(frozen)]
pub struct DualRidge(KernelFit);

#[derive(FromPyObject)]
enum RidgeWeights<'py> {
    Rows(Y<'py>),
    Uniform(f64),
}

#[pymethods]
impl DualRidge {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: X<'_>,
        options: Options,
        alpha: Vec<f64>,
        weights: Option<RidgeWeights<'_>>,
    ) -> PyResult<Self> {
        let solver = KernelRidge::default().with_kernel(kernel(options, x.view().shape().1)?);
        let y = y.as_array().to_owned();
        let fit = match weights {
            Some(RidgeWeights::Uniform(w)) => {
                py.detach(|| solver.fit_targets_with_uniform_weight(x.view(), &y, w, Some(&alpha)))
            }
            Some(RidgeWeights::Rows(w)) => {
                let w = w.as_array().to_owned();
                py.detach(|| solver.fit_targets(x.view(), &y, Some(&w), Some(&alpha)))
            }
            None => py.detach(|| solver.fit_targets(x.view(), &y, None, Some(&alpha))),
        };
        fit.map(Self).map_err(invalid)
    }
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.dual_coef.clone().into_pyarray(py)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.predict_targets(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct KernelAxes(KernelProjection);

#[pymethods]
impl KernelAxes {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        n_components: Option<usize>,
        options: Options,
        remove_zero_eig: bool,
        inverse_alpha: Option<f64>,
    ) -> PyResult<Self> {
        let cfg = KernelPCA {
            kernel: kernel(options, x.view().shape().1)?,
            n_components,
            remove_zero_eig,
            inverse_alpha,
        };
        py.detach(|| cfg.fit(x.view())).map(Self).map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item(
            "eigenvalues_",
            self.0.eigenvalues().clone().into_pyarray(py),
        )?;
        attrs.set_item(
            "eigenvectors_",
            self.0.eigenvectors().clone().into_pyarray(py),
        )?;
        if let Some(dual) = self.0.inverse_coefficients() {
            attrs.set_item("dual_coef_", dual.clone().into_pyarray(py))?;
            attrs.set_item(
                "X_transformed_fit_",
                self.0.training_coordinates().into_pyarray(py),
            )?;
        }
        Ok(attrs)
    }

    fn coordinates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        py.detach(|| self.0.training_coordinates()).into_pyarray(py)
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.transform(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = z.as_array().to_owned();
        Ok(py
            .detach(|| self.0.inverse_transform(&z))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

enum Map {
    Landmarks(LandmarkMap),
    Fourier(RandomFeatures),
    Polynomial(TensorSketch),
    Histogram(AdditiveChi2Sampler),
    Center(KernelCenterer),
}

#[pyclass(frozen)]
pub struct FeatureMap(Map);

#[pymethods]
impl FeatureMap {
    #[staticmethod]
    fn landmarks(
        py: Python<'_>,
        x: &Input,
        m: usize,
        seed: u32,
        options: Options,
    ) -> PyResult<Self> {
        let cfg = Nystroem {
            components: m,
            seed,
            kernel: kernel(options, x.view().shape().1)?,
        };
        py.detach(|| cfg.fit(x.view()))
            .map(|fit| Self(Map::Landmarks(fit)))
            .map_err(invalid)
    }
    #[staticmethod]
    fn sample(
        py: Python<'_>,
        x: &Input,
        m: usize,
        seed: u32,
        gamma: Option<f64>,
        skew: Option<f64>,
    ) -> PyResult<Self> {
        py.detach(|| match skew {
            Some(skew) => SkewedChi2Sampler {
                skew,
                components: m,
                seed: seed.into(),
            }
            .fit(x.view()),
            None => RBFSampler {
                gamma,
                components: m,
                seed,
            }
            .fit(x.view()),
        })
        .map(|fit| Self(Map::Fourier(fit)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn polynomial(
        py: Python<'_>,
        x: &Input,
        m: usize,
        seed: u32,
        degree: usize,
        gamma: f64,
        coef0: f64,
    ) -> PyResult<Self> {
        let config = PolynomialCountSketch {
            components: m,
            seed: seed.into(),
            degree,
            gamma,
            coef0,
        };
        py.detach(|| config.fit(x.view()))
            .map(|fit| Self(Map::Polynomial(fit)))
            .map_err(invalid)
    }
    #[staticmethod]
    fn histogram(py: Python<'_>, x: &Input, steps: usize, interval: f64) -> PyResult<Self> {
        let config = AdditiveChi2Sampler { steps, interval };
        py.detach(|| config.validate(x.view())).map_err(invalid)?;
        Ok(Self(Map::Histogram(config)))
    }
    #[staticmethod]
    fn center(py: Python<'_>, x: &Input) -> PyResult<Self> {
        let Features::Dense(a) = x.view() else {
            return Err(invalid("expected a dense kernel matrix"));
        };
        py.detach(|| KernelCenterer::fit(a))
            .map(|fit| Self(Map::Center(fit)))
            .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        match &self.0 {
            Map::Landmarks(fit) => {
                attrs.set_item("normalization_", fit.normalization.clone().into_pyarray(py))?;
                attrs.set_item(
                    "component_indices_",
                    fit.component_indices.clone().into_pyarray(py),
                )?;
            }
            Map::Fourier(m) => {
                attrs.set_item("random_weights_", m.weights.clone().into_pyarray(py))?;
                attrs.set_item("random_offset_", m.offsets.clone().into_pyarray(py))?;
                if let Some(g) = m.gamma {
                    attrs.set_item("_gamma", g)?;
                }
            }
            Map::Polynomial(m) => {
                attrs.set_item("indexHash_", m.indices.clone().into_pyarray(py))?;
                attrs.set_item("bitHash_", m.signs.mapv(|v| v as i64).into_pyarray(py))?;
            }
            Map::Histogram(_) => (),
            Map::Center(m) => {
                attrs.set_item("K_fit_rows_", m.column_mean().clone().into_pyarray(py))?;
                attrs.set_item("K_fit_all_", m.column_mean().mean().unwrap())?;
            }
        }
        Ok(attrs)
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        let view = x.view();
        if let (Map::Histogram(m), Features::Sparse(a)) = (&self.0, view) {
            return output(
                py,
                py.detach(|| m.transform_sparse(a)).map_err(invalid)?,
                true,
            );
        }
        let z = py
            .detach(|| match (&self.0, view) {
                (Map::Landmarks(fit), _) => fit.transform(view),
                (Map::Fourier(m), _) => m.transform(view),
                (Map::Polynomial(m), _) => m.transform(view),
                (Map::Histogram(m), Features::Dense(a)) => m.transform(a),
                (Map::Center(m), Features::Dense(a)) => m.transform(a),
                _ => Err("expected a dense matrix"),
            })
            .map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }
}
