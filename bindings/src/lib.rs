//! Copy potentially strided Python inputs once before detaching from the interpreter.
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use sklearn_rust::{
    cluster::DBSCAN,
    linear_model::{ElasticNet, LinearModel, RidgeStats},
    naive_bayes::GaussianNB,
    neighbors::KernelDensity,
    preprocessing::StandardScaler,
};

mod active;
mod baselines;
mod bayesian;
mod boosting;
mod calibration;
mod centroid;
mod coordinate;
mod covariance;
mod cross_decomposition;
mod decomposition;
mod dictionary;
mod discriminant;
mod distributions;
mod encoders;
mod expansions;
mod features;
#[cfg(feature = "full")]
mod ferro_tree;
mod folds;
mod forest;
mod gaussian_process;
mod glm;
mod hierarchy;
mod histogram;
mod isotonic;
mod kernels;
mod latent;
mod logistic;
mod manifold;
mod metrics;
#[cfg(feature = "full")]
mod mixture;
mod mlp;
mod modes;
mod multiclass;
mod naive_bayes;
mod neighbors;
#[cfg(feature = "full")]
mod neural;
mod nonnegative;
mod random_projection;
mod rbm;
mod reachability;
mod ridge;
mod robust;
mod selection;
mod semi_supervised;
mod spectral;
mod stochastic;
#[cfg(feature = "full")]
mod svm;
mod target;
mod topics;
mod transforms;
mod tree;

type X<'a> = PyReadonlyArray2<'a, f64>;
type Y<'a> = PyReadonlyArray1<'a, f64>;
type Classes<'a> = PyReadonlyArray1<'a, usize>;

fn invalid(reason: &'static str) -> PyErr {
    PyValueError::new_err(reason)
}

#[pyclass]
struct Scale(StandardScaler);
#[pymethods]
impl Scale {
    #[new]
    fn new(py: Python<'_>, x: X<'_>) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| StandardScaler::fit(&x))
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>) -> PyResult<()> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.partial_fit(&x)).map_err(invalid)
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut x = x.as_array().to_owned();
        py.detach(|| self.0.transform_inplace(&mut x))
            .map_err(invalid)?;
        Ok(x.into_pyarray(py))
    }
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut x = x.as_array().to_owned();
        py.detach(|| self.0.inverse_transform_inplace(&mut x))
            .map_err(invalid)?;
        Ok(x.into_pyarray(py))
    }
    fn count(&self) -> usize {
        self.0.count()
    }
    fn mean(&self) -> Vec<f64> {
        self.0.mean().to_vec()
    }
    fn scale(&self) -> Vec<f64> {
        self.0.scale().to_vec()
    }
    fn variance(&self) -> Vec<f64> {
        self.0.variance().to_vec()
    }
}

#[pyclass]
struct NormalEquations(RidgeStats);
#[pymethods]
impl NormalEquations {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Y<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| RidgeStats::from_batch(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>, y: Y<'_>) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit(&x, &y)).map_err(invalid)
    }
    fn solve(&self, py: Python<'_>, alpha: f64) -> PyResult<Linear> {
        py.detach(|| self.0.solve(alpha))
            .map(Linear)
            .map_err(invalid)
    }
}
#[pyclass]
struct Linear(LinearModel);
#[pymethods]
impl Linear {
    #[staticmethod]
    fn coordinate(
        py: Python<'_>,
        x: &features::Input,
        y: Y<'_>,
        settings: (f64, f64, bool, usize, f64, bool),
        weights: Option<Y<'_>>,
    ) -> PyResult<(Self, usize, f64, bool)> {
        let (alpha, l1_ratio, fit_intercept, max_iter, tol, positive) = settings;
        let cfg = ElasticNet {
            alpha,
            l1_ratio,
            fit_intercept,
            max_iter,
            tol,
            positive,
        };
        let y = y.as_array().to_owned();
        let w = weights.map(|w| w.as_array().to_owned());
        let fit = py
            .detach(|| match w {
                Some(w) => cfg.fit_with_sample_weight(x.view(), &y, &w),
                None => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        Ok((Self(fit.model), fit.n_iter, fit.dual_gap, fit.converged))
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &features::Input,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn parameters(&self) -> (Vec<f64>, f64) {
        (self.0.coef.to_vec(), self.0.intercept)
    }
}

#[pyclass]
struct Bayes(GaussianNB);
#[pymethods]
impl Bayes {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| GaussianNB::fit(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn update(&mut self, py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit(&x, &y)).map_err(invalid)
    }
    fn classes(&self) -> Vec<usize> {
        self.0.classes()
    }
    fn probabilities<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type DensityPartition<'py> = (
    Bound<'py, PyArray1<isize>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray2<f64>>,
    usize,
);

#[pyfunction]
fn dbscan<'py>(
    py: Python<'py>,
    x: X<'_>,
    eps: f64,
    min_samples: usize,
    weights: Option<Y<'_>>,
) -> PyResult<DensityPartition<'py>> {
    let x = x.as_array().to_owned();
    let weights = weights.map(|v| v.as_array().to_owned());
    let cfg = DBSCAN { eps, min_samples };
    let fit = py
        .detach(|| match weights {
            Some(ref w) => cfg.fit_with_sample_weight(&x, w),
            None => cfg.fit(&x),
        })
        .map_err(invalid)?;
    Ok((
        fit.labels.into_pyarray(py),
        fit.core_sample_indices.into_pyarray(py),
        fit.components.into_pyarray(py),
        fit.n_clusters,
    ))
}

#[pyclass]
struct Density(KernelDensity);
#[pymethods]
impl Density {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, bandwidth: f64) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(move || KernelDensity::fit_owned(x, bandwidth))
            .map(Self)
            .map_err(invalid)
    }
    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

/// The Python wrapper trains arbitrary members. Aggregate their integer
/// predictions with the same signed, row-local vote as the Rust ensemble.
#[pyfunction]
fn hard_vote_indices<'py>(
    py: Python<'py>,
    predictions: PyReadonlyArray2<'_, usize>,
    classes: usize,
    weights: Vec<f64>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let votes = predictions.as_array().to_owned();
    let indices = py
        .detach(|| sklearn_rust::ensemble::hard_vote_indices(&votes, classes, &weights))
        .map_err(invalid)?;
    Ok(indices.into_pyarray(py))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hard_vote_indices, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::classification_score, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::regression_score, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::tweedie, m)?)?;
    m.add_class::<Scale>()?;
    m.add_class::<distributions::Marginals>()?;
    m.add_class::<expansions::Expansion>()?;
    m.add_class::<expansions::Poly>()?;
    m.add_class::<encoders::LabelEnc>()?;
    m.add_class::<encoders::LabelBin>()?;
    m.add_class::<encoders::MultiLabelBin>()?;
    m.add_class::<encoders::OrdinalEnc>()?;
    m.add_class::<encoders::OneHotEnc>()?;
    m.add_class::<isotonic::Isotonic>()?;
    m.add_class::<calibration::CalibrationMap>()?;
    m.add_function(wrap_pyfunction!(multiclass::pairwise_decisions, m)?)?;
    m.add_class::<target::TargetMeans>()?;
    m.add_class::<covariance::Moments>()?;
    m.add_class::<covariance::Covariance>()?;
    m.add_class::<cross_decomposition::Paired>()?;
    m.add_class::<decomposition::Axes>()?;
    m.add_class::<dictionary::SparseAxes>()?;
    m.add_class::<dictionary::MiniBatchDict>()?;
    m.add_class::<dictionary::MiniBatchSparseAxes>()?;
    m.add_function(wrap_pyfunction!(dictionary::learn_dictionary, m)?)?;
    m.add_function(wrap_pyfunction!(dictionary::sparse_code, m)?)?;
    m.add_class::<latent::Latent>()?;
    m.add_class::<nonnegative::Nonnegative>()?;
    m.add_class::<topics::Topics>()?;
    m.add_class::<discriminant::GaussianRule>()?;
    m.add_class::<features::Input>()?;
    m.add_class::<folds::Splits>()?;
    m.add_function(wrap_pyfunction!(folds::sample_parameter_indices, m)?)?;
    m.add_class::<features::MissingInput>()?;
    m.add_class::<features::Vocabulary>()?;
    m.add_class::<features::Tfidf>()?;
    m.add_class::<features::DictVec>()?;
    m.add_function(wrap_pyfunction!(features::hash_features, m)?)?;
    m.add_function(wrap_pyfunction!(features::hash_text, m)?)?;
    m.add_function(wrap_pyfunction!(features::extract_patches, m)?)?;
    m.add_class::<random_projection::RandomAxes>()?;
    m.add_function(wrap_pyfunction!(random_projection::jl_dimension, m)?)?;
    m.add_class::<kernels::FeatureMap>()?;
    m.add_class::<kernels::DualRidge>()?;
    m.add_class::<kernels::KernelAxes>()?;
    m.add_function(wrap_pyfunction!(kernels::pairwise, m)?)?;
    m.add_class::<baselines::Prior>()?;
    m.add_class::<baselines::Constant>()?;
    m.add_class::<transforms::Scaler>()?;
    m.add_class::<transforms::Impute>()?;
    m.add_class::<transforms::Chain>()?;
    m.add_class::<transforms::NeighborFill>()?;
    m.add_class::<transforms::Indicator>()?;
    m.add_function(wrap_pyfunction!(metrics::nan_distances, m)?)?;
    m.add_class::<transforms::Variance>()?;
    m.add_function(wrap_pyfunction!(selection::class_scores, m)?)?;
    m.add_function(wrap_pyfunction!(selection::regression_scores, m)?)?;
    m.add_function(wrap_pyfunction!(selection::select_columns, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::row_transform, m)?)?;
    m.add_class::<NormalEquations>()?;
    m.add_class::<ridge::Margins>()?;
    m.add_function(wrap_pyfunction!(ridge::ridge, m)?)?;
    m.add_function(wrap_pyfunction!(ridge::ridge_cv, m)?)?;
    m.add_class::<Linear>()?;
    m.add_class::<robust::Responses>()?;
    m.add_function(wrap_pyfunction!(robust::least_squares, m)?)?;
    m.add_function(wrap_pyfunction!(robust::huber, m)?)?;
    m.add_function(wrap_pyfunction!(robust::quantile_regression, m)?)?;
    m.add_function(wrap_pyfunction!(robust::ransac, m)?)?;
    m.add_function(wrap_pyfunction!(robust::theil_sen, m)?)?;
    m.add_function(wrap_pyfunction!(active::pursuit, m)?)?;
    m.add_function(wrap_pyfunction!(active::pursuit_cv, m)?)?;
    m.add_class::<active::Angle>()?;
    m.add_function(wrap_pyfunction!(active::angle_ic, m)?)?;
    m.add_class::<coordinate::Joint>()?;
    m.add_function(wrap_pyfunction!(coordinate::coordinate_path, m)?)?;
    m.add_class::<bayesian::Posterior>()?;
    m.add_class::<glm::Glm>()?;
    m.add_class::<logistic::Logit>()?;
    m.add_class::<stochastic::Online>()?;
    m.add_class::<Bayes>()?;
    m.add_class::<naive_bayes::Discrete>()?;
    m.add_class::<naive_bayes::Categories>()?;
    m.add_class::<centroid::Centroids>()?;
    m.add_class::<hierarchy::Hierarchy>()?;
    m.add_class::<hierarchy::SummaryTree>()?;
    m.add_class::<reachability::Reachability>()?;
    m.add_class::<reachability::DensityTree>()?;
    m.add_function(wrap_pyfunction!(spectral::spectral_fit, m)?)?;
    m.add_function(wrap_pyfunction!(spectral::bicluster, m)?)?;
    m.add_function(wrap_pyfunction!(manifold::scale_distances, m)?)?;
    m.add_class::<manifold::NeighborhoodMap>()?;
    m.add_class::<manifold::NeighborEmbedding>()?;
    m.add_function(wrap_pyfunction!(manifold::neighborhood_score, m)?)?;
    m.add_class::<modes::Modes>()?;
    m.add_class::<modes::Exemplars>()?;
    m.add_function(wrap_pyfunction!(modes::estimate_bandwidth, m)?)?;
    m.add_function(wrap_pyfunction!(modes::bin_seeds, m)?)?;
    m.add_class::<tree::Branches>()?;
    m.add_class::<forest::Grove>()?;
    m.add_class::<boosting::Boost>()?;
    m.add_class::<histogram::HistBoost>()?;
    m.add_function(wrap_pyfunction!(dbscan, m)?)?;
    m.add_class::<neighbors::NeighborIndex>()?;
    m.add_class::<neighbors::Nca>()?;
    m.add_class::<neighbors::ClassMeans>()?;
    m.add_class::<semi_supervised::Diffusion>()?;
    m.add_function(wrap_pyfunction!(semi_supervised::self_train, m)?)?;
    m.add_class::<gaussian_process::GpKernel>()?;
    m.add_class::<gaussian_process::GpRegression>()?;
    m.add_class::<gaussian_process::GpClassification>()?;
    m.add_class::<rbm::Rbm>()?;
    m.add_class::<mlp::Mlp>()?;
    #[cfg(feature = "full")]
    {
        m.add_class::<svm::FerroSvc>()?;
        m.add_class::<svm::FerroSvr>()?;
        m.add_class::<svm::FerroLinearSvc>()?;
        m.add_class::<svm::FerroLinearSvr>()?;
        m.add_class::<svm::FerroNuSvc>()?;
        m.add_class::<svm::FerroNuSvr>()?;
        m.add_class::<svm::FerroOneClassSvm>()?;
        m.add_class::<mixture::FerroGmm>()?;
        m.add_class::<mixture::FerroBayesianGmm>()?;
        m.add_class::<neural::FerroMlpClassifier>()?;
        m.add_class::<neural::FerroMlpRegressor>()?;
        m.add_class::<neural::FerroRbm>()?;
        m.add_class::<ferro_tree::FerroIsolationForest>()?;
        m.add_class::<ferro_tree::FerroRandomTreesEmbedding>()?;
        m.add_class::<ferro_tree::FerroAdaBoostClassifier>()?;
        m.add_class::<ferro_tree::FerroAdaBoostRegressor>()?;
        m.add_class::<ferro_tree::FerroBaggingClassifier>()?;
        m.add_class::<ferro_tree::FerroBaggingRegressor>()?;
    }
    m.add_class::<Density>()
}
