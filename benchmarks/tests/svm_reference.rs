#![cfg(feature = "reference")]

//! Small independent fits against the benchmark environment's scikit-learn.
//! Run with `--features reference --test svm_reference -- --ignored --test-threads=1`.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Labels, Matrix, Vector, array,
    svm::{
        ClassWeight, Kernel, KernelOptions, LinearOptions, LinearSVC, LinearSVR, NuSVC, NuSVR,
        OneClassSVM, SVC, SVR,
    },
};

const TOL: f64 = 1e-8;
const MAX_ITER: usize = 50_000;
const C: f64 = 1.3;
const GAMMA: f64 = 0.65;
const NU: f64 = 0.37;
const EPSILON: f64 = 0.15;
// LIBSVM stores cached kernel entries at single precision. Compare the
// resulting functions, not the particular choice of support vectors.
const KERNEL_ATOL: f64 = 3e-6;
const LINEAR_ATOL: f64 = 3e-7;

fn linear_options() -> LinearOptions {
    LinearOptions {
        c: C,
        intercept_scaling: 1.5,
        tol: TOL,
        max_iter: MAX_ITER,
        ..Default::default()
    }
}

fn kernel_options() -> KernelOptions {
    KernelOptions {
        kernel: Some(Kernel::Rbf(GAMMA)),
        tol: TOL,
        max_iter: MAX_ITER,
        ..Default::default()
    }
}

fn reference<'py>(
    py: Python<'py>,
    name: &str,
    x: &Matrix,
    y: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
    assert_eq!(version, "1.10.0");
    let kwargs = PyDict::new(py);
    kwargs.set_item("tol", TOL)?;
    kwargs.set_item("max_iter", MAX_ITER)?;
    let linear = name.starts_with("Linear");
    if linear {
        kwargs.set_item("dual", true)?;
        kwargs.set_item("random_state", 0)?;
        kwargs.set_item("fit_intercept", true)?;
        kwargs.set_item("intercept_scaling", 1.5)?;
        kwargs.set_item(
            "loss",
            if name == "LinearSVC" {
                "squared_hinge"
            } else {
                "epsilon_insensitive"
            },
        )?;
    } else {
        kwargs.set_item("kernel", "rbf")?;
        kwargs.set_item("gamma", GAMMA)?;
        kwargs.set_item("shrinking", false)?;
    }
    if matches!(name, "LinearSVC" | "SVC") {
        kwargs.set_item("class_weight", "balanced")?;
    }
    if matches!(name, "LinearSVR" | "SVR") {
        kwargs.set_item("epsilon", EPSILON)?;
    }
    if matches!(name, "NuSVC" | "NuSVR" | "OneClassSVM") {
        kwargs.set_item("nu", NU)?;
    }
    if !matches!(name, "NuSVC" | "OneClassSVM") {
        kwargs.set_item("C", C)?;
    }
    let model = py
        .import("sklearn.svm")?
        .getattr(name)?
        .call((), Some(&kwargs))?;
    let x = x.to_pyarray(py);
    if let Some(y) = y {
        model.call_method1("fit", (x, y))?;
    } else {
        model.call_method1("fit", (x,))?;
    }
    if linear {
        assert!(
            model.getattr("n_iter_")?.extract::<usize>()? < MAX_ITER,
            "{name}"
        );
    } else {
        assert_eq!(model.getattr("fit_status_")?.extract::<i32>()?, 0, "{name}");
    }
    Ok(model)
}

fn compare(
    model: &Bound<'_, PyAny>,
    method: &str,
    query: &Matrix,
    actual: &[f64],
    atol: f64,
) -> PyResult<()> {
    let name = model.get_type().name()?;
    let expected: Vec<f64> = model
        .call_method1(method, (query.to_pyarray(model.py()),))?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(actual.len(), expected.len(), "{name}.{method}");
    for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= atol,
            "{name}.{method}[{i}]: native {a}, reference {b}, atol {atol}"
        );
    }
    Ok(())
}

fn classification(y: &Labels) -> PyResult<()> {
    let x = array![
        [-1.9, -0.7],
        [-1.3, 0.4],
        [-0.8, -1.1],
        [-0.2, 0.2],
        [0.1, -0.8],
        [0.3, 1.2],
        [0.7, -0.3],
        [1.6, 0.2],
        [1.1, 1.4],
        [1.9, -0.6],
    ];
    let query = array![
        [-1.1, -0.4],
        [-0.6, 0.9],
        [0.2, -0.1],
        [0.9, 0.6],
        [1.8, -0.2]
    ];
    let linear = LinearSVC {
        class_weight: ClassWeight::Balanced,
        options: linear_options(),
        ..Default::default()
    }
    .fit(&x, y)
    .unwrap();
    let svc = SVC {
        c: C,
        class_weight: ClassWeight::Balanced,
        options: kernel_options(),
    }
    .fit(&x, y)
    .unwrap();
    let nu = NuSVC {
        nu: NU,
        options: kernel_options(),
        ..Default::default()
    }
    .fit(&x, y)
    .unwrap();
    assert!(linear.status.iter().all(|s| s.converged));
    assert!(
        svc.models
            .iter()
            .chain(&nu.models)
            .all(|m| m.status.converged)
    );
    Python::initialize();
    Python::attach(|py| {
        for (name, scores, labels, atol) in [
            (
                "LinearSVC",
                linear.decision_function(&query),
                linear.predict(&query),
                LINEAR_ATOL,
            ),
            (
                "SVC",
                svc.decision_function(&query),
                svc.predict(&query),
                KERNEL_ATOL,
            ),
            (
                "NuSVC",
                nu.decision_function(&query),
                nu.predict(&query),
                KERNEL_ATOL,
            ),
        ] {
            let model = reference(py, name, &x, Some(y.to_pyarray(py).into_any()))?;
            compare(
                &model,
                "decision_function",
                &query,
                scores.unwrap().as_slice().unwrap(),
                atol,
            )?;
            let expected: Vec<usize> = model
                .call_method1("predict", (query.to_pyarray(py),))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(labels.unwrap().to_vec(), expected, "{name}.predict");
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn binary_margins_and_predictions() -> PyResult<()> {
    classification(&array![3, 3, 3, 3, 3, 3, 3, 8, 8, 8])
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn multiclass_scores_and_predictions() -> PyResult<()> {
    classification(&array![3, 3, 3, 3, 8, 12, 8, 8, 12, 8])
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn regression_predictions() -> PyResult<()> {
    let x = array![
        [-1.8, 0.3],
        [-1.2, -0.7],
        [-0.5, 1.1],
        [-0.1, 0.4],
        [0.4, -1.3],
        [0.8, 0.6],
        [1.1, -0.2],
        [1.9, 1.1],
    ];
    let y: Vector = array![-0.8, 0.3, -1.2, 0.4, 2.3, 1.1, 2.6, 1.8];
    let query = array![
        [-2.2, -0.1],
        [-0.9, 0.2],
        [0., 0.7],
        [1.2, -0.6],
        [2.3, 0.5]
    ];
    let linear = LinearSVR {
        epsilon: EPSILON,
        options: linear_options(),
        squared: false,
    }
    .fit(&x, &y)
    .unwrap();
    let svr = SVR {
        c: C,
        epsilon: EPSILON,
        options: kernel_options(),
    }
    .fit(&x, &y)
    .unwrap();
    let nu = NuSVR {
        c: C,
        nu: NU,
        options: kernel_options(),
    }
    .fit(&x, &y)
    .unwrap();
    assert!(linear.status.converged && svr.model.status.converged && nu.model.status.converged);
    Python::initialize();
    Python::attach(|py| {
        for (name, output, atol) in [
            ("LinearSVR", linear.predict(&query), LINEAR_ATOL),
            ("SVR", svr.predict(&query), KERNEL_ATOL),
            ("NuSVR", nu.predict(&query), KERNEL_ATOL),
        ] {
            let model = reference(py, name, &x, Some(y.to_pyarray(py).into_any()))?;
            compare(
                &model,
                "predict",
                &query,
                output.unwrap().as_slice().unwrap(),
                atol,
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn novelty_scores_offset_and_predictions() -> PyResult<()> {
    let x = array![
        [-0.7, 0.2],
        [-0.1, 0.6],
        [0.4, 0.2],
        [0.2, -0.3],
        [-0.3, -0.5],
        [0., 0.]
    ];
    let query = array![[0.1, 0.1], [-0.3, 0.2], [1.2, 0.3], [-1.1, -0.9]];
    let fit = OneClassSVM {
        nu: NU,
        options: kernel_options(),
    }
    .fit(&x)
    .unwrap();
    assert!(fit.model.status.converged);
    Python::initialize();
    Python::attach(|py| {
        let model = reference(py, "OneClassSVM", &x, None)?;
        for (method, output) in [
            ("score_samples", fit.score_samples(&query)),
            ("decision_function", fit.decision_function(&query)),
        ] {
            compare(
                &model,
                method,
                &query,
                output.unwrap().as_slice().unwrap(),
                KERNEL_ATOL,
            )?;
        }
        let offset: f64 = model.getattr("offset_")?.get_item(0)?.extract()?;
        assert!((fit.offset() - offset).abs() <= KERNEL_ATOL);
        let expected: Vec<i32> = model
            .call_method1("predict", (query.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(fit.predict(&query).unwrap().to_vec(), expected);
        Ok(())
    })
}

/// Exercise the six inputs where the original binding could repeat a
/// nonpositive-curvature update indefinitely. None requires a download.
#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn sigmoid_one_class_six_datasets() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let data = py.import("sklearn.datasets")?;
        let classifier = py.import("sklearn.svm")?.getattr("OneClassSVM")?;
        let options = PyDict::new(py);
        options.set_item("kernel", "sigmoid")?;
        let mut rows = 0;
        for name in ["iris", "wine", "breast_cancer", "blobs", "moons", "circles"] {
            let samples = match name {
                "iris" | "wine" | "breast_cancer" => {
                    data.call_method0(format!("load_{name}"))?.getattr("data")?
                }
                _ => {
                    let params = PyDict::new(py);
                    params.set_item("random_state", 0)?;
                    match name {
                        "blobs" => params.set_item("centers", 2)?,
                        "moons" => params.set_item("noise", 0.2)?,
                        _ => {
                            params.set_item("noise", 0.1)?;
                            params.set_item("factor", 0.5)?;
                        }
                    }
                    data.call_method(format!("make_{name}"), (100,), Some(&params))?
                        .get_item(0)?
                }
            };
            let x = samples
                .extract::<PyReadonlyArray2<f64>>()?
                .as_array()
                .to_owned();
            rows += x.nrows();
            let reference = classifier
                .call((), Some(&options))?
                .call_method1("fit", (samples,))?;
            let gamma = KernelOptions::scaled_gamma(&x).unwrap();
            assert_eq!(
                gamma,
                reference.getattr("_gamma")?.extract::<f64>()?,
                "{name}"
            );
            let fit = OneClassSVM::default()
                .with_kernel(Kernel::Sigmoid { gamma, coef0: 0. })
                .fit(&x)
                .unwrap();
            assert!(fit.model.status.converged, "{name}");
            assert_eq!(reference.getattr("fit_status_")?.extract::<usize>()?, 0);
            assert_eq!(
                fit.model.status.n_iter,
                reference.getattr("n_iter_")?.extract::<usize>()?,
                "{name}"
            );
            let support: Vec<usize> = reference
                .getattr("support_")?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(fit.model.support, support, "{name}");
            let expected = reference
                .getattr("dual_coef_")?
                .extract::<PyReadonlyArray2<f64>>()?;
            for (&a, &b) in fit.model.dual_coef.iter().zip(expected.as_array()) {
                assert!((a - b).abs() < 1e-10, "{name}: {a} vs {b}");
            }
            let offset: f64 = reference.getattr("offset_")?.get_item(0)?.extract()?;
            assert!((fit.offset() - offset).abs() < 1e-10, "{name}");
            // Mix disjoint pairs of readings for eleven new queries. The
            // fit and scale above use only the original training rows.
            let query = Matrix::from_shape_fn((11, x.ncols()), |(i, j)| {
                0.25 * x[[i, j]] + 0.75 * x[[x.nrows() - 1 - i, j]]
            });
            for q in [&x, &query] {
                compare(
                    &reference,
                    "decision_function",
                    q,
                    fit.decision_function(q).unwrap().as_slice().unwrap(),
                    1e-10,
                )?;
                compare(
                    &reference,
                    "score_samples",
                    q,
                    fit.score_samples(q).unwrap().as_slice().unwrap(),
                    1e-10,
                )?;
                let labels: Vec<i32> = reference
                    .call_method1("predict", (q.to_pyarray(py),))?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(fit.predict(q).unwrap().to_vec(), labels, "{name}");
            }
        }
        assert_eq!(rows, 1197);
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark scikit-learn environment"]
fn sigmoid_one_class_independent_holdout() -> PyResult<()> {
    let x = sklearn_bench::sigmoid_samples(1024, 8, 42);
    let q = sklearn_bench::sigmoid_samples(512, 8, 43);
    let gamma = 1. / x.ncols() as f64;
    let fit = OneClassSVM::default()
        .with_kernel(Kernel::Sigmoid { gamma, coef0: 0. })
        .fit(&x)
        .unwrap();
    assert!(fit.model.status.converged);
    Python::initialize();
    Python::attach(|py| {
        let options = PyDict::new(py);
        options.set_item("kernel", "sigmoid")?;
        options.set_item("gamma", gamma)?;
        let reference = py
            .import("sklearn.svm")?
            .getattr("OneClassSVM")?
            .call((), Some(&options))?
            .call_method1("fit", (x.to_pyarray(py),))?;
        assert_eq!(
            fit.model.status.n_iter,
            reference.getattr("n_iter_")?.extract::<usize>()?
        );
        compare(
            &reference,
            "decision_function",
            &q,
            fit.decision_function(&q).unwrap().as_slice().unwrap(),
            1e-10,
        )?;
        let labels: Vec<i32> = reference
            .call_method1("predict", (q.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(fit.predict(&q).unwrap().to_vec(), labels);
        Ok(())
    })
}
