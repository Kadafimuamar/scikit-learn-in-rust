#![cfg(feature = "reference")]
//! Held-out checks against scikit-learn via the benchmark interpreter.

use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    ndarray::{ArrayView, Dimension},
};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Vector, array,
    gaussian_process::{GaussianProcessClassifier, GaussianProcessRegressor, Kernel},
};

fn close<D: Dimension>(actual: ArrayView<'_, f64, D>, expected: ArrayView<'_, f64, D>, tol: f64) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < tol, "entry {i}: {a} vs {b} (tol {tol})");
    }
}

fn features() -> (Matrix, Matrix) {
    let train = array![
        [-1.9, 0.3],
        [-1.2, -0.4],
        [-0.9, 0.2],
        [0.1, 1.3],
        [0.3, 1.7],
        [0.7, 1.0],
        [1.4, -0.6],
        [1.8, -0.2],
        [2.2, -0.7],
    ];
    let query = array![
        [-1.6, -0.1],
        [-0.4, 0.6],
        [0.4, 1.2],
        [1.7, -0.5],
        [3.4, 0.8]
    ];
    (train, query)
}

fn kernel() -> Kernel {
    Kernel::constant(2.3) * Kernel::rbf_ard(&[0.85, 1.4]) + Kernel::white(0.07)
}

fn fixed_options(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let kernels = py.import("sklearn.gaussian_process.kernels")?;
    let amplitude = kernels.getattr("ConstantKernel")?.call1((2.3,))?;
    let rbf = kernels.getattr("RBF")?.call1((vec![0.85, 1.4],))?;
    let white = kernels.getattr("WhiteKernel")?.call1((0.07,))?;
    let signal = kernels.getattr("Product")?.call1((amplitude, rbf))?;
    let options = PyDict::new(py);
    options.set_item("kernel", kernels.getattr("Sum")?.call1((signal, white))?)?;
    options.set_item("optimizer", py.None())?;
    Ok(options)
}

fn check_classifier(y: Labels) -> PyResult<()> {
    let (x, query) = features();
    let fit = GaussianProcessClassifier::new(kernel())
        .fit(&x, &y)
        .unwrap();
    assert!(fit.diagnostics.iter().all(|d| d.converged));
    let decisions = fit.decision_function(&query).unwrap();
    let (_, variances) = fit.latent_mean_and_variance(&query).unwrap();
    let probabilities = fit.predict_proba(&query).unwrap();
    let predictions = fit.predict(&query).unwrap();

    Python::initialize();
    Python::attach(|py| {
        let model = py
            .import("sklearn.gaussian_process")?
            .getattr("GaussianProcessClassifier")?
            .call((), Some(&fixed_options(py)?))?;
        model.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let q = query.into_pyarray(py);
        let labels: Vec<usize> = model
            .getattr("classes_")?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(fit.classes(), labels);
        let expected: Vec<usize> = model
            .call_method1("predict", (&q,))?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(predictions.to_vec(), expected);
        let p: PyReadonlyArray2<'_, f64> = model.call_method1("predict_proba", (&q,))?.extract()?;
        // Allow for rounding of the five logistic approximation coefficients.
        close(probabilities.view(), p.as_array(), 1e-8);
        let evidence: f64 = model.getattr("log_marginal_likelihood_value_")?.extract()?;
        assert!((fit.log_marginal_likelihood - evidence).abs() < 1e-10);

        // scikit-learn exposes latent decisions on binary estimators only.
        let tasks = if labels.len() == 2 {
            vec![model]
        } else {
            model
                .getattr("base_estimator_")?
                .getattr("estimators_")?
                .extract()?
        };
        assert_eq!(decisions.ncols(), tasks.len());
        for (j, task) in tasks.iter().enumerate() {
            let (mean, var): (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>) = task
                .call_method1("latent_mean_and_variance", (&q,))?
                .extract()?;
            close(decisions.column(j), mean.as_array(), 1e-10);
            close(variances.column(j), var.as_array(), 1e-10);
        }
        Ok(())
    })
}

#[test]
#[ignore]
fn binary_laplace() -> PyResult<()> {
    check_classifier(array![12, 12, 12, 3, 3, 3, 12, 12, 3])
}

#[test]
#[ignore]
fn multiclass_one_vs_rest() -> PyResult<()> {
    check_classifier(array![12, 12, 12, 3, 3, 3, 7, 7, 7])
}

#[test]
#[ignore]
fn balanced_repeats_check_the_laplace_factor() -> PyResult<()> {
    // At the mode, every observation has curvature 1/4. The system is
    // I + 1/4 J, so the variance is 4/(4+n) at the training site.
    Python::initialize();
    Python::attach(|py| {
        let gp = py.import("sklearn.gaussian_process")?;
        let np = py.import("numpy")?;
        let la = py.import("scipy.linalg")?;
        let options = PyDict::new(py);
        options.set_item("lower", true)?;
        for n in [24, 72, 256] {
            let x = Matrix::zeros((n, 1));
            let y = Labels::from_shape_fn(n, |i| i % 2);
            let q = array![[0.], [1.]];
            let fit = GaussianProcessClassifier::default().fit(&x, &y).unwrap();
            let (mean, var) = fit.latent_mean_and_variance(&q).unwrap();
            let exact = 4. / (4. + n as f64);
            assert!(mean.iter().all(|m| m.abs() < 1e-12));
            assert!((var[[0, 0]] - exact).abs() < 1e-12);
            assert!((var[[1, 0]] - (1. - (1. - exact) * (-1_f64).exp())).abs() < 1e-12);

            let model = gp.getattr("GaussianProcessClassifier")?.call0()?;
            model.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
            let (m, raw): (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>) = model
                .call_method1("latent_mean_and_variance", (q.into_pyarray(py),))?
                .extract()?;
            close(mean.column(0), m.as_array(), 1e-12);
            let factor = model.getattr("base_estimator_")?.getattr("L_")?;
            let upper = np.call_method1("triu", (&factor, 1))?;
            let count: usize = np.call_method1("count_nonzero", (upper,))?.extract()?;
            if count == 0 {
                close(var.column(0), raw.as_array(), 1e-12);
            } else {
                // Some SciPy builds leave workspace above the diagonal (#192).
                // Validate the lower triangle and solve against it independently,
                // without replacing the reference model's stored factor.
                let lower: PyReadonlyArray2<'_, f64> =
                    np.call_method1("tril", (&factor,))?.extract()?;
                let l = lower.as_array();
                close(l.dot(&l.t()).view(), (Matrix::eye(n) + 0.25).view(), 1e-12);
                let rhs = Vector::from_elem(n, 0.5).into_pyarray(py);
                let v: PyReadonlyArray1<'_, f64> = la
                    .call_method("solve_triangular", (&factor, rhs), Some(&options))?
                    .extract()?;
                let v = v.as_array();
                let reduction = v.dot(&v);
                for (row, k2) in [1., (-1_f64).exp()].into_iter().enumerate() {
                    assert!((var[[row, 0]] - (1. - k2 * reduction)).abs() < 1e-12);
                }
            }
            eprintln!(
                "n={n} nonzero_upper={count} raw={:.9} Rust={:.9} exact={exact:.9}",
                raw.as_array()[0],
                var[[0, 0]]
            );
        }
        Ok(())
    })
}

#[test]
#[ignore]
fn normalized_regression_with_ard_and_white_noise() -> PyResult<()> {
    let (x, query) = features();
    let y = array![4.1, 4.7, 4.3, 5.8, 6.2, 5.1, 3.8, 3.4, 4.2];
    let mut model = GaussianProcessRegressor::new(kernel());
    model.normalize_y = true;
    model.optimize = false;
    model.alpha = 0.025;
    let fit = model.fit(&x, &y).unwrap();
    let mean = fit.predict(&query).unwrap();
    let (_, covariance) = fit.predict_cov(&query).unwrap();

    Python::initialize();
    Python::attach(|py| {
        let options = fixed_options(py)?;
        options.set_item("alpha", 0.025)?;
        options.set_item("normalize_y", true)?;
        let reference = py
            .import("sklearn.gaussian_process")?
            .getattr("GaussianProcessRegressor")?
            .call((), Some(&options))?;
        reference.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("return_cov", true)?;
        let (m, cov): (PyReadonlyArray1<'_, f64>, PyReadonlyArray2<'_, f64>) = reference
            .call_method("predict", (query.into_pyarray(py),), Some(&kwargs))?
            .extract()?;
        close(mean.view(), m.as_array(), 1e-12);
        close(covariance.view(), cov.as_array(), 1e-12);
        Ok(())
    })
}

#[test]
#[ignore]
fn shared_factor_multi_target_posterior() -> PyResult<()> {
    let draw = |n, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((n, 2), |_| rng.random_range(-3.0_f64..3.0))
    };
    let x = draw(512, 171);
    let query = draw(257, 172);
    let y = Matrix::from_shape_fn((x.nrows(), 3), |(i, j)| match j {
        0 => 4. + x[[i, 0]].sin(),
        1 => 2. * x[[i, 0]] * x[[i, 1]],
        _ => -3.,
    });
    let noise = Vector::from_shape_fn(x.nrows(), |i| 0.01 + 0.02 * x[[i, 1]].abs());
    let mut cfg = GaussianProcessRegressor::new(kernel());
    cfg.optimize = false;
    cfg.normalize_y = true;
    let fit = cfg.fit_targets(&x, &y, Some(&noise)).unwrap();
    let (mean, std) = fit.predict_std_targets(&query).unwrap();
    let (lml, gradient) = fit.log_marginal_likelihood_at(&fit.kernel.theta()).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let options = fixed_options(py)?;
        options.set_item("alpha", noise.into_pyarray(py))?;
        options.set_item("normalize_y", true)?;
        let reference = py
            .import("sklearn.gaussian_process")?
            .getattr("GaussianProcessRegressor")?
            .call((), Some(&options))?;
        reference.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let dual: PyReadonlyArray2<'_, f64> = reference.getattr("alpha_")?.extract()?;
        close(fit.alpha.view(), dual.as_array(), 1e-10);
        let theta = reference.getattr("kernel_")?.getattr("theta")?;
        let (value, grad): (f64, PyReadonlyArray1<'_, f64>) = reference
            .call_method1("log_marginal_likelihood", (theta, true))?
            .extract()?;
        assert!((fit.log_marginal_likelihood - value).abs() < 1e-9);
        assert!((lml - value).abs() < 1e-9);
        close(Vector::from(gradient).view(), grad.as_array(), 1e-8);
        let (joint_mean, joint_cov) = fit.predict_cov_targets(&query).unwrap();
        let query = query.into_pyarray(py);
        let (m, cov): (PyReadonlyArray2<'_, f64>, PyReadonlyArray3<'_, f64>) = reference
            .call_method1("predict", (&query, false, true))?
            .extract()?;
        close(joint_mean.view(), m.as_array(), 1e-10);
        close(joint_cov.view(), cov.as_array(), 1e-10);
        let kwargs = PyDict::new(py);
        kwargs.set_item("return_std", true)?;
        let (m, s): (PyReadonlyArray2<'_, f64>, PyReadonlyArray2<'_, f64>) = reference
            .call_method("predict", (query,), Some(&kwargs))?
            .extract()?;
        close(mean.view(), m.as_array(), 1e-10);
        close(std.view(), s.as_array(), 1e-10);
        Ok(())
    })
}

#[test]
#[ignore]
fn optimized_rbf_regression() -> PyResult<()> {
    let x = array![[-2.], [-1.4], [-0.6], [0.], [0.5], [1.1], [1.7], [2.3]];
    let y = array![-0.3, -0.95, -0.72, 0.09, 0.8, 0.94, 0.46, -0.28];
    let query = array![[-1.7], [-0.2], [0.7], [1.95], [2.8]];
    let mut model = GaussianProcessRegressor::new(Kernel::rbf(1.).with_bounds(0.2, 3.));
    model.alpha = 0.03;
    let fit = model.fit(&x, &y).unwrap();
    let (mean, std) = fit.predict_std(&query).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let gp = py.import("sklearn.gaussian_process")?;
        let rbf = gp
            .getattr("kernels")?
            .getattr("RBF")?
            .call1((1., (0.2, 3.)))?;
        let options = PyDict::new(py);
        options.set_item("kernel", rbf)?;
        options.set_item("alpha", 0.03)?;
        let reference = gp
            .getattr("GaussianProcessRegressor")?
            .call((), Some(&options))?;
        reference.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("return_std", true)?;
        let (m, s): (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>) = reference
            .call_method("predict", (query.into_pyarray(py),), Some(&kwargs))?
            .extract()?;
        // Independent L-BFGS implementations and stopping tolerances.
        close(mean.view(), m.as_array(), 1e-5);
        close(std.view(), s.as_array(), 1e-5);
        Ok(())
    })
}

#[test]
#[ignore]
fn implicit_kernel_matches_explicit_optimizer_choice() -> PyResult<()> {
    // In scikit-learn 1.10 the regression default is C() * RBF(), with
    // both parameters free. Classification still uses a fixed unit RBF.
    let (x, q) = features();
    let y = array![4.1, 4.7, 4.3, 5.8, 6.2, 5.1, 3.8, 3.4, 4.2];
    Python::initialize();
    Python::attach(|py| {
        let cls = py
            .import("sklearn.gaussian_process")?
            .getattr("GaussianProcessRegressor")?;
        for optimize in [true, false] {
            let model = GaussianProcessRegressor {
                alpha: 0.025,
                optimize,
                ..Default::default()
            };
            let fit = model.fit(&x, &y).unwrap();
            let options = PyDict::new(py);
            options.set_item("alpha", model.alpha)?;
            if !optimize {
                options.set_item("optimizer", py.None())?;
            }
            let reference = cls.call((), Some(&options))?;
            reference.call_method1(
                "fit",
                (x.clone().into_pyarray(py), y.clone().into_pyarray(py)),
            )?;
            let expected: PyReadonlyArray1<'_, f64> =
                reference.getattr("kernel_")?.getattr("theta")?.extract()?;
            let theta = Vector::from(fit.kernel.theta());
            assert_eq!(
                theta.len(),
                2,
                "optimized={optimize}, reference theta {:?}",
                expected.as_array()
            );
            let tol = if optimize { 1e-5 } else { 1e-11 };
            close(theta.view(), expected.as_array(), tol);
            let (mean, std) = fit.predict_std(&q).unwrap();
            let (m, s): (PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>) = reference
                .call_method1("predict", (q.clone().into_pyarray(py), true))?
                .extract()?;
            close(mean.view(), m.as_array(), tol);
            close(std.view(), s.as_array(), tol);
        }
        Ok(())
    })
}
