#![cfg(feature = "reference")]

use numpy::{PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Vector, array,
    csr::Features,
    linear_model::{ElasticNet, Lasso, MultiTaskElasticNet, MultiTaskLasso},
};

fn max_error(actual: &Vector, expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .fold(0., |error: f64, (&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            error.max((a - b).abs())
        })
}

// Reproduce #170. Subtract the origin from the *rounded* observations.
// Reusing the original noise instead would test a different design matrix.
fn compare(name: &str, rows: usize, origin: f64) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let rng = py
            .import("numpy.random")?
            .getattr("RandomState")?
            .call1((0,))?;
        let normal = |n| -> PyResult<Matrix> {
            let draws: PyReadonlyArray2<'_, f64> = rng.call_method1("randn", (n, 3))?.extract()?;
            Ok(draws.as_array().to_owned())
        };
        let x = normal(rows)? + origin;
        let local = &x - origin;
        let noise: PyReadonlyArray1<'_, f64> = rng.call_method1("randn", (rows,))?.extract()?;
        let y = local.dot(&array![1., 2., 3.]) + 0.1 * &noise.as_array() + 7.;
        let query = normal(4_097)? + origin;
        let kw = PyDict::new(py);
        kw.set_item("alpha", 0.01)?;
        kw.set_item("tol", 1e-10)?;
        let estimator = py.import("sklearn.linear_model")?.getattr(name)?;
        let reference = |a: &Matrix| {
            estimator
                .call((), Some(&kw))?
                .call_method1("fit", (a.to_pyarray(py), y.to_pyarray(py)))
        };
        let native = |a: &Matrix| {
            match name {
                "Lasso" => Lasso::new().with_alpha(0.01).with_tol(1e-10).fit(a, &y),
                "ElasticNet" => ElasticNet::new()
                    .with_alpha(0.01)
                    .with_tol(1e-10)
                    .fit(a, &y),
                _ => unreachable!(),
            }
            .unwrap()
        };
        let (fit, base) = (native(&x), native(&local));
        assert!(fit.converged && base.converged);
        let model = reference(&x)?;
        let slopes: Vec<f64> = model.getattr("coef_")?.extract()?;
        let centered: Vec<f64> = reference(&local)?.getattr("coef_")?.extract()?;
        let expected: Vec<f64> = model
            .call_method1("predict", (query.to_pyarray(py),))?
            .extract()?;
        let shift = max_error(&fit.coef, base.coef.as_slice().unwrap());
        let sklearn_shift = max_error(&Vector::from_vec(slopes.clone()), &centered);
        let coef = max_error(&fit.coef, &slopes);
        let prediction = max_error(&fit.predict(&query).unwrap(), &expected);
        let unit = origin.next_up() - origin;
        println!(
            "{name}, origin {origin:e}: slope change {shift:e} vs {sklearn_shift:e} in scikit-learn, coefficient gap {coef:e}, prediction gap {prediction:e}"
        );
        assert!(max_error(&base.coef, &centered) < 1e-11);
        assert!(shift < 1e-12 && coef < 1e-11 + sklearn_shift && prediction < 32. * unit);
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn lasso_at_one_billion() -> PyResult<()> {
    compare("Lasso", 20_000, 1e9)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn lasso_at_one_trillion() -> PyResult<()> {
    compare("Lasso", 2_000, 1e12)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn elastic_net_at_one_billion() -> PyResult<()> {
    compare("ElasticNet", 20_000, 1e9)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn elastic_net_at_one_trillion() -> PyResult<()> {
    compare("ElasticNet", 2_000, 1e12)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn weighted_joint_fit_matches_local_units_with_masked_sensor_gaps() -> PyResult<()> {
    // Local readings are multiples of 1/64, so the large translations
    // preserve every training and query value. The last two columns have
    // real implicit zeros; the first two are missing only at zero weight.
    let design = |n, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((n, 4), |(_, j)| {
            if j >= 2 && rng.random_ratio(3, 4) {
                0.
            } else {
                rng.random_range(-128..128) as f64 / 64.
            }
        })
    };
    let n = 16_385;
    let local = design(n, 201);
    let query = design(2_051, 202);
    let y = local.dot(&array![
        [1., -2., 0.],
        [0., 3., 2.],
        [-1., 0., 4.],
        [1., 2., 0.]
    ]);
    let w = Vector::from_shape_fn(n, |i| (i % 5) as f64);
    let origin = array![1e12, -1e12, 0., 0.];
    let baseline = array![1e12, 0., -1e12];
    let mut x = &local + &origin;
    for i in (0..n).step_by(5) {
        x.row_mut(i).fill(0.);
    }
    let target = &y + &baseline;
    let q = &query + &origin;
    let sparse = Features::from(&x).to_csr().unwrap();
    let qs = Features::from(&q).to_csr().unwrap();
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("alpha", 0.05)?;
        kw.set_item("tol", 1e-11)?;
        let opts = PyDict::new(py);
        opts.set_item("sample_weight", w.to_pyarray(py))?;
        for name in ["MultiTaskLasso", "MultiTaskElasticNet"] {
            let model = py
                .import("sklearn.linear_model")?
                .getattr(name)?
                .call((), Some(&kw))?;
            model.call_method("fit", (local.to_pyarray(py), y.to_pyarray(py)), Some(&opts))?;
            let slopes: PyReadonlyArray2<'_, f64> = model.getattr("coef_")?.extract()?;
            let predicted: PyReadonlyArray2<'_, f64> = model
                .call_method1("predict", (query.to_pyarray(py),))?
                .extract()?;
            for (input, test) in [
                (Features::from(&x), Features::from(&q)),
                (Features::from(&sparse), Features::from(&qs)),
            ] {
                let fit = if name == "MultiTaskLasso" {
                    MultiTaskLasso::new()
                        .with_alpha(0.05)
                        .with_tol(1e-11)
                        .fit_with_sample_weight(input, &target, &w)
                } else {
                    MultiTaskElasticNet::new()
                        .with_alpha(0.05)
                        .with_tol(1e-11)
                        .fit_with_sample_weight(input, &target, &w)
                }
                .unwrap();
                assert!(fit.converged);
                let scores = fit.predict(test).unwrap() - &baseline;
                for (actual, expected, tol) in [
                    (&fit.coef, slopes.as_array(), 1e-9),
                    (&scores, predicted.as_array(), 0.004),
                ] {
                    assert_eq!(actual.dim(), expected.dim());
                    for (a, b) in actual.iter().zip(expected) {
                        assert!((a - b).abs() < tol, "{name}: {a} vs {b}");
                    }
                }
            }
        }
        Ok(())
    })
}
