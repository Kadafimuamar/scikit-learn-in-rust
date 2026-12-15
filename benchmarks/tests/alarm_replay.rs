//! Independently replay the single-reset experiment. Construct a complete
//! uninterrupted sequence first, locate the first pair of high windows
//! offline, then start a new fit on the suffix strictly after the alarm.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_bench::online::alarms::{Regime, simulate};

type Sample = ([f64; 2], f64);

fn rows(seed: u64, case: Regime) -> Vec<Sample> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..2048)
        .map(|i| {
            let x = [rng.random_range(-1.0..1.), rng.random_range(-1.0..1.)];
            let e = rng.random_range(-0.02..0.02);
            let base = 0.25 + 2. * x[0] - 0.5 * x[1] + e;
            let y = match case {
                Regime::Abrupt if i >= 1024 => base - 4. * x[0],
                Regime::Gradual if i >= 1024 => base - (i - 1023).min(256) as f64 * x[0] / 64.,
                Regime::Noise if (1024..1088).contains(&i) => base + 9. * e,
                _ => base,
            };
            (x, y)
        })
        .collect()
}

fn scalar(input: &[Sample]) -> Vec<f64> {
    let (mut a, mut b, mut c) = (0., 0., 0.);
    input
        .iter()
        .map(|&([x, z], y)| {
            let prediction = a * x + b * z + c;
            let step = (y - prediction) / 20.;
            a += x * step;
            b += z * step;
            c += step;
            prediction
        })
        .collect()
}

fn alarm(input: &[Sample], prediction: &[f64]) -> Option<usize> {
    let high: Vec<_> = (512..2048)
        .step_by(16)
        .map(|start| {
            let sse: f64 = (start..start + 16)
                .map(|i| (input[i].1 - prediction[i]).powi(2))
                .sum();
            sse > 16. / 625.
        })
        .collect();
    high.windows(2)
        .position(|v| v == [true, true])
        .map(|i| 512 + (i + 2) * 16)
}

const CASES: [Regime; 4] = [
    Regime::Abrupt,
    Regime::Gradual,
    Regime::Noise,
    Regime::Stable,
];

#[test]
fn offline_alarm_and_both_forecasts_on_all_128_draws() {
    let mut worst = 0_f64;
    for seed in 1000..1032 {
        for case in CASES {
            let samples = rows(seed, case);
            let control = scalar(&samples);
            let signal = alarm(&samples, &control);
            let split = signal.unwrap_or(samples.len());
            let fresh = scalar(&samples[split..]);
            let trial = simulate(seed, case).unwrap();
            assert_eq!(signal, trial.alarm, "{seed}, {case:?}");
            assert_eq!(trial.rows.len(), 2048);
            let reset = control[..split].iter().chain(&fresh);
            for (i, (&r, row)) in reset.zip(&trial.rows).enumerate() {
                for (expected, actual) in [control[i], r, samples[i].1].into_iter().zip(row) {
                    let gap = (expected - actual).abs();
                    assert!(gap < 1e-12, "{seed}, {case:?}, row {}: {gap:e}", i + 1);
                    worst = worst.max(gap);
                }
            }
        }
    }
    println!("128 alarm decisions · 524,288 forecasts · worst gap including targets {worst:e}");
}

#[cfg(feature = "reference")]
#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sgd_before_and_after_reset_at_each_window_boundary() -> pyo3::PyResult<()> {
    use numpy::IntoPyArray;
    use pyo3::{prelude::*, types::PyDict};
    use sklearn_rust::{Matrix, Vector, array};

    // Check independent scikit-learn fits, including the first forecast
    // after every monitoring boundary and every restarted learning clock.
    fn check(py: Python<'_>, samples: &[Sample], predictions: &[f64]) -> PyResult<()> {
        let options = PyDict::new(py);
        options.set_item("penalty", py.None())?;
        options.set_item("learning_rate", "constant")?;
        options.set_item("eta0", 0.05)?;
        options.set_item("shuffle", false)?;
        options.set_item("random_state", 0)?;
        let model =
            py.import("sklearn.linear_model")?
                .call_method("SGDRegressor", (), Some(&options))?;
        assert_eq!(predictions[0], 0.);
        for (j, group) in samples.as_chunks::<16>().0.iter().enumerate() {
            let x = Matrix::from_shape_fn((16, 2), |(i, k)| group[i].0[k]);
            let y = Vector::from_iter(group.iter().map(|v| v.1));
            model.call_method1("partial_fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
            let n = (j + 1) * 16;
            assert_eq!(model.getattr("t_")?.extract::<f64>()?, (n + 1) as f64);
            if let Some(&([a, b], _)) = samples.get(n) {
                let query = array![[a, b]].into_pyarray(py);
                let p: f64 = model
                    .call_method1("predict", (query,))?
                    .get_item(0)?
                    .extract()?;
                assert!((predictions[n] - p).abs() < 1e-12, "prefix of {n}");
            }
        }
        Ok(())
    }

    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            py.import("sklearn")?
                .getattr("__version__")?
                .extract::<String>()?,
            "1.10.0"
        );
        for seed in [1000, 1031] {
            for case in CASES {
                let samples = rows(seed, case);
                let trial = simulate(seed, case).unwrap();
                let continuous: Vec<_> = trial.rows.iter().map(|r| r[0]).collect();
                let reset: Vec<_> = trial.rows.iter().map(|r| r[1]).collect();
                check(py, &samples, &continuous)?;
                let signal = alarm(&samples, &scalar(&samples));
                assert_eq!(signal, trial.alarm);
                let start = signal.unwrap_or(2048);
                assert_eq!(continuous[..start], reset[..start]);
                if start < samples.len() {
                    check(py, &samples[start..], &reset[start..])?;
                }
            }
        }
        Ok(())
    })
}
