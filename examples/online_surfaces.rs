//! Streaming forecasts, source separation and factor likelihoods for the playbook.
use serde_json::json;
use sklearn_rust::{
    Axis, Labels, Matrix, Result, array,
    decomposition::{FactorAnalysis, FastICA},
    linear_model::{
        SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdLoss, SgdOptions, SgdRate, SgdRegressorFit,
    },
    naive_bayes::BernoulliNB,
    neural_network::{MLPRegressor, MlpOptions},
};
use std::f64::consts::TAU;

const CHECKS: [[f64; 2]; 5] = [
    [0.07, 0.83],
    [0.24, 0.55],
    [0.51, 0.41],
    [0.73, 0.33],
    [0.91, 0.14],
];

fn grid(n: usize) -> Vec<[f64; 2]> {
    (0..n * n)
        .map(|i| [(i % n) as f64 / n as f64, (i / n) as f64 / n as f64])
        .collect()
}

fn design<const N: usize>(points: &[[f64; 2]], map: impl Fn(f64, f64) -> [f64; N]) -> Matrix {
    Matrix::from_shape_fn((points.len(), N), |(i, j)| {
        map(points[i][0], points[i][1])[j]
    })
}

fn wind() -> Result<()> {
    let waves = |x: f64, z: f64| [(TAU * x).sin(), (TAU * z).cos(), (TAU * (x + z)).sin()];
    let x = design(&grid(20), waves);
    let checks = design(&CHECKS, waves);
    let cfg = SGDRegressor {
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.04),
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut model: Option<SgdRegressorFit> = None;
    println!("export const windFits=[");
    for batch in 0..16 {
        let ids: Vec<_> = (25 * batch..25 * (batch + 1))
            .map(|i| (i * 173 + 17) % 400)
            .collect();
        let target = x.dot(&if batch < 8 {
            array![0.58, -0.31, 0.17]
        } else {
            array![-0.56, 0.29, 0.22]
        });
        let rows = x.select(Axis(0), &ids);
        let y = target.select(Axis(0), &ids);
        let fit = match model.take() {
            None => cfg.partial_fit(&rows, &y, None)?,
            Some(mut fit) => {
                fit.partial_fit(&rows, &y, None)?;
                fit
            }
        };
        let rmse = (fit.predict(&x)? - &target)
            .mapv(|v| v * v)
            .mean()
            .unwrap()
            .sqrt();
        println!(
            "{},",
            json!([
                fit.intercept,
                fit.coef.to_vec(),
                rmse,
                fit.predict(&checks)?.to_vec()
            ])
        );
        model = Some(fit);
    }
    println!("];");
    Ok(())
}

fn front() -> Result<()> {
    let basis = |x: f64, z: f64| [2. * x - 1., (TAU * z).cos(), (2. * TAU * z).sin()];
    let x = design(&grid(11), basis);
    let y: Labels = x.dot(&array![1., 0.53, 0.17]).mapv(|v| usize::from(v > 0.));
    let checks = design(&CHECKS, basis);
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.14),
            average: Some(1),
            seed: 17,
            ..Default::default()
        },
        ..Default::default()
    };
    println!("export const frontFits=[");
    let mut fit = cfg.partial_fit(&x, &y, &[0, 1], None)?;
    for epoch in 1..=24 {
        if epoch > 1 {
            fit.partial_fit(&x, &y, None)?;
        }
        let accuracy = fit
            .predict(&x)?
            .iter()
            .zip(&y)
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "{},",
            json!([
                fit.intercepts()[0],
                fit.weights().row(0).to_vec(),
                accuracy,
                fit.predict_proba(&checks)?.column(1).to_vec()
            ])
        );
    }
    println!("];");
    Ok(())
}

fn novelty() -> Result<()> {
    let peaks = [[0.26, 0.66], [0.72, 0.34]];
    let sites: Vec<_> = (0..80)
        .map(|i| {
            let [x, z] = peaks[i % 2];
            let a = i as f64 * 2.4;
            let r = 0.025 + 0.17 * (i as f64 / 79.).powf(1.4);
            [x + r * a.cos(), z + r * a.sin()]
        })
        .collect();
    let map =
        |x: f64, z: f64| peaks.map(|[a, b]| (-18. * ((x - a).powi(2) + (z - b).powi(2))).exp());
    let x = design(&sites, map);
    let checks = design(&CHECKS, map);
    println!("export const normalSites={};", json!(sites));
    println!("export const supportFits=[");
    for i in 1..=12 {
        let cfg = SGDOneClassSVM {
            nu: i as f64 / 20.,
            options: SgdOptions {
                max_iter: 80,
                tol: None,
                seed: 37,
                average: Some(3201),
                learning_rate: SgdRate::InvScaling {
                    eta0: 0.18,
                    power: 0.45,
                },
                ..Default::default()
            },
        };
        let fit = cfg.fit(&x)?;
        let outside = fit.predict(&x)?.iter().filter(|&&v| v < 0).count();
        println!(
            "{},",
            json!([
                fit.offset(),
                fit.coef().to_vec(),
                outside,
                fit.decision_function(&checks)?.to_vec()
            ])
        );
    }
    println!("];");
    Ok(())
}

fn audio() -> Result<()> {
    let signals = |x: f64, z: f64| {
        [
            (TAU * x).sin() + 0.28 * (2. * TAU * x).sin(),
            (2. * (TAU * z).cos()).tanh(),
        ]
    };
    let mixing = array![[1., 0.35], [0.88, 1.2]];
    let s = design(&grid(32), signals);
    let x = s.dot(&mixing);
    let checks = design(&CHECKS, signals).dot(&mixing);
    let fit = FastICA {
        tol: 1e-10,
        ..FastICA::new(2)
    }
    .fit(&x)?;
    let z = fit.transform(&x)?;
    // Resolve sign, order and scale against the first simulated track.
    let correlations = z.t().dot(&s.column(0)) / x.nrows() as f64;
    let j = usize::from(correlations[1].abs() > correlations[0].abs());
    let isolated = fit.transform(&checks)?.column(j).to_owned() * correlations[j];
    println!("export const audioFits=[");
    for step in 0..=20 {
        let t = step as f64 / 20.;
        let mut weights = &fit.components().row(j) * (correlations[j] * t);
        let intercept = -weights.dot(fit.mean());
        weights[0] += 1. - t;
        let refs = &checks.column(0) * (1. - t) + &isolated * t;
        println!(
            "{},",
            json!([
                intercept,
                weights.to_vec(),
                mixing.row(1).dot(&weights),
                refs.to_vec()
            ])
        );
    }
    println!("];");
    Ok(())
}

fn instruments() -> Result<()> {
    let checks = design(&CHECKS, |x, z| [6. * x - 3., 6. * z - 3.]);
    println!("export const factorFits=[");
    for step in 2..=15 {
        let noise = step as f64 / 10.;
        let x = Matrix::from_shape_fn((96, 2), |(i, j)| {
            let t = TAU * i as f64 / 96.;
            2_f64.sqrt() * (t.sin() + noise * ((j + 2) as f64 * t).cos())
        });
        let fit = FactorAnalysis {
            tol: 1e-9,
            ..FactorAnalysis::new(1)
        }
        .fit(&x)?;
        let precision = fit.get_precision();
        let cov = fit.get_covariance();
        let correlation = cov[[0, 1]] / (cov[[0, 0]] * cov[[1, 1]]).sqrt();
        let peak = fit.score(&Matrix::zeros((1, 2)))?;
        let refs = (fit.score_samples(&checks)? - peak).mapv(f64::exp);
        println!(
            "{},",
            json!([
                [precision[[0, 0]], precision[[0, 1]], precision[[1, 1]]],
                correlation,
                fit.noise_variance()[0],
                refs.to_vec()
            ])
        );
    }
    println!("];");
    Ok(())
}

// With zero inputs only the bias moves. The first two readings share a
// prediction, while the third sees the result of their update.
fn batch_loss() -> Result<()> {
    let x = Matrix::zeros((3, 1));
    let checks = [[0., 1.], [1., 0.], [0.5, 0.5], [0.37, 0.81], [0.9, 0.42]];
    println!("export const batchChecks={}, batchFits=[", json!(checks));
    for step in 1..=20 {
        let model = MLPRegressor {
            options: MlpOptions {
                hidden_layer_sizes: vec![],
                alpha: 0.,
                learning_rate: step as f64 / 20.,
                shuffle: false,
                batch_size: 2,
                max_iter: 1,
                tol: None,
                ..Default::default()
            },
        };
        // Isolate the part of the second epoch's starting bias due to
        // initialization. The two target means contribute the rest.
        let residual = model.fit(&x, &array![0., 0., 0.])?.layers()[0].biases[0];
        let mut losses = Vec::new();
        for [u, v] in checks {
            let y = array![1. + 4. * u, 3., 1. + 4. * v];
            let mut fit = model.fit(&x, &y)?;
            fit.warm_start(&x, &y)?;
            losses.push(fit.loss_curve()[1]);
        }
        println!("{},", json!([residual, losses]));
    }
    println!("];");
    Ok(())
}

// The first two days have already been counted at a cutoff of zero.
// Include readings exactly at the new cutoff on both steps of the surface.
fn rain_rule() -> Result<()> {
    let checks = [
        [0.8, 0.92],
        [0.8, 0.25],
        [0., 0.],
        [0.39, 1.],
        [0.4, 1. / 3.],
        [0.4, 0.5],
        [0.79, 0.1],
        [0.8, 2. / 3.],
        [1., 1.],
    ];
    println!(
        "export const rainChecks={}, rainFitsByCutoff=[",
        json!(checks)
    );
    let y = array![1, 0];
    for step in 1..=20 {
        let alpha = step as f64 / 10.;
        let mut scores = Vec::new();
        for [x, z] in checks {
            let mut fit = BernoulliNB::default().fit(&array![[1.], [0.]], &y)?;
            let next = BernoulliNB {
                binarize: Some(2.5 * x),
                ..BernoulliNB::new(alpha)
            };
            fit.partial_fit_with_config(&array![[1.], [2.]], &y, next)?;
            scores.push(fit.predict_proba(&array![[3. * z]])?[[0, 1]]);
        }
        println!("{},", json!([alpha, scores]));
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!("export const onlineChecks={};", json!(CHECKS));
    wind()?;
    front()?;
    novelty()?;
    audio()?;
    instruments()?;
    batch_loss()?;
    rain_rule()
}
