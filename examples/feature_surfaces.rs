//! Terrain bands, commuting profiles, café ratings and feature selection.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, Vector, array,
    feature_selection::{GenericUnivariateSelect, RFECV, VarianceThreshold},
    linear_model::Ridge,
    metrics::native::r2_score,
    preprocessing::{
        BinStrategy, KBinsDiscretizer, SplineExtrapolation, SplineTransformer, TargetEncoder,
        TargetType,
    },
};

const CHECKS: [[usize; 2]; 5] = [[3, 10], [12, 5], [8, 8], [5, 4], [10, 13]];

fn hill(x: f64, y: f64, a: f64, b: f64, rate: f64) -> f64 {
    (-rate * ((x - a).powi(2) + (y - b).powi(2))).exp()
}

fn terrain() -> Result<()> {
    let elevations = Matrix::from_shape_fn((65 * 65, 1), |(i, _)| {
        let (x, y) = ((i % 65) as f64 / 64., (i / 65) as f64 / 64.);
        let saddle = 0.29 * (-26. * (y - 0.82 + 0.63 * x).powi(2)).exp();
        1000. * (saddle + 0.68 * hill(x, y, 0.29, 0.65, 29.) + 0.46 * hill(x, y, 0.74, 0.33, 38.))
    });
    println!("export const contourFits=[");
    for n_bins in 2..=10 {
        let cfg = KBinsDiscretizer {
            strategy: BinStrategy::KMeans,
            ..KBinsDiscretizer::new(n_bins)
        };
        let fit = cfg.fit(&elevations)?;
        let recovered = fit.inverse_transform(&fit.transform(&elevations)?)?;
        let error = (&recovered - &elevations).mapv(f64::abs).mean().unwrap();
        let probes = CHECKS.map(|[x, y]| recovered[[4 * (y * 65 + x), 0]] / 1000.);
        println!("{},", json!([fit.bin_edges()[0], error, probes]));
    }
    println!("];");
    Ok(())
}

fn clock(period: usize, degree: usize, axis: usize) -> Result<Matrix> {
    let cfg = SplineTransformer {
        extrapolation: SplineExtrapolation::Periodic,
        ..SplineTransformer::new(period + 1, degree)
    };
    let fit = cfg.fit(&array![[0.], [period as f64]])?;
    // Keep the basis centers at the same time as degree changes.
    let times = Matrix::from_shape_fn((CHECKS.len(), 1), |(i, _)| {
        CHECKS[i][axis] as f64 * period as f64 / 16. + (1. - degree as f64) / 2.
    });
    fit.transform(&times)
}

fn commuters() -> Result<()> {
    let counts = Matrix::from_shape_fn((7, 12), |(day, hour)| {
        let peak = |at: f64| (-0.87 * (hour as f64 - at).powi(2)).exp();
        if day < 5 {
            55. + 900. * peak(4.) + 730. * peak(9.) + 95. * peak(6.5)
        } else {
            45. + 575. * peak(6.) + 175. * peak(8.)
        }
    });
    let weights: Vec<_> = counts.rows().into_iter().map(|r| r.to_vec()).collect();
    println!("export const gateCounts={}, gateFits=[", json!(weights));
    for d in 0..=5 {
        let hour = clock(12, d, 0)?;
        let day = clock(7, d, 1)?;
        let probes = day
            .dot(&counts)
            .dot(&hour.t())
            .diag()
            .mapv(|v| v / 1000.)
            .to_vec();
        println!("{},", json!([d, probes]));
    }
    println!("];");
    Ok(())
}

fn cafes() -> Result<()> {
    let mut ids = vec![];
    let mut ratings = vec![];
    let mut records = vec![];
    for i in 0..17 * 17 {
        let (x, y) = ((i % 17) as f64 / 16., (i / 17) as f64 / 16.);
        let count = 1 + (59. * hill(x, y, 0.75, 0.3125, 16.)).round() as usize;
        let score = 1.7
            + 3.4 * hill(x, y, 0.1875, 0.625, 33.)
            + 3.4 * hill(x, y, 0.75, 0.3125, 26.)
            + 0.7 * hill(x, y, 0.65, 0.85, 19.);
        let total = (score.min(5.) * count as f64).round() as usize;
        records.push([count, total]);
        for r in 0..count {
            ids.push(i);
            ratings.push((total / count + usize::from(r < total % count)) as f64);
        }
    }
    let x = sklearn_rust::Array1::from_vec(ids).insert_axis(sklearn_rust::Axis(1));
    let y = Vector::from_vec(ratings);
    let query = sklearn_rust::Array2::from_shape_fn((records.len(), 1), |(i, _)| i);
    println!(
        "export const reviews={}, cityMean={}, cafeFits=[",
        json!(records),
        y.mean().unwrap()
    );
    for prior in 0..=20 {
        let cfg = TargetEncoder {
            target_type: TargetType::Continuous,
            smooth: Some(prior as f64),
            ..Default::default()
        };
        let model = cfg.fit(&x, &y)?;
        let scores = model.transform(&query)?;
        let probes = CHECKS.map(|[a, b]| (scores[[b * 17 + a, 0]] - 1.) / 4.);
        println!("{},", json!([prior, probes]));
    }
    println!("];");
    Ok(())
}

fn discoveries() -> Result<()> {
    let checks = [
        [0., 0.],
        [0.36, 0.36],
        [0.36, 0.86],
        [0.2, 0.4],
        [0.8, 0.6],
        [0.73, 0.18],
        [1., 1.],
    ];
    println!("export const fdrChecks={}, fdrFits=[", json!(checks));
    for percent in 0..=10 {
        let alpha = percent as f64 / 100.;
        let count = |a, b| -> Result<usize> {
            let p = array![a, 0.090, b, 0.042, 0.031];
            let fit = GenericUnivariateSelect::Fdr(alpha).select(Vector::ones(5), p)?;
            Ok(fit.indices.len())
        };
        // Every p-value in a bin passes exactly the same rank cutoffs.
        // Use each inclusive upper endpoint and one value beyond all five.
        let cuts: Vec<_> = (1..=5).map(|rank| (alpha / 5.) * f64::from(rank)).collect();
        let mut grid = Vec::with_capacity(36);
        for &a in cuts.iter().chain([&1.]) {
            for &b in cuts.iter().chain([&1.]) {
                grid.push(count(a, b)?);
            }
        }
        let probes = checks
            .iter()
            .map(|[x, z]| count(x / 20., z / 20.))
            .collect::<Result<Vec<_>>>()?;
        println!("{},", json!([cuts, grid, probes]));
    }
    println!("];");
    Ok(())
}

fn variance_layout() -> Result<()> {
    // P and Q differ only in A. The two axes span [offset, offset+1]
    // and [0, 2]. Use dyadic probe positions exact at this offset.
    let offset = 1e12;
    let checks = [[0., 0.5], [1., 0.5], [0.25, 0.875], [0.5, 0.], [0.75, 0.25]];
    let query = Matrix::from_shape_fn((checks.len(), 2), |(i, j)| {
        if j == 0 {
            offset + checks[i][0]
        } else {
            2. * checks[i][1]
        }
    });
    println!(
        "export const varianceChecks={}, varianceFits=[",
        json!(checks)
    );
    for n in (5_000..=100_000).step_by(5_000) {
        let x = Matrix::from_shape_fn((n, 2), |(i, j)| {
            let bit = (i % 2) as f64;
            if j == 0 { offset + bit } else { 2. * bit }
        });
        let fit = VarianceThreshold(0.4).fit(&x)?;
        let mean = x.column(0).iter().fold(0., |sum, &v| sum + v) / n as f64;
        let center = fit.transform(&array![[mean, 1.]])?;
        let selected = fit.transform(&query)?;
        let distances: Vec<_> = selected
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(&center)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
            })
            .collect();
        println!(
            "{},",
            json!([
                mean - offset,
                fit.variances()[0],
                fit.indices().contains(&0),
                distances
            ])
        );
    }
    println!("];");
    Ok(())
}

// Check the closed-form score gap against both real elimination paths.
// Every fold holds out a whole day of eight switch combinations.
fn rfecv_step() -> Result<()> {
    let checks = [
        [0.5, 1. / 3.],
        [0.5, 1.],
        [0., 0.],
        [1., 1.],
        [0.125, 0.75],
        [0.9, 0.25],
    ];
    let x = Matrix::from_shape_fn((32, 3), |(i, j)| if i & (4 >> j) == 0 { -1. } else { 1. });
    println!("export const rfecvChecks={}, rfecvFits=[", json!(checks));
    for alpha in 1..=24 {
        let model = Ridge::new(f64::from(alpha));
        let mut gaps = Vec::new();
        for [u, v] in checks {
            let (b, d) = (1.2 + 1.6 * u, 3. * v);
            let y = Vector::from_shape_fn(32, |i| {
                let sign = if i / 8 % 2 == 0 { -1. } else { 1. };
                3. * x[[i, 0]] + b * x[[i, 1]] + sign * d * x[[i, 2]]
            });
            let best = |step| {
                RFECV {
                    folds: 4,
                    min_features: 1,
                    step,
                }
                .fit(
                    &x,
                    &y,
                    |x, y| model.fit(x, y),
                    |m| Ok(m.coef.clone()),
                    |m, x, y| r2_score(y, &m.predict(x)?),
                )
                .map(|fit| fit.cv_scores.into_iter().fold(f64::NEG_INFINITY, f64::max))
            };
            gaps.push(best(1)? - best(2)?);
        }
        println!("{},", json!([alpha, gaps]));
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "export const featureChecks={};",
        json!(CHECKS.map(|p| p.map(|v| v as f64 / 16.)))
    );
    terrain()?;
    commuters()?;
    cafes()?;
    discoveries()?;
    variance_layout()?;
    rfecv_step()
}
