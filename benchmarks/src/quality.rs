//! One scoring path for both engines. Only predictions leave the timed workers.
use anyhow::{Error, Result, ensure};
use serde::Serialize;
use sklearn_bench::{Case, Job};
use sklearn_rust::{Labels, Vector, metrics::native as metrics};

#[derive(Serialize)]
pub struct Score {
    pub name: &'static str,
    pub higher_is_better: bool,
    pub rust: f64,
    pub python: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dummy: Option<f64>,
}

#[derive(Serialize)]
pub struct Comparison {
    pub name: &'static str,
    pub value: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_counts: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sparse: Option<crate::real::rcv1::SparseReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity_means: Option<[crate::real::movielens::EntityScore; 2]>,
}

// Pair counts are invariant to permutations of the four zone IDs.
fn partition(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut counts = [[0.; 4]; 4];
    let mut rows = [0.; 4];
    let mut cols = [0.; 4];
    for (&x, &y) in a.iter().zip(b) {
        counts[x as usize][y as usize] += 1.;
        rows[x as usize] += 1.;
        cols[y as usize] += 1.;
    }
    let pairs = |n: f64| n * (n - 1.) / 2.;
    let joint: f64 = counts.iter().flatten().copied().map(pairs).sum();
    let x: f64 = rows.into_iter().map(pairs).sum();
    let y: f64 = cols.into_iter().map(pairs).sum();
    let chance = x * y / pairs(a.len() as f64);
    let max = (x + y) / 2.;
    let ari = if max == chance {
        1.
    } else {
        (joint - chance) / (max - chance)
    };
    let purity = (0..4)
        .map(|j| counts.iter().map(|r| r[j]).fold(0., f64::max))
        .sum::<f64>()
        / a.len() as f64;
    (ari, purity)
}

type Metric = (&'static str, bool, f64);

pub(crate) fn score(job: &Job, truth: &Vector, pred: &[f64]) -> Result<Vec<Metric>> {
    let width = match job.case {
        Case::Scale => job.features,
        Case::Logistic
        | Case::Adult
        | Case::AdultHist
        | Case::Higgs
        | Case::Susy
        | Case::Criteo
        | Case::CriteoSmall => 2,
        _ => 1,
    };
    ensure!(
        pred.len() == job.test * width && pred.iter().all(|v| v.is_finite()),
        "invalid prediction shape or values for {:?}",
        job.case
    );
    let n = job.test as f64;
    let metrics = match job.case {
        Case::Poker => anyhow::bail!("Poker Hand requires batched scoring"),
        Case::Rcv1 => anyhow::bail!("RCV1 requires multilabel scoring"),
        Case::Ridge
        | Case::Forest
        | Case::Bike
        | Case::BikeHist
        | Case::Year
        | Case::Taxi
        | Case::TaxiFeb
        | Case::Movielens => {
            let p = Vector::from_vec(pred.to_vec());
            let mut scores = vec![
                (
                    "RMSE",
                    false,
                    metrics::root_mean_squared_error(truth, &p).map_err(Error::msg)?,
                ),
                (
                    "MAE",
                    false,
                    metrics::mean_absolute_error(truth, &p).map_err(Error::msg)?,
                ),
                (
                    "R²",
                    true,
                    metrics::r2_score(truth, &p).map_err(Error::msg)?,
                ),
            ];
            if job.case.taxi() {
                // Nearest-rank quantile: at least 95% of errors are ≤ this value.
                let mut errors: Vec<_> = truth
                    .iter()
                    .zip(pred)
                    .map(|(&a, b)| (a - b).abs())
                    .collect();
                let index = errors.len() - errors.len() / 20 - 1;
                let (_, p95, _) = errors.select_nth_unstable_by(index, f64::total_cmp);
                scores.push(("P95 absolute error", false, *p95));
            }
            scores
        }
        Case::Digits
        | Case::Mnist
        | Case::MnistKnn
        | Case::MnistMlp
        | Case::FashionMnistMlp
        | Case::FashionMnist
        | Case::FashionMnistKnn
        | Case::Logistic
        | Case::Covertype
        | Case::Adult
        | Case::AdultHist
        | Case::Higgs
        | Case::Criteo
        | Case::CriteoSmall
        | Case::Susy => {
            let y = truth.mapv(|v| v as usize);
            let mut scores = vec![];
            let classes = if job.case == Case::Covertype {
                1..8
            } else {
                0..10
            };
            let labels = if width == 2 {
                let probabilities = pred.as_chunks::<2>().0;
                let mut loss = 0.;
                for (p, &class) in probabilities.iter().zip(&y) {
                    ensure!(
                        p.iter().all(|v| (0.0..=1.0).contains(v))
                            && (p[0] + p[1] - 1.).abs() < 1e-10,
                        "invalid probabilities"
                    );
                    loss -= p[class].max(f64::EPSILON).ln();
                }
                scores.push(("Log loss", false, loss / n));
                if job.case.online() {
                    let positive = Vector::from_iter(probabilities.iter().map(|p| p[1]));
                    scores.push((
                        "ROC AUC",
                        true,
                        metrics::roc_auc_score(&y, &positive).map_err(Error::msg)?,
                    ));
                }
                Labels::from_iter(probabilities.iter().map(|p| usize::from(p[1] > p[0])))
            } else {
                ensure!(
                    pred.iter()
                        .all(|&v| v.fract() == 0. && v >= 0. && classes.contains(&(v as usize))),
                    "invalid class label"
                );
                Labels::from_iter(pred.iter().map(|&v| v as usize))
            };
            scores.push((
                "Accuracy",
                true,
                metrics::accuracy_score(&y, &labels).map_err(Error::msg)?,
            ));
            let f1 = |class| metrics::f1_score(&y, &labels, class).map_err(Error::msg);
            if width == 1 {
                scores.push((
                    "Macro F1",
                    true,
                    classes.clone().map(f1).sum::<Result<f64>>()? / classes.len() as f64,
                ));
            } else {
                scores.push(("F1", true, f1(1)?));
            }
            scores.push((
                "Balanced accuracy",
                true,
                metrics::balanced_accuracy_score(&y, &labels).map_err(Error::msg)?,
            ));
            if job.case.images() {
                const ERRORS: [&str; 10] = [
                    "Class 0 errors",
                    "Class 1 errors",
                    "Class 2 errors",
                    "Class 3 errors",
                    "Class 4 errors",
                    "Class 5 errors",
                    "Class 6 errors",
                    "Class 7 errors",
                    "Class 8 errors",
                    "Class 9 errors",
                ];
                let mut counts = [0_usize; 10];
                for (&actual, &predicted) in y.iter().zip(&labels) {
                    counts[actual] += usize::from(actual != predicted);
                }
                scores.extend(
                    ERRORS
                        .into_iter()
                        .zip(counts)
                        .map(|(name, n)| (name, false, n as f64)),
                );
            }
            scores
        }
        Case::Kmeans => {
            ensure!(
                pred.iter()
                    .all(|&v| v.fract() == 0. && (0.0..4.0).contains(&v)),
                "invalid cluster ID"
            );
            let (ari, purity) = partition(truth.as_slice().unwrap(), pred);
            vec![("Adjusted Rand", true, ari), ("Purity", true, purity)]
        }
        Case::Kde => {
            let mae = truth
                .iter()
                .zip(pred)
                .map(|(&a, &b)| (a - b).abs())
                .sum::<f64>()
                / n;
            vec![
                ("Mean log density", true, pred.iter().sum::<f64>() / n),
                ("Log density MAE", false, mae),
            ]
        }
        Case::Scale => {
            let (mut mean, mut std) = (0_f64, 0_f64);
            for j in 0..width {
                let col = pred[j..].iter().step_by(width);
                let mu = col.clone().sum::<f64>() / n;
                let variance = col.map(|v| (v - mu).powi(2)).sum::<f64>() / n;
                mean = mean.max(mu.abs());
                std = std.max((variance.sqrt() - 1.).abs());
            }
            vec![("Max |mean|", false, mean), ("Max |std − 1|", false, std)]
        }
    };
    ensure!(
        metrics.iter().all(|(_, _, v)| v.is_finite()),
        "non-finite quality metric"
    );
    Ok(metrics)
}

pub fn compare(
    job: &Job,
    prepared: Option<&crate::real::Prepared>,
    rust: &[f64],
    python: &[f64],
) -> Result<(Vec<Score>, Comparison)> {
    let generated;
    let mut entity_means = None;
    let (truth, dummy) = if let Some(data) = prepared {
        match &data.targets {
            crate::real::Targets::Ratings { truth, entities } => {
                entity_means = Some(*entities);
                (truth, Some(score(job, truth, &vec![0.; job.test])?))
            }
            crate::real::Targets::Topics(targets) => return targets.compare(rust, python),
            crate::real::Targets::Poker { majority } => {
                return crate::real::poker::compare(&data.dir, job.test, *majority);
            }
            crate::real::Targets::Dense { truth, dummy } => {
                (truth, Some(score(job, truth, dummy)?))
            }
        }
    } else {
        generated = job.split(false)?.1;
        (&generated, None)
    };
    let a = score(job, truth, rust)?;
    let b = score(job, truth, python)?;
    let scores = a
        .into_iter()
        .zip(b)
        .enumerate()
        .map(
            |(i, ((name, higher_is_better, rust), (_, _, python)))| Score {
                name,
                higher_is_better,
                rust,
                python,
                dummy: dummy.as_ref().map(|values| values[i].2),
            },
        )
        .collect();
    let diff = rust.iter().zip(python).map(|(a, b)| (a - b).abs());
    let (name, value) = match job.case {
        Case::Kmeans => ("Partition ARI", partition(rust, python).0),
        Case::Digits
        | Case::Covertype
        | Case::Mnist
        | Case::MnistKnn
        | Case::MnistMlp
        | Case::FashionMnistMlp
        | Case::FashionMnist
        | Case::FashionMnistKnn => (
            "Label agreement",
            diff.filter(|&v| v == 0.).count() as f64 / job.test as f64,
        ),
        Case::Forest => (
            "Prediction gap RMSE",
            (diff.map(|v| v * v).sum::<f64>() / job.test as f64).sqrt(),
        ),
        _ => ("Max absolute gap", diff.fold(0., f64::max)),
    };
    Ok((
        scores,
        Comparison {
            name,
            value,
            test_counts: job.case.images().then(|| {
                let mut counts = vec![0; 10];
                for &label in truth {
                    counts[label as usize] += 1;
                }
                counts
            }),
            sparse: None,
            entity_means,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn taxi_tail_uses_the_smallest_rank_covering_95_percent() -> Result<()> {
        for (n, expected) in [(2, 2.), (19, 19.), (20, 19.), (21, 20.)] {
            let job = Job {
                case: Case::Taxi,
                train: 10,
                test: n,
                features: 13,
                seed: 42,
                threads: 1,
                repeats: 1,
                average: None,
                batch_rows: Some(8192),
            };
            let truth = Vector::from_iter((1..=n).rev().map(|i| i as f64));
            let scores = score(&job, &truth, &vec![0.; n])?;
            assert_eq!(
                scores.last(),
                Some(&("P95 absolute error", false, expected))
            );
        }
        Ok(())
    }

    #[test]
    fn agreement_is_independent_of_cluster_names_but_detects_mixed_groups() {
        let a = [0., 0., 1., 1.];
        assert_eq!(partition(&a, &[3., 3., 0., 0.]), (1., 1.));
        assert!((partition(&a, &[0., 1., 0., 1.]).0 + 0.5).abs() < 1e-12);
    }

    #[test]
    fn probabilities_score_the_true_class_and_reject_incomplete_outputs() {
        let job = Job {
            case: Case::Logistic,
            batch_rows: None,
            average: None,
            train: 10,
            test: 2,
            features: 3,
            seed: 0,
            threads: 1,
            repeats: 1,
        };
        let y = Vector::from_vec(vec![1., 0.]);
        let out = score(&job, &y, &[0.25, 0.75, 0.25, 0.75]).unwrap();
        assert!((out[0].2 + 0.1875_f64.ln() / 2.).abs() < 1e-12);
        assert_eq!(out[1].2, 0.5);
        assert!(score(&job, &y, &[0.25, 0.75]).is_err());
        assert!(score(&job, &y, &[0.25, 0.75, 0.1, 0.1]).is_err());
    }
}
