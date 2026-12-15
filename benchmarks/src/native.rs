use anyhow::{Context, Error, Result};
use sklearn_bench::{Case, Request, Worker, measure, measure_passes, training_batches};
use sklearn_rust::{
    Labels, Matrix,
    cluster::{CentroidInit, KMeans},
    csr::Features,
    ensemble::{
        HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
        RandomForestRegressor,
    },
    linear_model::{
        LogisticRegression, Ridge, RidgeStats, SGDClassifier, SGDRegressor, SgdClassifierFit,
        SgdLoss, SgdOptions, SgdRate,
    },
    neighbors::{KNeighborsClassifier, KernelDensity},
    neural_network::{MLPClassifier, MlpOptions},
    preprocessing::StandardScaler,
    tree::DecisionTreeClassifier,
};
use std::time::{Duration, Instant};

fn bench<T, M, O>(
    request: &Request,
    train: T,
    fit: impl Fn(&T) -> sklearn_rust::Result<M>,
    predict: impl Fn(&M, &Matrix) -> sklearn_rust::Result<O>,
    flatten: impl FnOnce(O) -> Vec<f64>,
) -> Result<Worker> {
    let job = &request.job;
    let (fit, model) = measure(job.train, job.repeats, || fit(&train).map_err(Error::msg))?;
    drop(train);
    let test = request.split(false)?.0;
    let (inference, out) = measure(job.test, job.repeats, || {
        predict(&model, &test).map_err(Error::msg)
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: flatten(out),
        versions: None,
    })
}

fn stream_ridge(request: &Request, rows: usize) -> Result<Worker> {
    let job = &request.job;
    let (fit, model) = measure_passes(job.train, job.repeats, |_| {
        let mut elapsed = Duration::ZERO;
        let mut state: Option<RidgeStats> = None;
        training_batches(request, rows, |x, y| {
            let start = Instant::now();
            match &mut state {
                Some(stats) => stats.partial_fit(&x, &y).map_err(Error::msg)?,
                None => state = Some(RidgeStats::from_batch(&x, &y).map_err(Error::msg)?),
            }
            elapsed += start.elapsed();
            Ok(())
        })?;
        let start = Instant::now();
        let model = state
            .context("no training rows")?
            .solve(1.)
            .map_err(Error::msg)?;
        Ok((elapsed + start.elapsed(), model))
    })?;
    let test = request.split(false)?.0;
    let (inference, out) = measure(job.test, job.repeats, || {
        model.predict(&test).map_err(Error::msg)
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: out.to_vec(),
        versions: None,
    })
}

fn sgd(seed: u32, average: bool) -> SGDClassifier {
    SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.01),
            max_iter: 1,
            average: average.then_some(1),
            shuffle: false,
            tol: None,
            seed,
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(crate) fn topic_classifier(seed: u32) -> SGDClassifier {
    let mut classifier = sgd(seed, true);
    classifier.options.learning_rate = SgdRate::Constant(0.1);
    classifier.options.max_iter = 5;
    classifier
}

fn topics(request: &Request) -> Result<Worker> {
    let job = &request.job;
    let x = request.sparse(true)?;
    let labels = request.topic_labels()?;
    let (fit, models) = measure(job.train, job.repeats, || {
        labels
            .iter()
            .map(|y| topic_classifier(job.seed).fit(&x, y).map_err(Error::msg))
            .collect::<Result<Vec<_>>>()
    })?;
    drop((x, labels));
    let test = request.sparse(false)?;
    let (inference, out) = measure(job.test, job.repeats, || {
        models
            .iter()
            .map(|m| m.predict(&test).map_err(Error::msg))
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: sklearn_bench::sparse::pack_topics(out, job.test)?,
        versions: None,
    })
}

fn ratings(request: &Request) -> Result<Worker> {
    let job = &request.job;
    let x = request.sparse(true)?;
    let y = request.rating_targets()?;
    let (fit, model) = measure(job.train, job.repeats, || {
        SGDRegressor {
            options: SgdOptions {
                alpha: 5e-7,
                learning_rate: SgdRate::Constant(0.05),
                fit_intercept: false,
                max_iter: 3,
                shuffle: false,
                average: Some(1),
                tol: None,
                seed: job.seed,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(&x, &y)
        .map_err(Error::msg)
    })?;
    drop((x, y));
    let test = request.sparse(false)?;
    let (inference, out) = measure(job.test, job.repeats, || {
        model.predict(&test).map_err(Error::msg)
    })?;
    Ok(Worker {
        fit,
        inference,
        predictions: out.to_vec(),
        versions: None,
    })
}

fn online(request: &Request) -> Result<Worker> {
    let job = &request.job;
    let rows = job.batch_rows.context("missing online batch size")?;
    let (fit, model) = measure_passes(job.train, job.repeats, |_| {
        let start = Instant::now();
        let classifier = sgd(job.seed, job.average.unwrap_or(false));
        let mut elapsed = start.elapsed();
        let mut model: Option<SgdClassifierFit> = None;
        let mut update = |x: Features<'_>, y: Labels| -> Result<()> {
            let start = Instant::now();
            match &mut model {
                Some(m) => m.partial_fit(x, &y, None).map_err(Error::msg)?,
                None => {
                    model = Some(
                        classifier
                            .partial_fit(x, &y, &[0, 1], None)
                            .map_err(Error::msg)?,
                    )
                }
            }
            elapsed += start.elapsed();
            Ok(())
        };
        if job.case.criteo() {
            sklearn_bench::criteo::batches(request, true, |x, y| update((&x).into(), y))?;
        } else {
            training_batches(request, rows, |x, y| {
                update((&x).into(), y.mapv_into_any(|v| v as usize))
            })?;
        }
        let model = model.context("no training rows")?;
        anyhow::ensure!(
            model.samples_seen() == job.train,
            "incorrect SGD sample count"
        );
        Ok((elapsed, model))
    })?;
    let (inference, predictions) = if job.case.criteo() {
        sklearn_bench::criteo::predict_batches(
            request,
            Ok,
            |batch| model.predict_proba(batch).map_err(Error::msg),
            |out| Ok(out.into_iter().collect()),
        )?
    } else {
        let test = request.split(false)?.0;
        let (phase, out) = measure(job.test, job.repeats, || {
            model.predict_proba(&test).map_err(Error::msg)
        })?;
        (phase, out.into_iter().collect())
    };
    Ok(Worker {
        fit,
        inference,
        predictions,
        versions: None,
    })
}

fn batch_classifier<M>(
    request: &Request,
    x: Matrix,
    y: Labels,
    fit: impl Fn(&Matrix, &Labels) -> sklearn_rust::Result<M>,
    predict: impl Fn(&M, &Matrix) -> sklearn_rust::Result<Labels>,
) -> Result<Worker> {
    let job = &request.job;
    let (fit, model) = measure(job.train, job.repeats, || fit(&x, &y).map_err(Error::msg))?;
    drop((x, y));
    let (inference, predictions) = sklearn_bench::predict_batches(
        request,
        "rust",
        std::convert::identity,
        |batch| predict(&model, batch).map_err(Error::msg),
        |labels| {
            Ok(labels
                .into_iter()
                .map(u8::try_from)
                .collect::<Result<_, _>>()?)
        },
    )?;
    Ok(Worker {
        fit,
        inference,
        predictions,
        versions: None,
    })
}

pub(crate) fn image_mlp(seed: u32) -> MLPClassifier {
    MLPClassifier {
        options: MlpOptions {
            hidden_layer_sizes: vec![32],
            max_iter: 3,
            batch_size: 128,
            learning_rate: 0.05,
            shuffle: false,
            tol: None,
            seed,
            ..Default::default()
        },
    }
}

pub fn run(request: &Request) -> Result<Worker> {
    if request.job.case == Case::Movielens {
        return ratings(request);
    }
    if request.job.case == Case::Rcv1 {
        return topics(request);
    }
    if request.job.case.online() {
        return online(request);
    }
    if let (Case::Year | Case::Taxi | Case::TaxiFeb, Some(rows)) =
        (request.job.case, request.job.batch_rows)
    {
        return stream_ridge(request, rows);
    }
    let (x, y) = request.split(true)?;
    let histogram = || HistBoostingOptions {
        max_iter: 40,
        max_bins: 64,
        max_leaf_nodes: Some(15),
        l2_regularization: 1.,
        early_stopping: Some(false),
        random_state: request.job.seed.into(),
        ..Default::default()
    };
    match request.job.case {
        Case::Higgs
        | Case::Susy
        | Case::Rcv1
        | Case::Movielens
        | Case::Criteo
        | Case::CriteoSmall => unreachable!(),
        Case::AdultHist => bench(
            request,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| {
                HistGradientBoostingClassifier {
                    options: histogram(),
                }
                .fit(x, y)
            },
            |m, q| m.predict_proba(q),
            |p| p.into_iter().collect(),
        ),
        Case::BikeHist => bench(
            request,
            (x, y),
            |(x, y)| {
                HistGradientBoostingRegressor {
                    options: histogram(),
                }
                .fit(x, y)
            },
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
        Case::MnistMlp | Case::FashionMnistMlp => {
            let classifier = image_mlp(request.job.seed);
            bench(
                request,
                (x, y.mapv_into_any(|v| v as usize)),
                |(x, y)| classifier.fit(x, y),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::MnistKnn | Case::FashionMnistKnn => batch_classifier(
            request,
            x,
            y.mapv_into_any(|v| v as usize),
            |x, y| KNeighborsClassifier::new().fit(x, y),
            |m, q| m.predict(q),
        ),
        Case::Poker => batch_classifier(
            request,
            x,
            y.mapv_into_any(|v| v as usize),
            |x, y| {
                DecisionTreeClassifier::new()
                    .with_max_depth(Some(12))
                    .with_random_state(request.job.seed.into())
                    .fit(x, y)
            },
            |m, q| m.predict(q),
        ),
        Case::Ridge | Case::Bike | Case::Year | Case::Taxi | Case::TaxiFeb => bench(
            request,
            (x, y),
            |(x, y)| Ridge::new(1.).fit(x, y),
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
        Case::Logistic | Case::Adult => bench(
            request,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| {
                LogisticRegression::new()
                    .with_tol(1e-7)
                    .with_max_iter(if request.job.case == Case::Adult {
                        1000
                    } else {
                        100
                    })
                    .fit(x, y)
            },
            |m, q| m.predict_proba(q),
            |p| p.into_iter().collect(),
        ),
        Case::Digits => bench(
            request,
            (x, y.mapv_into_any(|v| v as usize)),
            |(x, y)| KNeighborsClassifier::new().fit(x, y),
            |m, q| m.predict(q),
            |p| p.mapv(|v| v as f64).to_vec(),
        ),
        Case::Covertype | Case::Mnist | Case::FashionMnist => {
            let classifier = sgd(request.job.seed, true);
            bench(
                request,
                (x, y.mapv_into_any(|v| v as usize)),
                |(x, y)| classifier.fit(x, y),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::Kmeans => {
            let init = CentroidInit::Centers(Case::centers());
            bench(
                request,
                x,
                |x| KMeans::new(4).fit_with_options(x, None, &init, Some(1), 1e-4),
                |m, q| m.predict(q),
                |p| p.mapv(|v| v as f64).to_vec(),
            )
        }
        Case::Scale => bench(
            request,
            x,
            StandardScaler::fit,
            |m, q| m.transform(q),
            |p| p.into_iter().collect(),
        ),
        Case::Kde => bench(
            request,
            x,
            |x| KernelDensity::fit(x, 0.45),
            |m, q| m.score_samples(q),
            |p| p.to_vec(),
        ),
        Case::Forest => bench(
            request,
            (x, y),
            |(x, y)| {
                RandomForestRegressor::new()
                    .with_n_estimators(16)
                    .with_max_depth(Some(10))
                    .with_random_state(request.job.seed.into())
                    .fit(x, y)
            },
            |m, q| m.predict(q),
            |p| p.to_vec(),
        ),
    }
}
