use ndarray::s;
use sklearn_rust::{
    Axis, Labels, Matrix, Result, array,
    linear_model::{
        SGDClassifier, SgdClassWeight, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate,
        SolverStop,
    },
};

fn log_loss(eta: f64, fit_intercept: bool) -> SGDClassifier {
    SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(eta),
            penalty: SgdPenalty::None,
            fit_intercept,
            max_iter: 3,
            tol: None,
            seed: 42,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn same(a: &SgdClassifierFit, b: &SgdClassifierFit) {
    assert_eq!(a.classes(), b.classes());
    assert_eq!(a.weights(), b.weights());
    assert_eq!(a.intercepts(), b.intercepts());
    assert_eq!(a.samples_seen(), b.samples_seen());
    assert_eq!(a.n_iter(), b.n_iter());
    assert_eq!(a.stop_reason(), b.stop_reason());
}

fn mixed_stream(cfg: &SGDClassifier, classes: &[usize]) -> Result<()> {
    let storage = Matrix::from_shape_fn((13, 33), |(i, j)| {
        if j % 2 == 1 {
            f64::NAN
        } else {
            ((i * 37 + j) as f64).sin()
        }
    });
    let rows = storage.slice(s![.., ..;-2]);
    let first = rows.row(0).to_owned().insert_axis(Axis(0));
    let mut stream = cfg.partial_fit_one(rows.row(0), classes[0], classes)?;
    let mut general = cfg.partial_fit(&first, &array![classes[0]], classes, None)?;
    same(&stream, &general);
    for i in 1..rows.nrows() {
        let label = classes[i % classes.len()];
        if i == 4 || i == 9 {
            let batch = rows.slice(s![i - 2..i, ..]).to_owned();
            let y = array![label, classes[0]];
            let w = array![0.25, 1.75];
            stream.partial_fit(&batch, &y, Some(&w))?;
            general.partial_fit(&batch, &y, Some(&w))?;
            same(&stream, &general);
        }
        let x = rows.row(i).to_owned().insert_axis(Axis(0));
        if i % 2 == 0 {
            stream.partial_fit_one(x.as_slice().unwrap(), label)?;
        } else {
            stream.partial_fit_one(rows.row(i), label)?;
        }
        general.partial_fit(&x, &array![label], None)?;
        same(&stream, &general);
    }
    assert_eq!(stream.samples_seen(), rows.nrows() + 4);
    Ok(())
}

#[test]
fn log_loss_matches_the_solver_across_views_late_classes_and_weighted_batches() -> Result<()> {
    for intercept in [false, true] {
        let cfg = log_loss(0.07, intercept);
        mixed_stream(&cfg, &[73, 5, 73])?;
        mixed_stream(&cfg, &[73, 5, 19])?;
        mixed_stream(&cfg, &[73, 5, 19, 13, 43, 2, 10, 9, 99, 8])?;
    }
    Ok(())
}

#[test]
fn other_losses_weights_rates_penalties_and_averages_follow_the_general_solver() -> Result<()> {
    let plain = log_loss(0.03, true);
    for classes in [&[73, 5][..], &[73, 5, 19]] {
        let mut cfg = plain.clone();
        cfg.class_weight = SgdClassWeight::Values([0.25, 1.75, 0.][..classes.len()].to_vec());
        mixed_stream(&cfg, classes)?;
        let mut cfg = plain.clone();
        cfg.loss = SgdLoss::ModifiedHuber;
        mixed_stream(&cfg, classes)?;
        let mut cfg = plain.clone();
        cfg.options.average = Some(4);
        mixed_stream(&cfg, classes)?;
        let mut cfg = plain.clone();
        cfg.options.penalty = SgdPenalty::ElasticNet(0.4);
        mixed_stream(&cfg, classes)?;
        let mut cfg = plain.clone();
        cfg.options.learning_rate = SgdRate::InvScaling {
            eta0: 0.05,
            power: 0.3,
        };
        mixed_stream(&cfg, classes)?;
    }
    Ok(())
}

fn reject(fit: &mut SgdClassifierFit, row: &[f64], label: usize) {
    let mut general = fit.clone();
    let x = Matrix::from_shape_vec((1, row.len()), row.to_vec()).unwrap();
    let error = general
        .partial_fit(&x, &Labels::from_elem(1, label), None)
        .unwrap_err();
    assert_eq!(fit.partial_fit_one(row, label), Err(error));
    same(fit, &general);
}

#[test]
fn declarations_rejections_and_restart_after_a_full_fit() -> Result<()> {
    let cfg = log_loss(0.2, true);
    for classes in [&[][..], &[5, 5], &[7, 19]] {
        assert!(cfg.partial_fit_one(&[1.], 5, classes).is_err());
    }
    assert!(cfg.partial_fit_one(&[f64::NAN], 5, &[5, 19]).is_err());
    assert!(
        log_loss(0., true)
            .partial_fit_one(&[1.], 5, &[5, 19])
            .is_err()
    );
    let x = array![[1., -1.], [0., 1.], [0.5, -0.5]];
    let y = array![19, 5, 73];
    let mut fit = cfg.fit_with_sample_weight(&x, &y, &array![1., 0.5, 1.5])?;
    let mut general = fit.clone();
    for bad in [
        &[][..],
        &[1.],
        &[1., 2., 3.],
        &[1., f64::INFINITY],
        &[f64::NAN, 0.],
    ] {
        reject(&mut fit, bad, 5);
    }
    reject(&mut fit, &[1., 0.], 11);
    assert_eq!(fit.stop_reason(), SolverStop::FixedEpochs);
    fit.partial_fit_one(&[1., 0.], 5)?;
    general.partial_fit(&array![[1., 0.]], &array![5], None)?;
    same(&fit, &general);
    assert_eq!(fit.samples_seen(), 10);
    assert_eq!(fit.n_iter(), 1);
    assert_eq!(fit.stop_reason(), SolverStop::PartialFit);

    let balanced = SGDClassifier {
        class_weight: SgdClassWeight::Balanced,
        ..cfg
    };
    assert!(
        balanced
            .partial_fit_one(x.row(0), 19, &[5, 19, 73])
            .is_err()
    );
    let mut fit = balanced.fit(&x, &y)?;
    reject(&mut fit, &[1., 0.], 5);
    Ok(())
}

#[test]
fn a_later_class_overflow_cannot_commit_an_earlier_valid_change() -> Result<()> {
    let cfg = log_loss(2., false);
    let row = [-200., 1e160];
    // The first class's tiny negative gradient gives a valid nonzero update.
    // The second class has the opposite margin: its new squared norm overflows.
    let mut first = cfg.partial_fit_one(&[1., 0.], 5, &[0, 5])?;
    first.partial_fit_one(&row, 0)?;
    assert!(first.weights()[[0, 1]] < 0.);
    let mut fit = cfg.partial_fit_one(&[1., 0.], 5, &[5, 19, 73])?;
    let mut general = fit.clone();
    reject(&mut fit, &row, 73);
    fit.partial_fit_one(&[0., 1.], 19)?;
    general.partial_fit(&array![[0., 1.]], &array![19], None)?;
    same(&fit, &general);
    Ok(())
}

#[test]
fn extreme_slopes_and_saturated_correct_predictions_keep_solver_overflow_checks() -> Result<()> {
    let cfg = log_loss(2., false);
    let mut fit = cfg.partial_fit_one(&[2., 0.], 19, &[5, 19])?;
    // Positive infinite margins have zero log loss but are invalid predictions.
    reject(&mut fit, &[f64::MAX, 0.], 19);
    reject(&mut fit, &[0., 1e200], 19);
    let mut general = fit.clone();
    for value in [1e150, -1e150] {
        fit.partial_fit_one(&[0., value], 19)?;
        general.partial_fit(&array![[0., value]], &array![19], None)?;
        same(&fit, &general);
        assert_eq!(fit.weights()[[0, 1]], value);
        reject(&mut fit, &[0., value * 1e30], 19);
    }
    Ok(())
}
