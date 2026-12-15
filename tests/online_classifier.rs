use ndarray::s;
use sklearn_rust::{
    Axis, Matrix, Result, array,
    linear_model::{SGDClassifier, SgdLoss, SgdOptions, SgdPenalty, SgdRate},
};

#[test]
fn strided_predictions_match_batches_before_each_stream_update() -> Result<()> {
    // The non-finite padding is outside each reversed three-feature view.
    let pad = f64::NAN;
    let storage = array![
        [0.1, pad, -0.5, pad, 0.8],
        [-0.5, pad, 1., pad, 0.],
        [1., pad, 0.1, pad, -1.],
        [0., pad, 1.2, pad, 0.5],
        [-0.5, pad, -1., pad, 0.7],
        [0.8, pad, 0., pad, -0.3],
    ];
    let rows = storage.slice(s![.., ..;-2]);
    let declared = [73, 5, 19];
    for loss in [SgdLoss::LogLoss, SgdLoss::ModifiedHuber] {
        let cfg = SGDClassifier {
            loss,
            options: SgdOptions {
                learning_rate: SgdRate::Constant(0.125),
                average: Some(3),
                shuffle: false,
                ..Default::default()
            },
            ..Default::default()
        };
        for sorted in [&[5, 73][..], &[5, 19, 73]] {
            let k = sorted.len();
            let mut fit =
                cfg.partial_fit(&array![[1., 0., 0.5]], &array![73], &declared[..k], None)?;
            assert_eq!(fit.classes(), sorted);
            let mut out = vec![f64::NAN; k];
            for (i, row) in rows.rows().into_iter().enumerate() {
                let next = row.to_owned().insert_axis(Axis(0));
                let label = fit.predict(&next)?[0];
                assert_eq!(fit.predict_one(row)?, label);
                assert_eq!(fit.predict_one(next.as_slice().unwrap())?, label);
                let scores = fit.decision_function_one(row)?;
                let p = fit.predict_proba_one(row)?;
                fit.predict_proba_one_into(row, &mut out)?;
                assert_eq!(out, p.as_slice().unwrap());
                assert_eq!(scores.len(), if k == 2 { 1 } else { k });
                assert_eq!(p.len(), k);
                assert_eq!(scores, fit.decision_function(&next)?.row(0));
                assert_eq!(p, fit.predict_proba(&next)?.row(0));
                assert!((p.sum() - 1.).abs() < 1e-14);
                assert_eq!(fit.samples_seen(), i + 1);
                let y = array![declared[(i + 1) % k]];
                fit.partial_fit(&next, &y, Some(&array![0.5 + i as f64 * 0.25]))?;
            }
        }
    }
    Ok(())
}

// With orthogonal unit rows, each fresh coordinate gets one update at zero
// margin. These rates give slopes of exactly +1 or -1 for the two losses.
fn unit_slopes(loss: SgdLoss) -> SGDClassifier {
    SGDClassifier {
        loss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(if loss == SgdLoss::LogLoss { 2. } else { 0.5 }),
            penalty: SgdPenalty::None,
            fit_intercept: false,
            shuffle: false,
            max_iter: 1,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn binary_zero_ties_tails_and_clipping() -> Result<()> {
    let x = array![[0.], [1.]];
    let y = array![5, 73];
    let log = unit_slopes(SgdLoss::LogLoss).fit(&x, &y)?;
    assert_eq!(log.predict_one(&[0.])?, 5);
    assert_eq!(log.predict_proba_one(&[0.])?, array![0.5, 0.5]);
    let mut out = [f64::NAN; 2];
    for (margin, tail, label) in [(40_f64, 0, 73), (-710., 1, 5)] {
        assert_eq!(log.decision_function_one(&[margin])?, array![margin]);
        assert_eq!(log.predict_one(&[margin])?, label);
        let p = log.predict_proba_one(&[margin])?;
        log.predict_proba_one_into(&[margin], &mut out)?;
        assert_eq!(out, p.as_slice().unwrap());
        assert!((p[tail] / (-margin.abs()).exp() - 1.).abs() < 1e-14);
        assert_eq!(p, log.predict_proba(&array![[margin]])?.row(0));
    }
    let huber = unit_slopes(SgdLoss::ModifiedHuber).fit(&x, &y)?;
    assert_eq!(huber.predict_proba_one(&[-f64::MAX])?, array![1., 0.]);
    assert_eq!(huber.predict_proba_one(&[0.5])?, array![0.25, 0.75]);
    assert_eq!(huber.predict_proba_one(&[f64::MAX])?, array![0., 1.]);
    Ok(())
}

#[test]
fn multiclass_labels_use_raw_margins_even_when_probabilities_tie() -> Result<()> {
    for loss in [SgdLoss::ModifiedHuber, SgdLoss::LogLoss] {
        let fit = unit_slopes(loss).fit(&Matrix::eye(3), &array![73, 5, 19])?;
        // Two highest margins tie. All three estimates clip or underflow to zero.
        let x = array![[2000., 1000., 2000.]];
        let row = x.row(0);
        assert_eq!(
            fit.decision_function_one(row)?,
            array![-3000., -1000., -1000.]
        );
        assert_eq!(fit.predict_one(row)?, 19);
        assert_eq!(fit.predict_one(row)?, fit.predict(&x)?[0]);
        let p = fit.predict_proba_one(row)?;
        let mut out = [f64::NAN; 3];
        fit.predict_proba_one_into(row, &mut out)?;
        assert_eq!(out, [1. / 3.; 3]);
        assert_eq!(out, p.as_slice().unwrap());
        assert_eq!(p, fit.predict_proba(&x)?.row(0));
    }
    Ok(())
}

#[test]
fn invalid_rows_and_unsupported_probabilities_are_errors() -> Result<()> {
    let x = array![[0., 1.]];
    let fit = unit_slopes(SgdLoss::LogLoss).partial_fit(&x, &array![5], &[5, 19, 73], None)?;
    let mut out = [91., 92., 93.];
    for row in [
        &[][..],
        &[1.],
        &[1., 2., 3.],
        &[0., f64::NAN],
        &[f64::INFINITY, 0.],
        &[0., f64::NEG_INFINITY],
    ] {
        assert!(fit.predict_one(row).is_err());
        assert!(fit.decision_function_one(row).is_err());
        assert!(fit.predict_proba_one(row).is_err());
        assert!(fit.predict_proba_one_into(row, &mut out).is_err());
        assert_eq!(out, [91., 92., 93.]);
    }
    for len in [0, 1, 2, 4] {
        let mut wrong = vec![42.; len];
        assert!(fit.predict_proba_one_into(x.row(0), &mut wrong).is_err());
        assert_eq!(wrong, vec![42.; len]);
    }
    assert_eq!(fit.predict_one(x.row(0))?, 5);
    // A single binary margin still needs two probability slots.
    let binary = unit_slopes(SgdLoss::LogLoss).partial_fit_one(x.row(0), 5, &[5, 19])?;
    let mut single = [42.];
    assert!(
        binary
            .predict_proba_one_into(x.row(0), &mut single)
            .is_err()
    );
    assert_eq!(single, [42.]);
    let hinge = SGDClassifier::default().partial_fit(&x, &array![5], &[5, 19], None)?;
    assert_eq!(hinge.predict_one(x.row(0))?, 5);
    assert_eq!(
        hinge.predict_proba_one(x.row(0)),
        Err("probabilities require log loss or modified Huber")
    );
    assert!(
        hinge
            .predict_proba_one_into(x.row(0), &mut out[..2])
            .is_err()
    );
    assert_eq!(out, [91., 92., 93.]);
    Ok(())
}
