use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{
        SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdLoss, SgdOptions, SgdPenalty, SgdRate,
        SolverStop,
    },
};

#[test]
fn streaming_predictions_match_averaged_batches_on_strided_rows() -> Result<()> {
    for width in [1, 2, 17, 1025] {
        // Each observation is a non-contiguous column in the original layout.
        let x = Matrix::from_shape_fn((width, 4), |(j, i)| ((i * 5 + j) as f64).cos() * 0.01)
            .reversed_axes();
        let cfg = SGDRegressor {
            options: SgdOptions {
                average: Some(2),
                shuffle: false,
                ..SGDRegressor::default().options
            },
            ..Default::default()
        };
        let fit = cfg.partial_fit(&x, &array![3., -1., 2., 4.], None)?;
        let batch = fit.predict(&x)?;
        for (row, y) in x.rows().into_iter().zip(batch) {
            assert!((fit.predict_one(row)? - y).abs() < 1e-12);
        }
        let mut sample = vec![0.; width];
        assert_eq!(fit.predict_one(&sample)?, fit.intercept);
        assert!(fit.predict_one(&sample[..width - 1]).is_err());
        sample[width - 1] = f64::INFINITY;
        assert!(fit.predict_one(&sample).is_err());
        sample[width - 1] = f64::NAN;
        assert!(fit.predict_one(&sample).is_err());
        assert_eq!(fit.samples_seen(), x.nrows());
    }
    Ok(())
}

#[test]
fn borrowed_updates_match_the_solver_across_views_rejections_and_batches() -> Result<()> {
    let rows = array![
        [0., 9., 2., 4., 1.],
        [2., 8., 0., 5., -1.],
        [-3., 7., 1., 6., 0.]
    ];
    let x = rows.slice(ndarray::s![.., ..;-2]);
    let target = array![2., 3., -1.];
    let plain = SgdOptions {
        learning_rate: SgdRate::Constant(0.05),
        penalty: SgdPenalty::None,
        shuffle: false,
        ..Default::default()
    };
    for (loss, options) in [
        (SgdLoss::SquaredError, plain),
        (SgdLoss::Huber(0.2), plain),
        (SgdLoss::SquaredError, SGDRegressor::default().options),
    ] {
        let cfg = SGDRegressor { loss, options };
        assert!(cfg.partial_fit_one(&[][..], 1.).is_err());
        assert!(cfg.partial_fit_one(x.row(0), f64::NAN).is_err());
        let mut stream = cfg.partial_fit_one(x.row(0), target[0])?;
        let mut general = cfg.partial_fit(&array![[1., 2., 0.]], &array![2.], None)?;
        for (row, &label) in x.rows().into_iter().zip(&target).skip(1) {
            for (bad, y) in [
                (&[0., 1.][..], 0.),
                (&[1., f64::NAN, 2.], 0.),
                (&[0., 1., 2.], f64::INFINITY),
                (&[2., 1., 1e300], 2.),
            ] {
                assert!(stream.partial_fit_one(bad, y).is_err());
                assert_eq!(stream.coef, general.coef);
                assert_eq!(stream.intercept, general.intercept);
                assert_eq!(stream.samples_seen(), general.samples_seen());
            }
            stream.partial_fit_one(row, label)?;
            let owned = row.to_owned().insert_axis(Axis(0));
            general.partial_fit(&owned, &array![label], Some(&array![1.]))?;
        }
        let batch = x.to_owned();
        stream.partial_fit(&batch, &target, None)?;
        general.partial_fit(&batch, &target, None)?;
        stream.partial_fit_one(&[0., -0.2, 1.], 0.3)?;
        general.partial_fit(&array![[0., -0.2, 1.]], &array![0.3], Some(&array![1.]))?;
        assert_eq!(stream.coef, general.coef);
        assert_eq!(stream.intercept, general.intercept);
        assert_eq!(stream.samples_seen(), 7);
        assert_eq!(stream.stop_reason(), SolverStop::PartialFit);
    }
    Ok(())
}

#[test]
fn dense_singletons_preserve_column_order_and_resume_after_errors() -> Result<()> {
    // Positive stride two, reversed features and ordinary contiguous rows.
    let storage = array![[1., 90., -2., 80., 3., 70.]];
    let strided = storage.slice_move(ndarray::s![.., ..;2]);
    let reversed = strided.clone().slice_move(ndarray::s![.., ..;-1]);
    assert_eq!(strided.strides()[1], 2);
    assert_eq!(reversed.strides()[1], -2);
    let seed = array![[1., 4., 0.], [0., 3., 1.]];
    let sparse = Features::from(&reversed).to_csr()?;
    for fit_intercept in [false, true] {
        let cfg = SGDRegressor {
            options: SgdOptions {
                penalty: SgdPenalty::None,
                learning_rate: SgdRate::Constant(0.05),
                fit_intercept,
                shuffle: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut stream = cfg.partial_fit(&seed, &array![1., -2.], None)?;
        let mut general = stream.clone();
        for (x, label) in [
            (Features::Dense(&strided), -0.75),
            (Features::Sparse(&sparse), 1.),
            (Features::Dense(&reversed), 5e13),
            (Features::Dense(&array![[0., 0., 0.]]), -1.),
        ] {
            stream.partial_fit(x, &array![label], None)?;
            // Unit weights keep the same gradient but use the full solver.
            general.partial_fit(x, &array![label], Some(&array![1.]))?;
            for (bad, y) in [
                (array![[1., 2., f64::INFINITY]], 3.),
                (array![[1., f64::NAN, 0.]], 1.),
                (array![[1., 2.]], 1.),
                (array![[1., 1., 1.]], f64::MAX),
            ] {
                assert!(stream.partial_fit(&bad, &array![y], None).is_err());
            }
            assert_eq!(stream.coef, general.coef);
            assert_eq!(stream.intercept, general.intercept);
            assert_eq!(stream.samples_seen(), general.samples_seen());
            assert_eq!(stream.n_iter(), 1);
            assert_eq!(stream.stop_reason(), SolverStop::PartialFit);
        }
        // The last coordinate overflows the norm after a valid first update.
        // Choose fresh weights with a zero last slope to keep prediction finite.
        let start = array![[1., 0., 0.]];
        let mut fit = cfg.partial_fit(&start, &array![1.], None)?;
        let huge = array![[2., 1., 1e200]];
        assert!(fit.partial_fit(&huge, &array![4.], None).is_err());
        fit.partial_fit(&start, &array![3.], None)?;
        let batch = cfg.partial_fit(&array![[1., 0., 0.], [1., 0., 0.]], &array![1., 3.], None)?;
        assert_eq!(fit.coef, batch.coef);
        assert_eq!(fit.intercept, batch.intercept);
        assert_eq!(fit.samples_seen(), 2);
    }
    Ok(())
}

#[test]
fn single_sparse_steps_preserve_inactive_columns_and_match_the_ordered_batch() -> Result<()> {
    let offsets = [0, 2, 2, 4, 5, 7, 8];
    let ids = [1, 8, 2, 8, 1, 0, 4, 8];
    let data = [0.25, -2., 0., 3., 0.5, -0.5, 1., -0.1];
    let y = array![1., -2., 3., 5e13, -4., 0.5];
    let x = CsrMatrix::new((y.len(), 9), offsets.into(), ids.into(), data.into())?;
    for fit_intercept in [true, false] {
        let cfg = SGDRegressor {
            options: SgdOptions {
                penalty: SgdPenalty::None,
                learning_rate: SgdRate::Constant(0.05),
                shuffle: false,
                fit_intercept,
                ..Default::default()
            },
            ..Default::default()
        };
        let batch = cfg.partial_fit(&x, &y, None)?;
        let mut stream = None;
        let mut coef = Vector::zeros(9);
        let mut bias = 0.;
        for i in 0..y.len() {
            let range = offsets[i]..offsets[i + 1];
            let row = CsrMatrix::new(
                (1, 9),
                vec![0, range.len()],
                ids[range.clone()].to_vec(),
                data[range].to_vec(),
            )?;
            let dense = row.to_dense();
            let prediction = dense.row(0).dot(&coef) + bias;
            let step = 0.05 * (y[i] - prediction).clamp(-1e12, 1e12);
            coef.scaled_add(step, &dense.row(0));
            if fit_intercept {
                bias += 0.01 * step;
            }
            let fit = match &mut stream {
                None => stream.insert(cfg.partial_fit(&row, &array![y[i]], None)?),
                Some(fit) => {
                    fit.partial_fit(&row, &array![y[i]], None)?;
                    fit
                }
            };
            assert_eq!(fit.samples_seen(), i + 1);
            assert_eq!(fit.n_iter(), 1);
            assert_eq!(fit.stop_reason(), SolverStop::PartialFit);
            assert_eq!(fit.coef, coef);
            assert_eq!(fit.intercept, bias);
        }
        let fit = stream.unwrap();
        assert_eq!(fit.coef, batch.coef);
        assert_eq!(fit.intercept, batch.intercept);
    }
    Ok(())
}

#[test]
fn rejected_sparse_row_does_not_commit_an_earlier_coordinate_or_advance_time() -> Result<()> {
    let cfg = SGDRegressor {
        options: SgdOptions {
            penalty: SgdPenalty::None,
            learning_rate: SgdRate::Constant(0.05),
            ..Default::default()
        },
        ..Default::default()
    };
    let row = CsrMatrix::new((1, 4), vec![0, 1], vec![0], vec![1.])?;
    let bad = CsrMatrix::new((1, 4), vec![0, 2], vec![0, 3], vec![2., 1e200])?;
    let mut fit = cfg.partial_fit(&row, &array![1.], None)?;
    fit.partial_fit(&row, &array![3.], None)?;
    let mut clean = fit.clone();
    assert!(fit.partial_fit(&bad, &array![7.], None).is_err());
    assert!(fit.partial_fit(&row, &array![f64::MAX], None).is_err());
    assert!(fit.partial_fit(&row, &array![f64::NAN], None).is_err());
    assert!(fit.partial_fit(&row, &array![1., 2.], None).is_err());
    assert!(
        fit.partial_fit(&row, &array![1.], Some(&array![0.]))
            .is_err()
    );
    assert_eq!(fit.samples_seen(), 2);
    assert_eq!(fit.coef, clean.coef);
    assert_eq!(fit.intercept, clean.intercept);
    for weights in [None, Some(array![2.]), None] {
        fit.partial_fit(&row, &array![2.], weights.as_ref())?;
        // A unit weight forces the general solver for the same update.
        clean.partial_fit(
            &row,
            &array![2.],
            Some(weights.as_ref().unwrap_or(&array![1.])),
        )?;
        assert_eq!(fit.coef, clean.coef);
        assert_eq!(fit.intercept, clean.intercept);
        assert_eq!(fit.samples_seen(), clean.samples_seen());
    }
    // A very large but representable update is valid on the fallback path.
    let large = CsrMatrix::new((1, 4), vec![0, 1], vec![2], vec![1e110])?;
    fit.partial_fit(&large, &array![1.], None)?;
    clean.partial_fit(&large, &array![1.], Some(&array![1.]))?;
    assert!(fit.coef[2] > 1e100);
    assert_eq!(fit.coef, clean.coef);
    assert_eq!(fit.intercept, clean.intercept);
    Ok(())
}

#[test]
fn binary_intercept_average_is_independent_of_partial_fit_boundaries() -> Result<()> {
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            average: Some(1),
            learning_rate: SgdRate::Constant(0.01),
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    };
    // For all-positive labels and zero features only the bias moves.
    let mut bias = 0_f64;
    let mut total = 0.;
    for _ in 0..8 {
        bias += 0.01 / (1. + bias.exp());
        total += bias;
    }
    for n in [1, 4, 8] {
        let x = Matrix::zeros((n, 1));
        let y = Labels::ones(n);
        let mut model = cfg.partial_fit(&x, &y, &[0, 1], None)?;
        for _ in 1..8 / n {
            model.partial_fit(&x, &y, None)?;
        }
        assert!((model.intercepts()[0] - total / 8.).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn lazy_truncation_and_arithmetic_average_have_the_same_last_iterate() -> Result<()> {
    let x = array![[1.], [1.]];
    let y = array![4., 3.];
    for (penalty, mean) in [
        (SgdPenalty::L1, 2.5),
        (SgdPenalty::ReferenceElasticNet(1.), 2.),
    ] {
        let mut cfg = SGDRegressor {
            options: SgdOptions {
                penalty,
                alpha: 1.,
                average: Some(1),
                learning_rate: SgdRate::Constant(1.),
                fit_intercept: false,
                shuffle: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut fit = cfg.partial_fit(&x, &y, None)?;
        // The post-penalty steps are 3 and 2. Only the reference convention
        // applies the second shrinkage to the pending first term as well.
        assert_eq!(fit.coef, array![mean]);
        cfg.options.penalty = SgdPenalty::None;
        cfg.options.learning_rate = SgdRate::Constant(0.5);
        fit.partial_fit_with_config(&array![[1.]], &array![0.], None, &cfg)?;
        assert_eq!(fit.coef, array![(2. * mean + 1.) / 3.]);
        let before = fit.coef.clone();
        cfg.options.alpha = -1.;
        assert!(fit.partial_fit_with_config(&x, &y, None, &cfg).is_err());
        assert_eq!(fit.coef, before);
        assert_eq!(fit.samples_seen(), 3);
        assert_eq!(fit.config().options.alpha, 1.);
    }
    Ok(())
}

#[test]
fn sparse_lazy_decay_and_average_match_eager_weight_updates() -> Result<()> {
    let x = Matrix::from_shape_fn((139, 7), |(i, j)| {
        if (i + 2 * j) % 4 == 0 {
            ((i * j + 7) as f64).sin()
        } else {
            0.
        }
    });
    let y = Vector::from_shape_fn(139, |i| ((i + 1) as f64 * 0.72).cos());
    let w = Vector::from_shape_fn(139, |i| (i % 5) as f64 / 3.);
    let csr = Features::from(&x).to_csr()?;
    // Strong decay repeatedly crosses the rescaling threshold.
    let cfg = SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            alpha: 2.,
            average: Some(19),
            fit_intercept: false,
            max_iter: 3,
            tol: None,
            learning_rate: SgdRate::Constant(0.15),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut b = Vector::zeros(7);
    let mut sum = b.clone();
    for t in 1..=417 {
        let i = (t - 1) % 139;
        let change = 0.15 * w[i] * (y[i] - x.row(i).dot(&b));
        b *= 0.7;
        b.scaled_add(change, &x.row(i));
        if t >= 19 {
            sum += &b;
        }
    }
    let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!(fit.samples_seen(), 417);
    assert_eq!(fit.n_iter(), 3);
    let error = (&fit.coef - sum / 399.).mapv(f64::abs).sum();
    assert!(error < 1e-12, "averaged slope error: {error:e}");
    Ok(())
}

#[test]
fn uneven_batches_keep_the_clock_and_rejected_updates_are_atomic() -> Result<()> {
    let x = Matrix::from_shape_fn((71, 4), |(i, j)| ((i * j + 3 * i + 1) as f64).sin());
    let y = &x.column(1) * 2. - &x.column(2) * 1.5 + 3.;
    let cfg = SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            max_iter: 1,
            average: Some(13),
            ..SGDRegressor::default().options
        },
        ..Default::default()
    };
    let expected = cfg.fit(&x, &y)?;
    let first: Vec<_> = (0..7).collect();
    let mut stream =
        cfg.partial_fit(&x.select(Axis(0), &first), &y.select(Axis(0), &first), None)?;
    for rows in (7..71).collect::<Vec<_>>().chunks(19) {
        stream.partial_fit(&x.select(Axis(0), rows), &y.select(Axis(0), rows), None)?;
    }
    let before = stream.predict(&x)?;
    assert!(
        stream
            .partial_fit(&x, &y, Some(&Vector::zeros(71)))
            .is_err()
    );
    assert!((&before - expected.predict(&x)?).mapv(f64::abs).sum() < 1e-12);
    assert!(stream.partial_fit(&x, &y, Some(&array![-1.])).is_err());
    assert!(stream.partial_fit(&(&x * 1e308), &y, None).is_err());
    assert_eq!(stream.samples_seen(), 71);
    assert_eq!(before, stream.predict(&x)?);
    Ok(())
}

#[test]
fn late_classes_and_independent_one_vs_rest_probabilities() -> Result<()> {
    let x = array![
        [2., 0.],
        [1., 0.],
        [0., 1.],
        [0., 2.],
        [-1., -1.],
        [-2., -2.]
    ];
    let y = array![400, 400, 7, 7, 26, 26];
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.2),
            shuffle: false,
            max_iter: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let a = [0, 1];
    let b = [2, 3, 4, 5];
    let mut fit = cfg.partial_fit(
        &x.select(Axis(0), &a),
        &y.select(Axis(0), &a),
        &[26, 400, 7],
        None,
    )?;
    let before = fit.weights();
    assert!(fit.partial_fit(&x, &Labels::zeros(6), None).is_err());
    assert_eq!(fit.weights(), before);
    fit.partial_fit(&x.select(Axis(0), &b), &y.select(Axis(0), &b), None)?;
    assert_eq!(fit.classes(), &[7, 26, 400]);
    assert_eq!(fit.predict(&x)?, y);
    let margins = fit.decision_function(&x)?;
    let mut strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let csr = Features::from(&x).to_csr()?;
    assert_eq!(fit.decision_function(&strided)?, margins);
    assert_eq!(fit.decision_function(&csr)?, margins);
    strided[[5, 1]] = f64::NAN;
    assert_eq!(fit.decision_function(&strided), Err("X must be finite"));
    assert_eq!(
        fit.decision_function(&Matrix::zeros((1, 3))),
        Err("feature count mismatch")
    );
    assert!(fit.decision_function(&Matrix::zeros((0, 2))).is_err());
    for (j, &label) in fit.classes().iter().enumerate() {
        let binary = cfg.fit(&x, &y.mapv(|v| usize::from(v == label)))?;
        let pred = binary.decision_function(&x)?;
        assert!((&pred.column(0) - &margins.column(j)).mapv(f64::abs).sum() < 1e-12);
    }
    for row in fit.predict_proba(&x)?.rows() {
        assert!((row.sum() - 1.).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn passive_aggressive_and_one_class_have_distinct_offsets() -> Result<()> {
    let x = array![[3., 4.], [3., 4.]];
    let options = SgdOptions {
        penalty: SgdPenalty::None,
        fit_intercept: false,
        shuffle: false,
        max_iter: 1,
        learning_rate: SgdRate::Pa1(1.),
        ..Default::default()
    };
    let model = SGDClassifier {
        options,
        ..Default::default()
    }
    .partial_fit(&x, &array![2, 2], &[1, 2], None)?;
    assert!((model.decision_function(&x)?[[0, 0]] - 1.).abs() < 1e-12);
    let outlier = SGDOneClassSVM {
        nu: 0.25,
        options: SgdOptions {
            fit_intercept: true,
            learning_rate: SgdRate::Constant(0.1),
            ..options
        },
    };
    let model = outlier.fit(&array![[1., 0.]])?;
    assert!((model.offset() + 0.075).abs() < 1e-14);
    let q = array![[1., 0.], [-1., 0.]];
    assert_eq!(model.predict(&q)?, array![1, -1]);
    assert_eq!(
        model.decision_function(&q)?,
        model.score_samples(&q)? - model.offset()
    );
    Ok(())
}

#[test]
fn sparse_work_is_proportional_to_the_batch_and_stored_coordinates() -> Result<()> {
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| i % 2 * (p - 1)).collect(),
        vec![1.; n],
    )?;
    let y = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 1. } else { -1. });
    let cfg = SGDRegressor {
        options: SgdOptions {
            max_iter: 2,
            average: Some(500),
            learning_rate: SgdRate::Constant(0.02),
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    assert!(fit.coef[0] > 0.98 && fit.coef[p - 1] < -0.98);
    assert_eq!(fit.coef.iter().filter(|&&v| v != 0.).count(), 2);
    Ok(())
}

#[test]
fn resume_averaged_sgd_after_rejected_streaming_batch() -> Result<()> {
    let cfg = SGDRegressor {
        options: SgdOptions {
            shuffle: false,
            max_iter: 1,
            average: Some(3),
            ..SGDRegressor::default().options
        },
        ..Default::default()
    };
    let initial_x = array![[1., -2.], [-0.5, 1.5]];
    let initial_y = array![-3., 2.5];
    let bad_x = array![[0.5, -1.], [1e308, 1e308]];
    let bad_y = array![1.25, 1.];
    let resume_x_1 = array![[2., 1.], [-1.5, 0.5]];
    let resume_y_1 = array![5., -1.];
    let resume_x_2 = array![[0.25, -0.75], [3., -1.]];
    let resume_y_2 = array![-0.5, 4.];
    let query = array![[1., 1.], [-2., 0.5], [0., -1.5]];

    let mut control = cfg.partial_fit(&initial_x, &initial_y, None)?;
    let mut stream = cfg.partial_fit(&initial_x, &initial_y, None)?;
    let snapshot = stream.clone();
    let snapshot_coef = snapshot.coef.clone();
    let snapshot_intercept = snapshot.intercept;
    let snapshot_pred = snapshot.predict(&query)?;

    assert!(stream.partial_fit(&bad_x, &bad_y, None).is_err());
    assert_eq!(stream.samples_seen(), 2);
    assert_eq!(stream.predict(&query)?, snapshot_pred);

    for (x, y) in [(&resume_x_1, &resume_y_1), (&resume_x_2, &resume_y_2)] {
        control.partial_fit(x, y, None)?;
        stream.partial_fit(x, y, None)?;
    }

    assert_eq!(stream.samples_seen(), 6);
    assert_eq!(stream.samples_seen(), control.samples_seen());
    assert_eq!(stream.predict(&query)?, control.predict(&query)?);
    assert_eq!(stream.coef, control.coef);
    assert_eq!(stream.intercept, control.intercept);

    assert_eq!(snapshot.samples_seen(), 2);
    assert_eq!(snapshot.coef, snapshot_coef);
    assert_eq!(snapshot.intercept, snapshot_intercept);
    assert_eq!(snapshot.predict(&query)?, snapshot_pred);
    Ok(())
}
