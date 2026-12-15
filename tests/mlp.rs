use sklearn_rust::{
    array,
    neural_network::{Activation, MLPClassifier, MLPRegressor, MlpOptions},
};

#[test]
fn classification_minibatches_and_continuation() {
    let x = array![
        [-2., -1.],
        [-1., -2.],
        [-1., -1.],
        [1., 1.],
        [2., 1.],
        [1., 2.]
    ];
    let y = array![3, 3, 3, 7, 7, 7];
    let options = MlpOptions {
        hidden_layer_sizes: vec![4],
        activation: Activation::Tanh,
        batch_size: 2,
        learning_rate: 0.1,
        max_iter: 40,
        tol: None,
        ..Default::default()
    };
    let estimator = MLPClassifier {
        options: options.clone(),
    };
    let mut split = estimator.fit(&x, &y).unwrap();
    let repeat = estimator.fit(&x, &y).unwrap();
    assert_eq!(split.loss_curve(), repeat.loss_curve());
    let ordered = MLPClassifier {
        options: MlpOptions {
            shuffle: false,
            ..options.clone()
        },
    }
    .fit(&x, &y)
    .unwrap();
    assert_ne!(split.loss_curve(), ordered.loss_curve());
    split.warm_start(&x, &y).unwrap();
    let whole = MLPClassifier {
        options: MlpOptions {
            max_iter: 80,
            ..options
        },
    }
    .fit(&x, &y)
    .unwrap();
    assert_eq!(split.loss_curve(), whole.loss_curve());
    assert_eq!(split.predict(&x).unwrap(), y);
    assert_eq!(split.classes(), &[3, 7]);
    for row in split.predict_proba(&x).unwrap().rows() {
        assert!((row.sum() - 1.).abs() < 1e-12);
    }
    let before = split.loss_curve().to_vec();
    assert!(split.warm_start(&x, &array![3, 3, 3, 7, 7, 8]).is_err());
    assert_eq!(split.loss_curve(), before);
}

#[test]
fn regression_warm_start_and_validation() {
    let x = array![[-2.], [-1.], [0.], [1.], [2.]];
    let y = array![-3., -1., 1., 3., 5.];
    let options = MlpOptions {
        hidden_layer_sizes: vec![],
        batch_size: 2,
        learning_rate: 0.05,
        max_iter: 100,
        tol: None,
        ..Default::default()
    };
    let mut fit = MLPRegressor {
        options: options.clone(),
    }
    .fit(&x, &y)
    .unwrap();
    fit.warm_start(&x, &y).unwrap();
    let whole = MLPRegressor {
        options: MlpOptions {
            max_iter: 200,
            ..options
        },
    }
    .fit(&x, &y)
    .unwrap();
    assert_eq!(fit.loss_curve(), whole.loss_curve());
    for (p, target) in fit.predict(&x).unwrap().iter().zip(y.iter()) {
        assert!((p - target).abs() < 0.01);
    }
    assert!(fit.predict(&array![[1., 2.]]).is_err());
    assert!(fit.warm_start(&x, &array![1.]).is_err());
    assert!(
        MLPRegressor {
            options: MlpOptions {
                batch_size: 0,
                ..Default::default()
            }
        }
        .fit(&x, &y)
        .is_err()
    );
}

#[test]
fn stopping_and_multiclass() {
    let x = array![[-1.], [0.], [1.]];
    let y = array![8, 2, 4];
    let fit = MLPClassifier {
        options: MlpOptions {
            max_iter: 100,
            tol: Some(1e9),
            n_iter_no_change: 2,
            ..Default::default()
        },
    }
    .fit(&x, &y)
    .unwrap();
    // scikit-learn 1.10.0: n_iter_ == 4
    assert_eq!(fit.loss_curve().len(), 4);
    assert_eq!(fit.classes(), &[2, 4, 8]);
    assert_eq!(fit.predict_proba(&x).unwrap().dim(), (3, 3));
}

#[test]
fn flat_loss_at_zero_tolerance_is_not_a_stall() {
    // scikit-learn 1.10.0: n_iter_ == 12
    let x = array![[0., 0.], [0., 0.], [0., 0.], [0., 0.]];
    let y = array![1., 3., 1., 3.];
    let fit = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            alpha: 0.,
            learning_rate: 1.,
            batch_size: 4,
            max_iter: 12,
            tol: Some(0.),
            n_iter_no_change: 2,
            shuffle: false,
            seed: 7,
            ..Default::default()
        },
    }
    .fit(&x, &y)
    .unwrap();
    assert!(fit.loss_curve()[0] > 0.6);
    assert_eq!(fit.loss_curve()[1..], [0.5; 11]);
    assert_eq!(fit.predict(&x).unwrap(), array![2., 2., 2., 2.]);
}

#[test]
fn short_last_batch_counts_once_and_uses_its_own_starting_bias() {
    // Zero inputs, no penalty and a unit step set the bias to each batch's
    // mean. The second epoch starts at 5, then moves to 2 and back to 5.
    let x = array![[0.], [0.], [0.]];
    let fit = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            alpha: 0.,
            learning_rate: 1.,
            batch_size: 2,
            max_iter: 2,
            tol: None,
            shuffle: false,
            ..Default::default()
        },
    }
    .fit(&x, &array![1., 3., 5.])
    .unwrap();
    assert_eq!(fit.layers()[0].biases[0], 5.);
    assert_eq!(fit.loss_curve()[1], (4. * 4. + 2. * 2. + 3. * 3.) / 6.);
}

#[test]
fn rejected_epoch_preserves_the_shuffle_and_new_row_counts_reset_it() {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![0., 2., -1., 3., 1.];
    let mut fit = MLPRegressor {
        options: MlpOptions {
            hidden_layer_sizes: vec![],
            max_iter: 3,
            learning_rate: 0.05,
            batch_size: 2,
            tol: None,
            seed: 7,
            ..Default::default()
        },
    }
    .fit(&x, &y)
    .unwrap();
    let mut control = fit.clone();
    // This reaches backpropagation after shuffling; validation alone
    // cannot detect the overflow in the squared residual.
    assert!(
        fit.warm_start(&x, &array![0., 1., f64::MAX, 2., 3.])
            .is_err()
    );
    fit.warm_start(&x, &y).unwrap();
    control.warm_start(&x, &y).unwrap();
    assert_eq!(fit.loss_curve(), control.loss_curve());
    assert_eq!(fit.predict(&x).unwrap(), control.predict(&x).unwrap());
    fit.warm_start(&array![[1.], [2.]], &array![2., -1.])
        .unwrap();
    fit.warm_start(&x, &y).unwrap();
    assert_eq!(fit.loss_curve().len(), 12);
}

#[test]
fn class_indices_follow_logical_rows_and_keep_the_original_output_columns() {
    let x = array![[0.], [-1.], [1.], [2.], [-2.]];
    let mut indices = array![0, 2, 0, 1, 2];
    indices.invert_axis(sklearn_rust::Axis(0));
    let named = array![usize::MAX, 7, 3, usize::MAX, 3];
    let config = MLPClassifier {
        options: MlpOptions {
            batch_size: 2,
            max_iter: 5,
            tol: None,
            seed: 13,
            ..Default::default()
        },
    };
    let mut compact = config.fit(&x, &indices).unwrap();
    let mut remapped = config.fit(&x, &named).unwrap();
    assert_eq!(compact.loss_curve(), remapped.loss_curve());
    assert_eq!(remapped.classes(), &[3, 7, usize::MAX]);
    assert!(compact.warm_start(&x, &array![0, 2, 0, 1, 3]).is_err());
    assert!(compact.warm_start(&x, &array![0, 1]).is_err());
    // Class 1 is absent here; the last output column must still be class 2.
    compact.warm_start(&x, &array![0, 2, 0, 0, 2]).unwrap();
    remapped
        .warm_start(&x, &array![3, usize::MAX, 3, 3, usize::MAX])
        .unwrap();
    assert_eq!(compact.loss_curve(), remapped.loss_curve());
    assert_eq!(
        compact.predict_proba(&x).unwrap(),
        remapped.predict_proba(&x).unwrap()
    );
}
