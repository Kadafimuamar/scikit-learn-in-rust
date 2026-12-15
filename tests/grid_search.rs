use sklearn_rust::{
    Array2, Vector, array,
    compose::{Column, ColumnTransformer, MixedData, Output},
    impute::Strategy,
    linear_model::Ridge,
    model_selection::{
        Direction, GridSearchCV, SelectRows, Split, TunedThresholdClassifierCV, group_k_fold,
        stratified_k_fold, time_series_split,
    },
    pipeline::Pipeline,
};
use std::cell::RefCell;

fn mse(y: &Vector, pred: &Vector) -> sklearn_rust::Result<f64> {
    Ok(y.iter()
        .zip(pred)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / y.len() as f64)
}

#[test]
fn scores_selection_ties_and_refit() {
    // Constant estimator: training means [3.5, 1.5], hence test MSE
    // [4.25, 4.25]. Adding one gives [9.25, 1.25].
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![1., 2., 3., 4.];
    let splits = vec![
        Split {
            train: vec![2, 3],
            test: vec![0, 1],
        },
        Split {
            train: vec![0, 1],
            test: vec![2, 3],
        },
    ];
    let calls = RefCell::new(Vec::new());
    let fit = |offset: &f64, x: &Array2<f64>, y: &Vector| {
        calls.borrow_mut().push(x.nrows());
        Ok(y.sum() / y.len() as f64 + offset)
    };
    let predict = |value: &f64, x: &Array2<f64>| Ok(Vector::from_elem(x.nrows(), *value));
    let result = GridSearchCV::new(vec![0., 1., 0.], Direction::Minimize, splits.clone())
        .fit(&x, &y, fit, predict, mse)
        .unwrap();
    assert_eq!(result.candidates[0].fold_scores, vec![4.25, 4.25]);
    assert_eq!(result.candidates[1].fold_scores, vec![9.25, 1.25]);
    assert_eq!(result.best_index, 0);
    assert_eq!(
        predict(&result.best_estimator, &array![[9.], [10.]]).unwrap(),
        array![2.5, 2.5]
    );
    assert_eq!(*calls.borrow(), vec![2, 2, 2, 2, 2, 2, 4]);
    let max = GridSearchCV::new(vec![0., 1.], Direction::Maximize, splits)
        .fit(&x, &y, fit, predict, mse)
        .unwrap();
    assert_eq!(max.best_index, 1);
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn leave_one_out(order: &[usize]) -> Vec<Split> {
    order
        .iter()
        .map(|&i| Split {
            train: (0..order.len()).filter(|&j| i != j).collect(),
            test: vec![i],
        })
        .collect()
}

#[test]
fn cancellation_cannot_flip_the_refit_when_folds_move() {
    let x = array![0usize, 1, 2];
    let y = array![0., 0., 0.];
    let scores = [1e16, 1., -1e16];
    for order in ORDERS {
        for (direction, winner) in [(Direction::Maximize, 1), (Direction::Minimize, 0)] {
            let grid = GridSearchCV::new(
                vec![scores, [0.4; 3], [0.4; 3]],
                direction,
                leave_one_out(&order),
            );
            let result = grid
                .fit(
                    &x,
                    &y,
                    |c, train, _| Ok((*c, train.len())),
                    |(c, _), test| Ok(c[test[0]]),
                    |_, score| Ok(*score),
                )
                .unwrap();
            assert_eq!(result.best_index, winner);
            assert_eq!(result.best_estimator, (grid.candidates[winner], 3));
            assert_eq!(result.candidates[0].fold_scores, order.map(|i| scores[i]));
            assert_eq!(result.candidates[0].mean_score, 1. / 3.);
            assert_eq!(result.candidates[1].mean_score, 0.4);
        }
    }
}

#[test]
fn cutoff_search_uses_the_same_fold_mean() {
    // The three validation pairs have 0, 1 and 2 positives respectively.
    // A constant response lets the scorer distinguish the two decision rules.
    let x = Array2::from_elem((6, 1), 0.5);
    let y = array![0, 0, 0, 1, 1, 1];
    let scores = [1e16, 1., -1e16];
    for order in ORDERS {
        let splits = order
            .iter()
            .map(|&i| Split {
                train: (0..6).filter(|&j| j / 2 != i).collect(),
                test: vec![2 * i, 2 * i + 1],
            })
            .collect();
        let search = TunedThresholdClassifierCV::new(vec![0.25, 0.75], Direction::Maximize, splits);
        let result = search
            .fit(
                &x,
                &y,
                |train, _| Ok(train.nrows()),
                |_, test| Ok(test.column(0).to_owned()),
                |truth, pred| {
                    Ok(if pred[0] == 1 {
                        scores[truth.sum()]
                    } else {
                        0.4
                    })
                },
            )
            .unwrap();
        assert_eq!(result.best_threshold(), 0.75);
        assert_eq!(result.best_estimator.estimator, 6);
        assert_eq!(result.candidates[0].fold_scores, order.map(|i| scores[i]));
        assert_eq!(result.candidates[0].mean_score, 1. / 3.);
    }
}

#[test]
fn finite_scores_can_have_an_unrepresentable_sum() {
    let x = array![0usize, 1, 2, 3, 4];
    let y = Vector::zeros(5);
    let run = |scores: [f64; 5]| {
        GridSearchCV::new(
            vec![scores],
            Direction::Maximize,
            leave_one_out(&[0, 1, 2, 3, 4]),
        )
        .fit(
            &x,
            &y,
            |c, _, _| Ok(*c),
            |c, test| Ok(c[test[0]]),
            |_, score| Ok(*score),
        )
        .map(|r| r.candidates[0].mean_score)
    };
    for value in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        assert_eq!(run([value; 5]), Ok(value));
    }
    let m = f64::MAX;
    assert_eq!(run([m, m, -m, -m, 1.]), Ok(0.2));
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(run([0., 0., invalid, 0., 0.]).is_err());
    }
}

#[test]
fn seeded_split_invariants_and_invalid_inputs() {
    let labels = array![0, 0, 0, 0, 1, 1, 1, 1];
    let folds = stratified_k_fold(&labels, 2, 42).unwrap();
    assert_eq!(folds, stratified_k_fold(&labels, 2, 42).unwrap());
    for fold in &folds {
        assert_eq!(fold.test.iter().filter(|&&i| labels[i] == 0).count(), 2);
        assert_eq!(fold.test.iter().filter(|&&i| labels[i] == 1).count(), 2);
    }
    let groups = [0, 0, 1, 1, 2, 2, 3, 3];
    let grouped = group_k_fold(&groups, 2, 9).unwrap();
    assert_eq!(grouped, group_k_fold(&groups, 2, 9).unwrap());
    for fold in &grouped {
        assert!(
            fold.train
                .iter()
                .all(|&a| fold.test.iter().all(|&b| groups[a] != groups[b]))
        );
    }
    let time = time_series_split(&[0., 1., 2., 3., 4., 5., 6., 7.], 2, 1).unwrap();
    assert_eq!(
        time[0],
        Split {
            train: vec![0, 1, 2],
            test: vec![4, 5]
        }
    );
    assert_eq!(
        time[1],
        Split {
            train: vec![0, 1, 2, 3, 4],
            test: vec![6, 7]
        }
    );
    assert!(time_series_split(&[0., 1., 1., 2.], 2, 0).is_err());
    assert!(time_series_split(&[0., 1., 2., 3.], 2, 2).is_err());
    assert!(group_k_fold(&[0, 0, 1], 3, 0).is_err());
    assert!(stratified_k_fold(&array![0, 1], 2, 0).is_err());
    assert!(array![1, 2].select_rows(&[2]).is_err());
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let bad = vec![
        Split {
            train: vec![0, 1],
            test: vec![1, 2]
        };
        2
    ];
    assert!(
        GridSearchCV::new(vec![0.], Direction::Minimize, bad)
            .fit(
                &x,
                &y,
                |_: &f64, _: &Array2<f64>, _: &Vector| Ok(()),
                |_: &(), _: &Array2<f64>| Ok(()),
                |_: &Vector, _: &()| Ok(0.)
            )
            .is_err()
    );
}

#[test]
fn mixed_pipeline_fits_only_training_rows() {
    // Held-out missing value must be imputed with its training fold's mean.
    // With y=x on the two training rows, the missing test row predicts the
    // training intercept 2 (not the full-data mean), yielding error 64.
    let x = MixedData {
        numerical: array![[1.], [3.], [f64::NAN], [100.]],
        categorical: array![["a"], ["a"], ["unseen"], ["a"]],
    };
    let y = array![1., 3., 10., 100.];
    let splits = vec![
        Split {
            train: vec![0, 1],
            test: vec![2],
        },
        Split {
            train: vec![0, 1],
            test: vec![3],
        },
    ];
    let make = || {
        ColumnTransformer::new(
            vec![
                Column::Numerical {
                    columns: vec![0],
                    impute: Some(Strategy::Mean),
                    scale: false,
                },
                Column::Categorical {
                    columns: vec![0],
                    drop: sklearn_rust::preprocessing::DropCategory::None,
                    ignore_unknown: true,
                },
            ],
            Output::Dense,
        )
    };
    let result = GridSearchCV::new(vec![1.], Direction::Minimize, splits.clone())
        .fit(
            &x,
            &y,
            |alpha, x, y| Pipeline::new(make(), Ridge::new(*alpha)).fit(x, y),
            |model, x| model.predict(x),
            mse,
        )
        .unwrap();
    // Ridge(alpha=1) predicts the intercept 2 for the missing row.
    assert!((result.candidates[0].fold_scores[0] - 64.).abs() < 1e-9);
    let pred = result.best_estimator.predict(&x).unwrap();
    assert_eq!(pred.len(), 4);
    assert!(pred.iter().all(|v| v.is_finite()));
    // The rare-category centered column is orthogonal to the imputed numeric
    // column. Two complementary one-hot columns share the ridge penalty,
    // making their coefficient difference -18.5 / (0.75 + 0.5).
    let category_coef = -14.8;
    assert!((pred[2] - (28.5 + 0.75 * category_coef)).abs() < 1e-9);
    let slope = 19214. / 19217.;
    // Both one-hot columns are fitted, so their coefficients share the effect.
    assert!((pred[3] - (28.5 + slope * (100. - 104. / 3.) - 0.25 * category_coef)).abs() < 1e-9);

    let strict = || {
        ColumnTransformer::new(
            vec![Column::Categorical {
                columns: vec![0],
                drop: sklearn_rust::preprocessing::DropCategory::None,
                ignore_unknown: false,
            }],
            Output::Dense,
        )
    };
    assert!(
        GridSearchCV::new(vec![1.], Direction::Minimize, splits)
            .fit(
                &x,
                &y,
                |alpha, x, y| Pipeline::new(strict(), Ridge::new(*alpha)).fit(x, y),
                |model, x| model.predict(x),
                mse
            )
            .is_err()
    );
}
