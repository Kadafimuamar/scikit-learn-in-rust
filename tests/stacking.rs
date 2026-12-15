use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    ensemble::{Predictor, StackingClassifier, StackingRegressor, SyncTrainer, Trainer},
};
use std::{cell::RefCell, num::NonZeroUsize, rc::Rc};

fn cap(width: usize) -> NonZeroUsize {
    NonZeroUsize::new(width).unwrap()
}

// Mark a prediction with the rows the learner actually saw, including
// duplicate rows if a split accidentally supplies one twice.
fn tagged(offset: f64) -> SyncTrainer<f64> {
    Box::new(move |x, y| {
        assert_eq!(x.column(0), y.view());
        let value = y.sum() + offset;
        Ok(Box::new(move |q| Ok(Vector::from_elem(q.nrows(), value))))
    })
}

#[test]
fn unequal_folds_exclude_held_out_rows_then_refit_on_every_row() -> Result<()> {
    let x = array![[1.], [2.], [4.], [8.], [16.], [32.], [64.]];
    let y = x.column(0).to_owned();
    // The last prediction in the first fold belongs at row 6.
    let sums = [54., 109., 91., 54., 109., 91., 54.];
    let base = [tagged(0.), tagged(1000.), tagged(2000.)];
    let observed = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = observed.clone();
    let meta: Trainer<f64> = Box::new(move |z, y| {
        assert_eq!(y.to_vec(), [1., 2., 4., 8., 16., 32., 64.]);
        *capture.borrow_mut() = z.clone();
        Ok(Box::new(|q| Ok(&q.column(1) - &q.column(0))))
    });
    let query = array![[7.], [9.]];
    for width in [1, 2, 4, usize::MAX] {
        let fit = StackingRegressor::fit_bounded(3, &base, &meta, cap(width), &x, &y)?;
        assert_eq!(
            *observed.borrow(),
            Matrix::from_shape_fn((7, 3), |(i, j)| sums[i] + 1000. * j as f64)
        );
        assert_eq!(
            fit.transform(&query)?,
            array![[127., 1127., 2127.], [127., 1127., 2127.]]
        );
        assert_eq!(fit.predict(&query)?, array![1000., 1000.]);
        assert!(fit.transform(&Matrix::ones((2, 2))).is_err());
    }
    Ok(())
}

#[test]
fn serial_trainers_keep_local_state_and_member_first_call_order() -> Result<()> {
    let calls = Rc::new(RefCell::new(vec![]));
    let base = (0..2)
        .map(|j| {
            let log = calls.clone();
            let train: Trainer<f64> = Box::new(move |x, y| {
                log.borrow_mut().push((j, y.len()));
                tagged(j as f64)(x, y)
            });
            train
        })
        .collect();
    let model = StackingRegressor {
        folds: 2,
        base,
        final_estimator: Box::new(|_, _| Ok(Box::new(|q| Ok(q.column(0).to_owned())))),
    };
    let x = array![[1.], [2.], [4.]];
    let fit = model.fit(&x, &x.column(0).to_owned())?;
    assert_eq!(
        *calls.borrow(),
        [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]
    );
    assert_eq!(fit.transform(&array![[8.]])?, array![[7., 8.]]);
    Ok(())
}

#[test]
fn hard_votes_use_one_block_per_member_in_sorted_class_order() -> Result<()> {
    let x = array![[5.], [0.], [4.], [1.], [2.], [3.]];
    let y = array![40, 7, 40, 7, 12, 12];
    let always = |label| -> SyncTrainer<usize> {
        Box::new(move |x, y| {
            assert!(y.iter().is_sorted());
            assert_eq!(x.column(0).mapv(|r| [7, 12, 40][r as usize / 2]), *y);
            Ok(Box::new(move |q| Ok(Labels::from_elem(q.nrows(), label))))
        })
    };
    let meta: Trainer<usize> = Box::new(|z, y| {
        assert_eq!(y.to_vec(), [7, 7, 12, 12, 40, 40]);
        assert_eq!(z.dim(), (6, 6));
        for row in z.rows() {
            assert_eq!(row, array![0., 0., 1., 1., 0., 0.]);
        }
        Ok(Box::new(|q| Ok(Labels::from_elem(q.nrows(), 12))))
    });
    let fit = StackingClassifier::fit_bounded(2, &[always(40), always(7)], &meta, cap(2), &x, &y)?;
    let q = array![[2.5]];
    assert_eq!(fit.transform(&q)?, array![[0., 0., 1., 1., 0., 0.]]);
    assert_eq!(fit.predict(&q)?, array![12]);
    assert_eq!(
        StackingClassifier::fit_bounded(2, &[always(8)], &meta, cap(1), &x, &y).err(),
        Some("unknown class prediction")
    );
    Ok(())
}

#[test]
fn invalid_splits_and_earliest_member_error_stop_before_the_final_fit() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let meta: Trainer<f64> = Box::new(|_, _| panic!("unexpected meta fit"));
    let fit = |k, base: &[SyncTrainer<f64>]| {
        StackingRegressor::fit_bounded(k, base, &meta, cap(2), &x, &y).err()
    };
    let never = || -> SyncTrainer<f64> { Box::new(|_, _| panic!("unexpected fit")) };
    assert_eq!(fit(2, &[]), Some("empty ensemble"));
    for folds in [0, 1, 4] {
        assert_eq!(
            fit(folds, &[never()]),
            Some("require 2 <= folds <= n_samples")
        );
    }
    let fail: SyncTrainer<f64> = Box::new(|_, _| Err("second"));
    let short: SyncTrainer<f64> = Box::new(|_, _| Ok(Box::new(|_| Ok(Vector::zeros(0)))));
    assert_eq!(
        fit(2, &[short, fail, never()]),
        Some("base estimator returned wrong row count")
    );
}

#[test]
fn refit_and_final_prediction_lengths_are_checked_at_inference() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let short = || -> Predictor<f64> { Box::new(|_| Ok(Vector::zeros(0))) };
    let malformed: SyncTrainer<f64> = Box::new(move |x, y| {
        if x.nrows() == 3 {
            Ok(short())
        } else {
            tagged(0.)(x, y)
        }
    });
    let meta: Trainer<f64> = Box::new(move |_, _| Ok(short()));
    let fit = StackingRegressor::fit_bounded(2, &[malformed], &meta, cap(1), &x, &y)?;
    assert!(fit.transform(&x).is_err());
    let fit = StackingRegressor::fit_bounded(2, &[tagged(0.)], &meta, cap(1), &x, &y)?;
    assert!(fit.predict(&x).is_err());
    Ok(())
}
