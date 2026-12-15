use ndarray::s;
use sklearn_rust::{Axis, Matrix, Result, array, feature_selection::VarianceThreshold};

#[test]
fn a_zero_cutoff_uses_the_range_but_positive_cutoffs_dont() -> Result<()> {
    let train = array![[-10., 1., 7.], [10., 2., 7.]];
    let held_out = array![[9., -2., 0.], [9., -2., 1000.]];
    for zero in [0., -0.] {
        let mask = VarianceThreshold(zero).fit(&train)?;
        assert_eq!(mask.variances(), &array![20., 0.25, 0.]);
        assert_eq!(mask.indices(), [0, 1]);
        assert_eq!(mask.transform(&held_out)?, array![[9., -2.], [9., -2.]]);
    }
    for cutoff in [0.25, 20., 100_f64.next_down()] {
        let mask = VarianceThreshold(cutoff).fit(&train)?;
        assert_eq!(mask.variances(), &array![100., 0.25, 0.]);
        assert_eq!(mask.indices(), [0]);
    }
    assert!(VarianceThreshold(100.).fit(&train).is_err());
    Ok(())
}

#[test]
fn distinguish_mean_roundoff_from_a_nonzero_range_with_underflowed_squares() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![[0.1, 0., 1.], [0.1, tiny, 2.], [0.1, 0., 3.]];
    let fit = VarianceThreshold(0.).fit(&x)?;
    assert_eq!(fit.variances(), &array![0., 0., 2. / 3.]);
    assert_eq!(fit.indices(), [2]);
    let positive = VarianceThreshold(1e-36).fit(&x)?;
    assert_eq!(positive.variances()[0], (0.1_f64.next_up() - 0.1).powi(2));
    assert_eq!(positive.indices(), [0, 2]);
    Ok(())
}

#[test]
fn extrema_can_be_in_different_blocks_including_a_short_last_one() -> Result<()> {
    let rows = 2 * (65_536 / 4) + 1;
    let padded = Matrix::from_shape_fn((rows, 8), |(i, j)| match j {
        0 if i == rows - 1 => 14.,
        0 if i < rows / 2 => -10.,
        0 => 10.,
        2 => (i % 2) as f64,
        4 => 0.1,
        6 => 7.,
        _ => f64::NAN,
    })
    .slice_move(s![.., ..;2]);
    let packed = padded.as_standard_layout().into_owned();
    for x in [
        packed.clone(),
        padded,
        packed.t().as_standard_layout().into_owned().reversed_axes(),
        packed.slice_move(s![..;-1, ..]),
    ] {
        let fit = VarianceThreshold(0.).fit(&x)?;
        assert_eq!(fit.indices(), [0, 1]);
        assert_eq!(fit.variances()[0], 24.);
        assert!((fit.variances()[1] - 0.25).abs() < 1e-9);
        assert_eq!(fit.variances()[2], 0.);
        assert_eq!(fit.variances()[3], 0.);
        assert_eq!(fit.transform(&x)?, x.select(Axis(1), &[0, 1]));
    }
    Ok(())
}

#[test]
fn broad_prefix_and_short_wide_inputs_both_preserve_small_variances() -> Result<()> {
    for (rows, cols) in [(65_538, 1), (2, 65_537)] {
        let x = Matrix::from_shape_fn((rows, cols), |(i, _)| (i % 2) as f64);
        let fit = VarianceThreshold(0.).fit(&x)?;
        assert!(fit.variances().iter().all(|&v| v == 0.25));
        assert_eq!(fit.indices().len(), cols);
    }
    Ok(())
}

#[test]
fn invalid_data_and_empty_support_are_rejected_before_projection() -> Result<()> {
    let x = array![[1., 7.], [2., 7.]];
    for t in [-1., f64::INFINITY, f64::NAN] {
        assert!(VarianceThreshold(t).fit(&x).is_err());
    }
    let selector = VarianceThreshold(0.);
    let mask = selector.fit(&x)?;
    for bad in [
        Matrix::zeros((0, 2)),
        Matrix::zeros((3, 0)),
        array![[3., f64::INFINITY]],
        array![[9., 7.], [2., f64::NAN]],
    ] {
        assert!(selector.fit(&bad).is_err());
        assert!(mask.transform(&bad).is_err());
    }
    assert!(mask.transform(&array![[9.]]).is_err());
    assert!(selector.fit(&array![[1., 2.]]).is_err());
    assert!(selector.fit(&Matrix::from_elem((10, 2), 0.1)).is_err());
    assert!(selector.fit(&array![[-f64::MAX], [f64::MAX]]).is_err());
    Ok(())
}
