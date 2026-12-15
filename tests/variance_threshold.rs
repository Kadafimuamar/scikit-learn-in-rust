use ndarray::s;
use sklearn_rust::{
    Axis, Matrix, Result, array,
    csr::{CsrMatrix, Features},
    feature_selection::VarianceThreshold,
    linear_model::Ridge,
    pipeline::Pipeline,
};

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
fn dense_cutoffs_follow_the_training_layout_across_blocks() -> Result<()> {
    let rows = 100_000;
    let x = Matrix::from_shape_fn((rows, 3), |(i, j)| match j {
        0 => 0.1,
        1 => 1e12 + (i % 2) as f64,
        _ => 2. * (i % 2) as f64,
    });
    // The same mathematical data has different rounded centers when
    // summing rows sequentially or reducing a column in a balanced tree.
    let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
    assert_eq!(VarianceThreshold(1e-26).fit(&x)?.indices(), [0, 1, 2]);
    assert_eq!(
        VarianceThreshold(1e-26).fit(&column_major)?.indices(),
        [1, 2]
    );
    let sequential = VarianceThreshold(0.4).fit(&x)?;
    let pairwise = VarianceThreshold(0.4).fit(&column_major)?;
    assert_eq!(sequential.indices(), [1, 2]);
    assert_eq!(pairwise.indices(), [2]);
    assert_eq!(pairwise.variances()[1], 0.25);
    let boundary = sequential.variances()[1];
    assert_eq!(VarianceThreshold(boundary).fit(&x)?.indices(), [2]);
    assert_eq!(
        VarianceThreshold(boundary.next_down()).fit(&x)?.indices(),
        [1, 2]
    );
    assert_eq!(VarianceThreshold(0.).fit(&x)?.indices(), [1, 2]);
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
        array![[9., f64::NAN], [2., f64::NEG_INFINITY]],
    ] {
        assert!(selector.fit(&bad).is_err());
        assert!(mask.transform(&bad).is_err());
    }
    assert!(mask.transform(&array![[9.]]).is_err());
    assert!(selector.fit(&array![[1., 2.]]).is_err());
    assert!(
        selector
            .fit(&array![[1., f64::NAN], [f64::NAN, f64::NAN]])
            .is_err()
    );
    assert!(selector.fit(&Matrix::from_elem((10, 2), 0.1)).is_err());
    assert!(selector.fit(&array![[-f64::MAX], [f64::MAX]]).is_err());
    Ok(())
}

#[test]
fn missing_readings_skip_the_range_only_in_their_own_column() -> Result<()> {
    let na = f64::from_bits(0x7ff8_0000_0000_1234);
    let data = array![
        [-10., -10., na, 7., 0.1],
        [10., 10., na, na, 0.1],
        [na, -10., na, na, 0.1],
        [na, 10., na, na, na]
    ];
    let mask = VarianceThreshold(0.).fit(&data)?;
    assert_eq!(mask.variances()[0], 100.);
    assert_eq!(mask.variances()[1], 20.);
    assert!(mask.variances()[2].is_nan());
    assert_eq!(mask.variances()[3], 0.);
    assert_eq!(mask.variances()[4], (0.1_f64.next_up() - 0.1).powi(2));
    assert_eq!(mask.indices(), [0, 1, 4]);
    let query = array![[na, 4., na, na, -0.], [2., 3., 4., na, 5.]];
    for held in [
        query.clone(),
        query.t().as_standard_layout().into_owned().reversed_axes(),
    ] {
        let z = mask.transform(&held)?;
        assert_eq!(z[[0, 0]].to_bits(), na.to_bits());
        assert!(z[[0, 2]].is_sign_negative());
        assert_eq!(z.row(1), array![2., 3., 5.]);
        assert!(mask.inverse_transform(&z).is_err());
    }
    assert!(sklearn_rust::preprocessing::StandardScaler::fit(&data).is_err());
    Ok(())
}

#[test]
fn late_missing_values_and_overflow_in_strided_training_rows() -> Result<()> {
    let n = 32_769;
    let mut x = Matrix::from_shape_fn((n, 6), |(i, j)| match j {
        0 | 2 if i % 2 == 1 => -10.,
        0 | 2 => 10.,
        4 => 7.,
        _ => f64::INFINITY, // padding is not part of the logical input
    })
    .slice_move(s![.., ..;2]);
    x[[n - 1, 0]] = f64::NAN;
    for train in [x.clone(), x.clone().slice_move(s![..;-1, ..])] {
        let fit = VarianceThreshold(0.).fit(&train)?;
        assert_eq!(fit.variances(), &array![100., 20., 0.]);
        assert_eq!(fit.indices(), [0, 1]);
    }
    x[[0, 2]] = f64::MAX;
    assert!(VarianceThreshold(0.).fit(&x).is_err());
    x[[1, 2]] = f64::MAX;
    assert!(VarianceThreshold(0.).fit(&x).is_err());
    Ok(())
}

#[test]
fn sparse_zeros_and_empty_rows_count_without_densifying() -> Result<()> {
    // The third column contains an explicit zero; the last row is empty.
    let train = CsrMatrix::new(
        (4, 5),
        vec![0, 3, 5, 6, 6],
        vec![0, 2, 4, 0, 2, 4],
        vec![-10., 0., 2., 10., 2., 2.],
    )?;
    let mask = VarianceThreshold::default().fit(&train)?;
    assert_eq!(mask.variances(), &array![20., 0., 0.75, 0., 1.]);
    assert_eq!(mask.indices(), [0, 2, 4]);
    let strict = VarianceThreshold(0.75).fit(&train)?;
    assert_eq!(strict.variances(), &array![50., 0., 0.75, 0., 1.]);
    assert_eq!(strict.indices(), [0, 4]);
    let held = CsrMatrix::new(
        (4, 5),
        vec![0, 2, 3, 3, 5],
        vec![1, 2, 3, 0, 4],
        vec![99., -0., 1., -8., 3.],
    )?;
    let z = mask.transform_sparse(&held)?;
    assert_eq!(z.shape(), (4, 3));
    assert_eq!(z.to_dense(), mask.transform(&held.to_dense())?);
    let restored = mask.inverse_transform_sparse(&z)?;
    assert_eq!(restored.shape(), held.shape());
    assert_eq!(restored.to_dense(), mask.inverse_transform(&z.to_dense())?);
    let (offsets, columns, data) = restored.into_parts();
    assert_eq!(offsets, [0, 1, 1, 1, 3]);
    assert_eq!(columns, [2, 0, 4]);
    assert_eq!(data, [0., -8., 3.]);
    assert!(data[0].is_sign_negative());
    assert!(mask.transform_sparse(&z).is_err());
    assert!(mask.inverse_transform_sparse(&held).is_err());
    assert!(mask.inverse_transform(&held.to_dense()).is_err());
    assert!(mask.inverse_transform(&Matrix::zeros((0, 3))).is_err());
    assert!(mask.inverse_transform(&array![[1., 2., f64::NAN]]).is_err());
    assert!(VarianceThreshold(50.).fit(&train).is_err());
    Ok(())
}

#[test]
fn sparse_missing_values_change_the_divisor_not_the_implicit_zero_count() -> Result<()> {
    let na = f64::from_bits(0x7ff8_0000_0000_0031);
    // Columns 0 and 2 have the same observations. One zero is explicit.
    // Column 1 has no observations. Only the complete column 4 is capped.
    let train = CsrMatrix::with_missing(
        (3, 5),
        vec![0, 5, 10, 13],
        vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 2, 3],
        vec![na, na, na, -10., -10., 4., na, 4., 10., 10., na, 0., na],
    )?;
    let mask = VarianceThreshold(0.).fit_sparse(&train)?;
    assert!(mask.variances()[1].is_nan());
    assert_eq!(
        mask.variances().select(Axis(0), &[0, 2, 3, 4]),
        array![4., 4., 100., 20.]
    );
    assert_eq!(mask.indices(), [0, 2, 3, 4]);
    let strict = VarianceThreshold(4.).fit_sparse(&train)?;
    assert_eq!(strict.indices(), [3, 4]);
    assert_eq!(strict.variances()[4], 200. / 3.);
    let held = CsrMatrix::with_missing(
        (3, 5),
        vec![0, 2, 2, 4],
        vec![1, 4, 0, 3],
        vec![na, -0., na, 8.],
    )?;
    let selected = mask.transform_sparse(&held)?;
    assert_eq!(selected.shape(), (3, 4));
    let (offsets, columns, values) = mask.inverse_transform_sparse(&selected)?.into_parts();
    assert_eq!(offsets, [0, 1, 1, 3]);
    assert_eq!(columns, [4, 0, 3]);
    assert_eq!(values[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(values[1].to_bits(), na.to_bits());
    assert_eq!(values[2], 8.);
    let empty = CsrMatrix::with_missing((2, 2), vec![0, 1, 2], vec![1, 1], vec![na, na])?;
    assert!(VarianceThreshold(0.).fit_sparse(&empty).is_err());
    Ok(())
}

#[test]
fn missing_sparse_scatter_keeps_corrected_variance_at_every_frequency() -> Result<()> {
    let m = 1e15_f64;
    for n in 1..=32 {
        for k in 0..=n {
            let mut data = vec![f64::NAN; 33];
            data[..k].fill(m.next_up());
            data[k..n].fill(m);
            let x = CsrMatrix::with_missing((33, 1), (0..=33).collect(), vec![0; 33], data)?;
            let fit = VarianceThreshold(0.).fit_sparse(&x);
            if k == 0 || k == n {
                assert!(fit.is_err());
            } else {
                let expected = (k * (n - k)) as f64 / (n * n) as f64 / 64.;
                assert!((fit?.variances()[0] - expected).abs() < 2e-16);
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_scatter_corrects_roundoff_and_only_pads_incomplete_columns() -> Result<()> {
    let m = 1e15_f64;
    let data = array![[m, 1e200, 50., 50.], [m.next_up(), 1e200, 60., 0.]];
    let sparse = Features::from(&data).to_csr()?;
    let mask = VarianceThreshold(0.).fit(&sparse)?;
    assert_eq!(mask.variances(), &array![0.00390625, 0., 10., 50.]);
    assert_eq!(mask.indices(), [0, 2, 3]);
    let positive = VarianceThreshold(0.00390625).fit(&sparse)?;
    assert_eq!(positive.variances(), &array![0.00390625, 0., 25., 625.]);
    assert_eq!(positive.indices(), [2, 3]);
    let large = Features::from(&array![[-f64::MAX], [f64::MAX]]).to_csr()?;
    assert!(VarianceThreshold(0.).fit(&large).is_err());
    Ok(())
}

#[test]
fn variance_pipeline_learns_only_from_training_and_restores_zero_columns() -> Result<()> {
    let train = array![[1., 7., 2.], [2., 7., -3.], [4., 7., 1.]];
    let y = array![4., 2., 9.];
    let query = array![[2., -99., 5.], [2., 70., 5.]];
    let pipe = Pipeline::new(VarianceThreshold(0.), Ridge::new(1.)).fit(&train, &y)?;
    let direct = Ridge::new(1.).fit(&train.select(Axis(1), &[0, 2]), &y)?;
    let expected = direct.predict(&query.select(Axis(1), &[0, 2]))?;
    assert_eq!(pipe.predict(&query)?, expected);
    let z = pipe.transformer.transform(&query)?;
    let reversed = z.slice_move(s![.., ..;-1]);
    assert_eq!(
        pipe.transformer.inverse_transform(&reversed)?,
        array![[5., 0., 2.], [5., 0., 2.]]
    );
    assert!(pipe.predict(&array![[2., 5.]]).is_err());
    Ok(())
}
