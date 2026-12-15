use ndarray::s;
use sklearn_rust::{Matrix, Result, array, preprocessing::StandardScaler};

#[test]
fn scores_belong_to_the_snapshot_that_produced_them() -> Result<()> {
    let m = 1e15;
    let batch = |d| array![[m - d, -2., 7.], [m + d, 2., 7.]];
    let mut live = StandardScaler::fit(&batch(0.25))?;
    let frozen = live.clone();
    let raw = array![[m + 0.5, 3., 5.], [m - 2., -1., 8.]];
    let scores = frozen.transform(&raw)?;
    assert_eq!(scores, array![[0.5, 1.5, -2.], [-2., -0.5, 1.]]);
    live.partial_fit(&batch(4.))?;
    assert_eq!(live.count(), 4);
    assert_eq!(frozen.inverse_transform(&scores)?, raw);
    assert_ne!(live.inverse_transform(&scores)?, raw);
    assert_eq!(live.inverse_transform(&live.transform(&raw)?)?, raw);
    Ok(())
}

#[test]
fn restore_strided_scores_without_reordering_features_or_touching_padding() -> Result<()> {
    let fit = StandardScaler::fit(&array![[6., 7., -0.5], [10., 7., 0.5]])?;
    for rows in [1, 2, 12_401, 44_009] {
        let scores = Matrix::from_shape_fn((6, rows), |(i, j)| {
            if i % 2 == 0 {
                f64::NAN
            } else {
                (i + j % 37) as f64 / 4.
            }
        })
        .slice_move(s![1..;2, ..;-1])
        .reversed_axes();
        let expected = Matrix::from_shape_fn((rows, 3), |(i, j)| match j {
            0 => 8. + 2. * scores[[i, j]],
            1 => 7. + scores[[i, j]],
            _ => 0.5 * scores[[i, j]],
        });
        assert_eq!(fit.inverse_transform(&scores)?, expected);
        let mut buffer = scores.clone();
        fit.inverse_transform_inplace(&mut buffer)?;
        assert_eq!(buffer, expected);
        fit.transform_inplace(&mut buffer)?;
        assert_eq!(buffer, scores);
        let (storage, _) = buffer.into_raw_vec_and_offset();
        for padding in storage.chunks_exact(rows).step_by(2) {
            assert!(padding.iter().all(|v| v.is_nan()));
        }
    }
    Ok(())
}

fn reject(fit: &StandardScaler, mut x: Matrix, inverse: bool) {
    let bits = x.mapv(f64::to_bits);
    let (owned, in_place) = if inverse {
        (
            fit.inverse_transform(&x),
            fit.inverse_transform_inplace(&mut x),
        )
    } else {
        (fit.transform(&x), fit.transform_inplace(&mut x))
    };
    assert_eq!(owned.unwrap_err(), in_place.unwrap_err());
    assert_eq!(x.mapv(f64::to_bits), bits);
}

#[test]
fn no_broadcasting_and_no_partial_writes_on_a_late_error() -> Result<()> {
    let fit = StandardScaler::fit(&array![[1., -2.], [3., 2.]])?;
    for inverse in [false, true] {
        for shape in [(0, 2), (3, 0), (3, 1), (3, 3)] {
            reject(&fit, Matrix::zeros(shape), inverse);
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = Matrix::ones((9089, 4)).slice_move(s![..;-1, ..;2]);
            x[[9088, 1]] = bad;
            reject(&fit, x, inverse);
        }
    }
    let mut scores = Matrix::ones((9089, 2));
    scores[[9088, 1]] = f64::MAX;
    reject(&fit, scores, true);
    let at_max = StandardScaler::fit_one(&[0., f64::MAX])?;
    reject(&at_max, array![[1., 0.], [2., -f64::MAX]], false);
    reject(&at_max, array![[1., 0.], [2., f64::MAX]], true);
    assert_eq!(
        at_max.inverse_transform(&array![[1., -f64::MAX]])?,
        array![[1., 0.]]
    );
    Ok(())
}

#[test]
fn valid_extremes_pass_but_one_more_ulp_overflows_in_each_direction() -> Result<()> {
    let tiny = 2_f64.powi(-537);
    let fit = StandardScaler::fit(&array![[-2., -tiny], [2., tiny]])?;
    let raw = array![[f64::MAX, -f64::MAX * tiny]];
    let scores = array![[f64::MAX / 2., -f64::MAX]];
    assert_eq!(fit.transform(&raw)?, scores);
    assert_eq!(fit.inverse_transform(&scores)?, raw);
    reject(&fit, array![[0., raw[[0, 1]].next_down()]], false);
    reject(&fit, array![[scores[[0, 0]].next_up(), 0.]], true);
    Ok(())
}
