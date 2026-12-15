use ndarray::s;
use sklearn_rust::{Axis, Matrix, Result, Vector, array, preprocessing::StandardScaler};

fn close(actual: &Vector, expected: &Vector) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-12 * (1. + b.abs()), "{a} vs {b}");
    }
}

fn same_state(actual: &StandardScaler, expected: &StandardScaler) {
    assert_eq!(actual.count(), expected.count());
    assert_eq!(actual.mean(), expected.mean());
    assert_eq!(actual.variance(), expected.variance());
    assert_eq!(actual.scale(), expected.scale());
}

#[test]
fn strided_rows_and_reused_output_match_every_batch_prefix() -> Result<()> {
    let storage = array![
        [4., f64::NAN, -2., 30., 0.5],
        [6., f64::NAN, 1., 40., 2.5],
        [3., f64::NAN, 5., 50., 1.5],
        [9., f64::NAN, 3., 60., -4.],
        [7., f64::NAN, -3., 70., 12.]
    ];
    let rows = storage.slice(s![.., ..;-2]);
    let mut scaler = StandardScaler::fit_one(rows.row(0))?;
    let mut buffer = array![0., 91., 0., 92., 0.];
    for i in 1..=rows.nrows() {
        let prefix = StandardScaler::fit(&rows.slice(s![..i, ..]).to_owned())?;
        assert_eq!(scaler.count(), i);
        close(scaler.mean(), prefix.mean());
        close(&scaler.variance(), &prefix.variance());
        close(&scaler.scale(), &prefix.scale());
        if i == rows.nrows() {
            break;
        }
        let next = rows.row(i);
        let query = next.to_owned().insert_axis(Axis(0));
        let expected = prefix.transform(&query)?.row(0).to_owned();
        scaler.transform_one_into(next, buffer.slice_mut(s![..;2]))?;
        close(&buffer.slice(s![..;2]).to_owned(), &expected);
        assert_eq!([buffer[1], buffer[3]], [91., 92.]);
        close(&scaler.transform_one(next)?, &expected);
        scaler.partial_fit_one(next)?;
    }
    Ok(())
}

#[test]
fn learning_the_spike_first_masks_its_size() -> Result<()> {
    let mut scaler = StandardScaler::fit_one(&[9.])?;
    assert_eq!(scaler.transform_one(&[11.])?, array![2.]);
    scaler.partial_fit_one(&[11.])?;
    let mut out = [0.];
    scaler.transform_one_into(&[110.], &mut out)?;
    assert_eq!(out, [100.]);
    assert_eq!(scaler.count(), 2);
    scaler.partial_fit_one(&[110.])?;
    scaler.transform_one_into(&[110.], &mut out)?;
    assert!((1.41..1.42).contains(&out[0]));
    Ok(())
}

#[test]
fn adjacent_values_recover_their_variance_for_every_frequency_and_layout() -> Result<()> {
    let lo = 1e15_f64;
    let hi = lo.next_up();
    // Column k has k high values. No intermediate mean is representable
    // except at the two ends, but every expected variance is dyadic.
    let x = Matrix::from_shape_fn((64, 65), |(i, k)| if i < k { hi } else { lo });
    let expected = Vector::from_shape_fn(65, |k| {
        (k * (64 - k)) as f64 * (hi - lo).powi(2) / (64. * 64.)
    });
    let reversed = x
        .t()
        .as_standard_layout()
        .into_owned()
        .reversed_axes()
        .slice_move(s![..;-1, ..]);
    for rows in [&x, &reversed] {
        let fit = StandardScaler::fit(rows)?;
        assert_eq!(fit.variance(), expected);
        assert_eq!(fit.scale(), Vector::ones(65));
    }
    Ok(())
}

#[test]
fn packed_and_padded_batches_agree_with_an_uneven_final_chunk() -> Result<()> {
    for width in [2, 3, 8, 15, 16, 17, 65] {
        let rows = 2 * (65_536 / width) + 3;
        let padded = Matrix::from_shape_fn((rows, width + 1), |(i, j)| {
            if j == width {
                return f64::NAN;
            }
            let local = ((13 * i + 5 * j) % 97) as f64 / 97.;
            [1e12, local, -1e12, -local][i % 4]
        })
        .slice_move(s![.., ..width]);
        let packed = padded.as_standard_layout().into_owned();
        assert!(!padded.is_standard_layout());
        same_state(
            &StandardScaler::fit(&packed)?,
            &StandardScaler::fit(&padded)?,
        );
    }
    // A contiguous single column has a different reduction order in ndarray.
    let column = Matrix::from_shape_fn((8191, 1), |(i, _)| [1e16, 1., -1e16, 1.][i % 4]);
    let expected = column.mean_axis(Axis(0)).unwrap();
    assert_eq!(StandardScaler::fit(&column)?.mean(), &expected);
    Ok(())
}

#[test]
fn a_finite_correction_can_have_an_overflowing_numerator() -> Result<()> {
    let lo = 2_f64.powi(562);
    let hi = lo.next_up();
    let step = hi - lo;
    assert!((4. * step).powi(2).is_infinite());
    let x = Matrix::from_shape_fn((8, 2), |(i, j)| {
        let value = if i % 2 == 0 { lo } else { hi };
        if j == 0 { value } else { -value }
    });
    let fit = StandardScaler::fit(&x)?;
    assert_eq!(fit.variance(), Vector::from_elem(2, (step / 2.).powi(2)));
    assert_eq!(fit.scale(), array![1., 1.]);
    Ok(())
}

#[test]
fn the_same_spread_can_cross_the_precision_bound_as_count_grows() -> Result<()> {
    let m = 2_f64.powi(50);
    let pair = array![[m - 0.75, -m - 0.75, -0.75], [m + 0.75, -m + 0.75, 0.75],];
    let mut fit = StandardScaler::fit(&pair)?;
    assert_eq!(fit.scale(), array![0.75, 0.75, 0.75]);
    fit.merge(&fit.clone())?;
    assert_eq!(fit.count(), 4);
    assert_eq!(fit.variance(), array![0.5625, 0.5625, 0.5625]);
    assert_eq!(fit.scale(), array![1., 1., 0.75]);
    let probe = array![m + 1.5, 0., -m - 1.5, 0., 1.5];
    let mut out = [91., 92., 93., 94., 95.];
    fit.transform_one_into(probe.slice(s![..;2]), &mut out[..3])?;
    assert_eq!(out, [1.5, -1.5, 2., 94., 95.]);
    // The first four observations must still contribute 4 × 0.5625.
    fit.partial_fit_one(&[m + 10., -m - 10., 10.])?;
    assert_eq!(fit.mean(), &array![m + 2., -m - 2., 2.]);
    assert_eq!(fit.variance(), Vector::from_elem(3, 16.45));
    assert_eq!(fit.scale(), Vector::from_elem(3, 16.45_f64.sqrt()));
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn resuming_a_near_constant_feature_retains_its_positive_scatter()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let m = 1e15;
    let pair = |d: f64| array![[m - d], [m + d], [m - d], [m + d]];
    let fit = StandardScaler::fit(&pair(0.25))?;
    let mut resumed: StandardScaler = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
    same_state(&fit, &resumed);
    assert_eq!(resumed.scale(), array![1.]);
    assert_eq!(resumed.variance(), array![0.0625]);
    assert_eq!(resumed.transform_one(&[m + 0.5])?, array![0.5]);
    resumed.partial_fit(&pair(4.))?;
    assert_eq!(resumed.variance(), array![257. / 32.]);
    assert_eq!(resumed.scale(), array![(257_f64 / 32.).sqrt()]);
    Ok(())
}

#[test]
fn rejected_rows_leave_moments_and_output_untouched() -> Result<()> {
    assert!(StandardScaler::fit_one(&[][..]).is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(StandardScaler::fit_one(&[1., bad]).is_err());
    }
    let initial = StandardScaler::fit(&array![[1., 0.25], [3., 0.75]])?;
    let mut scaler = initial.clone();
    let mut out = [91., 92.];
    for row in [
        &[][..],
        &[4.],
        &[4., 2., 6.],
        &[4., f64::NAN],
        &[4., f64::INFINITY],
        &[4., f64::NEG_INFINITY],
        &[4., f64::MAX], // finite input, but division by 0.25 and squaring overflow
    ] {
        assert!(scaler.transform_one(row).is_err());
        assert!(scaler.transform_one_into(row, &mut out).is_err());
        assert_eq!(out, [91., 92.]);
        assert!(scaler.partial_fit_one(row).is_err());
        same_state(&scaler, &initial);
    }
    for len in [0, 1, 3] {
        let mut wrong = vec![42.; len];
        assert!(
            scaler
                .transform_one_into(&[4., 2.], &mut wrong[..])
                .is_err()
        );
        assert_eq!(wrong, vec![42.; len]);
    }
    scaler.partial_fit_one(&[5., 1.25])?;
    assert_eq!(scaler.mean(), &array![3., 0.75]);
    Ok(())
}

#[test]
fn the_smallest_divisor_accepts_the_last_finite_result_but_not_its_successor() -> Result<()> {
    let tiny = 2_f64.powi(-537);
    let scaler = StandardScaler::fit(&array![[-2., -tiny], [2., tiny]])?;
    assert_eq!(scaler.scale(), array![2., tiny]);
    let largest = f64::MAX * tiny;
    let mut out = [0.; 2];
    scaler.transform_one_into(&[f64::MAX, -largest], &mut out)?;
    assert_eq!(out, [f64::MAX / 2., -f64::MAX]);
    for value in [largest.next_up(), -largest.next_up()] {
        assert_eq!(
            scaler.transform_one_into(&[1., value], &mut out),
            Err("standardization overflow")
        );
        assert_eq!(out, [f64::MAX / 2., -f64::MAX]);
    }
    Ok(())
}

#[test]
fn narrow_and_wide_rows_commit_only_after_the_last_feature_passes() -> Result<()> {
    for width in [1, 8, 16, 17, 97] {
        let x = Matrix::from_shape_fn((2, width), |(i, _)| if i == 0 { -0.25 } else { 0.25 });
        let fit = StandardScaler::fit(&x)?;
        let mut probe = Vector::from_shape_fn(width, |i| i as f64 + 0.5);
        let mut out = Vector::from_elem(width * 2, -7.);
        for bad in [f64::MAX, f64::NAN, f64::NEG_INFINITY] {
            probe[width - 1] = bad;
            assert!(
                fit.transform_one_into(probe.view(), out.slice_mut(s![..;-2]))
                    .is_err()
            );
            assert!(out.iter().all(|&v| v == -7.));
            let mut updated = fit.clone();
            assert!(
                updated
                    .partial_fit(&probe.clone().insert_axis(Axis(0)))
                    .is_err()
            );
            same_state(&updated, &fit);
        }
        probe[width - 1] = 5.;
        fit.transform_one_into(probe.view(), out.slice_mut(s![..;-2]))?;
        assert_eq!(out.slice(s![..;-2]), &probe * 4.);
        assert!(out.slice(s![..;2]).iter().all(|&v| v == -7.));
    }
    Ok(())
}

#[test]
fn nonfinite_samples_and_overflow_in_late_chunks_are_distinct_and_atomic() -> Result<()> {
    // More than two chunks, with only one row in the last one.
    let mut x = Matrix::ones((8193, 16));
    let seed = StandardScaler::fit_one(&[2.; 16])?;
    let mut fit = seed.clone();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        x[[8192, 15]] = bad;
        let expected = if bad.is_finite() {
            "feature moments overflow"
        } else {
            "X must be finite"
        };
        assert_eq!(fit.partial_fit(&x), Err(expected));
        same_state(&fit, &seed);
    }
    x[[0, 1]] = f64::NAN;
    assert_eq!(fit.partial_fit(&x), Err("X must be finite"));
    same_state(&fit, &seed);
    Ok(())
}

#[test]
fn bulk_standardization_matches_single_rows_across_memory_layouts() -> Result<()> {
    let m = 1e15;
    let fit = StandardScaler::fit(&array![
        [m - 0.25, -5., 1., 1.5],
        [m + 0.25, -5., -3., 2.5],
        [m - 0.25, -5., 4., 3.5],
        [m + 0.25, -5., 2., 4.5],
    ])?;
    for n in [3, 12_401] {
        let data = Matrix::from_shape_fn((n, 4), |(i, j)| {
            let v = ((17 * i + j) % 127) as f64 / 8.;
            if j == 0 { m + v } else { v }
        });
        let expected = fit.transform(&data)?;
        let transposed = data.t().as_standard_layout().into_owned().reversed_axes();
        let reversed = transposed.slice_move(s![..;-1, ..]);
        assert_eq!(fit.transform(&reversed)?, expected.slice(s![..;-1, ..]));
        let mut in_place = reversed.clone();
        fit.transform_inplace(&mut in_place)?;
        assert_eq!(in_place, expected.slice(s![..;-1, ..]));
        let mut row = [0.; 4];
        for i in 0..n {
            fit.transform_one_into(data.row(i), &mut row)?;
            assert_eq!(expected.row(i), ndarray::ArrayView1::from(&row[..]));
        }
    }
    Ok(())
}

#[test]
fn finite_squares_can_overflow_when_combined() -> Result<()> {
    let initial = StandardScaler::fit(&array![[1., -8e153], [3., 8e153]])?;
    let mut scaler = initial.clone();
    let next = array![[5., 1e154]];
    assert!(scaler.partial_fit_one(next.row(0)).is_err());
    same_state(&scaler, &initial);
    assert!(scaler.partial_fit(&next).is_err());
    same_state(&scaler, &initial);
    assert!(StandardScaler::fit(&array![[1e154], [-1e154]]).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn resume_and_check_count_overflow() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_slice, from_value, json, to_value, to_vec};

    let mut live = StandardScaler::fit_one(&[1., 2.])?;
    live.partial_fit_one(&[3., 7.])?;
    live.partial_fit_one(&[6., -8.])?;
    let mut resumed: StandardScaler = from_slice(&to_vec(&live)?)?;
    for row in [[-4., 3.], [5., 20.]] {
        assert_eq!(live.transform_one(&row)?, resumed.transform_one(&row)?);
        live.partial_fit_one(&row)?;
        resumed.partial_fit_one(&row)?;
        same_state(&resumed, &live);
    }
    let batch = array![[0.5, 11.], [1.5, 10.]];
    live.partial_fit(&batch)?;
    resumed.partial_fit(&batch)?;
    same_state(&resumed, &live);

    let mut full = to_value(&resumed)?;
    full["count"] = json!(usize::MAX);
    let mut saturated: StandardScaler = from_value(full.clone())?;
    assert!(saturated.partial_fit_one(&[4., 5.]).is_err());
    assert_eq!(to_value(saturated)?, full);
    Ok(())
}
