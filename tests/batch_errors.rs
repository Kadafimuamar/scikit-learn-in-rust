use ndarray::s;
use sklearn_rust::{
    Result, Vector, array,
    metrics::native::{
        mean_absolute_error as mae, mean_squared_error as mse, root_mean_squared_error as rmse,
    },
};

#[test]
fn ordinary_scores_keep_logical_order_and_rounding() -> Result<()> {
    let big = 2_f64.powi(53);
    let actual = |small: f64| {
        let mut v = Vector::from_elem(16, small + 1.);
        v[0] = big;
        v.slice_move(s![..;2])
    };
    let predicted = array![1., 1., 1., 1., 1., 1., 1., 0.].slice_move(s![..;-1]);
    // Each small term rounds away separately, but their sum would not.
    assert_eq!(mae(&actual(1.), &predicted)?, big / 8.);
    let y = actual(2_f64.powi(26));
    assert_eq!(mse(&y, &predicted)?, 2_f64.powi(103));
    assert_eq!(rmse(&y, &predicted)?, 2_f64.powi(103).sqrt());
    Ok(())
}

#[test]
fn individual_squares_or_their_sum_can_overflow_before_division() -> Result<()> {
    let edge = 2_f64.powi(512);
    let zero = Vector::zeros(4);
    for y in [array![edge, 0., 0., 0.], Vector::from_elem(4, edge / 2.)] {
        assert_eq!(mse(&y, &zero)?, 2_f64.powi(1022));
        assert_eq!(rmse(&y, &zero)?, edge / 2.);
    }
    assert!(mse(&array![edge], &array![0.]).is_err());
    Ok(())
}

#[test]
fn losses_just_beyond_the_ceiling_can_round_back_to_max() -> Result<()> {
    let quarter_ulp = 2_f64.powi(969);
    for score in [mae, rmse] {
        assert_eq!(score(&array![f64::MAX], &array![0.])?, f64::MAX);
        assert!(score(&array![f64::MAX], &array![-quarter_ulp]).is_err());
    }

    // In units of 2^1024, the mean is 1 - 2^-53 + 2^-107.
    let edge = 2_f64.powi(512);
    assert!(mse(&array![edge, edge.next_down()], &Vector::zeros(2)).is_err());
    Ok(())
}

#[test]
fn a_tiny_offset_can_cross_the_limit_even_when_both_floats_round_to_max() -> Result<()> {
    let max = f64::MAX;
    for d in [f64::from_bits(1), f64::MIN_POSITIVE, 1., 2_f64.powi(969)] {
        let y = array![max, max];
        let p = array![d, -d];
        // Mean magnitude is MAX, but mean square is MAX² + d².
        assert_eq!(mae(&y, &p)?, max);
        assert!(rmse(&y, &p).is_err());
        for score in [mae, rmse] {
            assert_eq!(score(&array![-max], &array![-d])?, max);
            assert!(score(&array![-max], &array![d]).is_err());
        }
    }
    Ok(())
}

#[test]
fn constant_residuals_retain_their_magnitude_across_the_exponent_range() -> Result<()> {
    let zero = Vector::zeros(4);
    for (x, square) in [
        (f64::from_bits(1), 0.),
        (1e-170, 0.),
        (1e154, 1e308),
        (2_f64.powi(512).next_down(), f64::MAX.next_down()),
    ] {
        let y = Vector::from_elem(4, -x);
        assert_eq!(mae(&y, &zero)?, x);
        assert_eq!(mse(&y, &zero)?, square);
        assert_eq!(rmse(&y, &zero)?, x);
    }
    let zero = Vector::zeros(5);
    let y = Vector::from_elem(5, f64::MAX);
    assert_eq!(mae(&y, &zero)?, f64::MAX);
    assert!(mse(&y, &zero).is_err());
    assert_eq!(rmse(&y, &zero)?, f64::MAX);
    Ok(())
}

#[test]
fn subnormal_mse_rounds_after_averaging_and_rmse_before_underflow() -> Result<()> {
    let x = 2_f64.powi(-537);
    let zero = Vector::zeros(2);
    // In units of the least subnormal the two means are 1/2 and 5/8.
    assert_eq!(mse(&array![x, 0.], &zero)?, 0.);
    let y = array![x, x / 2.];
    assert_eq!(mse(&y, &zero)?, f64::from_bits(1));
    assert_eq!(rmse(&y, &zero)?, x * 0.625_f64.sqrt());
    Ok(())
}

#[test]
fn identical_extremes_cancel_before_scaling_tiny_residuals() -> Result<()> {
    let tiny = 2_f64.powi(-1000);
    let huge = 2_f64.powi(1000);
    let predicted = array![f64::MAX, -f64::MAX, tiny, 0.];
    let mut y = array![f64::MAX, -f64::MAX, -tiny, 0.];
    assert_eq!(mae(&y, &predicted)?, tiny / 2.);
    assert_eq!(mse(&y, &predicted)?, 0.);
    assert_eq!(rmse(&y, &predicted)?, tiny);
    y[3] = huge;
    assert_eq!(mae(&y, &predicted)?, huge / 4.);
    assert!(mse(&y, &predicted).is_err());
    assert_eq!(rmse(&y, &predicted)?, huge / 2.);
    Ok(())
}

#[test]
fn overflowing_subtraction_can_be_diluted_on_strided_inputs() -> Result<()> {
    let m = f64::MAX;
    let pad = f64::NAN;
    let y = array![m, pad, m, pad, 0., pad, 0.].slice_move(s![..;2]);
    let p = array![0., pad, 0., pad, m, pad, -m].slice_move(s![..;-2]);
    assert_eq!(mae(&y, &p)?, m / 2.);
    assert!(mse(&y, &p).is_err());
    assert_eq!(rmse(&y, &p)?, m);

    let y = y.slice_move(s![..2]);
    let p = p.slice_move(s![..2]);
    assert_eq!(mae(&y, &p)?, m);
    assert!(rmse(&y, &p).is_err());
    for score in [mae, mse, rmse] {
        assert!(
            score(&array![m], &array![-m])
                .unwrap_err()
                .contains("overflow")
        );
    }
    Ok(())
}

#[test]
fn shape_and_nonfinite_errors_take_precedence_over_overflow() {
    for score in [mae, mse, rmse] {
        let shape = Err("expected two nonempty vectors of equal length");
        assert_eq!(score(&Vector::zeros(0), &Vector::zeros(0)), shape);
        assert_eq!(score(&array![f64::NAN], &Vector::zeros(2)), shape);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let y = array![f64::MAX, bad];
            let p = array![-f64::MAX, 0.];
            assert_eq!(score(&y, &p), Err("expected finite targets"));
            assert_eq!(score(&p, &y), Err("expected finite targets"));
        }
    }
}
