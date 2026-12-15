use crate::{Result, Vector, array_all};

#[derive(Clone, Copy)]
pub(crate) struct Rules {
    pub negative: bool,
    pub zero_mass: bool,
    pub finite_total: bool,
}

impl Rules {
    pub const POSITIVE: Self = Self {
        negative: false,
        zero_mass: false,
        finite_total: false,
    };
    pub const FINITE_MASS: Self = Self {
        finite_total: true,
        ..Self::POSITIVE
    };
}

// Specialize at each call site. A caller that ignores the total and does
// not require finite mass can skip the reduction altogether.
#[inline]
pub(crate) fn check(w: Option<&Vector>, n: usize, rules: Rules) -> Result<f64> {
    let Some(w) = w else {
        return Ok(n as f64);
    };
    if w.len() != n || !array_all(w.view(), |v| v.is_finite() & (rules.negative | (v >= 0.))) {
        return Err(if rules.negative {
            "expected one finite weight per sample"
        } else {
            "expected one finite nonnegative weight per sample"
        });
    }
    let total = w.sum();
    if rules.finite_total && !total.is_finite() {
        return Err("sample weight overflow");
    }
    // For signed weights, cancellation is valid. Only reject a vector
    // consisting entirely of positive and negative zeros.
    let all_zero = || {
        if rules.finite_total && !rules.negative {
            total == 0.
        } else {
            array_all(w.view(), |v| v == 0.)
        }
    };
    if !rules.zero_mass && all_zero() {
        return Err(if rules.negative {
            "sample weights must not all be zero"
        } else {
            "sample weights must have positive mass"
        });
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn signed_cancellation_differs_from_all_zero_even_in_strided_inputs() {
        let signed = Rules {
            negative: true,
            ..Rules::POSITIVE
        };
        let mut w = Vector::from_elem(1031, f64::NAN);
        w.slice_mut(ndarray::s![..;2]).fill(-0.);
        w[0] = 2.;
        w[1030] = -2.;
        let w = w.slice_move(ndarray::s![..;-2]);
        for mut input in [w.to_owned(), w] {
            let n = input.len();
            assert_eq!(check(Some(&input), n, signed), Ok(0.));
            assert!(check(Some(&input), n, Rules::POSITIVE).is_err());
            input[0] = 0.;
            assert_eq!(check(Some(&input), n, Rules::FINITE_MASS), Ok(2.));
            input[n - 1] = -0.;
            assert!(check(Some(&input), n, signed).is_err());
            input[n - 1] = f64::INFINITY;
            assert!(check(Some(&input), n, signed).is_err());
        }
    }

    #[test]
    fn rules_select_which_weights_are_rejected() {
        let signed = Rules {
            negative: true,
            ..Rules::POSITIVE
        };
        let streaming = Rules {
            zero_mass: true,
            ..Rules::POSITIVE
        };
        assert_eq!(check(None, 3, Rules::FINITE_MASS), Ok(3.));
        for w in [
            array![1., 1.],
            array![1., f64::NAN, 1.],
            array![1., f64::INFINITY, 1.],
            array![1., -1., 1.],
        ] {
            assert_eq!(
                check(Some(&w), 3, Rules::POSITIVE),
                Err("expected one finite nonnegative weight per sample")
            );
        }
        let zeros = array![0., 0., 0.];
        assert_eq!(
            check(Some(&zeros), 3, Rules::POSITIVE),
            Err("sample weights must have positive mass")
        );
        assert_eq!(check(Some(&zeros), 3, streaming), Ok(0.));
        assert_eq!(
            check(Some(&zeros), 3, signed),
            Err("sample weights must not all be zero")
        );
        assert_eq!(check(Some(&array![0., -2., 0.]), 3, signed), Ok(-2.));
        assert_eq!(
            check(Some(&array![0., f64::NAN, 0.]), 3, signed),
            Err("expected one finite weight per sample")
        );
        let huge = array![f64::MAX, f64::MAX, 0.];
        assert_eq!(check(Some(&huge), 3, Rules::POSITIVE), Ok(f64::INFINITY));
        assert_eq!(
            check(Some(&huge), 3, Rules::FINITE_MASS),
            Err("sample weight overflow")
        );
        assert_eq!(
            check(Some(&array![0., 5e-324, 0.]), 3, Rules::FINITE_MASS),
            Ok(5e-324)
        );
    }
}
