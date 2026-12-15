use crate::{Result, Vector};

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

pub(crate) fn check(w: Option<&Vector>, n: usize, rules: Rules) -> Result<f64> {
    let Some(w) = w else {
        return Ok(n as f64);
    };
    if w.len() != n
        || w.iter()
            .any(|v| !v.is_finite() || (!rules.negative && *v < 0.))
    {
        return Err(if rules.negative {
            "expected one finite weight per sample"
        } else {
            "expected one finite nonnegative weight per sample"
        });
    }
    if !rules.zero_mass && w.iter().all(|v| *v == 0.) {
        return Err(if rules.negative {
            "sample weights must not all be zero"
        } else {
            "sample weights must have positive mass"
        });
    }
    let total = w.sum();
    if rules.finite_total && !total.is_finite() {
        return Err("sample weight overflow");
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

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
