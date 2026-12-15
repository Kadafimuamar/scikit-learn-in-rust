//! Test the exact upper limit without representing a mean or taking a root.
//! Work in multiples of 2^-1074 for magnitudes, 2^-2148 for squares.
use super::{Loss, Vector};

// A finite binary64 is m * 2^e units, with |m| < 2^53 and e <= 2045.
fn parts(value: f64) -> (i128, usize) {
    let bits = value.abs().to_bits();
    let exponent = (bits >> 52) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let m = i128::from(fraction | (u64::from(exponent != 0) << 52));
    (
        if value.is_sign_negative() { -m } else { m },
        exponent.saturating_sub(1),
    )
}

// Each coefficient (including 2ab) needs at most 107 bits. A shift
// within a digit adds at most 19 more. Split before adding: even four
// contributions per row for 2^64 rows fit comfortably in an i128 digit.
const BITS: usize = 20;
const BASE: i128 = 1 << BITS;
const DIGITS: usize = (2 * 2045 + 107_usize).div_ceil(BITS);

#[cold]
pub(super) fn exceeded(loss: Loss, actual: &Vector, predicted: &Vector) -> bool {
    let mut digits = [0_i128; DIGITS];
    let mut add = |m: i128, shift: usize| {
        let mut coefficient = m << (shift % BITS);
        let mut i = shift / BITS;
        while coefficient != 0 {
            digits[i] += coefficient % BASE;
            coefficient /= BASE;
            i += 1;
        }
    };
    let (max, e) = parts(f64::MAX);
    for (&a, &b) in actual.iter().zip(predicted) {
        let (x, i) = parts(a);
        let (y, j) = parts(b);
        if loss == Loss::Mae {
            let sign = if a < b { -1 } else { 1 };
            add(sign * x, i);
            add(-sign * y, j);
            add(-max, e);
        } else {
            // Expand before subtracting so each product fits in i128.
            add(x * x, 2 * i);
            add(-2 * x * y, i + j);
            add(y * y, 2 * j);
            if loss == Loss::Mse {
                add(-max, e + 1074);
            } else {
                add(-max * max, 2 * e);
            }
        }
    }

    // Euclidean division leaves all low digits nonnegative. The final
    // signed carry distinguishes a negative total even after cancellation.
    let mut carry = 0;
    let mut nonzero = false;
    for digit in digits {
        let value = digit + carry;
        nonzero |= value.rem_euclid(BASE) != 0;
        carry = value.div_euclid(BASE);
    }
    carry > 0 || (carry == 0 && nonzero)
}
