//! Compare the original batch reductions with checked native scores.
//! Use SKLEARN_PROFILE_PAIRS=1 to print every measurement and control.
mod online_profile;

use sklearn_rust::{
    Result, Vector,
    metrics::native::{mean_absolute_error, mean_squared_error, root_mean_squared_error},
};
use std::{hint::black_box, time::Instant};

type Score = fn(&Vector, &Vector) -> Result<f64>;
const ROWS: usize = 262_144;
const PASSES: usize = 32;

// Preserve the earlier validation and reduction order on each trial.
fn original<const SQUARED: bool, const ROOT: bool>(y: &Vector, p: &Vector) -> Result<f64> {
    if y.is_empty() || y.len() != p.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    if y.iter().chain(p).any(|v| !v.is_finite()) {
        return Err("expected finite targets");
    }
    let mean = y
        .iter()
        .zip(p)
        .map(|(a, b)| {
            if SQUARED {
                (a - b).powi(2)
            } else {
                (a - b).abs()
            }
        })
        .sum::<f64>()
        / y.len() as f64;
    Ok(if ROOT { mean.sqrt() } else { mean })
}

fn main() -> Result<()> {
    // Repeat the 35 adjacent pairs, never joining the end to the start.
    let levels = include_str!("../cli/examples/traffic.csv")
        .lines()
        .skip(1)
        .map(|line| {
            line.split_once(',')
                .ok_or("need timestamp and value")?
                .1
                .parse::<f64>()
                .map_err(|_| "expected a traffic level")
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(levels.len(), 36);
    let actual = Vector::from_shape_fn(ROWS, |i| levels[i % 35 + 1]);
    let prior = Vector::from_shape_fn(ROWS, |i| levels[i % 35]);
    let methods: [(&str, Score, Score); 3] = [
        ("MAE", original::<false, false>, mean_absolute_error),
        ("MSE", original::<true, false>, mean_squared_error),
        ("RMSE", original::<true, true>, root_mean_squared_error),
    ];
    for (name, a, b) in methods {
        let expected = a(&actual, &prior)?;
        assert_eq!(expected, b(&actual, &prior)?);
        println!("Batch {name} · {ROWS} traffic pairs · {PASSES} passes · {expected:.9}");
        online_profile::paired("direct", "checked", |candidate| {
            let score = black_box(if candidate { b } else { a });
            let mut value = 0.;
            let start = Instant::now();
            for _ in 0..PASSES {
                value = black_box(score(black_box(&actual), black_box(&prior))?);
            }
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(value, expected);
            Ok(elapsed as f64 / (PASSES * ROWS) as f64)
        })?;
    }
    Ok(())
}
