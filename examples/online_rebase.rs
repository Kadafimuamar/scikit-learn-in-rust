//! `RAYON_NUM_THREADS=1 cargo run --locked --release --example online_rebase`
//!
//! Only the scaler learns from the stream. Rebasing keeps the fitted prediction
//! fixed; it does not reproduce future optimizer steps in the old coordinates.
use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{LinearModel, LinearRegression},
    preprocessing::StandardScaler,
};
use std::{hint::black_box, time::Instant};

fn grid_errors() -> Result<()> {
    let train = array![[0., 1.], [2., 0.], [1., 4.], [3., 2.], [4., -1.]];
    let targets = train.dot(&array![1.5, -2.]) + 3.;
    let mut scaler = StandardScaler::fit(&train)?;
    let frozen = LinearRegression.fit(&scaler.transform(&train)?, &targets)?;
    // Fractional coordinates keep this grid separate from all observed rows.
    let grid = Matrix::from_shape_fn((21 * 21, 2), |(i, j)| {
        let index = if j == 0 { i % 21 } else { i / 21 };
        index as f64 - 9.75
    });
    let baseline = frozen.predict(&scaler.transform(&grid)?)?;
    let stream = array![
        [7., -3.],
        [90., -40.],
        [110., -30.],
        [95., -45.],
        [80., -50.]
    ];
    let mut snapshot = frozen.clone();
    for row in stream.rows() {
        let mut next = scaler.clone();
        next.partial_fit_one(row)?;
        snapshot = scaler.rebase_linear_model(&snapshot, &next)?;
        scaler = next;
    }
    let standardized = scaler.transform(&grid)?;
    let error = |model: &LinearModel| -> Result<f64> {
        let delta = model.predict(&standardized)? - &baseline;
        assert!(delta.iter().all(|v| v.is_finite()));
        Ok(delta.iter().fold(0_f64, |max, v| max.max(v.abs())))
    };
    let naive = error(&frozen)?;
    let converted = error(&snapshot)?;
    assert!(naive > 1. && converted < 1e-10);
    println!(
        "{} updates, {} held-out points: max absolute prediction shift, unchanged weights {naive:.6}, rebased {converted:.3e}",
        stream.nrows(),
        grid.nrows()
    );
    Ok(())
}

fn measure(width: usize) -> Result<()> {
    let history = Matrix::from_shape_fn((4, width), |(i, j)| (i * (1 + j % 7)) as f64 - 3.);
    let old = StandardScaler::fit(&history)?;
    let mut next = old.clone();
    let row = Vector::from_shape_fn(width, |j| 25. + (j % 19) as f64);
    next.partial_fit_one(row.view())?;
    let model = LinearModel {
        coef: Vector::from_shape_fn(width, |j| ((j % 13) as f64 - 5.) / width as f64),
        intercept: -0.5,
    };
    let converted = old.rebase_linear_model(&model, &next)?;
    let before = model.predict_one(old.transform_one(row.view())?.view())?;
    let after = converted.predict_one(next.transform_one(row.view())?.view())?;
    assert!((before - after).abs() < 1e-10);

    // Time only the conversion, including allocation and drop of the snapshot.
    let calls = (1 << 20) / width;
    let mut times = [0.; 9];
    for ns in &mut times {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(old.rebase_linear_model(black_box(&model), &next)?);
        }
        *ns = start.elapsed().as_secs_f64() * 1e9 / calls as f64;
    }
    times.sort_unstable_by(f64::total_cmp);
    println!(
        "{width} features, {calls} conversions × {} repeats: median {:.1} ns/conversion [Q1 {:.1}, Q3 {:.1}]",
        times.len(),
        times[4],
        times[2],
        times[6]
    );
    Ok(())
}

fn main() -> Result<()> {
    grid_errors()?;
    measure(8)?;
    measure(4096)
}
