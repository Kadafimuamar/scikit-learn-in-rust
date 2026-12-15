//! Ordered labels can be delayed even when features arrive one by one.
//! The immediate learner only checks state *after* scoring each group.
use super::{RATE, SHIFT, Signal, WARMUP, regressor};
use anyhow::{Error, Result, ensure};
use sklearn_rust::{Matrix, Vector};

pub const SCHEDULES: [(usize, usize); 5] = [(1, 1), (8, 8), (64, 64), (64, 32), (256, 256)];

pub struct Trial {
    pub forecasts: Vec<(f64, f64)>,
    pub missing_labels: usize,
    pub deliveries: usize,
}

pub fn simulate(seed: u64, batch: usize, first: usize) -> Result<Trial> {
    ensure!(
        (1..=batch).contains(&first) && batch <= 256,
        "invalid delivery schedule"
    );
    let mut stream = Signal::with_seed(seed);
    let (x, y) = stream.draw();
    let mut immediate = regressor(RATE).partial_fit_one(&x, y).map_err(Error::msg)?;
    for _ in 1..WARMUP {
        let (x, y) = stream.draw();
        immediate.partial_fit_one(&x, y).map_err(Error::msg)?;
    }
    let mut model = immediate.clone();
    let mut result = Trial {
        forecasts: Vec::with_capacity(2 * SHIFT - WARMUP),
        missing_labels: 0,
        deliveries: 0,
    };
    let mut seen = WARMUP;
    while seen < 2 * SHIFT {
        let n = (if seen == WARMUP { first } else { batch }).min(2 * SHIFT - seen);
        let mut features = Matrix::zeros((n, 2));
        let mut labels = Vector::zeros(n);
        let mut stored = Vec::with_capacity(n);
        for i in 0..n {
            let (row, target) = stream.draw();
            stored.push(model.predict_one(&row).map_err(Error::msg)?);
            // Relative to immediate delivery, the preceding predictions
            // in this group have not supplied their labels yet.
            result.missing_labels += seen + i - model.samples_seen();
            features[[i, 0]] = row[0];
            features[[i, 1]] = row[1];
            labels[i] = target;
        }
        // Match saved predictions to answers before either learner advances.
        result
            .forecasts
            .extend(stored.into_iter().zip(labels.iter().copied()));
        model
            .partial_fit(&features, &labels, None)
            .map_err(Error::msg)?;
        for (row, &label) in features.rows().into_iter().zip(&labels) {
            immediate.partial_fit_one(row, label).map_err(Error::msg)?;
        }
        seen += n;
        ensure!(
            model.samples_seen() == seen
                && immediate.samples_seen() == seen
                && model.coef == immediate.coef
                && model.intercept == immediate.intercept,
            "ordered SGD state mismatch at delivery after row {seen}"
        );
        result.deliveries += 1;
    }
    Ok(result)
}
