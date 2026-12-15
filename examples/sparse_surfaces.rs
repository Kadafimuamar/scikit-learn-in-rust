//! Learn image patterns, find thermal signals and compress sparse word counts.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, array,
    csr::Features,
    decomposition::{DictionaryLearning, DictionaryMethod, PCA, SparseCoding, SparsePCA},
};

const CHECKS: [[usize; 2]; 5] = [[5, 21], [9, 14], [16, 16], [23, 9], [26, 24]];
const WIDTH: usize = 33;
const CELLS: usize = WIDTH * WIDTH;

fn position(j: usize) -> (f64, f64) {
    ((j % WIDTH) as f64 / 32., (j / WIDTH) as f64 / 32.)
}

fn image() -> Result<()> {
    // Five brush marks at three different exposures. Neither their
    // identities nor the mixture in the query is supplied to the fit.
    let marks = Matrix::from_shape_fn((5, CELLS), |(i, j)| {
        let (x, y) = position(j);
        let bell = |v: f64, w: f64| (-0.5 * (v / w).powi(2)).exp();
        match i {
            0 => bell((x - 0.31).hypot(y - 0.63) - 0.195, 0.044),
            1 => bell(x - 0.72, 0.085) * bell(y - 0.28, 0.11),
            2 => bell(y - 0.18 - 0.11 * (6. * x).sin(), 0.043) * bell(x - 0.29, 0.17),
            3 => bell(x - 0.83 + 0.16 * (y - 0.65), 0.044) * bell(y - 0.72, 0.13),
            _ => bell(x - 0.31, 0.042) * bell(y - 0.63, 0.042),
        }
    });
    let train = Matrix::from_shape_fn((15, CELLS), |(i, j)| {
        (0.6 + 0.23 * (i / 5) as f64) * marks[[i % 5, j]]
    });
    let cfg = DictionaryLearning {
        alpha: 0.18,
        method: DictionaryMethod::CoordinateDescent,
        max_iter: 30,
        ..DictionaryLearning::new(5)
    };
    let model = cfg.fit(&train)?;
    let query = array![[0.68, 1., 0.46, 0.57, 0.83]].dot(&marks);
    let atoms: Vec<_> = model
        .components()
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect();
    println!("export const brushMarks={}, brushFits=[", json!(atoms));
    for budget in 1..=5 {
        let cfg = SparseCoding {
            n_nonzero_coefs: Some(budget),
            ..Default::default()
        };
        let z = cfg.transform(&query, model.components())?;
        let recovered = cfg.inverse_transform(&z, model.components())?;
        let rmse = ((&recovered - &query).mapv(|v| v * v).sum() / CELLS as f64).sqrt();
        let values = CHECKS.map(|[x, y]| recovered[[0, y * WIDTH + x]]);
        println!("{},", json!([z.row(0).to_vec(), rmse, values]));
    }
    println!("];");
    Ok(())
}

fn heat() -> Result<()> {
    // Each column is a thermometer. Two vents respond strongly to the
    // same cycle. The rest of the roof warms and cools more weakly.
    let x = Matrix::from_shape_fn((16, CELLS), |(i, j)| {
        let (x, y) = position(j);
        let t = std::f64::consts::TAU * i as f64 / 16.;
        let west = (-38. * ((x - 0.25).powi(2) + 0.53 * (y - 0.625).powi(2))).exp();
        let east = (-30. * (0.57 * (x - 0.72).powi(2) + (y - 0.28).powi(2))).exp();
        let ambient = 0.13 * (1. + (5. * x - 8. * y).cos());
        18. + 2. * y
            + t.sin() * (1.23 * west + 0.84 * east + ambient)
            + 0.08 * (2. * t + 7. * x + y).cos()
    });
    println!("export const thermalFits=[");
    for step in 0..=16 {
        let cfg = SparsePCA {
            alpha: step as f64 * 0.2,
            method: DictionaryMethod::CoordinateDescent,
            max_iter: 12,
            ..SparsePCA::new(1)
        };
        let model = cfg.fit(&x)?;
        let axis = model.components().row(0);
        let nonzero: Vec<_> = axis
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v != 0.).then_some((i, v.abs())))
            .collect();
        let values = CHECKS.map(|[x, y]| axis[y * WIDTH + x].abs());
        // Use unnormalized weights in the numerical probes. The viewer
        // divides by the largest loading to preserve detail at each step.
        let residual = &x - model.inverse_transform(&model.transform(&x)?)?;
        let rmse = (residual.mapv(|v| v * v).sum() / x.len() as f64).sqrt();
        println!("{},", json!([nonzero, rmse, values]));
    }
    println!("];");
    Ok(())
}

// Add notes containing neither tracked word. Only the first two rows
// have stored counts. The others still change the mean and leading axis.
fn blank_notes() -> Result<()> {
    let checks = [
        [0., 0.],
        [1., 1.],
        [1., 0.],
        [0., 1.],
        [0.5, 0.5],
        [0.25, 0.75],
    ];
    let query = Matrix::from_shape_fn((checks.len(), 2), |(i, j)| checks[i][j] * [4., 3.][j]);
    let csr = Features::from(&query).to_csr()?;
    println!("export const noteChecks={}, centeredFits=[", json!(checks));
    for extra in 0..=18 {
        let mut train = Matrix::zeros((2 + extra, 2));
        train[[0, 0]] = 4.;
        train[[1, 1]] = 3.;
        let fit = PCA::new(1).fit_matrix(&Features::from(&train).to_csr()?)?;
        let z = fit.transform(&csr)?;
        let residuals = &query - &fit.inverse_transform(&z)?;
        let errors: Vec<_> = residuals.rows().into_iter().map(|r| r.dot(&r)).collect();
        println!(
            "{},",
            json!([
                fit.mean().to_vec(),
                fit.components().row(0).to_vec(),
                z[[0, 0]],
                errors
            ])
        );
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "export const sparseChecks={};",
        json!(CHECKS.map(|p| p.map(|v| v as f64 / 32.)))
    );
    image()?;
    heat()?;
    blank_notes()
}
