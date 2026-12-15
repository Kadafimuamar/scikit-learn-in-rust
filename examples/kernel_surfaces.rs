//! Export small Rust fits, not a discretized mesh. The browser can evaluate
//! each learned kernel expansion at any point, including the annotated probes.
use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    decomposition::KernelPCA,
    gaussian_process::GaussianProcessRegressor,
    kernel_ridge::{Kernel, KernelRidge},
    semi_supervised::{Affinity, LabelSpreading, UNLABELED},
    svm::OneClassSVM,
};

fn points(name: &str, x: &Matrix) {
    let rows: Vec<_> = x.rows().into_iter().map(|r| r.to_vec()).collect();
    println!("export const {name} = {rows:?};");
}

fn sigmoid_step() -> Result<()> {
    // Unit-square viewer coordinates span sensor values from -0.5 to 2.5.
    let probes = array![
        [0.55, 0.75],
        [0.72, 0.2],
        [0.16, 0.84],
        [0.52, 0.45],
        [0.27, 0.18]
    ];
    points("sigmoidChecks", &probes);
    let q = probes.mapv(|v| 3. * v - 0.5);
    let solver = OneClassSVM::new(0.5).with_kernel(Kernel::Sigmoid {
        gamma: 0.5,
        coef0: 0.,
    });
    println!("export const sigmoidFits = [");
    for i in 0..=20 {
        let d = i as f64 / 10.;
        let fit = solver.fit(&array![[2., 0.], [1., d]])?;
        assert!(fit.model.status.converged);
        let mut weights = [0.; 2];
        for (&row, &a) in fit.model.support.iter().zip(&fit.model.dual_coef) {
            weights[row] = a;
        }
        println!(
            "[{d}, {weights:?}, {}, {:?}],",
            fit.offset(),
            fit.decision_function(&q)?.to_vec()
        );
    }
    println!("];");
    Ok(())
}

fn repeat_sensor() -> Result<()> {
    let probes = array![[0.5, 0.5], [1., 0.5], [0., 0.], [0.4, 0.7], [0.75, 0.5]];
    points("sensorChecks", &probes);
    let query = probes.mapv(|v| 4. * v - 2.);
    let model = GaussianProcessRegressor {
        alpha: 1.,
        optimize: false,
        ..Default::default()
    };
    println!("export const sensorFits = [");
    for n in 1..=15 {
        let fit = model.fit(&Matrix::zeros((n, 2)), &Vector::ones(n))?;
        let (mean, std) = fit.predict_std(&query)?;
        println!("[{}, {:?}],", mean[0], std.to_vec());
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    repeat_sensor()?;
    sigmoid_step()?;
    let x = array![
        [0.20, 0.15],
        [0.75, 0.20],
        [0.30, 0.76],
        [0.79, 0.68],
        [0.47, 0.41]
    ];
    let y = array![0.8, 0.3, 0.6, 0.9, 0.05];
    points("anchors", &x);
    println!("export const ridgeWeights = [");
    for gamma in 1..=40 {
        let fit = KernelRidge::new(0.05)
            .with_kernel(Kernel::Rbf(gamma as f64))
            .fit(&x, &y)?;
        println!("{:?},", fit.dual_coef.column(0).to_vec());
    }
    println!("];");

    let rings = Matrix::from_shape_fn((16, 2), |(i, j)| {
        let t = (i % 8) as f64 * std::f64::consts::FRAC_PI_4;
        let r = if i < 8 { [0.14, 0.12] } else { [0.42, 0.38] };
        0.5 + r[j] * [t.cos(), t.sin()][j]
    });
    points("rings", &rings);
    println!("export const axes = [");
    for gamma in 1..=40 {
        let fit = KernelPCA::new(1)
            .with_kernel(Kernel::Rbf(gamma as f64))
            .fit(&rings)?;
        let (coef, offset) = fit.projection_coefficients();
        // Eigenvectors are defined up to sign. Keep the rightmost anchor
        // negative to avoid a visual flip as gamma moves by one step.
        let sign = -fit.training_coordinates()[[8, 0]].signum();
        println!(
            "[{}, {:?}],",
            sign * offset[0],
            (&coef.column(0) * sign).to_vec()
        );
    }
    println!("];");
    let moons = Matrix::from_shape_fn((26, 2), |(i, j)| {
        let t = (i % 13) as f64 * std::f64::consts::PI / 12.;
        let v = [0.35 - 0.3 * t.cos(), 0.4 + 0.4 * t.sin()][j];
        if i < 13 { v } else { 1. - v }
    });
    let mut labels = Labels::from_elem(26, UNLABELED);
    labels[0] = 0;
    labels[13] = 1;
    points("moons", &moons);
    println!("export const diffusion = [");
    for gamma in (5..=200).step_by(5) {
        let fit = LabelSpreading {
            kernel: Affinity::Rbf(gamma as f64),
            alpha: 0.8,
            tol: 1e-9,
            max_iter: 500,
        }
        .fit(&moons, &labels)?;
        assert!(fit.converged);
        let probe = fit.predict_proba(&array![[0.61, 0.42]])?[[0, 1]];
        println!(
            "[{}, {:?}, {probe}],",
            fit.n_iter,
            fit.label_distributions().column(1).to_vec()
        );
    }
    println!("];");
    Ok(())
}
