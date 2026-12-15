use ndarray::ShapeBuilder;
use sklearn_rust::{
    Matrix, Vector, array,
    csr::Features,
    svm::{Kernel, OneClassSVM},
};

#[test]
fn rbf_boundary_mass_and_novelty() {
    let x = array![[-0.5], [0.5]];
    let sparse = Features::from(&x).to_csr().unwrap();
    let fit = OneClassSVM::new(0.5)
        .with_kernel(Kernel::Rbf(1.))
        .fit(&sparse)
        .unwrap();
    assert!(fit.model.status.converged);
    assert_eq!(fit.model.dual_coef, array![0.5, 0.5]);
    let rho = (1. + (-1_f64).exp()) / 2.;
    assert!((fit.offset() - rho).abs() < 1e-12);
    assert!(
        fit.decision_function(&x)
            .unwrap()
            .iter()
            .all(|d| d.abs() < 1e-12)
    );
    let query = array![[0.], [5.]];
    assert_eq!(fit.predict(&query).unwrap(), array![1, -1]);
    assert_eq!(
        fit.decision_function(&query).unwrap(),
        fit.score_samples(&query).unwrap() - rho
    );
}

#[test]
fn weighted_caps_saturation_and_duplicate_rows() {
    let x = array![[3.], [1.], [2.], [0.]];
    let weights = array![1., 0.5, 1.5, 0.];
    let mut model = OneClassSVM::new(0.5).with_kernel(Kernel::Linear);
    let fit = model.fit_with_sample_weight(&x, &weights).unwrap();
    assert_eq!(fit.model.support, [1, 2]);
    assert_eq!(fit.model.dual_coef, array![0.5, 1.]);
    assert_eq!(fit.offset(), 5.);
    model.nu = 1.;
    let full = model.fit_with_sample_weight(&x, &weights).unwrap();
    assert_eq!(full.model.dual_coef, array![1., 0.5, 1.5]);
    assert_eq!(full.offset(), 19.5);
    assert!(full.model.status.converged);
    let same = OneClassSVM::default()
        .fit(&array![[0.], [0.], [0.]])
        .unwrap();
    assert_eq!(same.offset(), 1.5);
    for nu in [0., 1.01, f64::NAN] {
        assert!(OneClassSVM::new(nu).fit(&x).is_err());
    }
}

#[test]
fn concave_sigmoid_step_uses_the_feasible_endpoint() -> sklearn_rust::Result<()> {
    let x = array![[2.], [1.]];
    let kernel = Kernel::Sigmoid {
        gamma: 0.5,
        coef0: 0.,
    };
    let gram = kernel.gram(&x)?;
    assert!(gram[[0, 0]] + gram[[1, 1]] < 2. * gram[[0, 1]]);
    let mut solver = OneClassSVM::default().with_kernel(kernel);
    solver.options.max_iter = 0;
    let start = solver.fit(&x)?;
    assert!(!start.model.status.converged);
    assert_eq!(start.model.status.n_iter, 0);
    assert_eq!(start.model.support, [0]);
    assert!(start.model.status.violation > 0.2);

    solver.options.max_iter = 2;
    let finish = solver.fit(&x)?;
    assert!(finish.model.status.converged);
    assert_eq!(finish.model.status.n_iter, 1);
    assert_eq!(finish.model.support, [1]);
    assert_eq!(finish.model.dual_coef, array![1.]);
    assert_eq!(finish.score_samples(&x)?, gram.column(1));
    assert_eq!(finish.predict(&x)?, array![1, -1]);
    assert!(finish.decision_function(&array![[1., 0.]]).is_err());
    assert!(finish.predict(&array![[f64::NAN]]).is_err());
    Ok(())
}

#[test]
fn sigmoid_preserves_weight_caps_and_sparse_row_ids_without_a_cache() -> sklearn_rust::Result<()> {
    let x = array![[0.], [2.], [1.]];
    let w = array![0., 1.5, 0.5];
    let sparse = Features::from(&x).to_csr()?;
    let mut solver = OneClassSVM::default().with_kernel(Kernel::Sigmoid {
        gamma: 0.5,
        coef0: 0.,
    });
    let cached = solver.fit_with_sample_weight(&x, &w)?;
    solver.options.cache_bytes = 0;
    let streamed = solver.fit_with_sample_weight(&sparse, &w)?;
    assert_eq!(streamed.model.support, [1, 2]);
    assert_eq!(streamed.model.dual_coef, array![0.5, 0.5]);
    assert_eq!(
        cached.decision_function(&sparse)?,
        streamed.decision_function(&x)?
    );
    assert_eq!(cached.offset(), streamed.offset());
    assert!(streamed.model.status.converged);
    for (gamma, coef0) in [(-1., 0.), (f64::NAN, 0.), (1., f64::INFINITY)] {
        assert!(
            solver
                .with_kernel(Kernel::Sigmoid { gamma, coef0 })
                .fit(&x)
                .is_err()
        );
    }
    solver.options.tol = 0.;
    assert!(solver.fit(&x).is_err());
    Ok(())
}

#[test]
fn weighted_sigmoid_triangle_matches_cached_rows_at_each_budget() -> sklearn_rust::Result<()> {
    let x = Matrix::from_shape_fn((29, 5), |(i, j)| ((17 * i + 13 * j) % 31) as f64 / 30.);
    let columns = Matrix::from_shape_fn(x.dim().f(), |index| x[index]);
    let csr = Features::from(&x).to_csr()?;
    let weights = Vector::from_shape_fn(29, |i| (i % 7) as f64 / 5.);
    let mut solver = OneClassSVM::new(0.47).with_kernel(Kernel::Sigmoid {
        gamma: 0.32,
        coef0: -0.2,
    });
    // The initial point includes a fractional row. Compare the offset
    // before any updates, after one pair and after convergence.
    for budget in [0, 1, 500] {
        solver.options.max_iter = budget;
        solver.options.cache_bytes = usize::MAX;
        let cached = solver.fit_with_sample_weight(&x, &weights)?;
        assert_eq!(cached.model.status.converged, budget == 500);
        let expected = cached.decision_function(&x)?;
        let row_bytes = weights.iter().filter(|&&w| w > 0.).count() * size_of::<f32>();
        for (features, cache) in [
            (Features::from(&x), 0),
            (Features::from(&columns), row_bytes),
            (Features::from(&csr), 2 * row_bytes),
        ] {
            solver.options.cache_bytes = cache;
            let fit = solver.fit_with_sample_weight(features, &weights)?;
            assert_eq!(fit.model.support, cached.model.support);
            assert_eq!(fit.model.dual_coef, cached.model.dual_coef);
            assert_eq!(fit.offset(), cached.offset());
            assert_eq!(fit.model.status.violation, cached.model.status.violation);
            assert_eq!(fit.decision_function(features)?, expected);
        }
    }
    Ok(())
}
