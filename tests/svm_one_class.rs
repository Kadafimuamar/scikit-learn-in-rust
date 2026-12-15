use sklearn_rust::{
    array,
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
