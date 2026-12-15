use sklearn_rust::{
    Matrix, Result, array,
    csr::Features,
    manifold::{DistanceMetric, TSNE, TsneInit, TsneMethod, trustworthiness},
};

#[test]
fn gaps_and_unsummed_suffixes_leave_the_same_neighbor_probabilities() -> Result<()> {
    let x = Matrix::from_shape_fn((103, 9), |(i, j)| {
        if j > 0 && (i * 7 + j * 13) % 11 < 6 {
            0.
        } else {
            ((i * 17 + j * 41 + 1) as f64).sin()
        }
    });
    let csr = Features::from(&x).to_csr()?;
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Minkowski(1.5),
        DistanceMetric::Cosine,
    ] {
        for method in [TsneMethod::Exact, TsneMethod::BarnesHut { angle: 0.5 }] {
            let cfg = TSNE {
                metric,
                method,
                perplexity: 6.,
                ..TSNE::new(2)
            };
            let dense = cfg.joint_probabilities(&x)?.into_parts();
            let sparse = cfg.joint_probabilities(&csr)?.into_parts();
            assert_eq!(dense.0, sparse.0);
            assert_eq!(dense.1, sparse.1);
            assert_eq!(dense.2.len(), sparse.2.len());
            for (a, b) in dense.2.iter().zip(sparse.2) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{metric:?} {method:?}: {a} vs {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn affinities_have_unit_mass_and_survive_large_distance_offsets() -> Result<()> {
    let x = Matrix::from_shape_fn((90, 3), |(i, j)| 1e4 * ((i * 11 + j * 3) as f64).cos());
    let csr = Features::from(&x).to_csr()?;
    let cfg = TSNE {
        perplexity: 4.,
        ..Default::default()
    };
    let p = cfg.joint_probabilities(&csr)?;
    assert!(p.nnz() <= 2 * 90 * 13);
    let a = p.to_dense();
    assert_eq!(a, a.t());
    assert!(a.diag().iter().all(|&v| v == 0.));
    assert!((a.sum() - 1.).abs() < 1e-12);
    let duplicates = cfg.joint_probabilities(&Matrix::zeros((7, 2)))?.to_dense();
    assert!((duplicates[[1, 0]] - 1. / 42.).abs() < 1e-14);
    Ok(())
}

#[test]
fn exact_and_sparse_optimizers_preserve_local_neighborhoods() -> Result<()> {
    let x = Matrix::from_shape_fn((72, 4), |(i, j)| {
        let offset = if i % 4 == j { 6. } else { 0. };
        offset + (i as f64 * 0.29 + j as f64).sin() + 0.1 * ((i * 43 + j * 7) as f64).cos()
    });
    let csr = Features::from(&x).to_csr()?;
    for method in [TsneMethod::Exact, TsneMethod::BarnesHut { angle: 0.5 }] {
        let cfg = TSNE {
            perplexity: 7.,
            method,
            seed: 18,
            max_iter: 450,
            init: TsneInit::Random,
            ..Default::default()
        };
        let fit = cfg.fit(&csr)?;
        let score = trustworthiness(&x, &fit.embedding, 5, DistanceMetric::Euclidean)?;
        assert!(score > 0.93, "{method:?} {score}");
        assert!(fit.kl_divergence < 0.6 && fit.kl_divergence >= 0.);
        assert_eq!(fit.learning_rate, 50.);
        assert!(fit.iterations <= 450);
    }
    Ok(())
}

#[test]
fn dense_precomputed_and_different_worker_counts_agree() -> Result<()> {
    let x = Matrix::from_shape_fn((136, 1), |(i, _)| (i * i + i) as f64);
    let d = Matrix::from_shape_fn((136, 136), |(i, j)| (x[[i, 0]] - x[[j, 0]]).abs());
    let cfg = TSNE {
        min_grad_norm: 1e6,
        perplexity: 8.,
        init: TsneInit::Random,
        seed: 103,
        ..Default::default()
    };
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let a = single.install(|| cfg.fit(&x))?;
    let b = TSNE {
        metric: DistanceMetric::Precomputed,
        ..cfg
    }
    .fit(&d)?;
    assert_eq!(a.embedding, b.embedding);
    assert_eq!(a.iterations, 100);
    assert_eq!(trustworthiness(&d, &x, 4, DistanceMetric::Precomputed)?, 1.);
    assert!(trustworthiness(&x, &x, 68, DistanceMetric::Euclidean).is_err());
    assert!(TSNE::default().fit(&array![[1., 2.], [3., 4.]]).is_err());
    Ok(())
}
