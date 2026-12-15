use sklearn_rust::cluster::{AffinityPropagation, Preference};
use sklearn_rust::{
    cluster::{
        BisectingKMeans, BisectingStrategy, CentroidInit, DBSCAN, KMeans, MeanShift,
        MiniBatchKMeans, estimate_bandwidth, get_bin_seeds,
    },
    csr::Features,
    *,
};

#[test]
fn radius_includes_boundary_and_border_does_not_join_components() -> Result<()> {
    // The first sample borders both clusters but has only three neighbors.
    let x = array![
        [0.],
        [1.],
        [1.5],
        [1.5],
        [1.5],
        [-1.],
        [-1.5],
        [-1.5],
        [-1.5],
        [12.]
    ];
    let fit = DBSCAN::new(1.).with_min_samples(4).fit(&x)?;
    assert_eq!(fit.labels, array![0, 0, 0, 0, 0, 1, 1, 1, 1, -1]);
    assert_eq!(fit.n_clusters, 2);
    assert_eq!(fit.core_sample_indices, (1..9).collect::<Vec<_>>());
    assert_eq!(fit.components.dim(), (8, 1));
    let none = DBSCAN::new(0.1).fit(&x)?;
    assert_eq!(none.n_clusters, 0);
    assert_eq!(none.components.dim(), (0, 1));
    Ok(())
}

#[test]
fn inhibitory_weight_and_extreme_geometry() -> Result<()> {
    let x = array![[0., 0.], [3., 4.], [100., 0.]];
    let cfg = DBSCAN::new(5.).with_min_samples(2);
    assert_eq!(cfg.fit_predict(&x)?, array![0, 0, -1]);
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &array![2., -1., 3.])?.labels,
        array![-1, -1, 0]
    );
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &array![0., 0., 0.]).err(),
        Some("sample weights must not all be zero")
    );
    for scale in [1e-200, 1e200] {
        let q = array![[0., 0.], [scale, scale]];
        assert_eq!(
            DBSCAN::new(scale).with_min_samples(2).fit_predict(&q)?,
            array![-1, -1]
        );
    }
    assert!(DBSCAN::new(0.).fit(&x).is_err());
    Ok(())
}

#[test]
fn separated_clouds_and_degenerate_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    let m = KMeans::new(2).fit(&x)?;
    assert_eq!(m.inertia, 4.);
    assert_eq!(m.labels[0], m.labels[1]);
    assert_ne!(m.labels[0], m.labels[2]);
    assert_eq!(m.labels, m.predict(&x)?);
    let same = Matrix::ones((5, 2));
    assert_eq!(KMeans::new(3).fit(&same)?.inertia, 0.);
    assert!(KMeans::new(0).fit(&x).is_err());
    Ok(())
}

#[test]
fn kmeans_rejects_seeds_that_do_not_fit_in_32_bits() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    // 1 << 32 used to fold onto seed 1, so distinct seeds gave one model.
    for seed in [1_u64 << 32, (1_u64 << 32) | 1, u64::MAX] {
        let cfg = KMeans {
            seed,
            ..KMeans::new(2)
        };
        assert_eq!(cfg.fit(&x).err(), Some("expected 32-bit seed"));
    }
    let cfg = KMeans {
        seed: u64::from(u32::MAX),
        ..KMeans::new(2)
    };
    assert_eq!(cfg.fit(&x)?.inertia, 4.);
    Ok(())
}

#[test]
fn lloyd_matches_strided_search_through_reassignments_and_ties() -> Result<()> {
    for p in [1, 2, 3, 7] {
        let x = Matrix::from_shape_fn((2049, p), |(i, j)| {
            1e10 + ((i * (3 + j) + 11 * j) % 53) as f64
        });
        let strided = x.t().as_standard_layout().into_owned().reversed_axes();
        let init = CentroidInit::Centers(x.select(Axis(0), &[0, 1, 2]));
        let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 7) as f64);
        for max_iter in [1, 100] {
            let cfg = KMeans {
                max_iter,
                ..KMeans::new(3)
            };
            let fit = |data: &Matrix| cfg.fit_with_options(data, Some(&weights), &init, None, 0.);
            let mut model = fit(&x)?;
            let reference = fit(&strided)?;
            assert_eq!(model.centers, reference.centers);
            assert_eq!(model.iterations, reference.iterations);
            assert_eq!(model.inertia, reference.inertia);
            assert_eq!(model.labels, model.predict(&x)?);
            assert_eq!(model.labels, model.predict(&strided)?);
            assert_eq!(model.labels, reference.labels);
            model.centers.row_mut(0).fill(1e10);
            model.centers.row_mut(1).fill(1e10 + 2.);
            model.centers.row_mut(2).fill(1e10 + 3.);
            assert_eq!(
                model.predict(&Matrix::from_elem((1, p), 1e10 + 1.))?,
                array![0]
            );
            assert!(model.predict(&Matrix::from_elem((1, p), f64::MAX)).is_err());
        }
    }
    Ok(())
}

#[test]
fn weighted_lloyd_repairs_empty_centers_and_scores_held_out_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.], [100., 100.]];
    let weights = array![1., 3., 3., 1., 0.];
    let sparse = Features::from(&x).to_csr()?;
    let init = CentroidInit::Centers(Matrix::zeros((2, 2)));
    let fit = KMeans::new(2).fit_with_options(&sparse, Some(&weights), &init, None, 0.)?;
    assert_eq!(fit.centers, array![[0., 1.5], [8., 0.5]]);
    assert_eq!(fit.inertia, 6.);
    assert_eq!(fit.score_with_sample_weight(&x, &weights)?, -6.);
    let query = array![[0., 0.5], [8., 2.5]];
    assert_eq!(fit.predict(&query)?, array![0, 1]);
    assert_eq!(fit.score(&query)?, -5.);
    assert_eq!(fit.transform(&query)?.diag(), array![1., 2.]);
    Ok(())
}

#[test]
fn partial_fit_matches_weighted_means_and_rejects_bad_batches_atomically() -> Result<()> {
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0., 0.], [8., 0.]]),
        reassignment_ratio: 0.,
        ..MiniBatchKMeans::new(2)
    };
    let a = array![[0., 1.], [2., 1.], [7., 0.], [9., 0.]];
    let mut model = cfg.partial_fit_with_sample_weight(&a, &array![1., 3., 1., 1.])?;
    assert_eq!(model.centers(), &array![[1.5, 1.], [8., 0.]]);
    let b = Features::from(&array![[3., 0.]]).to_csr()?;
    model.partial_fit_with_sample_weight(&b, &array![2.])?;
    assert_eq!(model.count(), 5);
    assert_eq!(model.n_steps, 2);
    assert_eq!(model.counts(), &array![6., 2.]);
    assert_eq!(model.centers(), &array![[2., 2. / 3.], [8., 0.]]);
    assert_eq!(model.labels.as_ref(), Some(&array![0]));
    assert_eq!(
        model.inertia,
        Some(-model.score_with_sample_weight(&b, &array![2.])?)
    );
    let before = model.centers().clone();
    assert!(model.partial_fit(&array![[1.]]).is_err());
    assert!(model.partial_fit(&array![[f64::MAX, 0.]]).is_err());
    assert!(
        model
            .partial_fit_with_sample_weight(&a, &array![1., -1., 1., 2.])
            .is_err()
    );
    assert_eq!(model.n_steps, 2);
    assert_eq!(model.centers(), &before);
    assert_eq!(model.counts(), &array![6., 2.]);
    Ok(())
}

#[test]
fn mini_batches_are_seeded_and_use_all_steps_without_early_stopping() -> Result<()> {
    let x = Matrix::from_shape_fn((173, 8), |(i, j)| {
        if i % 3 == j {
            1. + (i % 11) as f64 / 100.
        } else {
            0.
        }
    });
    let w = Vector::from_shape_fn(173, |i| (i % 5) as f64);
    let sparse = Features::from(&x).to_csr()?;
    for init in [CentroidInit::Random, CentroidInit::KMeansPlusPlus] {
        let cfg = MiniBatchKMeans {
            init,
            n_init: Some(3),
            seed: 17,
            batch_size: 21,
            max_iter: 7,
            max_no_improvement: None,
            ..MiniBatchKMeans::new(3)
        };
        let a = cfg.fit_with_sample_weight(&x, &w)?;
        let b = cfg.fit_with_sample_weight(&sparse, &w)?;
        assert_eq!(a.n_steps, 7 * 173 / 21);
        assert_eq!(a.n_iter, Some(7));
        assert_eq!(a.centers(), b.centers());
        assert_eq!(a.counts(), b.counts());
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.labels.as_ref(), Some(&a.predict(&sparse)?));
        assert!((b.inertia.unwrap() + b.score_with_sample_weight(&x, &w)?).abs() < 1e-12);
        assert!(a.inertia.unwrap() < 0.6);
        let stream = MiniBatchKMeans {
            compute_labels: false,
            ..cfg
        }
        .partial_fit(&x)?;
        assert!(stream.inertia.is_none() && stream.labels.is_none());
    }
    Ok(())
}

#[test]
fn sparse_center_distance_keeps_small_unshared_coordinates() -> Result<()> {
    let x = array![[1e12, 1.], [1e12, 2.]];
    let query = Features::from(&array![[1e12, 0.]]).to_csr()?;
    let centers =
        KMeans::new(2).fit_with_options(&x, None, &CentroidInit::Centers(x.clone()), None, 0.)?;
    assert_eq!(centers.transform(&query)?, array![[1., 2.]]);
    assert_eq!(centers.predict(&query)?, array![0]);
    Ok(())
}

#[test]
fn bisecting_prediction_preserves_the_parent_decision() -> Result<()> {
    // Root centers 2 and 20 split at 11. After splitting the left child,
    // the flat nearest-center boundary between 4 and 20 would be at 12.
    let x = array![[0.], [0.], [4.], [4.], [20.], [20.]];
    let sparse = Features::from(&x).to_csr()?;
    for strategy in [
        BisectingStrategy::BiggestInertia,
        BisectingStrategy::LargestCluster,
    ] {
        let fit = BisectingKMeans {
            strategy,
            n_init: 4,
            ..BisectingKMeans::new(3)
        }
        .fit(&sparse)?;
        assert_eq!(fit.inertia, 0.);
        assert_eq!(fit.labels, fit.predict(&x)?);
        let test = Features::from(&array![[11.5]]).to_csr()?;
        assert_eq!(fit.predict(&test)?[0], fit.labels[4]);
        assert_eq!(fit.leaves.predict(&test)?[0], fit.labels[2]);
        assert_eq!(fit.score(&test)?, -7.5 * 7.5);
    }
    Ok(())
}

#[test]
fn bisections_use_weighted_child_means_and_allow_a_single_root() -> Result<()> {
    let x = array![[0.], [4.], [17.], [21.]];
    let root = BisectingKMeans::new(1).fit(&x)?;
    assert_eq!(root.centers, array![[10.5]]);
    assert_eq!(root.labels, Labels::zeros(4));
    let weights = array![3., 1., 1., 3.];
    let split = BisectingKMeans {
        init: CentroidInit::KMeansPlusPlus,
        ..BisectingKMeans::new(2)
    }
    .fit_with_sample_weight(&x, &weights)?;
    assert_eq!(split.centers[[split.labels[0], 0]], 1.);
    assert_eq!(split.centers[[split.labels[3], 0]], 20.);
    assert_eq!(split.inertia, 24.);
    assert!(BisectingKMeans::new(5).fit(&x).is_err());
    let same = BisectingKMeans::new(4).fit(&Matrix::ones((5, 2)))?;
    assert_eq!(same.inertia, 0.);
    assert_eq!(same.predict(&Matrix::ones((5, 2)))?, same.labels);
    Ok(())
}

#[test]
fn shift_modes_merge_overlapping_seeds_and_leave_remote_rows_unassigned() -> Result<()> {
    let x = array![[0.], [1.], [2.], [8.], [9.], [30.]];
    let cfg = MeanShift {
        seeds: Some(array![[0.], [1.], [1.5], [9.], [100.]]),
        cluster_all: false,
        ..MeanShift::new(1.5)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.centers(), &array![[1.], [8.5]]);
    assert_eq!(fit.labels, array![0, 0, 0, 1, 1, -1]);
    assert_eq!(fit.predict(&array![[30.], [0.]])?, array![1, 0]);
    assert_eq!(fit.iterations, 2);
    assert!(
        MeanShift {
            seeds: Some(array![[-40.]]),
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}

#[test]
fn bandwidth_includes_the_query_and_grid_rounds_half_to_even() -> Result<()> {
    let x = array![[-1.], [0.], [1.], [3.], [4.], [5.]];
    assert_eq!(estimate_bandwidth(&x, 0.5, None, 0)?, 10. / 6.);
    assert_eq!(estimate_bandwidth(&x, 0., None, 0)?, 0.);
    assert_eq!(get_bin_seeds(&x, 2., 3)?, array![[0.], [4.]]);
    let cfg = MeanShift {
        bin_seeding: true,
        min_bin_freq: 3,
        ..MeanShift::new(2.)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.centers(), &array![[4.], [0.]]);
    let repeated = MeanShift::default().fit(&Matrix::zeros((213, 3)))?;
    assert_eq!(repeated.bandwidth, 0.);
    assert_eq!(repeated.centers().dim(), (1, 3));
    Ok(())
}

#[test]
fn affinity_exemplars_are_real_rows_with_consistent_precomputed_labels() -> Result<()> {
    let x = array![
        [0., 1.],
        [1., 1.],
        [2., 1.],
        [10., 0.],
        [10., 1.],
        [10., 2.]
    ];
    let cfg = AffinityPropagation {
        preference: Preference::Shared(-9.),
        seed: 3,
        ..AffinityPropagation::new()
    };
    let sparse = Features::from(&x).to_csr()?;
    let model = cfg.fit(&sparse)?;
    assert!(model.converged);
    assert_eq!(model.center_indices, vec![1, 4]);
    assert_eq!(model.labels, array![0, 0, 0, 1, 1, 1]);
    assert_eq!(model.predict(&array![[8., 1.], [1., 0.]])?, array![1, 0]);
    assert!(matches!(model.centers(), Some(Features::Sparse(_))));
    let s = Matrix::from_shape_fn((6, 6), |(i, j)| {
        -(&x.row(i) - &x.row(j)).mapv(|v| v * v).sum()
    });
    let from_s = cfg.fit_precomputed(&s)?;
    assert_eq!(from_s.center_indices, model.center_indices);
    assert_eq!(from_s.iterations, model.iterations);
    assert_eq!(from_s.labels, model.labels);
    assert!(from_s.predict(&x).is_err());
    Ok(())
}

#[test]
fn affinity_handles_ties_and_absent_exemplars() -> Result<()> {
    let x = Matrix::ones((4, 2));
    let mut cfg = AffinityPropagation::default();
    assert_eq!(cfg.fit(&x)?.center_indices, vec![0]);
    cfg.preference = Preference::Shared(1.);
    assert_eq!(cfg.fit(&x)?.center_indices, vec![0, 1, 2, 3]);
    cfg.preference = Preference::Shared(-1e5);
    cfg.max_iter = 1;
    let model = cfg.fit(&array![[0.], [2.], [5.]])?;
    assert!(!model.converged);
    assert!(model.center_indices.is_empty());
    assert_eq!(model.predict(&array![[2.]])?, array![-1]);
    assert!(cfg.fit_precomputed(&x).is_err());
    cfg.preference = Preference::PerSample(array![1., 2.]);
    assert!(cfg.fit(&x).is_err());
    Ok(())
}
