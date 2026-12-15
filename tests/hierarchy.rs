use sklearn_rust::cluster::Birch;
use sklearn_rust::{
    Axis, Labels, Matrix, Result, array,
    cluster::{AgglomerativeClustering, DistanceMetric, FeatureAgglomeration, Linkage, TreeCut},
    csr::{CsrMatrix, Features},
};

#[test]
fn sparse_linkage_preserves_small_and_large_merges() -> Result<()> {
    for (x, labels) in [
        (array![[0.], [3e-200], [4e-200]], array![1, 0, 0]),
        (array![[0.], [1e200], [3e200]], array![0, 0, 1]),
    ] {
        let sparse = Features::from(&x).to_csr()?;
        for linkage in [
            Linkage::Single,
            Linkage::Average,
            Linkage::Complete,
            Linkage::Ward,
        ] {
            let cfg = AgglomerativeClustering {
                linkage,
                ..Default::default()
            };
            let dense = cfg.fit(&x)?;
            let csr = cfg.fit(&sparse)?;
            assert_eq!(csr.labels, labels, "{linkage:?}, {x}");
            assert_eq!(csr.tree.children(), dense.tree.children());
            assert_eq!(csr.tree.distances(), dense.tree.distances());
            if linkage != Linkage::Ward {
                let minkowski = AgglomerativeClustering {
                    metric: DistanceMetric::Minkowski(2.),
                    ..cfg
                };
                assert_eq!(
                    minkowski.fit(&sparse)?.tree.distances(),
                    dense.tree.distances()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_suffix_preserves_column_order_at_a_strict_cut() -> Result<()> {
    // Individually, each trailing square is too small to change 1.
    // Summing the tail separately first pushes the distance above 1.
    let mut x = Matrix::from_elem((2, 9), 2_f64.powi(-27));
    x.row_mut(0).fill(0.);
    x[[0, 0]] = 1.;
    x[[1, 0]] = 0.;
    let cfg = AgglomerativeClustering {
        linkage: Linkage::Single,
        cut: TreeCut::Distance(1_f64.next_up()),
        ..Default::default()
    };
    for _ in 0..2 {
        let fit = cfg.fit(&Features::from(&x).to_csr()?)?;
        assert_eq!(fit.tree.distances(), &array![1.]);
        assert_eq!(fit.labels, Labels::zeros(2));
        x.invert_axis(Axis(0));
    }
    Ok(())
}

#[test]
fn wide_sparse_separation_uses_only_the_differing_entries() -> Result<()> {
    let last = (1 << 30) - 1;
    let model = AgglomerativeClustering::default();
    for unit in [1e200, 1e-160, 1e-200, f64::from_bits(1)] {
        // Equal enormous coordinates cancel. The two residuals are on
        // different supports, separated by a billion implicit zeros.
        let x = CsrMatrix::new(
            (2, last + 1),
            vec![0, 2, 5],
            vec![0, 1, 0, 1, last],
            vec![f64::MAX, 3. * unit, f64::MAX, -0., 4. * unit],
        )?;
        let d = model.fit(&x)?.tree.distances()[0];
        assert_eq!(d, (3. * unit).hypot(4. * unit));
    }
    let overflow = array![[f64::MAX], [-f64::MAX]];
    assert!(model.fit(&Features::from(&overflow).to_csr()?).is_err());
    Ok(())
}

#[test]
fn minkowski_recovers_finite_lengths_after_unrepresentable_powers() -> Result<()> {
    for p in [1.5_f64, 3., 1000.] {
        let cfg = AgglomerativeClustering {
            linkage: Linkage::Single,
            metric: DistanceMetric::Minkowski(p),
            ..Default::default()
        };
        for unit in [1e-240, 1., 1e240] {
            // The shared huge column must cancel before rescaling.
            let x = array![[f64::MAX, 2. * unit, 0.], [f64::MAX, 0., 2. * unit]];
            let sparse = Features::from(&x).to_csr()?;
            let expected = 2. * 2_f64.powf(1. / p);
            for input in [Features::from(&x), Features::from(&sparse)] {
                let d = cfg.fit(input)?.tree.distances()[0] / unit;
                assert!((d - expected).abs() < 1e-12, "p={p}: {d} vs {expected}");
            }
        }
        let same = array![[0., f64::MAX], [0., f64::MAX]];
        let opposite = array![[f64::MAX], [-f64::MAX]];
        assert_eq!(cfg.fit(&same)?.tree.distances()[0], 0.);
        assert!(cfg.fit(&Features::from(&opposite).to_csr()?).is_err());
    }
    Ok(())
}

#[test]
fn all_linkages_preserve_the_dendrogram_and_cut_at_strict_thresholds() -> Result<()> {
    let x = array![[0.], [2.], [7.], [10.]];
    let sparse = Features::from(&x).to_csr()?;
    // Each merge joins two equal-sized groups, so the Ward distance of
    // the final pair is sqrt(2) times the gap between their two means.
    for (linkage, last) in [
        (Linkage::Single, 5.),
        (Linkage::Complete, 10.),
        (Linkage::Average, 7.5),
        (Linkage::Ward, 7.5 * 2_f64.sqrt()),
    ] {
        let cfg = AgglomerativeClustering {
            linkage,
            ..Default::default()
        };
        let fit = cfg.fit(&x)?;
        assert_eq!(fit.tree.children(), &array![[0, 1], [2, 3], [4, 5]]);
        assert_eq!(fit.labels[0], fit.labels[1]);
        assert_ne!(fit.labels[0], fit.labels[2]);
        assert_eq!(fit.labels, cfg.fit_predict(&sparse)?);
        let d = fit.tree.distances();
        assert_eq!(d[0], 2.);
        assert!((d[1] - 3.).abs() < 1e-13 && (d[2] - last).abs() < 1e-13);
        assert_eq!(fit.tree.cut(TreeCut::Distance(d[2]))?, fit.labels);
        assert_eq!(
            fit.tree.cut(TreeCut::Distance(d[2].next_up()))?,
            Labels::zeros(4)
        );
        assert_eq!(
            fit.tree.cut(TreeCut::Count(3))?,
            fit.tree.cut(TreeCut::Distance(3.))?
        );
        assert!(fit.tree.cut(TreeCut::Count(5)).is_err());
    }
    Ok(())
}

#[test]
fn feature_means_count_implicit_zeros_and_reconstruct_in_input_order() -> Result<()> {
    let train = array![[0., 20., 1., 21.], [1., 22., 0., 23.], [0., 18., 1., 19.]];
    let grouped = FeatureAgglomeration::new(2).fit(&Features::from(&train).to_csr()?)?;
    let x = array![[0., 11., 6., 13.], [4., 0., 0., 8.]];
    let z = grouped.transform(&Features::from(&x).to_csr()?)?;
    let back = grouped.inverse_transform(&z)?;
    assert_eq!(back, array![[3., 12., 3., 12.], [2., 4., 2., 4.]]);
    assert_eq!(grouped.transform(&back)?, z);
    assert!(grouped.inverse_transform(&x).is_err());
    Ok(())
}

#[test]
fn precomputed_and_cosine_linkages_validate_the_distance_domain() -> Result<()> {
    let mut cfg = AgglomerativeClustering {
        linkage: Linkage::Average,
        metric: DistanceMetric::Cosine,
        cut: TreeCut::Distance(0.4),
    };
    let x = array![[1., 0.], [0., 3.], [2., 0.], [-5., 0.]];
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.n_clusters, 3);
    assert_eq!(fit.labels[0], fit.labels[2]);
    assert!(cfg.fit(&Matrix::zeros((2, 1))).is_err());
    cfg.metric = DistanceMetric::Precomputed;
    let s = array![
        [0., 1., 0., 2.],
        [1., 0., 1., 1.],
        [0., 1., 0., 2.],
        [2., 1., 2., 0.]
    ];
    assert_eq!(cfg.fit_predict(&s)?, fit.labels);
    assert!(cfg.fit(&x).is_err());
    assert!(cfg.fit(&array![[0., -1.], [-1., 0.]]).is_err());
    cfg.linkage = Linkage::Ward;
    assert!(cfg.fit(&s).is_err());
    Ok(())
}

#[test]
fn single_linkage_connects_nonconsecutive_rows_and_handles_duplicate_ties() -> Result<()> {
    let cfg = AgglomerativeClustering {
        linkage: Linkage::Single,
        metric: DistanceMetric::Manhattan,
        cut: TreeCut::Distance(1.01),
    };
    let x = array![
        [0., 0.],
        [10., 10.],
        [1., 0.],
        [11., 10.],
        [0., 1.],
        [0., 0.]
    ];
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.n_clusters, 2);
    assert_eq!(fit.tree.distances(), &array![0., 1., 1., 1., 19.]);
    for (i, &v) in fit.labels.iter().enumerate() {
        assert_eq!(v == fit.labels[1], i == 1 || i == 3);
    }
    Ok(())
}

#[test]
fn birch_leaf_splits_and_delayed_ward_match_one_pass_training() -> Result<()> {
    let x = Matrix::from_shape_fn((240, 2), |(i, j)| {
        let t = (i * 17 % 40) as f64;
        if j == 0 {
            t + (i / 40) as f64 * 0.01
        } else {
            (t * 1.8).sin()
        }
    });
    let cfg = Birch {
        threshold: 0.08,
        branching_factor: 3,
        n_clusters: Some(5),
        compute_labels: true,
    };
    let direct = cfg.fit(&x)?;
    let chunks: Vec<_> = x
        .axis_chunks_iter(sklearn_rust::Axis(0), 37)
        .map(|b| b.to_owned())
        .collect();
    let mut stream = Birch {
        n_clusters: None,
        ..cfg
    }
    .partial_fit(&chunks[0])?;
    for batch in &chunks[1..] {
        stream.partial_fit(&Features::from(batch).to_csr()?)?;
    }
    let m = stream.subcluster_centers().nrows();
    assert_eq!(stream.count(), 240);
    // Greedy routing may put repeated readings from one station in
    // different leaves after a split. The mass per station is conserved.
    let mut readings = [0_usize; 40];
    for (row, n) in stream
        .subcluster_centers()
        .outer_iter()
        .zip(stream.subcluster_sizes())
    {
        readings[row[0].round() as usize] += n;
    }
    assert_eq!(readings, [6; 40]);
    assert!(
        stream
            .subcluster_radii()
            .iter()
            .all(|&v| v <= cfg.threshold)
    );
    assert_eq!(stream.subcluster_centers(), direct.subcluster_centers());
    assert_eq!(stream.subcluster_labels(), &Labels::from_iter(0..m));
    stream.finalize(Some(5))?;
    assert_eq!(stream.subcluster_labels(), direct.subcluster_labels());
    assert_eq!(stream.predict(&x)?, direct.labels.unwrap());
    assert_eq!(
        stream.labels.as_ref(),
        Some(&stream.predict(chunks.last().unwrap())?)
    );
    assert_eq!(stream.transform(&x)?.dim(), (240, m));
    let before = stream.subcluster_centers().clone();
    assert!(
        stream
            .partial_fit(&array![[5., 2.], [f64::MAX, 0.]])
            .is_err()
    );
    assert_eq!(stream.count(), 240);
    assert_eq!(stream.subcluster_centers(), &before);
    Ok(())
}

#[test]
fn birch_radius_uses_centered_scatter_and_accepts_the_boundary() -> Result<()> {
    let t = 1e12;
    let fit = Birch {
        compute_labels: false,
        ..Birch::new(1.)
    }
    .fit(&array![[t], [t + 2.], [t + 6.]])?;
    assert!(fit.labels.is_none());
    assert_eq!(fit.subcluster_centers(), &array![[t + 1.], [t + 6.]]);
    assert_eq!(fit.subcluster_radii(), array![1., 0.]);
    assert_eq!(fit.predict(&array![[t], [t + 5.]])?, array![0, 1]);
    Ok(())
}
