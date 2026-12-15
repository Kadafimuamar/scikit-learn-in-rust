use sklearn_rust::{cluster::*, decomposition::*, manifold::ClassicalMDS, *};

#[test]
fn pca_variance_selection_and_whitening() -> Result<()> {
    let train = array![[7., 0.], [13., 0.], [10., 1.], [10., -1.]];
    let fit = PCA::with_variance_ratio(0.85)
        .with_whiten(true)
        .fit_matrix(&train)?;
    assert_eq!(fit.components().dim(), (1, 2));
    assert!((fit.explained_variance_ratio()[0] - 0.9).abs() < 1e-12);
    assert!((fit.noise_variance() - 2. / 3.).abs() < 1e-12);
    let z = fit.transform(&train)?;
    assert!((z.column(0).dot(&z.column(0)) - 3.).abs() < 1e-12);
    let test = array![[17., 4.]];
    let recon = fit.inverse_transform(&fit.transform(&test)?)?;
    assert!((recon - array![[17., 0.]]).mapv(f64::abs).sum() < 1e-12);
    assert!(PCA::new(3).fit_matrix(&train).is_err());
    assert!(fit.inverse_transform(&test).is_err());
    Ok(())
}

#[test]
fn uncentered_svd_follows_offset_not_centered_variation() -> Result<()> {
    let x = array![[10., -2.], [10., 0.], [10., 2.]];
    let csr = csr::Features::from(&x).to_csr()?;
    let pca = PCA::new(1).fit_matrix(&x)?;
    assert!((pca.components()[[0, 1]] - 1.).abs() < 1e-12);
    let svd = TruncatedSVD::new(1).fit_matrix(&csr)?;
    assert!((svd.components()[[0, 0]] - 1.).abs() < 1e-12);
    assert!(svd.explained_variance()[0] < 1e-20);
    assert!(
        (svd.transform(&csr)? - svd.transform(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert!(
        (pca.transform(&csr)? - pca.transform(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    Ok(())
}

#[test]
fn centered_csr_pca_distinguishes_constants_zeros_and_unobserved_axes() -> Result<()> {
    let x = array![[9., 2., 0.], [9., 0., 5.], [9., -2., 0.], [9., 0., -5.]];
    let csr = csr::Features::from(&x).to_csr()?;
    let fit = PCA::auto().with_whiten(true).fit_matrix(&csr)?;
    assert_eq!(fit.mean(), &array![9., 0., 0.]);
    assert_eq!(fit.components(), &array![[0., 0., 1.], [0., 1., 0.]]);
    assert!((fit.explained_variance()[0] - 50. / 3.).abs() < 1e-12);
    assert!((fit.explained_variance_ratio().sum() - 1.).abs() < 1e-12);
    assert!(fit.noise_variance() < 1e-12);
    let z = fit.transform(&csr)?;
    assert!((z.t().dot(&z) - Matrix::eye(2) * 3.).mapv(f64::abs).sum() < 1e-12);
    assert!((fit.inverse_transform(&z)? - &x).mapv(f64::abs).sum() < 1e-12);
    for cfg in [PCA::new(0), PCA::new(3), PCA::with_variance_ratio(0.9)] {
        assert!(cfg.fit_matrix(&csr).is_err());
    }
    let zeros = csr::Features::from(&Matrix::zeros((4, 6))).to_csr()?;
    let constant = PCA::new(2).fit_matrix(&zeros)?;
    assert_eq!(constant.transform(&zeros)?, Matrix::zeros((4, 2)));
    assert!(
        constant
            .explained_variance_ratio()
            .iter()
            .all(|v| v.is_nan())
    );
    Ok(())
}

#[test]
fn centered_csr_pca_keeps_small_variations_on_fully_stored_columns() -> Result<()> {
    let x = array![[1., 4., 0.], [2., -1., 0.], [-1., -1., 2.], [-2., -2., -2.]];
    let mut shifted = x.clone();
    shifted.column_mut(0).mapv_inplace(|v| v + 1e12);
    let csr = csr::Features::from(&shifted).to_csr()?;
    let model = PCA::new(2);
    let expected = model.fit_matrix(&x)?.transform(&x)?;
    let query = array![[0., 3., 1.], [1e12 + 3., 1., 0.], [0., 0., 0.]];
    let sparse_query = csr::Features::from(&query).to_csr()?;
    for fit in [model.fit_matrix(&shifted)?, model.fit_matrix(&csr)?] {
        assert!((fit.transform(&shifted)? - &expected).mapv(f64::abs).sum() < 1e-10);
        assert!((fit.transform(&csr)? - &expected).mapv(f64::abs).sum() < 1e-10);
        let dense = fit.transform(&query)?;
        let sparse = fit.transform(&sparse_query)?;
        for (&a, &b) in dense.iter().zip(&sparse) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.), "{a} != {b}");
        }
    }
    Ok(())
}

#[test]
fn wide_csr_pca_lifts_the_row_subspace_back_to_feature_coordinates() -> Result<()> {
    let (n, p) = (128, 16_384);
    let x = csr::CsrMatrix::new(
        (n, p),
        (0..=n).map(|i| 2 * i).collect(),
        (0..n)
            .flat_map(|i| [0, if i % 2 == 0 { 7 } else { p - 1 }])
            .collect(),
        (0..n)
            .flat_map(|i| [100., [2., 3., -2., -3.][i % 4]])
            .collect(),
    )?;
    let fit = PCA::new(2).with_seed(183).fit_matrix(&x)?;
    assert_eq!(fit.components().dim(), (2, p));
    assert!((fit.components()[[0, p - 1]] - 1.).abs() < 1e-12);
    assert!((fit.components()[[1, 7]] - 1.).abs() < 1e-12);
    let query = csr::CsrMatrix::new((1, p), vec![0, 2], vec![7, p - 1], vec![-0.5, 1.5])?;
    assert!(
        (fit.transform(&query)? - array![[1.5, -0.5]])
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn sparse_pca_training_does_not_materialize_observations() -> Result<()> {
    // A dense copy would require 20 GB. Only three columns are stored.
    let n = 50_000;
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        indices.extend([0, 1, 2]);
        values.extend([10., (i % 5) as f64, (i % 3) as f64]);
        offsets.push(indices.len());
    }
    let x = csr::CsrMatrix::new((n, n), offsets, indices, values)?;
    let fit = PCA::new(2).fit_matrix(&x)?;
    assert_eq!(fit.components().dim(), (2, n));
    assert!((fit.mean()[0] - 10.).abs() < 1e-12);
    assert!(fit.components().column(0).mapv(f64::abs).sum() < 1e-8);
    assert!((fit.explained_variance_ratio().sum() - 1.).abs() < 1e-8);
    Ok(())
}

#[test]
fn incremental_full_rank_captures_between_batch_variance() -> Result<()> {
    let mut state = IncrementalPCA::new(2).fit_matrix(&array![[10., 0.], [10., 1.], [10., 2.]])?;
    let query = array![[0., 0.], [10., 1.], [0., 2.]];
    let rows = csr::Features::from(&query).to_csr()?;
    let first = state.transform(&rows)?;
    assert!((&first - state.transform(&query)?).mapv(f64::abs).sum() < 1e-12);
    state.partial_fit(&array![[-10., 0.], [-10., 1.], [-10., 2.]])?;
    // Both batches have zero within-batch variance along the first feature.
    assert_eq!(state.n_samples_seen(), 6);
    assert!((state.var()[0] - 100.).abs() < 1e-12);
    assert!((state.explained_variance()[0] - 120.).abs() < 1e-10);
    assert!((state.explained_variance_ratio().sum() - 1.).abs() < 1e-12);
    // The axes have rotated and the large feature mean is gone. Queries
    // must see the new offsets, even if the old projection was already used.
    let second = state.transform(&rows)?;
    assert_ne!(first, second);
    assert!((&second - state.transform(&query)?).mapv(f64::abs).sum() < 1e-12);
    assert!(state.partial_fit(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(state.n_samples_seen(), 6);
    assert_eq!(state.transform(&rows)?, second);
    Ok(())
}

#[test]
fn shared_sparse_queries_agree_on_the_first_projection() -> Result<()> {
    let x = array![[1e10, 4., 0.], [1e10 + 1., 0., 3.], [1e10 - 1., 0., 0.]];
    let fit = PCA::new(2).fit_matrix(&x)?;
    let query = array![[1e10, 0., 0.], [1e10 + 2., 1., 3.]];
    let expected = fit.transform(&query)?;
    let rows = csr::Features::from(&query).to_csr()?;
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                barrier.wait();
                let scores = fit.transform(&rows).unwrap();
                assert!((&scores - &expected).mapv(f64::abs).sum() < 1e-12);
                assert_eq!(fit.transform(&rows).unwrap(), scores);
            });
        }
    });
    Ok(())
}

#[test]
fn recover_blocks_and_pairwise_distances() -> Result<()> {
    let x = array![
        [8., 9., 1., 1.],
        [9., 8., 1., 1.],
        [1., 1., 8., 9.],
        [1., 1., 9., 8.]
    ];
    for groups in [
        SpectralCoclustering(2).fit(&x)?,
        SpectralBiclustering(2, 2).fit(&x)?,
    ] {
        for y in [groups.column_labels, groups.row_labels] {
            assert_eq!(y[0], y[1]);
            assert_ne!(y[1], y[2]);
            assert_eq!(y[2], y[3]);
        }
    }
    let z = ClassicalMDS(1).fit_transform(&array![[0., 2., 5.], [2., 0., 3.], [5., 3., 0.]])?;
    assert!(((z[[0, 0]] - z[[2, 0]]).abs() - 5.).abs() < 1e-10);
    Ok(())
}

#[test]
fn sparse_codes_shrink_and_learn() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [-2., 0.], [0., -1.]];
    let sparse = SparseCoder {
        dictionary: Matrix::eye(2),
        alpha: 0.5,
    };
    assert_eq!(sparse.transform(&x)?.row(0), array![1.5, 0.]);
    let opts = MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 3,
        seed: 1,
        batch_size: 2,
    };
    let model = opts.fit(&x)?;
    let recon = model.transform(&x)?.dot(&model.dictionary);
    assert!((&recon - &x).mapv(|v| v * v).sum() < 9.);
    let projected = MiniBatchSparsePCA(opts).fit(&x)?.transform(&x)?;
    assert!(projected.mapv(f64::abs).sum() > 1.);
    Ok(())
}
