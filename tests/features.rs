use sklearn_rust::{
    feature_extraction::*, impute::MissingIndicator, kernel_approximation::*,
    preprocessing::KernelCenterer, *,
};

#[test]
fn dictionary_matches_only_training_keys_and_retains_stored_zeros() -> Result<()> {
    let model = DictVectorizer::fit(&[
        Record::from([("z".into(), 1.), ("a".into(), 2.)]),
        Record::from([("z".into(), 4.)]),
    ]);
    assert_eq!(model.vocabulary, ["a", "z"]);
    let rows = [
        Record::from([("z".into(), -0.), ("a".into(), 3.)]),
        Record::from([("unseen".into(), 99.)]),
        Record::new(),
        Record::from([("a".into(), 0.)]),
    ];
    let x = model.transform_sparse(&rows)?;
    assert_eq!(x.to_dense(), model.transform(&rows));
    let (offsets, ids, values) = x.into_parts();
    assert_eq!(offsets, [0, 2, 2, 2, 3]);
    assert_eq!(ids, [0, 1, 0]);
    assert!(values[1].is_sign_negative());
    let missing = [Record::from([("z".into(), f64::NAN)])];
    assert!(model.transform_sparse(&missing).is_err());
    assert!(model.sparse_parts(&missing).2[0].is_nan());
    Ok(())
}

#[test]
fn seeded_sketches_match_random_state_and_csr() -> Result<()> {
    let x = array![[1., 2.], [3., -1.], [0., 1.5]];
    let csr = csr::Features::Dense(&x).to_csr()?;
    let fourier = RBFSampler {
        components: 3,
        gamma: Some(0.5),
        seed: 42,
    }
    .fit(&csr)?;
    assert!((fourier.weights[[0, 0]] - 0.4967141530112327).abs() < 1e-14);
    assert!(
        (fourier.transform(&x)? - fourier.transform(&csr)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let sketch = PolynomialCountSketch {
        degree: 3,
        gamma: 1.,
        coef0: 1.,
        components: 5,
        seed: 42,
    }
    .fit(&x)?;
    assert_eq!(sketch.indices, array![[3, 4, 2], [4, 4, 1], [2, 2, 2]]);
    assert!(
        (sketch.transform(&csr)?.row(1).to_owned() - array![5., -15., -5., 10., 30.])
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn fitted_vocabulary_and_missingness_do_not_leak() -> Result<()> {
    let text = TfidfVectorizer::fit(&["rust rust book", "rust code"])?;
    let z = text.transform(&["RUST code", "unknown"]);
    assert_eq!(text.dictionary.vocabulary, ["book", "code", "rust"]);
    assert!(z[[0, 1]] > z[[0, 2]]);
    assert_eq!(z.row(1).sum(), 0.);
    let hash = HashingVectorizer(128).transform(&["book rust", "Rust BOOK"])?;
    assert_eq!(hash.row(0), hash.row(1));
    let indicator = MissingIndicator::fit(&array![[1., f64::NAN]])?;
    assert!(indicator.transform(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(
        PatchExtractor(1, 2).transform(&array![[1., 2., 3.]])?,
        array![[1., 2.], [2., 3.]]
    );
    Ok(())
}

#[test]
fn explicit_kernel_maps() -> Result<()> {
    let k = array![[1., 2.], [2., 4.]];
    assert_eq!(
        KernelCenterer::fit(&k)?.transform(&k)?,
        array![[0.25, -0.25], [-0.25, 0.25]]
    );
    let x = array![[2.], [3.]];
    let z = PolynomialCountSketch {
        degree: 3,
        gamma: 1.,
        coef0: 0.,
        components: 32,
        seed: 42,
    }
    .transform(&x)?;
    assert!((z.row(0).dot(&z.row(1)) - 216.).abs() < 1e-9);
    let h = AdditiveChi2Sampler {
        steps: 3,
        interval: 0.4,
    }
    .transform(&x)?;
    assert!((h.row(0).dot(&h.row(0)) - 2.).abs() < 0.2);
    let s = SkewedChi2Sampler {
        skew: 1.,
        components: 4096,
        seed: 10,
    }
    .transform(&x)?;
    assert!((s.row(0).dot(&s.row(0)) - 1.).abs() < 0.08);
    Ok(())
}
