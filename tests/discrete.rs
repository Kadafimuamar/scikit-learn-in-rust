use sklearn_rust::{csr::Features, naive_bayes::*, *};

#[test]
fn categorical_gaps_are_smoothed_without_a_dense_code_table() -> Result<()> {
    let mut model = CategoricalNB::default().fit(&array![[0.], [1e9]], &array![2, 99])?;
    assert_eq!(model.n_categories(), &[1_000_000_001]);
    assert_eq!(model.predict_proba(&array![[5.]])?, array![[0.5, 0.5]]);
    assert!(model.predict(&array![[1e9 + 1.]]).is_err());
    assert!(
        model
            .partial_fit(&array![[1e9 + 1.], [-1.]], &array![2, 99])
            .is_err()
    );
    assert_eq!(model.class_count(), &array![1., 1.]);
    model.partial_fit(&array![[1e9 + 1.]], &array![2])?;
    assert_eq!(model.predict(&array![[1e9 + 1.]])?, array![2]);
    Ok(())
}

#[test]
fn mixed_batches_and_unseen_classes() -> Result<()> {
    let x = array![[2., 0., 1.], [0., 4., 1.], [0., 1., 0.]];
    let y = array![99, 5, 5];
    let config = MultinomialNB::new(0.5);
    let mut model = config.fit_with_classes(&array![[2., 0., 1.]], &array![99], &[5, 99])?;
    assert_eq!(
        model.predict_proba(&array![[0., 1., 0.]])?,
        array![[0., 1.]]
    );
    let batch = Features::from(&array![[0., 4., 1.], [0., 1., 0.]]).to_csr()?;
    model.partial_fit(&batch, &array![5, 5])?;
    assert_eq!(model.classes(), &[5, 99]);
    assert_eq!(model.predict(&x)?, y);
    let batch_fit = config.fit(&x, &y)?;
    assert_eq!(model.feature_count(), batch_fit.feature_count());
    assert!(model.partial_fit(&x, &array![5, 99, 22]).is_err());
    assert_eq!(
        model.predict_log_proba(&x)?,
        batch_fit.predict_log_proba(&x)?
    );
    Ok(())
}

#[test]
fn class_order_is_fixed_before_count_allocation() -> Result<()> {
    let x = array![[0., 1.], [1., 0.]];
    let y = array![41, 7];
    let ids = [41, 7, 12];
    let options = MultinomialNB::default();
    let mut counts = options.fit_with_classes(&x, &y, &ids)?;
    let mut categories = CategoricalNB::default().fit_with_classes(&x, &y, &ids)?;
    assert_eq!(counts.classes(), &[7, 12, 41]);
    assert_eq!(counts.classes(), categories.classes());
    assert_eq!(counts.class_count(), &array![1., 0., 1.]);
    assert_eq!(counts.class_count(), categories.class_count());
    assert!(counts.partial_fit(&x, &array![12, 19]).is_err());
    assert!(categories.partial_fit(&x, &array![12, 19]).is_err());
    counts.partial_fit(&x, &array![12, 12])?;
    categories.partial_fit(&x, &array![12, 12])?;
    assert_eq!(counts.class_count(), &array![1., 2., 1.]);
    assert_eq!(counts.class_count(), categories.class_count());
    assert!(options.fit_with_classes(&x, &y, &[]).is_err());
    assert!(options.fit_with_classes(&x, &y, &[41, 7, 41]).is_err());
    assert!(
        CategoricalNB::default()
            .fit_with_classes(&x, &y, &[7])
            .is_err()
    );
    Ok(())
}

#[test]
fn binary_absences_influence_empty_documents() -> Result<()> {
    let train = array![[0., 0.], [0., 1.], [1., 1.], [1., 1.]];
    let y = array![8, 8, 3, 3];
    let model = BernoulliNB::default().fit(&train, &y)?;
    let query = Features::from(&array![[0., 0.], [2., 2.]]).to_csr()?;
    let probabilities = model.predict_proba(&query)?;
    // P(00|3) = 1/16; P(00|8) = 3/8. Equal priors give P(3|00) = 1/7.
    assert!((probabilities[[0, 0]] - 1. / 7.).abs() < 1e-13);
    assert_eq!(model.predict(&query)?, array![8, 3]);
    assert!(MultinomialNB::new(0.).fit(&train, &y).is_err());
    assert!(ComplementNB::default().fit(&(-train), &y).is_err());
    Ok(())
}
