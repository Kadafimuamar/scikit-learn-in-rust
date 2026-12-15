use sklearn_rust::{
    Result, array,
    csr::CsrMatrix,
    feature_extraction::{CountVectorizer, TfidfTransformer, TfidfVectorizer},
};

#[test]
fn empty_rows_and_invalid_sparse_layouts() -> Result<()> {
    let csr = CsrMatrix::new((3, 3), vec![0, 1, 1, 3], vec![1, 0, 2], vec![2., -1., 4.])?;
    assert_eq!(
        csr.to_dense(),
        array![[0., 2., 0.], [0., 0., 0.], [-1., 0., 4.]]
    );
    assert_eq!(csr.row(1).count(), 0);
    let bad = |ptr, cols| CsrMatrix::new((2, 3), ptr, cols, vec![0., 2.]).is_err();
    assert!(bad(vec![], vec![0, 1]));
    assert!(bad(vec![0, 3, 2], vec![0, 1]));
    assert!(bad(vec![0, 0, 2], vec![2, 2]));
    assert!(bad(vec![0, 1, 2], vec![0, 3]));
    assert!(bad(vec![0, 2, 2], vec![1, 0]));
    Ok(())
}

#[test]
fn stored_nans_require_opt_in_and_never_permit_infinities() -> Result<()> {
    let missing = f64::from_bits(0x7ff8_0000_0000_0123);
    for v in [missing, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![v]).is_err());
        let x = CsrMatrix::with_missing((1, 1), vec![0, 1], vec![0], vec![v]);
        assert_eq!(x.is_ok(), v.is_nan());
    }
    let x = CsrMatrix::with_missing((3, 2), vec![0, 1, 1, 2], vec![1, 0], vec![missing, -0.])?;
    let (offsets, indices, values) = x.transpose().into_parts();
    assert_eq!(offsets, [0, 1, 2]);
    assert_eq!(indices, [2, 0]);
    assert_eq!(values[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(values[1].to_bits(), missing.to_bits());
    assert!(CsrMatrix::with_missing((1, 2), vec![0, 2], vec![1, 1], vec![missing, 1.]).is_err());
    Ok(())
}

#[test]
fn document_frequency_ignores_repetition_and_held_out_terms() -> Result<()> {
    let train = ["Red red blue", "BLUE", "green"];
    let query = ["red red blue", "unseen text", "a blue"];
    let counts = CountVectorizer::fit(&train)?;
    let x = counts.transform_sparse(&train)?;
    assert_eq!(x.nnz(), 4);
    let tfidf = TfidfTransformer::fit(&x)?;
    let direct = TfidfVectorizer::fit(&train)?;
    assert_eq!(tfidf.idf(), direct.idf());
    assert_eq!(tfidf.idf()[2], 1. + 2_f64.ln());
    let sparse = tfidf.transform_sparse(&counts.transform_sparse(&query)?)?;
    assert_eq!(sparse.nnz(), 3);
    assert_eq!(sparse.to_dense(), direct.transform(&query));
    assert_eq!(sparse.row(2).collect::<Vec<_>>(), vec![(0, 1.)]);
    assert!(tfidf.transform(&array![[0., 1.]]).is_err());
    assert!(TfidfTransformer::fit(&array![[-1., 1.]]).is_err());
    Ok(())
}
