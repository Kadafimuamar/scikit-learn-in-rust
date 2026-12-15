use sklearn_rust::{Result, array, preprocessing::*};

#[test]
fn target_codes_and_binary_decision_thresholds() -> Result<()> {
    let names = ["new", "closed", "open", "closed"];
    let enc = LabelEncoder::fit(&names)?;
    assert_eq!(enc.classes(), ["closed", "new", "open"]);
    assert_eq!(enc.transform(&names)?, array![1, 0, 2, 0]);
    assert_eq!(enc.inverse_transform(&enc.transform(&names)?)?, names);
    assert!(enc.transform(&["unknown"]).is_err());
    assert!(enc.inverse_transform(&array![3]).is_err());
    let bin = LabelBinarizer::fit(&[9, 2, 9])?.with_labels(-1., 1.)?;
    assert_eq!(bin.transform(&[2, 9, 99])?, array![[-1.], [1.], [-1.]]);
    assert_eq!(
        bin.inverse_transform(&array![[-0.3], [0.], [0.01]])?,
        [2, 2, 9]
    );
    assert!(bin.transform_sparse(&[2]).is_err());
    let multi = LabelBinarizer::fit(&names)?;
    assert_eq!(
        multi.transform_sparse(&names)?.to_dense(),
        multi.transform(&names)?
    );
    assert_eq!(multi.inverse_transform(&array![[0., 0.5, 0.5]])?, ["new"]);
    assert!(LabelEncoder::fit(&[1., f64::NAN]).is_err());
    Ok(())
}

#[test]
fn multilabel_sparse_roundtrip_preserves_empty_rows_and_set_semantics() -> Result<()> {
    let train = vec![vec!["sun", "wind"], vec!["rain"], vec![]];
    let model = MultiLabelBinarizer::fit(&train)?;
    let y = vec![vec!["wind", "hail", "rain", "rain"], vec![], vec!["sun"]];
    let m = model.transform_sparse(&y)?;
    assert_eq!(m.nnz(), 3);
    assert_eq!(
        m.to_dense(),
        array![[1., 0., 1.], [0., 0., 0.], [0., 1., 0.]]
    );
    assert_eq!(
        model.inverse_transform(&m)?,
        [vec!["rain", "wind"], vec![], vec!["sun"]]
    );
    assert!(model.inverse_transform(&array![[0., 0.4, 1.]]).is_err());
    Ok(())
}

#[test]
fn categorical_unknowns_and_dropped_baselines_share_a_fixed_schema() -> Result<()> {
    let train = array![["tea", "M"], ["coffee", "S"], ["tea", "L"]];
    let query = array![["tea", "S"], ["coffee", "XXL"]];
    let encoder = OrdinalEncoder::fit(&train)?;
    assert!(encoder.transform(&query).is_err());
    let encoder = encoder.with_unknown_value(-1.)?;
    let z = encoder.transform(&query)?;
    assert_eq!(z, array![[1., 2.], [0., -1.]]);
    let decoded = array![[Some("tea"), Some("S")], [Some("coffee"), None]];
    assert_eq!(encoder.inverse_transform(&z)?, decoded);
    assert!(encoder.with_unknown_value(2.).is_err());
    let enc = OneHotEncoder::fit_with_options(&train, DropCategory::IfBinary, true)?;
    let hot = enc.transform_sparse(&query)?;
    assert_eq!(hot.to_dense(), array![[1., 0., 0., 1.], [0., 0., 0., 0.]]);
    assert_eq!(enc.inverse_transform(&hot)?, decoded);
    assert!(enc.inverse_transform(&array![[0., 1., 0., 1.]]).is_err());
    assert!(
        OneHotEncoder::fit(&train)?
            .transform_sparse(&query)
            .is_err()
    );
    Ok(())
}

#[test]
fn ordinal_observed_missing_is_feature_local_and_not_an_unknown() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[nan, 2., nan], [4., 3., nan], [4., 7., nan]];
    let query = array![[nan, nan, nan], [4., 3., 42.]];
    let fit = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), 1.)?;
    let values: Vec<_> = fit.categories().collect();
    assert_eq!(values[0][0], 4.);
    assert!(values[0][1].is_nan());
    assert_eq!(values[1], [2., 3., 7.]);
    assert!(values[2].len() == 1 && values[2][0].is_nan());
    assert!(fit.transform(&query).is_err());
    let fit = fit.with_unknown_value(-1.)?;
    let z = fit.transform(&query)?;
    assert_eq!(z, array![[1., -1., 1.], [0., 1., -1.]]);
    let strided = query.t().as_standard_layout().into_owned().reversed_axes();
    let ptr = strided.as_ptr();
    let encoded = fit.transform_owned(strided)?;
    assert_eq!(encoded.as_ptr(), ptr);
    assert_eq!(encoded, z);
    let decoded = fit.inverse_transform(&z)?;
    assert!(decoded[[0, 0]].unwrap().is_nan());
    assert!(decoded[[0, 2]].unwrap().is_nan());
    assert_eq!(decoded[[0, 1]], None);
    assert_eq!(decoded[[1, 1]], Some(3.));
    assert_eq!(decoded[[1, 2]], None);
    assert!(fit.with_unknown_value(2.).is_err());
    assert!(OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), 0.).is_err());
    assert!(OrdinalEncoder::fit(&x).is_err());
    Ok(())
}

#[test]
fn ordinal_missing_marker_need_not_be_ordered_last() -> Result<()> {
    let x = array![["?"], ["west"], ["east"]];
    let enc =
        OrdinalEncoder::fit_with_missing(&x, |v| *v == "?", f64::NAN)?.with_unknown_value(-1.)?;
    assert_eq!(enc.categories().next().unwrap(), ["east", "west", "?"]);
    let z = enc.transform(&array![["east"], ["?"], ["north"]])?;
    assert!(z[[1, 0]].is_nan());
    assert_eq!(
        enc.inverse_transform(&z)?,
        array![[Some("east")], [Some("?")], [None]]
    );
    Ok(())
}

#[test]
fn numeric_and_constant_columns_roundtrip_without_dense_expansion() -> Result<()> {
    let x = sklearn_rust::Matrix::from_shape_fn(
        (10000, 3),
        |(i, j)| if j == 1 { i as f64 } else { 4. },
    );
    let enc = OneHotEncoder::fit_with_options(&x, DropCategory::First, false)?;
    let z = enc.transform_sparse(&x)?;
    assert_eq!(z.shape(), (10000, 9999));
    assert_eq!(z.nnz(), 9999);
    assert_eq!(enc.inverse_transform(&z)?, x.mapv(Some));
    Ok(())
}
