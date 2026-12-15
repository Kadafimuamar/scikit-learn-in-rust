use super::{
    Classes, X,
    features::{Input, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::{
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyList, PyString},
};
use sklearn_rust::{
    Array2, Matrix,
    preprocessing::{
        DropCategory, LabelBinarizer, LabelEncoder, MultiLabelBinarizer, OneHotEncoder,
        OrdinalEncoder,
    },
};
use std::cmp::Ordering;

#[derive(Clone, Debug)]
enum CatVal {
    Int(i64),
    // Values above i64::MAX only. Keep common signed categories compact
    // and avoid rounding adjacent unsigned IDs through an f64.
    Upper(u64),
    Float(f64),
    Text(String),
    Null,
    Nan,
}

impl PartialEq for CatVal {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

fn cmp_int_float(a: i128, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    // Truncating casts saturate at i128 bounds, both strictly outside
    // the union of i64 and u64. Only an equal integer part needs a tie check.
    let trunc = b as i128;
    match a.cmp(&trunc) {
        Ordering::Equal => {
            let frac = b.fract();
            if frac > 0.0 {
                Some(Ordering::Less)
            } else if frac < 0.0 {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
        ord => Some(ord),
    }
}

impl PartialOrd for CatVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (CatVal::Int(a), CatVal::Int(b)) => Some(a.cmp(b)),
            (CatVal::Upper(a), CatVal::Upper(b)) => Some(a.cmp(b)),
            (CatVal::Int(_), CatVal::Upper(_)) => Some(Ordering::Less),
            (CatVal::Upper(_), CatVal::Int(_)) => Some(Ordering::Greater),
            (CatVal::Float(a), CatVal::Float(b)) => a.partial_cmp(b),
            (CatVal::Int(a), CatVal::Float(b)) => cmp_int_float((*a).into(), *b),
            (CatVal::Upper(a), CatVal::Float(b)) => cmp_int_float((*a).into(), *b),
            (CatVal::Float(a), CatVal::Int(b)) => {
                cmp_int_float((*b).into(), *a).map(Ordering::reverse)
            }
            (CatVal::Float(a), CatVal::Upper(b)) => {
                cmp_int_float((*b).into(), *a).map(Ordering::reverse)
            }
            (CatVal::Text(a), CatVal::Text(b)) => Some(a.cmp(b)),
            (CatVal::Null, CatVal::Null) | (CatVal::Nan, CatVal::Nan) => Some(Ordering::Equal),
            (CatVal::Null, CatVal::Nan) => Some(Ordering::Less),
            (CatVal::Nan, CatVal::Null) => Some(Ordering::Greater),
            (CatVal::Null | CatVal::Nan, _) => Some(Ordering::Greater),
            (_, CatVal::Null | CatVal::Nan) => Some(Ordering::Less),
            (CatVal::Text(_), _) => Some(Ordering::Greater),
            (_, CatVal::Text(_)) => Some(Ordering::Less),
        }
    }
}

fn cat_to_py<'py>(py: Python<'py>, v: &CatVal) -> PyResult<Bound<'py, PyAny>> {
    match v {
        CatVal::Int(i) => Ok(i.into_pyobject(py)?.into_any()),
        CatVal::Upper(i) => Ok(i.into_pyobject(py)?.into_any()),
        CatVal::Float(f) => Ok(f.into_pyobject(py)?.into_any()),
        CatVal::Text(s) => Ok(s.into_pyobject(py)?.into_any()),
        CatVal::Null => Ok(py.None().into_bound(py)),
        CatVal::Nan => Ok(f64::NAN.into_pyobject(py)?.into_any()),
    }
}

fn cats_to_py<'py>(py: Python<'py>, vals: &[CatVal]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for v in vals {
        list.append(cat_to_py(py, v)?)?;
    }
    Ok(list)
}

fn extract_cat(obj: &Bound<'_, PyAny>) -> PyResult<CatVal> {
    if obj.is_none() {
        Ok(CatVal::Null)
    } else if obj.is_instance_of::<PyString>() {
        Ok(CatVal::Text(obj.extract::<String>()?))
    } else if obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<PyBool>() {
        obj.extract::<i64>()
            .map(CatVal::Int)
            .or_else(|_| obj.extract::<u64>().map(CatVal::Upper))
    } else if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        Ok(if f.is_nan() {
            CatVal::Nan
        } else {
            CatVal::Float(f)
        })
    } else if let Ok(i) = obj.extract::<i64>() {
        Ok(CatVal::Int(i))
    } else if let Ok(i) = obj.extract::<u64>() {
        Ok(CatVal::Upper(i))
    } else if let Ok(f) = obj.extract::<f64>() {
        Ok(if f.is_nan() {
            CatVal::Nan
        } else {
            CatVal::Float(f)
        })
    } else {
        Ok(CatVal::Text(obj.str()?.extract::<String>()?))
    }
}

fn extract_seq(items: &Bound<'_, PyAny>) -> PyResult<Vec<CatVal>> {
    let list: Vec<Bound<'_, PyAny>> = items.extract()?;
    if list.is_empty() {
        return Err(invalid("expected non-empty labels"));
    }
    list.iter().map(extract_cat).collect()
}

fn extract_rows(items: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<CatVal>>> {
    // Finish a row before advancing the outer iterator: it may yield a
    // generator, or reuse the same mutable container for the next row.
    let mut rows = Vec::new();
    for row in items.try_iter()? {
        let values = row?.try_iter()?.map(|v| extract_cat(&v?));
        rows.push(values.collect::<PyResult<Vec<_>>>()?);
    }
    if rows.is_empty() {
        return Err(invalid("expected non-empty rows"));
    }
    Ok(rows)
}

fn extract_table(items: &Bound<'_, PyAny>) -> PyResult<Array2<CatVal>> {
    let outer: Vec<Vec<Bound<'_, PyAny>>> = items.extract()?;
    if outer.is_empty() || outer[0].is_empty() {
        return Err(invalid("expected non-empty 2D table"));
    }
    let rows = outer.len();
    let cols = outer[0].len();
    if outer.iter().any(|r| r.len() != cols) {
        return Err(invalid("expected rectangular 2D table"));
    }
    let mut flat = Vec::with_capacity(rows * cols);
    for row in outer {
        for cell in row {
            flat.push(extract_cat(&cell)?);
        }
    }
    Array2::from_shape_vec((rows, cols), flat).map_err(|_| invalid("invalid table shape"))
}

fn opt_table_to_py<'py>(
    py: Python<'py>,
    arr: Array2<Option<CatVal>>,
) -> PyResult<Bound<'py, PyList>> {
    let (rows, cols) = arr.dim();
    let outer = PyList::empty(py);
    for i in 0..rows {
        let row = PyList::empty(py);
        for j in 0..cols {
            match &arr[[i, j]] {
                Some(v) => row.append(cat_to_py(py, v)?)?,
                None => row.append(py.None())?,
            }
        }
        outer.append(row)?;
    }
    Ok(outer)
}

#[pyclass(frozen)]
pub struct LabelEnc(LabelEncoder<CatVal>);

#[pymethods]
impl LabelEnc {
    #[new]
    fn new(py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<Self> {
        let vals = extract_seq(y)?;
        py.detach(|| LabelEncoder::fit(&vals))
            .map(Self)
            .map_err(invalid)
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        cats_to_py(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let vals = extract_seq(y)?;
        let codes = py.detach(|| self.0.transform(&vals)).map_err(invalid)?;
        Ok(codes.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, codes: Classes<'_>) -> PyResult<Bound<'py, PyList>> {
        let codes = codes.as_array().to_owned();
        let vals = py
            .detach(|| self.0.inverse_transform(&codes))
            .map_err(invalid)?;
        cats_to_py(py, &vals)
    }
}

#[pyclass(frozen)]
pub struct LabelBin(LabelBinarizer<CatVal>);

#[pymethods]
impl LabelBin {
    #[new]
    fn new(py: Python<'_>, y: &Bound<'_, PyAny>, neg_label: f64, pos_label: f64) -> PyResult<Self> {
        let vals = extract_seq(y)?;
        py.detach(|| LabelBinarizer::fit(&vals)?.with_labels(neg_label, pos_label))
            .map(Self)
            .map_err(invalid)
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        cats_to_py(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'_, PyAny>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let vals = extract_seq(y)?;
        if sparse {
            let z = py
                .detach(|| self.0.transform_sparse(&vals))
                .map_err(invalid)?;
            return output(py, z, true);
        }
        let z = py.detach(|| self.0.transform(&vals)).map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }

    fn inverse<'py>(
        &self,
        py: Python<'py>,
        y: X<'_>,
        threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let y = y.as_array().to_owned();
        let vals = py
            .detach(|| match threshold {
                Some(t) => self.0.inverse_at(&y, t),
                None => self.0.inverse_transform(&y),
            })
            .map_err(invalid)?;
        cats_to_py(py, &vals)
    }
}

#[pyclass(frozen)]
pub struct MultiLabelBin(MultiLabelBinarizer<CatVal>);

impl MultiLabelBin {
    fn encode<'py>(
        &self,
        py: Python<'py>,
        rows: &[Vec<CatVal>],
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let indicators = py
            .detach(|| self.0.transform_sparse(rows))
            .map_err(invalid)?;
        output(py, indicators, sparse)
    }
}

#[pymethods]
impl MultiLabelBin {
    /// `None` learns only the vocabulary. Otherwise reuse the same owned
    /// labels for the indicator matrix without a second Python traversal.
    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        sparse: Option<bool>,
    ) -> PyResult<(Self, Option<Bound<'py, PyAny>>)> {
        let rows = extract_rows(rows)?;
        let model = Self(
            py.detach(|| MultiLabelBinarizer::fit(&rows))
                .map_err(invalid)?,
        );
        let z = sparse.map(|s| model.encode(py, &rows, s)).transpose()?;
        Ok((model, z))
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        cats_to_py(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'_, PyAny>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.encode(py, &extract_rows(rows)?, sparse)
    }

    fn inverse<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyList>> {
        let rows = py
            .detach(|| self.0.inverse_transform(x.view()))
            .map_err(invalid)?;
        let outer = PyList::empty(py);
        for row in rows {
            outer.append(cats_to_py(py, &row)?)?;
        }
        Ok(outer)
    }
}

enum OrdinalModel {
    Numeric(OrdinalEncoder<f64>),
    Mixed(OrdinalEncoder<CatVal>),
}

#[pyclass(frozen)]
pub struct OrdinalEnc(OrdinalModel);

fn ordinal_fit<T: PartialOrd + Clone>(
    table: &Array2<T>,
    detect: fn(&T) -> bool,
    missing: f64,
    unknown: Option<f64>,
) -> sklearn_rust::Result<OrdinalEncoder<T>> {
    let model = OrdinalEncoder::fit_with_missing(table, detect, missing)?;
    match unknown {
        Some(v) => model.with_unknown_value(v),
        None => Ok(model),
    }
}

fn numbers(x: X<'_>) -> PyResult<Matrix> {
    let table = x.as_array();
    if table.iter().any(|v| v.is_infinite()) {
        return Err(invalid("expected finite categories or NaN"));
    }
    Ok(table.to_owned())
}

// A numeric fit can still receive an object query. An integer not exactly
// representable in f64 cannot equal any learned key. Infinity is outside the
// fitted domain, so these values go through the regular unknown policy.
fn numeric_key(value: CatVal) -> f64 {
    match value {
        CatVal::Float(f) => f,
        CatVal::Nan => f64::NAN,
        CatVal::Int(i) if cmp_int_float(i.into(), i as f64) == Some(Ordering::Equal) => i as f64,
        CatVal::Upper(i) if cmp_int_float(i.into(), i as f64) == Some(Ordering::Equal) => i as f64,
        _ => f64::INFINITY,
    }
}

#[pymethods]
impl OrdinalEnc {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        unknown_value: Option<f64>,
        encoded_missing_value: f64,
    ) -> PyResult<Self> {
        let model = if let Ok(array) = x.extract::<X<'_>>() {
            let table = numbers(array)?;
            py.detach(|| ordinal_fit(&table, |v| v.is_nan(), encoded_missing_value, unknown_value))
                .map(OrdinalModel::Numeric)
        } else {
            let table = extract_table(x)?;
            py.detach(|| {
                ordinal_fit(
                    &table,
                    |v| matches!(v, CatVal::Nan),
                    encoded_missing_value,
                    unknown_value,
                )
            })
            .map(OrdinalModel::Mixed)
        };
        model.map(Self).map_err(invalid)
    }

    fn has_missing(&self) -> bool {
        match &self.0 {
            OrdinalModel::Numeric(m) => m
                .categories()
                .any(|col| col.last().is_some_and(|v| v.is_nan())),
            OrdinalModel::Mixed(m) => m
                .categories()
                .any(|col| matches!(col.last(), Some(CatVal::Nan))),
        }
    }

    fn categories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let outer = PyList::empty(py);
        match &self.0 {
            OrdinalModel::Numeric(m) => {
                for col in m.categories() {
                    outer.append(col.to_pyarray(py))?;
                }
            }
            OrdinalModel::Mixed(m) => {
                for col in m.categories() {
                    outer.append(cats_to_py(py, col)?)?;
                }
            }
        }
        Ok(outer)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = match &self.0 {
            OrdinalModel::Numeric(m) => {
                let table = match x.extract::<X<'_>>() {
                    Ok(array) => numbers(array)?,
                    Err(_) => extract_table(x)?.mapv_into_any(numeric_key),
                };
                py.detach(|| m.transform_owned(table))
            }
            OrdinalModel::Mixed(m) => {
                let table = extract_table(x)?;
                py.detach(|| m.transform(&table))
            }
        }
        .map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Bound<'py, PyList>> {
        let z = z.as_array().to_owned();
        match &self.0 {
            OrdinalModel::Numeric(m) => {
                let decoded = py.detach(|| m.inverse_transform(&z)).map_err(invalid)?;
                let outer = PyList::empty(py);
                for row in decoded.rows() {
                    outer.append(row.to_vec())?;
                }
                Ok(outer)
            }
            OrdinalModel::Mixed(m) => {
                let decoded = py.detach(|| m.inverse_transform(&z)).map_err(invalid)?;
                opt_table_to_py(py, decoded)
            }
        }
    }
}

#[pyclass(frozen)]
pub struct OneHotEnc(OneHotEncoder<CatVal>);

#[pymethods]
impl OneHotEnc {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        drop: Option<&str>,
        ignore_unknown: bool,
    ) -> PyResult<Self> {
        let drop = match drop {
            None => DropCategory::None,
            Some("first") => DropCategory::First,
            Some("if_binary") => DropCategory::IfBinary,
            Some(_) => return Err(invalid("expected None, 'first', or 'if_binary'")),
        };
        let table = extract_table(x)?;
        py.detach(|| OneHotEncoder::fit_with_options(&table, drop, ignore_unknown))
            .map(Self)
            .map_err(invalid)
    }

    fn categories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let outer = PyList::empty(py);
        for col in self.0.categories() {
            outer.append(cats_to_py(py, col)?)?;
        }
        Ok(outer)
    }

    fn n_features_out(&self) -> usize {
        self.0.n_features_out()
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let table = extract_table(x)?;
        if sparse {
            let z = py
                .detach(|| self.0.transform_sparse(&table))
                .map_err(invalid)?;
            return output(py, z, true);
        }
        let z = py.detach(|| self.0.transform(&table)).map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }

    fn inverse<'py>(&self, py: Python<'py>, z: &Input) -> PyResult<Bound<'py, PyList>> {
        let decoded = py
            .detach(|| self.0.inverse_transform(z.view()))
            .map_err(invalid)?;
        opt_table_to_py(py, decoded)
    }
}
