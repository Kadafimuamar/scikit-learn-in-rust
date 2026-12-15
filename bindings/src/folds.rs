//! Own split indices before releasing the interpreter. A splitter may reuse
//! its output buffers, so snapshot each pair before requesting the next one.
use super::{Classes, invalid};
use pyo3::prelude::*;
use sklearn_rust::model_selection::Split;

#[pyclass(frozen)]
pub struct Splits(Vec<Split>);

#[pymethods]
impl Splits {
    #[new]
    fn new(pairs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut splits = Vec::new();
        for pair in pairs.try_iter()? {
            let pair = pair?;
            let (train, test): (Classes<'_>, Classes<'_>) = pair.extract()?;
            splits.push(Split {
                train: train.as_array().to_vec(),
                test: test.as_array().to_vec(),
            });
        }
        if splits.is_empty() {
            return Err(invalid("expected at least one validation split"));
        }
        Ok(Self(splits))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }
}

#[derive(FromPyObject)]
pub enum Cv<'py> {
    Count(usize),
    Explicit(PyRef<'py, Splits>),
}

impl Cv<'_> {
    pub fn parts(&self) -> (usize, Option<&[Split]>) {
        match self {
            Self::Count(count) => (*count, None),
            Self::Explicit(splits) => (splits.0.len(), Some(&splits.0)),
        }
    }
}
