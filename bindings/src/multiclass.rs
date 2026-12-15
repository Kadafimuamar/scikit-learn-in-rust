use super::{Classes, Y, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::multiclass::PairwiseVotes;

#[pyfunction]
pub fn pairwise_decisions<'py>(
    py: Python<'py>,
    rows: usize,
    classes: usize,
    responses: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut votes = PairwiseVotes::new(rows, classes).map_err(invalid)?;
    for pair in responses.try_iter()? {
        let pair = pair?;
        let (labels, scores): (Classes<'_>, Y<'_>) = pair.extract()?;
        votes
            .push(labels.as_array(), scores.as_array())
            .map_err(invalid)?;
    }
    Ok(py
        .detach(|| votes.finish())
        .map_err(invalid)?
        .into_pyarray(py))
}
