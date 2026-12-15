use super::{features::Input, invalid};
use numpy::{IntoPyArray, PyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::decomposition::{LatentDirichletAllocation, TopicLearning, TopicModel};

#[pyclass]
pub struct Topics(TopicModel);

type Priors = (usize, Option<f64>, Option<f64>, u32);
type Schedule<'a> = (&'a str, f64, f64, usize, f64);
type Stopping = (usize, Option<usize>, f64, f64, usize);

fn settings(
    priors: Priors,
    schedule: Schedule<'_>,
    stopping: Stopping,
) -> PyResult<LatentDirichletAllocation> {
    let (n_components, doc_topic_prior, topic_word_prior, seed) = priors;
    let (method, learning_decay, learning_offset, batch_size, total_samples) = schedule;
    let (max_iter, evaluate_every, perp_tol, mean_change_tol, max_doc_update_iter) = stopping;
    Ok(LatentDirichletAllocation {
        n_components,
        doc_topic_prior,
        topic_word_prior,
        seed,
        learning_method: match method {
            "batch" => TopicLearning::Batch,
            "online" => TopicLearning::Online,
            _ => return Err(invalid("expected batch or online topic updates")),
        },
        learning_decay,
        learning_offset,
        max_iter,
        batch_size,
        evaluate_every,
        total_samples,
        perp_tol,
        mean_change_tol,
        max_doc_update_iter,
    })
}

#[pymethods]
impl Topics {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        priors: Priors,
        schedule: Schedule<'_>,
        stopping: Stopping,
        partial: bool,
    ) -> PyResult<Self> {
        let cfg = settings(priors, schedule, stopping)?;
        py.detach(|| {
            if partial {
                cfg.partial_fit(x.view())
            } else {
                cfg.fit(x.view())
            }
        })
        .map(Self)
        .map_err(invalid)
    }

    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        priors: Priors,
        schedule: Schedule<'_>,
        stopping: Stopping,
    ) -> PyResult<()> {
        let cfg = settings(priors, schedule, stopping)?;
        py.detach(|| self.0.partial_fit_with_config(x.view(), cfg))
            .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.0;
        let out = PyDict::new(py);
        out.set_item("components_", m.components().to_pyarray(py))?;
        out.set_item(
            "exp_dirichlet_component_",
            m.exp_dirichlet_component().to_pyarray(py),
        )?;
        out.set_item("doc_topic_prior_", m.doc_topic_prior())?;
        out.set_item("topic_word_prior_", m.topic_word_prior())?;
        out.set_item("n_batch_iter_", m.n_batch_iter())?;
        // sklearn stops before advancing n_iter_ on the converging pass.
        out.set_item("n_iter_", m.n_iter() - usize::from(m.converged()))?;
        out.set_item("converged_", m.converged())?;
        if let Some(value) = m.bound() {
            out.set_item("bound_", value)?;
        }
        Ok(out)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let out = py
            .detach(|| {
                if normalize {
                    self.0.transform(x.view())
                } else {
                    self.0.unnormalized_transform(x.view())
                }
            })
            .map_err(invalid)?;
        Ok(out.into_pyarray(py))
    }

    fn score(&self, py: Python<'_>, x: &Input) -> PyResult<f64> {
        py.detach(|| self.0.score(x.view())).map_err(invalid)
    }

    fn perplexity(&self, py: Python<'_>, x: &Input, subsample: bool) -> PyResult<f64> {
        py.detach(|| self.0.perplexity_with_subsampling(x.view(), subsample))
            .map_err(invalid)
    }
}
