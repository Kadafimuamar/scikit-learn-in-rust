use super::{X, features::Input, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::cluster::{
    AgglomerativeClustering, AgglomerativeClusters, Birch, BirchClusters, DistanceMetric,
    FeatureAgglomeration, FeatureGroups, Linkage, TreeCut,
};

pub fn metric(name: &str) -> PyResult<DistanceMetric> {
    Ok(match name {
        "euclidean" | "l2" => DistanceMetric::Euclidean,
        "manhattan" | "l1" | "cityblock" => DistanceMetric::Manhattan,
        "cosine" => DistanceMetric::Cosine,
        "precomputed" => DistanceMetric::Precomputed,
        _ => {
            return Err(invalid(
                "expected euclidean, manhattan, cosine or precomputed distances",
            ));
        }
    })
}

fn cut(count: Option<usize>, threshold: Option<f64>) -> PyResult<TreeCut> {
    match (count, threshold) {
        (Some(k), None) => Ok(TreeCut::Count(k)),
        (None, Some(t)) => Ok(TreeCut::Distance(t)),
        _ => Err(invalid(
            "set exactly one of n_clusters and distance_threshold",
        )),
    }
}

enum Fit {
    Rows(AgglomerativeClusters),
    Columns(FeatureGroups),
}
#[pyclass]
pub struct Hierarchy(Fit);

impl Hierarchy {
    fn clustering(&self) -> &AgglomerativeClusters {
        match &self.0 {
            Fit::Rows(a) => a,
            Fit::Columns(g) => g.clustering(),
        }
    }
    fn groups(&self) -> PyResult<&FeatureGroups> {
        match &self.0 {
            Fit::Columns(g) => Ok(g),
            _ => Err(invalid("expected a feature grouping")),
        }
    }
}

#[pymethods]
impl Hierarchy {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        columns: bool,
        linkage: &str,
        distance: &str,
        count: Option<usize>,
        threshold: Option<f64>,
    ) -> PyResult<Self> {
        let cfg = AgglomerativeClustering {
            cut: cut(count, threshold)?,
            metric: metric(distance)?,
            linkage: match linkage {
                "ward" => Linkage::Ward,
                "complete" => Linkage::Complete,
                "average" => Linkage::Average,
                "single" => Linkage::Single,
                _ => {
                    return Err(invalid(
                        "expected ward, complete, average or single linkage",
                    ));
                }
            },
        };
        py.detach(|| {
            if columns {
                FeatureAgglomeration(cfg).fit(x.view()).map(Fit::Columns)
            } else {
                cfg.fit(x.view()).map(Fit::Rows)
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>, distances: bool) -> PyResult<Bound<'py, PyDict>> {
        let a = self.clustering();
        let attrs = PyDict::new(py);
        attrs.set_item("n_clusters_", a.n_clusters)?;
        attrs.set_item("n_leaves_", a.tree.n_leaves())?;
        attrs.set_item("n_connected_components_", 1)?;
        attrs.set_item("labels_", a.labels.clone().into_pyarray(py))?;
        attrs.set_item("children_", a.tree.children().clone().into_pyarray(py))?;
        if distances {
            attrs.set_item("distances_", a.tree.distances().clone().into_pyarray(py))?;
        }
        Ok(attrs)
    }
    fn cut<'py>(
        &self,
        py: Python<'py>,
        count: Option<usize>,
        threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let split = cut(count, threshold)?;
        Ok(py
            .detach(|| self.clustering().tree.cut(split))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let groups = self.groups()?;
        Ok(py
            .detach(|| groups.transform(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let groups = self.groups()?;
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| groups.inverse_transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct SummaryTree(BirchClusters);

#[pymethods]
impl SummaryTree {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        threshold: f64,
        branching_factor: usize,
        n_clusters: Option<usize>,
        compute_labels: bool,
    ) -> PyResult<Self> {
        let cfg = Birch {
            threshold,
            branching_factor,
            n_clusters,
            compute_labels,
        };
        py.detach(|| cfg.fit(x.view())).map(Self).map_err(invalid)
    }
    fn update(
        &mut self,
        py: Python<'_>,
        x: Option<&Input>,
        threshold: f64,
        branching_factor: usize,
        k: Option<usize>,
        labels: bool,
    ) -> PyResult<()> {
        let cfg = Birch {
            threshold,
            branching_factor,
            n_clusters: k,
            compute_labels: labels,
        };
        py.detach(|| match x {
            Some(x) => self.0.partial_fit_with_config(x.view(), cfg),
            None => self.0.finalize(k),
        })
        .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item(
            "subcluster_centers_",
            self.0.subcluster_centers().clone().into_pyarray(py),
        )?;
        attrs.set_item(
            "subcluster_labels_",
            self.0.subcluster_labels().clone().into_pyarray(py),
        )?;
        attrs.set_item(
            "subcluster_sizes_",
            self.0.subcluster_sizes().into_pyarray(py),
        )?;
        attrs.set_item(
            "subcluster_radii_",
            self.0.subcluster_radii().into_pyarray(py),
        )?;
        attrs.set_item("n_samples_seen_", self.0.count())?;
        if let Some(labels) = &self.0.labels {
            attrs.set_item("labels_", labels.clone().into_pyarray(py))?;
        }
        Ok(attrs)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.transform(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
