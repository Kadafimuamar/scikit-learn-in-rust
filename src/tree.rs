//! Single-output CART and randomized trees with weighted leaves and NaN routing.
//! Features are compared at `f32` precision, targets and statistics use `f64`.
use crate::{Axis, Labels, Matrix, Result, Vector, argmax};
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::ops::Deref;

pub(crate) mod boosting;
pub(crate) mod forest;
mod split;
use split::Target;

#[cfg(feature = "full")]
pub use ferrolearn_tree as backend;

#[derive(Clone, Copy, Debug, Default)]
pub enum ClassificationCriterion {
    #[default]
    Gini,
    Entropy,
    LogLoss,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum MaxFeatures {
    #[default]
    All,
    Sqrt,
    Log2,
    Count(usize),
}

impl MaxFeatures {
    pub fn resolve(self, p: usize) -> usize {
        match self {
            Self::All => p,
            Self::Count(n) => n.min(p),
            Self::Sqrt => (p as f64).sqrt() as usize,
            Self::Log2 => p.max(2).ilog2() as usize,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TreeOptions {
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub min_impurity_decrease: f64,
    pub max_features: MaxFeatures,
    pub random_state: u64,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.,
            max_features: MaxFeatures::All,
            random_state: 0,
        }
    }
}

/// Stored in depth-first order. The left child immediately follows its parent.
#[derive(Debug)]
pub enum Node {
    Split {
        feature: usize,
        threshold: f64,
        missing_left: bool,
        right: usize,
    },
    /// The regression mean or class probabilities in sorted class order.
    Leaf(Vector),
}

#[derive(Debug)]
pub struct Tree {
    nodes: Vec<Node>,
    importance: Vector,
    impurity_decrease: f64,
    depth: usize,
}

fn check_features(x: &Matrix, p: usize) -> Result<()> {
    if x.is_empty() || x.ncols() != p || x.iter().any(|&v| (v as f32).is_infinite()) {
        return Err(
            "expected a nonempty matrix of matching width with float32-range values or NaNs",
        );
    }
    Ok(())
}

// Search uses +∞ as a sortable missing-value sentinel; raw infinities are rejected.
fn goes_left(v: f64, threshold: f64, missing_left: bool) -> bool {
    if v.is_finite() {
        v <= threshold
    } else {
        missing_left
    }
}

impl Tree {
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    pub fn n_features(&self) -> usize {
        self.importance.len()
    }
    pub fn feature_importances(&self) -> &Vector {
        &self.importance
    }
    /// Total weighted reduction in impurity divided by training weight.
    pub fn impurity_decrease(&self) -> f64 {
        self.impurity_decrease
    }
    pub fn depth(&self) -> usize {
        self.depth
    }
    pub fn n_leaves(&self) -> usize {
        self.nodes.len().div_ceil(2)
    }

    fn leaf(&self, row: ArrayView1<f64>) -> (usize, &Vector) {
        let mut id = 0;
        loop {
            match &self.nodes[id] {
                Node::Leaf(values) => return (id, values),
                &Node::Split {
                    feature,
                    threshold,
                    missing_left,
                    right,
                } => {
                    let x = row[feature] as f32 as f64;
                    let left = goes_left(x, threshold, missing_left);
                    id = if left { id + 1 } else { right };
                }
            }
        }
    }

    fn map<T: Send>(&self, x: &Matrix, f: impl Fn(usize, &Vector) -> T + Sync) -> Result<Vec<T>> {
        check_features(x, self.n_features())?;
        Ok(x.axis_iter(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .map(|row| {
                let (id, values) = self.leaf(row);
                f(id, values)
            })
            .collect())
    }
    /// Node index of the leaf containing each query row.
    pub fn apply(&self, x: &Matrix) -> Result<Labels> {
        self.map(x, |id, _| id).map(Labels::from_vec)
    }
}

fn apply_trees(trees: &[Tree], x: &Matrix) -> Result<crate::Array2<usize>> {
    check_features(x, trees[0].n_features())?;
    let mut result = crate::Array2::zeros((x.nrows(), trees.len()));
    result
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut row)| {
            for (v, t) in row.iter_mut().zip(trees) {
                *v = t.leaf(x.row(i)).0;
            }
        });
    Ok(result)
}

/// Weighted classification tree with Gini or Shannon impurity.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecisionTreeClassifier {
    pub options: TreeOptions,
    pub criterion: ClassificationCriterion,
}
/// Weighted least-squares regression tree.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecisionTreeRegressor {
    pub options: TreeOptions,
}
/// Draw one random cut per candidate feature. The default subset size is √p.
#[derive(Clone, Copy, Debug)]
pub struct ExtraTreeClassifier {
    pub options: TreeOptions,
    pub criterion: ClassificationCriterion,
}
impl Default for ExtraTreeClassifier {
    fn default() -> Self {
        Self {
            options: TreeOptions {
                max_features: MaxFeatures::Sqrt,
                ..Default::default()
            },
            criterion: ClassificationCriterion::Gini,
        }
    }
}
/// Least-squares tree with randomized thresholds.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtraTreeRegressor {
    pub options: TreeOptions,
}

#[derive(Debug)]
pub struct FittedDecisionTreeClassifier {
    tree: Tree,
    classes: Vec<usize>,
}
#[derive(Debug)]
pub struct FittedDecisionTreeRegressor(Tree);

impl Deref for FittedDecisionTreeClassifier {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}
impl Deref for FittedDecisionTreeRegressor {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.0
    }
}

impl FittedDecisionTreeClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.map(x, |_, p| self.classes[argmax(p.view())])
            .map(Labels::from_vec)
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_features(x, self.n_features())?;
        let mut out = Matrix::zeros((x.nrows(), self.classes.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, mut row)| row.assign(self.leaf(x.row(i)).1));
        Ok(out)
    }
    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_proba(x)?.mapv_into(f64::ln))
    }
}
impl FittedDecisionTreeRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        self.map(x, |_, mean| mean[0]).map(Vector::from_vec)
    }
}

fn encode(y: &Labels) -> (Vec<usize>, Labels) {
    let mut classes = y.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let codes = y.mapv(|v| classes.binary_search(&v).unwrap());
    (classes, codes)
}

macro_rules! options {
    ($name:ident,$target:ty,$model:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_max_depth(mut self, v: Option<usize>) -> Self {
                self.options.max_depth = v;
                self
            }
            pub fn with_min_samples_split(mut self, v: usize) -> Self {
                self.options.min_samples_split = v;
                self
            }
            pub fn with_min_samples_leaf(mut self, v: usize) -> Self {
                self.options.min_samples_leaf = v;
                self
            }
            pub fn with_min_impurity_decrease(mut self, v: f64) -> Self {
                self.options.min_impurity_decrease = v;
                self
            }
            pub fn with_random_state(mut self, v: u64) -> Self {
                self.options.random_state = v;
                self
            }
            pub fn with_max_features(mut self, v: MaxFeatures) -> Self {
                self.options.max_features = v;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$model> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
    };
}

macro_rules! classifier {
    ($name:ident,$random:expr) => {
        options!($name, Labels, FittedDecisionTreeClassifier);
        impl $name {
            pub fn with_criterion(mut self, v: ClassificationCriterion) -> Self {
                self.criterion = v;
                self
            }
            pub fn fit_with_sample_weight(
                &self,
                x: &Matrix,
                y: &Labels,
                w: &Vector,
            ) -> Result<FittedDecisionTreeClassifier> {
                let (classes, codes) = encode(y);
                let target = Target::Classes(&codes, classes.len(), self.criterion);
                let tree = split::build(x, target, w, self.options, $random)?;
                Ok(FittedDecisionTreeClassifier { tree, classes })
            }
        }
    };
}

macro_rules! regressor {
    ($name:ident,$random:expr) => {
        options!($name, Vector, FittedDecisionTreeRegressor);
        impl $name {
            pub fn fit_with_sample_weight(
                &self,
                x: &Matrix,
                y: &Vector,
                w: &Vector,
            ) -> Result<FittedDecisionTreeRegressor> {
                split::build(x, Target::Numbers(y), w, self.options, $random)
                    .map(FittedDecisionTreeRegressor)
            }
        }
    };
}

classifier!(DecisionTreeClassifier, false);
classifier!(ExtraTreeClassifier, true);
regressor!(DecisionTreeRegressor, false);
regressor!(ExtraTreeRegressor, true);
