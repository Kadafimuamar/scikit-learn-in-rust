use super::{
    ClassificationCriterion as Criterion, Node, Tree, TreeOptions, check_features, goes_left,
};
use crate::{
    Labels, Matrix, Result, Vector,
    sample_weight::{self, Rules},
};
use rand::{Rng, SeedableRng, rngs::StdRng};

#[derive(Clone, Copy)]
pub(super) enum Target<'a> {
    Classes(&'a Labels, usize, Criterion),
    Numbers(&'a Vector),
}

// Weighted loss is mass times impurity. Moving one row changes only one
// histogram bin, so even entropy costs constant time per candidate boundary.
#[derive(Clone)]
struct Stats {
    mass: f64,
    bins: Vector,
    sum: f64,
    moment: f64,
    origin: f64,
}

fn cost(weight: f64, criterion: Criterion) -> f64 {
    match criterion {
        Criterion::Gini => weight * weight,
        _ if weight > 0. => weight * weight.log2(),
        _ => 0.,
    }
}

impl Stats {
    fn new(y: Target<'_>, first: usize) -> Self {
        let (size, origin) = match y {
            Target::Classes(_, k, _) => (k, 0.),
            Target::Numbers(values) => (0, values[first]),
        };
        Self {
            mass: 0.,
            bins: Vector::zeros(size),
            sum: 0.,
            moment: 0.,
            origin,
        }
    }
    fn add(&mut self, y: Target<'_>, i: usize, w: f64) {
        self.mass += w;
        match y {
            Target::Classes(codes, _, criterion) => {
                let bin = &mut self.bins[codes[i]];
                let next = *bin + w;
                self.moment += cost(next, criterion) - cost(*bin, criterion);
                *bin = next;
            }
            Target::Numbers(values) => {
                // Translate at every node to avoid subtracting large raw squares.
                let d = values[i] - self.origin;
                self.sum += w * d;
                self.moment += w * d * d;
            }
        }
    }
    fn loss(&self, y: Target<'_>) -> f64 {
        match y {
            Target::Classes(_, _, Criterion::Gini) => self.mass - self.moment / self.mass,
            Target::Classes(_, _, _) => self.mass * self.mass.log2() - self.moment,
            Target::Numbers(_) => self.moment - self.sum / self.mass * self.sum,
        }
    }
    fn prediction(self) -> Vector {
        if self.bins.is_empty() {
            Vector::from_vec(vec![self.origin + self.sum / self.mass])
        } else {
            self.bins / self.mass
        }
    }
}

struct Split {
    feature: usize,
    threshold: f64,
    missing_left: bool,
    gain: f64,
}

struct Search<'a> {
    x: &'a Matrix,
    y: Target<'a>,
    weights: &'a Vector,
    options: TreeOptions,
    random: bool,
    rng: StdRng,
    features: Vec<usize>,
    sorted: Vec<(f64, usize)>,
}

impl Search<'_> {
    fn best_split(&mut self, rows: &[usize], parent: &Stats, loss: f64) -> Option<Split> {
        let mut best: Option<Split> = None;
        let budget = self.options.max_features.resolve(self.x.ncols());
        let mut examined = 0;
        for j in 0..self.features.len() {
            if examined >= budget && best.is_some() {
                break;
            }
            let next = self.rng.random_range(j..self.features.len());
            self.features.swap(j, next);
            let feature = self.features[j];
            self.sorted.clear();
            let (mut min, mut max, mut missing) = (f64::INFINITY, f64::NEG_INFINITY, 0);
            for &i in rows {
                let mut v = self.x[[i, feature]] as f32 as f64;
                if v.is_nan() {
                    missing += 1;
                    v = f64::INFINITY;
                } else {
                    min = min.min(v);
                    max = max.max(v);
                }
                self.sorted.push((v, i));
            }
            if missing == rows.len() || (missing == 0 && max <= min + 1e-7) {
                continue;
            }
            examined += 1;
            let mut consider =
                |threshold: f64, missing_left: bool, n: usize, left: &Stats, right: &Stats| {
                    if n.min(rows.len() - n) < self.options.min_samples_leaf
                        || left.mass <= 0.
                        || right.mass <= 0.
                    {
                        return;
                    }
                    let gain = loss - left.loss(self.y).max(0.) - right.loss(self.y).max(0.);
                    if gain.is_finite() && best.as_ref().is_none_or(|s| gain > s.gain) {
                        let missing_left = if missing == 0 {
                            n > rows.len() - n
                        } else {
                            missing_left
                        };
                        best = Some(Split {
                            feature,
                            threshold,
                            missing_left,
                            gain,
                        });
                    }
                };
            let move_row = |i: usize, left: &mut Stats, right: &mut Stats| {
                left.add(self.y, i, self.weights[i]);
                right.add(self.y, i, -self.weights[i]);
            };

            if self.random {
                // Extra trees require no sort: one linear partition per feature.
                let threshold = if min == max {
                    f64::INFINITY
                } else {
                    self.rng.random_range(min..max)
                };
                let missing_left = missing > 0 && min != max && self.rng.random();
                let mut left = Stats::new(self.y, rows[0]);
                let mut right = parent.clone();
                let mut n = 0;
                for &(v, i) in &self.sorted {
                    if goes_left(v, threshold, missing_left) {
                        move_row(i, &mut left, &mut right);
                        n += 1;
                    }
                }
                consider(threshold, missing_left, n, &left, &right);
                continue;
            }

            self.sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let (finite, nans) = self.sorted.split_at(rows.len() - missing);
            for missing_left in [false, true] {
                if missing_left && missing == 0 {
                    break;
                }
                let mut left = Stats::new(self.y, rows[0]);
                let mut right = parent.clone();
                if missing_left {
                    for &(_, i) in nans {
                        move_row(i, &mut left, &mut right);
                    }
                }
                for (pos, &(value, i)) in finite.iter().enumerate() {
                    move_row(i, &mut left, &mut right);
                    let threshold = if pos + 1 == finite.len() {
                        if missing_left || missing == 0 {
                            break;
                        }
                        // A cut separating all finite values from missing rows.
                        f64::INFINITY
                    } else {
                        let next = finite[pos + 1].0;
                        if next <= value + 1e-7 {
                            continue;
                        }
                        (value + next) * 0.5
                    };
                    let n = pos + 1 + if missing_left { missing } else { 0 };
                    consider(threshold, missing_left, n, &left, &right);
                }
            }
        }
        best
    }
}

pub(super) fn validate(
    x: &Matrix,
    y: Target<'_>,
    weights: &Vector,
    options: TreeOptions,
) -> Result<()> {
    let (n, p) = x.dim();
    check_features(x, p)?;
    let count = match y {
        Target::Classes(codes, _, _) => codes.len(),
        Target::Numbers(values) => {
            if values.iter().any(|v| !v.is_finite()) {
                return Err("tree targets must be finite");
            }
            values.len()
        }
    };
    if count != n {
        return Err("expected one target per row");
    }
    sample_weight::check(Some(weights), n, Rules::FINITE_MASS)?;
    if options.max_depth == Some(0)
        || options.min_samples_split < 2
        || options.min_samples_leaf == 0
        || options.max_features.resolve(p) == 0
        || !options.min_impurity_decrease.is_finite()
        || options.min_impurity_decrease < 0.
    {
        return Err("invalid tree depth, sample limits, feature count or impurity decrease");
    }
    Ok(())
}

pub(super) fn build(
    x: &Matrix,
    y: Target<'_>,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
) -> Result<Tree> {
    validate(x, y, weights, options)?;
    grow(x, y, weights, options, random)
}

// Ensembles validate the shared matrix once before spawning workers.
pub(super) fn grow(
    x: &Matrix,
    y: Target<'_>,
    weights: &Vector,
    options: TreeOptions,
    random: bool,
) -> Result<Tree> {
    let (n, p) = x.dim();
    let mass = weights.sum();
    let mut search = Search {
        x,
        y,
        weights,
        options,
        random,
        rng: StdRng::seed_from_u64(options.random_state),
        features: (0..p).collect(),
        sorted: Vec::with_capacity(n),
    };
    let mut tree = Tree {
        nodes: Vec::new(),
        importance: Vector::zeros(p),
        impurity_decrease: 0.,
        depth: 0,
    };
    let mut ids: Vec<_> = (0..n).filter(|&i| weights[i] > 0.).collect();
    // Partition one array of row IDs in place. Even a very deep, unbalanced
    // tree uses no recursion and never copies the feature matrix at a split.
    let mut stack = vec![(ids.as_mut_slice(), 0, None::<usize>)];
    while let Some((rows, depth, parent)) = stack.pop() {
        let id = tree.nodes.len();
        if let Some(parent) = parent
            && let Node::Split { right, .. } = &mut tree.nodes[parent]
        {
            *right = id;
        }
        tree.depth = tree.depth.max(depth);
        let mut stats = Stats::new(y, rows[0]);
        for &i in rows.iter() {
            stats.add(y, i, weights[i]);
        }
        let loss = stats.loss(y);
        if !loss.is_finite() {
            return Err("tree impurity overflow; rescale targets or weights");
        }
        let eligible = depth < options.max_depth.unwrap_or(usize::MAX)
            && rows.len() >= options.min_samples_split
            && rows.len() / 2 >= options.min_samples_leaf
            && loss > stats.mass * f64::EPSILON
            && (stats.bins.is_empty() || stats.bins.iter().filter(|&&w| w > 0.).nth(1).is_some());
        let split = eligible
            .then(|| search.best_split(rows, &stats, loss))
            .flatten()
            .filter(|s| s.gain / mass + f64::EPSILON >= options.min_impurity_decrease);
        let Some(Split {
            feature,
            threshold,
            missing_left,
            gain,
        }) = split
        else {
            tree.nodes.push(Node::Leaf(stats.prediction()));
            continue;
        };
        tree.importance[feature] += gain.max(0.);
        tree.nodes.push(Node::Split {
            feature,
            threshold,
            missing_left,
            right: 0,
        });
        let mut cut = 0;
        for j in 0..rows.len() {
            let v = x[[rows[j], feature]] as f32 as f64;
            if goes_left(v, threshold, missing_left) {
                rows.swap(cut, j);
                cut += 1;
            }
        }
        let (left, right) = rows.split_at_mut(cut);
        stack.push((right, depth + 1, Some(id)));
        stack.push((left, depth + 1, None));
    }
    let total = tree.importance.sum();
    tree.impurity_decrease = total / mass;
    if total > 0. {
        tree.importance /= total;
    }
    Ok(tree)
}
