# Native cross-validation and grid search

```sh
cargo run --locked --example mixed_pipeline
cargo run --locked --example grid_search
cargo xtask reference selection_reference
```

The [mixed-data example](../examples/mixed_pipeline.rs) fits imputation,
scaling and one-hot encoding on four training rows and classifies an unseen
category. The [Adult reader](../benchmarks/src/real/adult.rs) uses the same
`ColumnTransformer` with dense output for both benchmark workers. Selecting
`Output::Sparse` keeps the categorical block in CSR. The order of branches
and the order of the columns in each branch determine the feature order.
With `full`, earlier integrations are available via `compose::backend`,
`pipeline::backend` and `model_selection::backend`.

`sklearn_rust::model_selection` provides seeded stratified and grouped folds,
expanding time splits, and `GridSearchCV`. See `examples/grid_search.rs`.
Candidates are ordered configuration values; fit, predict and scoring closures
can call any native estimator, including `Pipeline::fit` and the returned
pipeline's `predict`. Fit must construct a fresh estimator on every call and
must not read validation data or retain state across calls. Preprocessing
belongs inside that closure, not before splitting.

Scores must be finite. Specify `Direction::Minimize` or `Maximize` explicitly;
scores are not negated. Means weight folds equally, not by test-set size.
Exact ties select the first candidate. Search returns all per-fold scores and
refits the winning configuration on the entire supplied dataset. It propagates
the first fit, prediction or scoring error rather than substituting a score.

Stratification uses seeded MT19937 and the crate's class allocation. Group folds
shuffle equal-sized groups with the seed and greedily balance sample counts;
groups never cross a fold. Time splits require finite strictly increasing
timestamps, use expanding training windows and optionally exclude a gap of rows.
Equal timestamps are rejected, rather than potentially leaking simultaneous
observations. Split generators need not match other libraries' group allocation.
Custom `Split` values are checked for nonempty, disjoint, unique, in-range rows,
but their group and temporal semantics are the caller's responsibility.

Search is sequential (one fit at a time); an estimator may itself use threads.
Each fold copies selected training and validation rows, and fitted preprocessing
may allocate additional dense or sparse matrices. Peak memory is therefore
roughly one fold's copies plus one fitted model and its intermediates, in addition
to the original data and the stored split indices and scores. Refit uses the
original full dataset. For custom data types implement `SelectRows` with owned
row selection; its implementation is responsible for validating its own shape.
With feature `full`, the upstream backend remains at `model_selection::backend`.

## One pipeline per label column

A parcel can have both a route and a bin. The route numbers and bin numbers
need not match. `MultiOutputClassifier` trains one independent classifier
for each column and returns its original labels. Give it a dense Rust
`Pipeline` to fit preprocessing separately with each classifier:

```rust
use sklearn_rust::{
    array, feature_selection::VarianceThreshold, multioutput::MultiOutputClassifier,
    neighbors::KNeighborsClassifier, pipeline::Pipeline,
};

let x = array![[0., 5.], [1., 5.], [2., 5.], [3., 5.]];
let y = array![[7, 2], [7, 8], [42, 2], [42, 8]];
let vote = KNeighborsClassifier::new().with_n_neighbors(1);
let step = Pipeline::new(VarianceThreshold(0.), vote);
let fit = MultiOutputClassifier::new(step).fit(&x, &y)?;
let q = array![[0.9, 1e6], [2.2, -1e6]];
assert_eq!(fit.predict(&q)?, array![[7, 8], [42, 2]]);
```

The second sensor was constant during training. Both pipelines discard it
even when it varies on the new rows. Check each fitted selection through
`fit.estimators()[j].transformer.indices()`.

The Rust adapter exposes label prediction. `LogisticRegression`,
`RidgeClassifier`, `KNeighborsClassifier` and `DecisionTreeClassifier`
work directly as final steps. For a label-only fit function, use
[`ClassifierStep::new`](../src/pipeline/classification.rs). A pipeline
does not infer probability or margin support from its final step.

`cargo xtask reference multi_reference` checks this pattern with one
Ridge classifier per output, 32,768 training rows and 4,097 queries.
The [test](../benchmarks/tests/multi_reference.rs) compares training
masks, sorted label sets of sizes two, three and four, and all 12,291
held-out labels with scikit-learn.
