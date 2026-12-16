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

**Does a sparse branch make the whole result sparse?** In Python, four
different IDs give four one-hot columns with four stored entries in 16
cells. At the default `sparse_threshold=0.3`, `ColumnTransformer` chooses
CSR because `4/16 < 0.3`. Pass through a dense column of zeros and all
four of its cells count as stored: `8/20` now gives a dense result.
The fitted `sparse_output_` decision applies to later queries, even if
every ID is unknown. `FeatureUnion` returns CSR whenever any branch is
sparse. [Try the weighted, mixed and wide examples](../tests/test_full_coverage.py).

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

**Can a fold disappear in the average?** Consider two candidates with
scores `[10¹⁶, 1, −10¹⁶]` and `[0.4, 0.4, 0.4]`. The first mean is
`1/3`, so the second candidate wins when maximizing. Dividing each
score by three before adding can give the first candidate `0.5`:
the small middle term rounds to one full step between large numbers.
The native search and cutoff tuner keep the rounding residuals and
divide after adding. If the sum overflows, they retry in smaller
power-of-two units. The original fold scores stay in caller order.
[Lean checks the exact margin under permutations](../proofs/Baselines.lean);
[Rust exercises all six orders](../tests/grid_search.rs). Compensation
reduces rounding error but cannot guarantee exact sums for every input.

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

## What does a draw buy?

With three penalties `[0.1, 1, 10]` and two intercept choices, a finite
search has six positions. A budget of six tries every combination once;
a budget of eight also tries six and the Python wrapper warns. Repeated
values still occupy distinct positions. For example, `[1, 1, 10]` gives
`1` two chances on the first draw.

Rust's `sample_parameter_indices` and both `RandomizedSearchCV` paths use
the same seeded sampler for finite grids. Pass an integer seed to compare
draws with scikit-learn. Python sorts parameter names and decodes only
the selected positions: with `alpha` first and `fit_intercept` last,
position 3 selects the second penalty and second intercept choice.
For small budgets the sampler tracks the positions already drawn instead
of shuffling the whole grid. If any Python parameter supplies `rvs`, the
search draws with replacement and spends the full budget.

## When a fold leaves rows out

Imagine predicting tomorrow's demand from the last three days. Today's
count arrives a day late. With rows numbered from zero, a forecast for
days **4 and 5** can train on **0, 1, 2**. Row **3** is the reporting gap;
rows **6 and 7** are still in the future. Training on every row outside
the test set would leak all three.

```rust
use sklearn_rust::{array, linear_model::RidgeCV, model_selection::Split};

let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.], [7.]];
let y = array![2., 3., 5., 9., 7., 9., 12., 15.];
let windows = [
    Split { train: vec![0, 1, 2], test: vec![4, 5] },
    Split { train: vec![2, 3, 4], test: vec![6, 7] },
];
let fit = RidgeCV::new([0.1, 1.]).fit_with_splits(&x, &y, &windows, None)?;
assert_eq!(fit.scores.dim(), (2, 1));
```

The last argument is an optional weight vector for the full dataset.
Each fold uses the supplied indices in order. Selection weights folds
equally; the final refit uses all eight rows. To test that refit, hold
back later days **before** calling `fit_with_splits`.

For a fixed candidate, changing a gap row cannot affect a score computed
only from these two lists. [Lean checks this property](../proofs/Baselines.lean)
for arbitrary ordered lists. Use `AlphaGrid::Fixed` to test it with Lasso:
an automatic penalty grid depends on correlations from the full sample.

| Rust entry point | Estimators |
|---|---|
| `fit_with_splits` | `LassoCV`, `ElasticNetCV`, both multitask variants, `RidgeCV`, `RidgeClassifierCV`, `LogisticRegressionCV` |
| `solve_with_splits` | `RidgeCV` with several responses |
| `select_with_splits` | `LarsCV`, `LassoLarsCV`, `OrthogonalMatchingPursuitCV` |
| `fit_with_splits(x, splits)` | `GraphicalLassoCV` |

These paths accept one holdout, rolling windows and repeated validation
across splits. Within a split, both sides must be nonempty, unique,
disjoint and in range. R² needs at least two validation rows. Logistic
training needs positive mass for each class. For ordinary K-fold, pass
the integer count to avoid storing every training index.

In Python, `cv` also accepts `(train, test)` pairs of integer vectors
or boolean masks, including a generator consumed once per fit. Use a
fresh generator on refit. A splitter receives `X`, `y` and, if provided,
`groups` before native label encoding. For example, keep each store in
one fold with `RidgeCV(cv=GroupKFold(4)).fit(X, y, groups=store_ids)`,
using `GroupKFold` from scikit-learn. `groups` goes to the splitter,
not to the underlying estimator. Stacking still needs exactly one
validation prediction per row; cross-fitted target encoding also
requires complementary training sets.

Try the [native checks](../tests/validation_plans.rs), [Python comparisons](../tests/test_native_cv.py)
and `cargo xtask reference selection_reference`. The reference compares
weighted sparse Lasso paths with scikit-learn on grouped and gapped rows.

## Can reversing a threshold list change the winner?

Suppose the validation probabilities are 0.2 and 0.8, and only the
second row is positive. Cutoffs `[0.99, 0.5, 0.01]` give accuracies
`[0.5, 1, 0.5]` using `probability >= cutoff`. Reversing the list
must still select 0.5. For an exact tie, the first maximum wins.

Python `TunedThresholdClassifierCV` averages scores at each supplied
cutoff, giving each fold equal weight. This deliberately differs from
scikit-learn 1.10.0, whose interpolation assumes ascending cutoffs even
for an explicit list. With an integer count, different folds can have
different probability ranges, so interpolation onto a common grid is
still needed. [Try the six permutations and the holdout checks](../tests/test_cv_splits.py).

## Which rows teach the probability curve?

Train a classifier on one part of the data and ask it for probabilities
on a separate holdout. Suppose the two negative rows get `0.25` and the
two positive rows get `0.75`. Platt scaling smooths the negative target
to `1 / (2 + 2)` and the positive target to `(2 + 1) / (2 + 2)`. The
reported probabilities already match those targets. The fitted sigmoid
of the **log-odds** should therefore leave even an unseen `0.6` at `0.6`.
Using the training counts, or fitting a regularized classifier on the
raw probabilities, changes this answer.

`CalibratedClassifierCV` fits one curve per binary fold and uses the
complement for the other label. With more classes it fits one curve per
class and normalizes the row before averaging across folds. Each training
fold needs every class; the holdout can lack one. The Python wrapper
prefers `predict_proba`, as in scikit-learn 1.10, and falls back to
`decision_function`. Margins go straight to the curve. Isotonic calibration
uses probabilities directly. The wrapper defaults to logistic regression;
pass the same base classifier on both sides for a paired comparison.

The [wrapper checks](../tests/test_calibration.py) exercise the example,
reversed class columns, probabilities and margins. Rust's
[`CalibrationMap`](../src/calibration.rs) also accepts precomputed holdout
responses. [Lean checks the signed correction](../proofs/Coordinate.lean)
used to evaluate the smoothed loss. Run `cargo xtask reference calibration_reference`
for the independent Rust comparison.

## What if every class gets one vote?

In a one-vs-one classifier, the pairs `(10, 20)`, `(10, 30)` and
`(20, 30)` might report margins `−0.412`, `+1.382` and `−0.043`.
A positive margin favors the larger label. The winners are `10`, `30`
and `20`: a three-way tie. Subtract each margin from the smaller label's
total and add it to the larger label's. Class `30` now has the largest
total, `1.382 − 0.043 = 1.339`.

Rust and Python add `s / (3 × (|s| + 1))` to the vote count for a class
with total `s`. The adjustment breaks this tie in favor of `30`, but
[cannot reverse a one-vote lead](../proofs/Baselines.lean). A probability-only
model contributes the larger label's probability directly; its predicted
label still determines the vote. The [shared reducer](../src/multiclass/votes.rs)
consumes one pair at a time. [Compare all three decisions](../tests/test_multiclass.py)
or run `cargo xtask reference multi_reference`.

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
