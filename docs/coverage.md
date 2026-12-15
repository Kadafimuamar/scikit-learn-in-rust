# Reading the estimator inventory

An import is just the first check. `cargo xtask catalog` builds a downstream
crate twice: with the default features for `core` paths, then with `full` for
the entire [pinned inventory](estimators.json). Each build checks both
qualified paths and the estimator names after importing all the estimator
modules together. The optional `python` flag
records inclusion in the binding export list. Neither flag checks model
quality. The [evidence viewer](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
links individual checks to the exact fixtures and recorded outcomes.

## Native replacements

Run `cargo xtask reference NAME` with the last column below, or omit `NAME`
to run the full independent comparison suite. These are Rust integration
tests using a pinned scikit-learn interpreter. Inputs are dense `f64` unless
specified. **Persistence:** support for incremental updates alone does
not imply a reloadable model. With `serde`, [SGD regression](streams/README.md#resume-an-online-model)
and [SGD classification](streams/online.md#7-what-survives-a-restart)
can resume from a checked fitted state, including the averaging counters.
The [ordered CSV commands](streams/checkpoints/) also save outstanding
questions, their original predictions and the score summaries. The separate
[versioned workflow](native-workflow.md) saves fitted mixed preprocessing
and Ridge together. The other wrappers and solvers below have no such guarantee.

For Python, a fresh estimator template and a saved fitted model serve
different purposes. Voting, stacking and recursive elimination copy the
constructor settings before training a new model. To reuse a trained
voter, wrap it in `FrozenEstimator`. Many fitted native objects still
cannot be copied with `deepcopy` or saved with `pickle` or `joblib`
([#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)).

### How can I repeat a randomized fit?

Pass an integer `random_state` between 0 and 2³²−1. In Python the default
for trees, forests, K-means and the spectral estimators is now `None`.
If an example relied on getting the same fit each time, pass `0` explicitly.
The [constructor check](../tests/test_estimator_protocol.py) compares the
scalar defaults shared with scikit-learn 1.10.0, including the public
placeholders for deprecated options.

When a native solver takes a seed, the Python helper draws one 32-bit
integer from NumPy's global stream for `None`, or from the supplied
`RandomState`. A shared stream advances between fits. The Rust solver
can use a different sequence of draws from scikit-learn. Neighborhood
components analysis draws its random start directly from NumPy; an
identity or warm start checks the seed without drawing anything.

`FixedThresholdClassifier` uses a probability of 0.5 if the wrapped
classifier supplies probabilities and a signed margin of zero otherwise.
Set `response_method="decision_function"` to apply a threshold in margin
units even when both responses exist. For a positive label in the first
column, the margin changes sign. An exact tie selects the positive label.

### Reference cases

For `VotingRegressor`, the [bounded fit experiment](bounded-folds.md#does-fitting-more-members-at-once-help)
checks serial agreement and measures the cost of concurrent fits on a dense
matrix. The reference suites below compare against scikit-learn.

| Paths | Options and limits | Sparse behavior | Reference test |
|---|---|---|---|
| DictVectorizer | Numeric records in Rust. Python also expands categorical strings and counts repeated tags. Fit on training keys only. | Store explicit zeros, skip unknown names, preserve empty rows. Python defaults to CSR; `sparse=False` returns dense. | `dictionary_reference` |
| Lasso, ElasticNet | [Change of origin](scaling.md#should-moving-the-zero-change-a-slope), positive penalty, optional intercept, normalized nonnegative weights and dual gap | Dense and CSR. Fully observed columns are centered in place; implicit observations stay sparse. | `coordinate_reference` (dense) |
| MultiTaskLasso, MultiTaskElasticNet | Shared feature selection across responses, with weight-zero rows excluded from centering. Compare slopes with a local-coordinate fit. | Dense and CSR, including a mix of fully observed sensors and sparse indicators | `coordinate_reference` |
| SGDRegressor | Single target, weighted updates, [arithmetic or reference averaging](streams/online.md#which-sgd-average), opt-in Serde for `SgdRegressorFit`. Restore between changes of penalty, intercept and averaging settings. | Dense and CSR; sparse intercept step is 0.01× the dense step | `solver_reference`, `stream_reference`, `continuation_reference` |
| SGDClassifier | Declare all classes before the first online update. Sorted probability columns for log loss and modified Huber; opt-in Serde for `SgdClassifierFit`. The binary compatibility path uses the reference intercept. Multiclass keeps the arithmetic intercept mean. | Dense and CSR batches; borrowed single rows are dense | `online_classifier_reference`, `online_class_updates_reference`, `online_classifier_restart_reference`, `stream_reference`, `continuation_reference` |
| SGDOneClassSVM | Change `nu`, pause averaging and freeze the offset; check signed decision scores | Dense then CSR | `solver_reference`, `continuation_reference` |
| GaussianNB | Empirical class priors, new classes during updates, opt-in Serde. Smoothing uses **all** rows seen, so compare with fresh prefix fits rather than scikit-learn’s last-batch smoothing | Dense | `online_gaussian_reference`, `stream_reference`, `moment_reference` |
| BernoulliNB, MultinomialNB, ComplementNB, CategoricalNB | [Declare distinct classes in any order](../benchmarks/tests/declared_classes_reference.rs). Count rows and probability columns use sorted order. [Keep counts across changes of cutoff and smoothing](streams/online.md#what-survives-a-change-of-settings), including older category codes. | Dense and CSR, except dense-only CategoricalNB | `declared_classes_reference`, `continuation_reference` |
| Birch | Existing nodes keep their merge limits. Compare aligned leaf centers and labels across changes of radius and capacity with global clustering disabled. | Dense check; also accepts CSR | `continuation_reference` |
| KMeans, KernelDensity, KNeighborsClassifier | [Frozen traffic prefixes](streams/README.md#five-frozen-models-on-one-road): explicit Lloyd centers, Gaussian density, uniform and inverse-distance three-neighbor votes without a tie at the cutoff | Dense comparison; KMeans also accepts CSR | `sensor_reference` |
| KMeans, TheilSenRegressor | [NumPy seed boundaries](../benchmarks/tests/seed_reference.rs): centers, labels and held-out regression predictions at 0, 1 and 2³²−1; reject three oversized seeds | CSR Lloyd clustering and dense permutation sampling. Native direct Theil–Sen sampling uses all 64 bits. | `seed_reference` |
| DBSCAN | Inclusive radius, self counts. [Signed weights](sample-weights.md) can cancel globally or inhibit a nearby core. Reject all-zero vectors. | Dense | `sample_weight_reference` |
| LogisticRegression | Binary and multinomial L-BFGS. [A zero-weight class keeps its probability column](sample-weights.md#is-zero-weight-the-same-as-deleting-a-row). Balancing requires positive mass per class. | Dense and CSR | `solver_reference`, `sample_weight_reference` |
| RANSACRegressor | Weighted linear fits on each random draw and the final consensus. [Zero-mass subsets](sample-weights.md#is-zero-weight-the-same-as-deleting-a-row) propagate fit errors. | Dense and CSR | `sample_weight_reference` |
| AgglomerativeClustering | Unconstrained single, complete, average and Ward linkage. [Euclidean merge heights](sparse-distances.md) and four [Minkowski powers](sparse-distances.md#what-if-distance-uses-a-different-power) for average linkage, each in three units. | Dense or CSR features; dense precomputed distances for non-Ward linkage | `sparse_distance_reference`, `geometry_reference` |
| TSNE | [Exact and Barnes–Hut affinities](sparse-distances.md#why-compare-a-t-sne-map-before-drawing-it), seeded layout agreement and ten-neighbor trustworthiness on handwritten digits. | Dense and CSR features with PCA, random or explicit starts; dense precomputed distances require random or explicit starts | `geometry_reference` |
| LabelPropagation, LabelSpreading | Directed k-NN with fixed or soft labels. [Compare 11-neighbor graphs](sparse-distances.md) through training distributions and held-out probabilities. The RBF option uses a square training matrix. | Dense, CSR and mixed queries | `sparse_distance_reference` |
| DecisionTreeClassifier, RandomForestRegressor | Depth-two splits on one column; five trees with no bootstrap to check deterministic leaf routing and averaging | Dense | `sensor_reference` |
| OrdinalEncoder | [One vocabulary per column](ordinal.md). Learned NaN, unknown levels, custom codes and inverse mapping. Automatic categories only; no rare-level grouping. | Dense numeric or mixed categories | `ordinal_reference` |
| StandardScaler | [Corrected population variance](scaling.md#can-a-rounded-mean-double-the-variance), [numerical constant check](scaling.md#when-can-a-positive-variance-give-a-divisor-of-one), [inverse transform](scaling.md#can-a-score-recover-the-original-reading) with owned or reused storage, fitted count, opt-in Serde. [Rebasing](streams/online.md#5-keep-the-same-prediction-when-units-change) preserves a linear prediction snapshot, not the optimizer’s training path | Dense, finite, matching width | `preprocessing_reference`, `scaler_precision_reference`, `scaler_inverse_reference`, `moment_reference`, `online_scaler_reference`, `online_rebase_reference` |
| PCA | [Centered projections](centered-pca.md), unit axes, explained and residual variance, whitening, held-out scores and reconstruction. Dense fits also support variance fractions. | Dense or CSR. Sparse count must be below both dimensions; the default keeps one fewer than the smaller dimension. | `pca_reference` |
| IncrementalPCA | Feature variances for adjacent readings. A separate shifted-batch case checks axes, scores and inverse projections while toggling whitening. Fixed rank. | Dense | `moment_reference`, `continuation_reference` |
| MiniBatchNMF, LatentDirichletAllocation | [Which parameters take effect?](streams/online.md#what-survives-a-change-of-settings) Compare dictionaries and held-out encodings with changed penalties, topic mixtures and update clocks with changed online schedules. | Dense and CSR; the reference uses sparse counts and blank documents | `continuation_reference` |
| KernelRidge | [Cosine similarity](cosine.md), weighted two-target fit, separate penalties and predictions. [One contributor versus none](sample-weights.md). Extreme rows are compared with the same directions in safe units. | Dense, CSR and mixed cross-kernels | `cosine_reference`, `sample_weight_reference` |
| VarianceThreshold | [Range cap at zero](scaling.md#why-does-a-variance-of-100-show-up-as-20), [layout-sensitive dense sums](scaling.md#can-a-copy-change-which-sensor-survives), [missing readings versus implicit zeros](scaling.md#is-an-absent-reading-zero), strict ties, indices, projection and zero-filled inverse. Fitting fails if no column qualifies. | Dense and CSR including NaNs (`CsrMatrix::with_missing` for stored NaNs). Sparse inverse preserves NaNs; dense inverse requires finite values. | `variance_threshold_reference`, `moment_reference` |
| ColumnTransformer, Pipeline, GridSearchCV | Ordered typed branches, explicit splits, fresh preprocessing per fold and refit; [one classifier pipeline per output](model_selection.md#one-pipeline-per-label-column) | Dense mixed input, optional CSR output to compatible estimators | `selection_reference`, `multi_reference` |
| FeatureUnion, TransformedTargetRegressor | Rust: two branches per union; one target with a supplied inverse | Native union densifies branch outputs. [Python unions use CSR for any sparse branch](model_selection.md). | `composition_reference`, `test_full_coverage.py` |
| LinearRegression, MultiOutputRegressor, TransformedTargetRegressor | [One fitted scaler and line per response](scaling.md#whose-units-does-a-prediction-use). Check target centers and divisors, including numerical constants, and predictions after an upstream variance filter. | Dense multioutput pipeline. A single LinearRegression also accepts the typed output of ColumnTransformer. | `composition_reference`, `multi_reference` |
| RandomizedSearchCV, FixedThresholdClassifier, TunedThresholdClassifierCV, CalibratedClassifierCV | Finite draws without replacement; binary cutoffs; sigmoid or isotonic on out-of-fold scores | Search delegates row selection; dense classifiers | `calibration_reference` |
| HistGradientBoostingClassifier, HistGradientBoostingRegressor | [Row counts versus weights](sample-weights.md#can-a-row-with-zero-weight-unlock-a-split), log loss or squared error, capped bin sampling, learned NaN routing, early stopping and lazy stages in both bindings | Dense numeric, including infinities | `histogram_reference` |
| IsolationForest, RandomTreesEmbedding | Seeded random splits; [different sampling and split procedures](../examples/anomaly_forest.md) | Dense input; one CSR entry per embedding tree | `anomaly_reference` |
| LinearSVC, LinearSVR, SVC, SVR, NuSVC, NuSVR, OneClassSVM | [Linear and kernel objectives](svm.md), including [bounded sigmoid OneClassSVM](svm.md#what-if-the-curve-bends-down). No built-in probability fitting. | Dense and CSR; caller owns precomputed kernels | `svm_reference` |
| MLPClassifier, MLPRegressor | [Adam and SGD](mlp.md), minibatch weights, seeded validation, shuffling and continuation. Binary labels use one logistic output in Python; Rust defaults to two softmax outputs. One target per row. | Dense and CSR | `rbm_reference` |
| BernoulliRBM | Persistent contrastive divergence, Gibbs sampling, [one-bit pseudo-likelihood](mlp.md#what-does-one-flipped-pixel-tell-us) and hidden activations | Dense and CSR | `rbm_reference` |
| BaggingClassifier, BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor | CART bagging with integer sample and feature counts, SAMME, AdaBoost.R2 | Dense | `ensemble_meta_reference` |
| VotingClassifier, VotingRegressor | [Signed hard votes, soft averages and regression](bounded-folds.md#how-many-totals-does-a-vote-need). Unweighted member transforms in declaration order. | Dense in Rust; Python passes sparse inputs through to compatible members | `ensemble_meta_reference` |
| StackingRegressor, StackingClassifier | Integer `cv`: contiguous KFold for regression and order-preserving StratifiedKFold for classification. [Bounded member fits and predictions](bounded-folds.md#sharing-a-fold-across-models). Native classifiers use one-hot hard votes; the reference adds that encoding explicitly. | Dense | `stacking_reference` |
| RFE, RFECV, SelectFromModel, SequentialFeatureSelector | Importance callbacks and absolute thresholds. RFECV and sequential selection maximize scores on [contiguous regression or stratified classification folds](selection.md#which-rows-should-a-selector-hold-out). [Shared column projection](scaling.md#why-did-padding-slow-down-selection) checked on 50,000 held-out rows. | Dense | `selectors_reference` |
| SelectFpr, SelectFwe, SelectFdr | χ² scores and p-values, [strict and inclusive tests](selection.md), support, transforms and zero-filled inverse. Additional step-up cases isolate floating-point cutoffs and undefined tests. | Dense and CSR count data | `univariate_reference` |
| GenericUnivariateSelect, SelectKBest, SelectPercentile | χ² fits, [tie order and interpolation](selection.md#which-sensors-win-a-tie), transforms and zero-filled inverse. Precomputed score cases include signed zeros, NaNs, infinities and a 163,841-feature family. | Dense and CSR count data | `univariate_reference`, `rank_reference` |
| OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier, MultiOutputClassifier, MultiOutputRegressor, ClassifierChain, RegressorChain | Sequential base fits, sorted classes, explicit or seeded chain order; optional held-out chain features | Dense, one column per output | `multi_reference` |
| GaussianMixture, BayesianGaussianMixture | [Full covariance, one start](../src/mixture/guide.md); compare components after alignment | Dense | `mixtures_reference` |
| GaussianProcessRegressor | [Shared training factor](gaussian-process.md), constant, RBF (shared or per-feature scale) and white kernels, sums and products, diagonal noise, optional bounded log-parameter optimization and seeded restarts. [Default Python build](gaussian-process.md#predicting-in-python) supports priors and joint covariance per target. | Dense, quadratic kernel storage | `gp_reference` |
| GaussianProcessClassifier | Fixed kernels, logistic link, Laplace approximation, binary or one-vs-rest; per-class diagnostics in Rust, probabilities and binary latent moments in both bindings | Dense, one quadratic factor per binary task | `gp_reference` |

## Migrating a `full` import

Use `tree` for individual trees and `ensemble` for forests and boosters.
This [downstream example](../tests/catalog.rs) now works with either feature set:

```rust
use sklearn_rust::{ensemble::*, tree::*};
let tree = DecisionTreeClassifier::new();
let forest = RandomForestClassifier::new();
```

Previously `full` pulled both families into both modules. Rust found two
different `RandomForestClassifier` types and reported `E0659`. The combined
import check exposed 40 such names across trees, projections, manifold
learning and wrapper estimators.

**For callers using the old `full` exports:** add `::backend` immediately
after the module for a FerroLearn type, function or submodule formerly
imported by a wildcard. These paths require `full` and OpenBLAS.

| Task | Native path in both builds | Explicit FerroLearn path |
| --- | --- | --- |
| Fit one tree | `tree::DecisionTreeClassifier` | `tree::backend::DecisionTreeClassifier` |
| Fit a forest | `ensemble::RandomForestClassifier` | `ensemble::backend::RandomForestClassifier` |
| Project paired data | `cross_decomposition::PLSRegression` | `decomposition::backend::PLSRegression` |
| Compare with a baseline | `dummy::DummyClassifier` | `model_selection::backend::DummyClassifier` |
| Compose steps | `pipeline::Pipeline` | `pipeline::backend::Pipeline` |
| Compute F1 | `metrics::f1_score` with a positive label | `metrics::backend::f1_score` with `metrics::backend::Average` |

`metrics::native` remains an alias for the native score interface. For
specialized helpers, see `neighbors::backend::kdtree`,
`covariance::backend::ledoit_wolf` and `model_selection::backend::KFold`.
The same convention applies to `svm`, `neural_network`, `feature_selection`,
`gaussian_process`, `calibration`, `mixture`, `multiclass` and `multioutput`.
For composition there are also `pipeline::BackendFeatureUnion`,
`compose::backend::ColumnTransformer` and `compose::BackendTransformedTargetRegressor`.
Use `pipeline::Predict` for native pipeline bounds. The `full` crate-root
`Predict` trait belongs to FerroLearn.

## Why do repeated observations change uncertainty?

With two identical inputs, opposite labels and a unit RBF kernel, the
classifier has no reason to prefer either label. At zero latent mean, each
label contributes `p(1−p) = 1/4` to the precision. Starting at unit precision
gives a latent variance of `1 / (1 + 1/4 + 1/4) = 2/3`. Both probabilities
stay at `1/2`. The [duplicate-row test](../src/gaussian_process/classifier.rs)
checks those values and the change in variance away from the training point.
See [why a larger reference run gave a negative variance](gaussian-process.md#what-can-a-tie-teach-us).

The [Lean checks](../proofs/Kernels.lean) cover one row of the Laplace
linear solve and the completed square behind the regression variance
correction. They assume the respective solves; they do not establish
convergence, calibration or floating-point accuracy. Run `cargo xtask
reference gp_reference` to compare the small five-query fixtures and
a 512-row regression with three targets and 257 independent queries
against scikit-learn.
