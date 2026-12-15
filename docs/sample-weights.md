# Which weights count?

Put three points at 0, 1 and 5. Give them weights **2, 1 and −3**.
The weights sum to zero. Can the first two points form a cluster?

DBSCAN adds weights within a radius, including the point itself. With
radius 1 and minimum mass 3, the first two points each see **2 + 1**.
The third point is too far away to matter. In [Weigh a neighborhood](https://dmoliveira.github.io/scikit-learn-in-rust/#models/weighted-dbscan),
move just the third point:

| Position of −3 | Mass at 0 | Mass at 1 | Core rows | Labels in input order |
| ---: | ---: | ---: | --- | --- |
| 5 | 3 | 3 | 0 and 1 | `0, 0, −1` |
| 2 | 3 | 0 | 0 | `0, 0, −1` |
| 1 | 0 | 0 | none | `−1, −1, −1` |

At 2, row 1 becomes a **border** point. It still touches a core point.
Labels alone miss this change. The [independent comparison](../benchmarks/tests/sample_weight_reference.rs)
also checks the core indices and their coordinates on 10,000 rows, including
duplicates and points exactly on the boundary.

## Is a zero sum enough to reject a batch?

- **DBSCAN** accepts negative weights. Reject an all-zero vector, but
  allow nonzero entries to cancel. In exact units, when the global sum is
  zero, the mass inside a neighborhood is the negative of the mass outside.
- **KernelRidge** takes square roots of nonnegative weights. A weight of
  zero removes that row's contribution to the solve. A vector with no
  contributor is invalid. The reference test compares two targets with
  just one contributor, including predictions on three new rows.
- **RegressionStats** counts rows in a zero-weight batch. It still checks
  the observations and predictions for finite values, but skips their
  residuals. Merge a positive-weight batch before asking for a score.
  The test starts with a zero-weight row and compares the resulting MSE
  and R² with a single reference call on all 65,537 rows.

`cargo xtask reference sample_weight_reference` also compares mean Tweedie
deviance and D² at powers −1, 0, 1, 1.5, 2 and 3. See the [recorded run](reliability/runs/weights-2026-12-16.txt).
`cargo xtask proofs` checks the exact integer arguments for
[nonnegative weights](../proofs/Kernels.lean) and [signed neighborhoods](../proofs/Neighbors.lean).
The tests cover floating-point behavior separately.

### Does the type of zero matter?

In the scikit-learn 1.10.0 Python API, yes. `KernelRidge` sends a
Python float straight to the solver. With `sample_weight=0.0` the
fitted coefficients are all zero. Integer `0` and a vector of zeros
go through vector validation and raise `ValueError`. `DBSCAN` accepts
nonzero scalar weights, including negative ones, and rejects either form
of scalar zero. The [binding tests](../tests/test_kernels.py) check
dual coefficients, held-out predictions and failed refits.

Rust makes the distinction explicit. `fit_targets_with_uniform_weight`
accepts a finite nonnegative scalar. When it is zero, the fit checks
the inputs and returns zero duals without forming a square kernel.
`fit_targets` takes an optional weight vector and requires positive mass
if supplied. Both paths check the query shape and values on prediction.

## Is zero weight the same as deleting a row?

Consider three readings: `(1, 7)`, `(1, 103)` and `(50, 29)`, where the
second number is a class label. Give the third reading zero weight. Its
value could be −50 instead: at fixed scores it contributes zero to the
[loss and gradient](../proofs/Coordinate.lean). Its **label** still sets
the size of the model. Deleting that row would remove class 29 entirely.

Fit logistic regression without an intercept. At input zero, all three
scores are zero, so each class gets probability **1/3**. At +1, the two
contributing labels push their scores above the score for 29. At −1 the
order reverses and **29 wins**. Try lesson 101 in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
`class_weight="balanced"` divides by each class’s total weight, so the
Rust implementation requires a positive total in every class in that mode.

Logistic regression’s Python `class_weight` dictionaries use the original labels. For these
readings `{29: 3}` gives the other classes weight one. `{"29": 3}` is an
error: a string key does not match a number. An extra key is harmless
when all labels already have weights. The [binding checks](../tests/test_estimator_protocol.py)
cover ten classifiers and first batches with a declared but absent label.

**RANSAC** fits on a random subset, then fits again on the winning
inliers. Both sets need a contributor. One positive weight can be enough
if every draw includes that row. Even a full-size draw can fail on refit:
give two readings at the same location values +1 and −1 with equal weight.
The fitted value is zero. With a residual threshold of 0.25 neither
contributor is an inlier. If the remaining rows all have value and weight
zero, the consensus contains many rows but no information for the refit.
The [independent cases](../benchmarks/tests/sample_weight_reference.rs)
distinguish this error from a failed draw.

## Can a row with zero weight unlock a split?

Try the [fourth row notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/fourth-row.html)
or lesson 103 in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
At positions **0, 0, 1**, a sensor reads **0, 0, 9**. Fit one histogram
tree with learning rate 1, no penalty and at least two rows per leaf.
The candidate cut is 0.5. Add a fourth reading of −100 with weight zero.
Where does the tree send it?

| Fourth position | Rows left / right | Weight left / right | Predictions at 0 and 1 |
| --- | ---: | ---: | ---: |
| No fourth row | 2 / 1 | 2 / 1 | 3, 3 |
| 0.50 | 3 / 1 | 2 / 1 | 3, 3 |
| 0.55 | 2 / 2 | 2 / 1 | 0, 9 |

At equality the row goes left. Just past the cut, both sides meet the
minimum count. The right mean is `(9 × 1 − 100 × 0) / 1`. Its denominator
is one, even though the leaf has two rows. A leaf with *no* weight would
still fail the curvature check. [Reduce the learning rate](https://dmoliveira.github.io/scikit-learn-in-rust/#models/fourth-row)
to 0.5: each prediction now moves halfway from 3, to **1.5** and **6**.

### What determines the cut?

1. [Set aside validation rows](../src/holdout.rs)
   before fitting. Automatic stopping uses the original row count
   (more than 10,000); classification stratifies by observed labels.
2. [Learn the cuts](../src/ensemble/histogram/bins.rs) from training
   observations. Drop NaNs and zero mass when estimating a column’s
   distribution. If the distinct values fit, take midpoints. Otherwise
   use the averaged inverse CDF: for eight equally weighted values
   `0…7` and three bins, ranks `8/3` and `16/3` select **2** and **5**.
   Average neighbors only at an exact boundary. At 4.75 the middle bin
   still applies.
3. Above 200,000 training rows, sample **200,000 with replacement**
   once for the whole table. Use weights as draw probabilities, then
   count the draws without weighting again. Supplying all ones changes
   the seeded sampling algorithm compared with omitting weights.
4. [Grow the tree](../src/ensemble/histogram/tree.rs) on all training
   rows. A NaN gets a learned direction. If none arrived at that split,
   new NaNs follow the larger child, right on a tie. Infinities are
   observed values. Numeric cuts are capped at `1e300`; undefined
   interpolations give no usable cut. A `+∞` split isolates missing rows.

### What can I predict in Python?

Both builds use the [Rust histogram estimators](../src/ensemble/histogram.rs)
for dense numeric features, log loss and half squared error. Sample weights
must be finite and nonnegative, with positive mass in each used partition.
The classifier keeps sorted labels seen only at zero weight. Three labels
still give three trees per stage and three probability columns. A single
observed label gives one margin and, as in scikit-learn 1.10.0, **two**
probability columns. Every predicted label is the observed one.

`HistGradientBoostingClassifier` uses the **original labels** as
`class_weight` keys. For `[1, 2, 1, 2]`, `{1: 3.}` gives row weights
`[3, 1, 3, 1]`. In a single leaf, class 1 gets `6/8` of the probability.
`"balanced"` uses label counts. Either kind of factor multiplies any
supplied sample weights.

**Compatibility change:** scikit-learn 1.10.0 and earlier versions of this
wrapper interpret keys as sorted class positions, which can silently give
the extra weight to class 2 in this example. Replace positional keys with
labels: for `["large", "small"]`, write `{"small": 3.}` instead of
`{1: 3.}`. The [comparison](../tests/test_histogram.py) passes explicit
row weights to the reference to check probabilities and predicted labels.

`staged_predict` yields one independent result per iteration. Classifiers
also expose `staged_predict_proba` and `staged_decision_function`. Iterators
share fitted trees and own their query and running scores. In Python,
`train_score_` and `validation_score_` are negative losses including the
baseline when monitored, empty otherwise. Set `validation_fraction=None`
to monitor training alone. Rust retains positive loss histories.

The [binding tests](../tests/test_histogram.py) cover refits, score
histories, scalar and per-row weights, and iterator snapshots. The
[reference checks](reliability/runs/histogram-2026-12-16.txt) compare cuts
and predictions. [Lean](../proofs/Baselines.lean) checks the integer
weighted-sum and rank arguments. Native feature subsampling uses a different
random stream; use `max_features=1.0` for these comparisons. Categorical
splits, custom scorers, external validation arrays, constraints and warm
starts are outside this interface.

## Two million rows

How much does a shared validation step cost? In the [first comparison](profiles/weights-shared.json)
it slowed summaries and deviance in all 24 pairs. [Packed checks](profiles/weights-blocks.json)
helped but left a second problem: walking one-column matrices as a series
of row views. [Flattening the loop](profiles/weights-single.json) helped
the one-contributor case, but mixed summaries still lost all six pairs.

The [final comparison](profiles/weights-packed.json) keeps a local
accumulator for packed single targets. Strided or multi-target input still
uses logical row order. The deviance loop checks every prediction first,
then loads a pair for the loss only when its normalized weight contributes.
Power zero uses half the squared residual without calling the other powers.

| Operation | Weights | Original → final, ms | Faster pairs |
| --- | --- | ---: | ---: |
| Regression summary | 0, 1, 2, 3, 4 repeating | 8.605 → 5.100 | 6/6 |
| Regression summary | last row only | 4.485 → 2.223 | 6/6 |
| Power-zero deviance | repeating | 8.090 → 2.760 | 6/6 |
| Power-zero deviance | last row only | 3.311 → 2.409 | 6/6 |
| One SGD pass | repeating | 27.869 → 27.231 | 4/6 |
| One SGD pass | last row only | 20.676 → 20.039 | 6/6 |

Each row is a median of six fresh-worker medians per build, seven timed
calls each. The original is `7dcde81`, the final build `087b45c`. Both
case order and build order reverse every round. The driver matches
result digests for mass and MSE, deviance, or coefficients and intercept.
It also checks both loss computations against an independent sum of
integer squares. Mixed-weight SGD was slower in two pairs, so treat
that small difference cautiously. Peak RSS stayed
within 0.1 MiB of 48 MiB for both builds. The extra RSS above the input
baseline rose by 0.031 MiB for summaries and 0.016 MiB for SGD.

**All zeros** require a different control. The original accepted the
invalid fits. Starting at `87572a8`, both builds reject them. In the
[first memory check](profiles/weights-zero-blocks.json), moving a target
copy after validation saved about 15 MiB. [Final measurements](profiles/weights-zero-packed.json):

| Operation | Shared check → final, ms | Peak RSS, MiB | Faster pairs |
| --- | ---: | ---: | ---: |
| Reject KernelRidge vector | 1.338 → 1.202 | 63.16 → 47.86 | 6/6 |
| Reject DBSCAN vector | 0.738 → 0.505 | 47.88 → 47.88 | 6/6 |
| Count an unscorable summary | 4.778 → 2.289 | 47.89 → 47.84 | 6/6 |

These are rejection costs, not times to fit a two-million-row kernel.
The driver checks a one-row rejection before trying a large invalid fit.
All runs used an Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release,
one worker thread and a separate memory pass. Inputs are deterministic
and generated outside the measured operations.

### Reproduce a comparison

Freeze the first build at a fresh path, then run the second command
from the changed checkout with that same path available:

```sh
cargo run --release --locked -p sklearn-bench --example sample_weight -- \
  --save-worker target/weights-before
cargo run --release --locked -p sklearn-bench --example sample_weight -- \
  --baseline target/weights-before --threads 1 --rows 2000000 \
  --rounds 6 --repeats 7 --output target/weights-after.json
```

For the zero batch, start with a build that rejects zero vectors, use a
fresh output path and append `--zero` to the comparison command.

## Predicting after a zero fit

With 65,536 training rows, 512 queries, four features and two targets,
the usual linear projection evaluates 33,554,432 pairs in small blocks.
When every dual coefficient is zero, the answer is already known. A
scan can replace all those blocks. Rust callers can edit the coefficients
after fitting, so the check runs on every prediction.

| Coefficients | Before → after, ms | Peak RSS, MiB | Faster pairs |
| --- | ---: | ---: | ---: |
| All zero | 85.015 → 0.0094 | 9.36 → 8.10 | 6/6 |
| Last row, second target only | 84.860 → 84.491 | 9.36 → 9.34 | 4/6 |
| Dense | 84.957 → 84.525 | 9.38 → 9.36 | 5/6 |

The saving applies to **all-zero** coefficients. The two edited controls
still take the ordinary path; their timing differences were below 1% and
extra RSS over the input baseline rose by 0.023 MiB. All 36 fresh workers
agreed on the 1,024 output values for their case, checked against the
reassociated product `query · (trainᵀ · dual)` with exact small integers.
The [measurements](profiles/kernel-projection-zero.json) compare `189c6a1`
and `30f5489` with the same host, alternating order, thread count, rounds
and repeats as above. Timing covers prediction only.

```sh
cargo run --release --locked -p sklearn-bench --example kernel_projection -- \
  --save-worker target/projection-control
cargo run --release --locked -p sklearn-bench --example kernel_projection -- \
  --baseline target/projection-control --rows 65536 --threads 1 \
  --rounds 6 --repeats 7 --output target/projection.json
```
