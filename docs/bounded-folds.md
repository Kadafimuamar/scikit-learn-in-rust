# Bounded cross-validation folds

`PathOptions::parallel_folds` (Lasso, ElasticNet and their multitask variants)
and `LogisticRegressionCV::parallel_folds` cap simultaneous fold workspaces
per fit. The default is 2. Use 1 to run folds serially; 0 is invalid.

The [private Rayon helper](../src/parallel.rs) runs consecutive batches of
at most `min(parallel_folds, cv)` folds in the current pool. It merges each
batch in fold order before starting the next. This keeps score placement,
winner averaging and tie breaking independent of completion order. If several
folds fail, the lowest failing index determines the error. Other jobs in its
batch finish, and later batches never start.

The cap includes temporary fold results waiting to merge. Shared inputs,
full-data solver state and final outputs such as `store_paths` still need
separate memory. Concurrent fits each have their own cap.

## Native buffer check

```sh
CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 cargo test --locked -j 2 --offline --lib parallel::tests::bounded_buffers_merge_in_order
```

Seven jobs on three Rayon workers each return a 64 KiB buffer. The test
counts live payload bytes from allocation through ordered merge, including
the last partial batch. It checks peaks of 64 KiB at width 1 and 128 KiB
at width 2, and zero bytes after merging. This measures buffer payloads,
not process RSS.

## Does fitting more members at once help?

Try [Soham Gangopadhyay’s voting experiment](https://github.com/dmoliveira/scikit-learn-in-rust/pull/123).
It holds the Rayon pool at **four threads** and changes how many member
fits can be active at once. An individual forest can already use the pool,
even at width one.

```sh
cargo run --release --locked -p sklearn-bench --example voting_regressor
```

The [example](../benchmarks/examples/voting_regressor.rs) starts a fresh
process for each width. Two Ridge regressors, three random forests and
three gradient boosting regressors train on the same 4,096 × 32 matrix
(seed 42). The worker checks every one of 1,024 weighted predictions
against the serial API, then the driver compares checksums across widths.

| Width | Fit ms | Fit RSS MiB · start / peak / extra | Predict ms | Predict RSS MiB · start / peak / extra |
|---:|---:|---:|---:|---:|
| 1 | 1,261.14 | 3.41 / 6.02 / 2.61 | 1.56 | 6.34 / 6.36 / 0.02 |
| 2 | 722.38 | 3.39 / 6.33 / 2.94 | 1.25 | 7.00 / 7.02 / 0.02 |
| 4 | 607.28 | 3.39 / 6.70 / 3.31 | 1.59 | 7.36 / 7.38 / 0.02 |

On an Apple M5 Pro (macOS 26.4.1, Rust 1.100.1, [c84edb2](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c84edb2),
15 December 2026), all three workers matched the serial predictions bit
for bit. Going from one to two saved about 539 ms; going from two to four
saved another 115 ms. Four used 0.70 MiB more extra fit memory than one.
Prediction uses the same ordered average at every width.

Each phase has a [separate RSS pass](../benchmarks/src/lib.rs) followed
by five timed calls. The table reports medians. Sampling about every
0.5 ms can miss peaks, especially in prediction. Fit the serial reference
**last**: otherwise the allocator can reuse its memory and make extra RSS
look small. Compare the [contributor’s repeat](https://github.com/dmoliveira/scikit-learn-in-rust/pull/123#issuecomment-7725697633)
to see how these measurements vary by host.

Use `VotingRegressor::fit_bounded` with `SyncTrainer<f64>` and a
`NonZeroUsize` width for independent training closures. The serial
`VotingRegressor::fit` accepts `Trainer<f64>` closures that keep local
state in `Rc` or `RefCell`. Both return the same fitted type.

## Sharing a fold across models

Suppose you want to estimate a missing sensor reading. One model has
already seen the answer; the other trained on the remaining sensors.
Which prediction should teach a third model? Try the
[leave-one-out notebook](../notebooks/ridge-cv.ipynb), then run **Stack
predictions** in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).

`StackingRegressor` trains the final estimator on one **held-out**
prediction per row per member. With seven readings and three folds,
scikit-learn's integer `cv` gives the extra row to the first block.
Try **Trace a fold** in the playbook. A model that always predicts its
training mean makes it easy to check which readings it saw:

| Held-out readings | Training readings | Prediction for each held-out row |
|---|---|---:|
| 1, 2, 3 | 4, 5, 6, 7 | 5.5 |
| 4, 5 | 1, 2, 3, 6, 7 | 3.8 |
| 6, 7 | 1, 2, 3, 4, 5 | 3.0 |

To go from the second fold to the third, swap `4, 5` with `6, 7`.
The first three readings stay put. The [split code](../src/folds/rows.rs)
rebuilds the arrays only when the block size changes, at most once
per pass. After training, `transform` uses models refitted on **all**
rows. The mean is now 4 for every row.

* `fit` works member by member, including the refit, for `Trainer` closures
  that may share local state.
* `fit_bounded` visits one fold at a time. Independent `SyncTrainer`
  closures share its matrices, even at width one. Refits come last.
  Within each batch the lowest failing member determines the error.
* Choose a separate `NonZeroUsize` width for `transform_bounded` or
  `predict_bounded`. They keep member order and cap the number of completed
  blocks waiting to merge. The final estimator runs once per `predict`.

`StackingClassifier` uses unshuffled `StratifiedKFold`. Classes receive
their shares in order of first appearance. Both halves of each split
preserve input order. The native classifier records hard votes in one-hot
columns in **sorted label order**. This column order is independent of
the order used to allocate folds.

The [reference](../benchmarks/tests/stacking_reference.rs) passes `cv=3`
to scikit-learn and lets it choose both splitters. It selects hard votes
and puts `OneHotEncoder` before the final classifier. Before
[Will Evonosky’s correction](https://github.com/dmoliveira/scikit-learn-in-rust/pull/149),
22 of 22 regression values and 34 of 66 one-hot entries differed. The
[new check](reliability/runs/stacking-kfold-2026-12-15.txt) also compares
refits and predictions on unseen inputs. [Lean](../proofs/Baselines.lean)
checks interval coverage, exclusion, placement and block exchange;
[Rust tests](../tests/stacking.rs) exercise the trainers with strided
inputs and uneven folds.

### Does the extra work pay off on music data?

```sh
cargo xtask reference stacking_reference
cargo xtask dataset fetch year
cargo xtask profile-stacking --rounds 4 --output target/stacking.json
```

Use a new output path for each run. The [driver](../benchmarks/src/real/profile_stacking.rs)
checks the YearPredictionMSD archive and prepares the artist-disjoint split
once: 463,715 training rows × 90 features and 51,630 held-out songs. Four
Ridge models (α = 1, 10⁵, 10⁷, 10⁹) teach a final Ridge (α = 1) using
five folds. Only the coordinator reads the test years.

**Would you keep all four models?** The training-mean baseline missed
by 10.852464 years RMSE. The best individual model scored 9.510161
and the stack 9.509864. The difference is under 0.0003 years on this
split. The smallest penalty alone is a reasonable starting point.

### How much does reusing the split save?

Both builds use the same five contiguous blocks. The first (`068d3b5`)
collects all training and validation indices, then copies each split.
The second (`fda31e2`) rotates one split. All 32 fresh workers matched
every one of the 51,630 predictions and 206,520 refitted features bit for
bit. See the [paired report](profiles/stacking-kfold.json) and
[worker snapshot commands](../BENCHMARKS.md#bounded-ensemble-fitting).

| API / width | Fit ms · copy → rotate | Median paired speedup | Faster fits | Peak fit RSS MiB · copy → rotate | Extra fit MiB · copy → rotate |
|---|---:|---:|---:|---:|---:|
| Serial | 1,310.56 → 1,191.54 | 1.140× | 4/4 | 747.56 → 710.74 | 383.34 → 346.55 |
| Bounded 1 | 1,314.60 → 1,131.03 | 0.987× | 2/4 | 748.14 → 711.79 | 383.92 → 347.62 |
| Bounded 2 | 1,153.76 → 1,069.12 | 1.057× | 3/4 | 752.34 → 716.97 | 388.12 → 352.80 |
| Bounded 4 | 1,235.74 → 1,259.69 | 1.053× | 3/4 | 761.43 → 724.16 | 397.21 → 359.98 |

Peak fit RSS fell in all 16 pairs. Timing was less consistent. At width
four, rotating won three pairs, yet its overall median was slower. The
last round included several fits over 1.5 seconds. To keep each comparison
local in time, the speedup column divides the two worker times **within**
each pair before taking the median.

| API / width | Transform ms · copy → rotate | Predict ms · copy → rotate |
|---|---:|---:|
| Serial | 4.986 → 4.929 | 5.148 → 5.170 |
| Bounded 1 | 5.726 → 5.128 | 5.781 → 5.311 |
| Bounded 2 | 3.047 → 3.311 | 3.175 → 3.401 |
| Bounded 4 | 2.359 → 2.528 | 2.402 → 2.705 |

The rotating build had its lowest median fit time at width two and
lowest median prediction time at width four. Compared with the copying
build, width-four prediction was slower in all four pairs. Inference
uses only the full-data refits; no split is constructed during prediction.

Each of four rounds reversed the previous width and build order. Times
summarize four worker medians (five timed calls per phase); RSS comes
from separate passes, with extra measured from phase entry. Prediction
ran before transform. Allocator reuse and sampling can hide short-lived
allocations. Timings exclude parsing and scoring. Apple M5 Pro, macOS
26.4.1, Rust 1.100.1 release, four Rayon threads, 15 December 2026 UTC.

**Earlier experiment.** The [original serial run](profiles/stacking-original.json)
(`0a11cd9`) and [first bounded runs](profiles/stacking-full.json) (`3c15e06`)
used interleaved folds. Replacing those folds changed the final predictions
(previous RMSE 9.510070) while preserving the refitted features exactly.
