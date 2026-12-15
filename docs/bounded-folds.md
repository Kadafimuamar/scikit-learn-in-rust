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
prediction per row per member. For three folds, the first set of omitted
rows is `0, 3, 6, …`, the next `1, 4, 7, …`. Moving from one to the next
only changes one training row per group of three. The
[implementation](../src/ensemble/stacking.rs) swaps these rows in place,
rebuilding the split only when its size changes. After training,
`transform` uses models refitted on **all** rows. It cannot reconstruct
those held-out predictions.

* `fit` works member by member, including the refit, for `Trainer` closures
  that may share local state.
* `fit_bounded` visits one fold at a time. Independent `SyncTrainer`
  closures share its matrices, even at width one. Refits come last.
  Within each batch the lowest failing member determines the error.
* Choose a separate `NonZeroUsize` width for `transform_bounded` or
  `predict_bounded`. They keep member order and cap the number of completed
  blocks waiting to merge. The final estimator runs once per `predict`.

`StackingClassifier` first sorts rows stably by label, then uses the same
round-robin rule. Each member supplies a one-hot block in sorted class
order. The [reference](../benchmarks/tests/stacking_reference.rs) specifies
the splits, selects hard predictions and puts `OneHotEncoder` before the
final scikit-learn classifier. The result applies to this encoding, not
probability stacking or scikit-learn's default folds. The
[Lean lemmas](../proofs/Baselines.lean) check the index arithmetic;
[Rust tests](../tests/stacking.rs) check actual row order and exclusion,
including strided inputs and uneven folds.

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

| API / width | Fit ms | Transform ms | Predict ms | Fit RSS MiB · peak / extra | Transform RSS MiB · peak / extra | Predict RSS MiB · peak / extra |
|---|---:|---:|---:|---:|---:|---:|
| Original serial | 1,270.86 | — | 4.368 | 741.89 / 377.78 | — | 743.64 / 0.06 |
| Serial | 1,231.48 | 4.859 | 5.035 | 709.45 / 345.26 | 713.66 / 0.00 | 713.65 / 0.03 |
| Bounded 1 | 1,113.88 | 4.796 | 5.160 | 708.19 / 344.00 | 714.30 / 0.00 | 714.30 / 0.03 |
| Bounded 2 | 1,088.07 | 2.899 | 3.049 | 715.31 / 351.13 | 719.48 / 0.00 | 719.47 / 0.11 |
| Bounded 4 | 1,074.87 | 1.856 | 2.144 | 725.03 / 360.84 | 728.05 / 0.00 | 728.02 / 0.37 |

Width one already saved 118 ms fitting by sharing splits. Width four
saved another 39 ms at a cost of 17 MiB of peak fit memory. Prediction
showed a larger gain at width four (2.35× versus same-build serial).
Serial and width-one prediction were both slower than the earlier
standalone measurement. Every worker matched all 51,630 predictions
and 206,520 refitted features bit for bit. The prediction digest also
matched the original stack.

**Would you keep all four models?** The training-mean baseline missed
by 10.852464 years RMSE. The best individual model scored 9.510161
and the stack 9.510070. That difference is under 0.0001 years on this
split. The smallest penalty alone is a reasonable starting point.

The [original](profiles/stacking-original.json) (`0a11cd9`) is a single
worker without a public transform. The [new measurements](profiles/stacking-full.json)
(`3c15e06`) used four fresh workers per round, alternating serial → 1 → 2 → 4
and reverse order, four rounds total. Each cell summarizes four worker
medians (five timed calls per phase) or four separate RSS measurements.
Extra RSS is measured from phase entry. Prediction ran before transform;
allocator reuse and sampling can hide short-lived allocations. Timings
exclude parsing and scoring. Apple M5 Pro, macOS 26.4.1, Rust 1.100.1
release, four Rayon threads, 15 December 2026.
