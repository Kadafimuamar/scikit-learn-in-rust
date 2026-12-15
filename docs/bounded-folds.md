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
