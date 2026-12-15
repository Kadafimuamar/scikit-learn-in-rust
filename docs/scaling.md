# Where do time and memory go?

These are local measurements on an Apple M5 Pro, 64 GiB, macOS arm64,
Rust 1.100.1 in release mode, scikit-learn 1.10.0, seed 42. See the
[dataset guide](../BENCHMARKS.md) for opt-in downloads, splits and scoring.
RSS is sampled during a separate warm-up. “Extra” means the peak minus the
baseline at phase entry. Times are medians; machine load can change them.

## When can a positive variance give a divisor of one?

Two sensors alternate between readings a quarter of a unit above and
below their centers. A half-unit rise seems like two standard deviations.
Would you trust that calculation as much if the center was `1e15`?

| Four readings around | Population variance | Divisor | Score for center + 0.5 |
|---:|---:|---:|---:|
| 0 | 0.0625 | 0.25 | 2 |
| 1,000,000,000,000,000 | 0.0625 | 1 | 0.5 |

Both columns keep their measured variance. The
[Rust scaler](../src/preprocessing/standard.rs) follows
[scikit-learn 1.10.0](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/preprocessing/_data.py#L91-L106):
for `n` samples, mean `m`, variance `v` and `ε = 2⁻⁵²`, use one if
`v ≤ n ε v + (n ε m)²`. Otherwise use `√v`. This bounds the effect
of rounding in a two-pass variance estimate. A variance that rounds to
zero also takes the unit divisor. Centering still applies.

Now add four high-offset readings at `m ± 4`. Their combined population
variance with the first four is `(4 × 0.0625 + 4 × 16) / 8 = 8.03125`,
so the divisor becomes `√8.03125`. Storing zero in place of the first
variance would have given the wrong result. Snapshots retain the count,
mean and sum of squared deviations; a restored scaler computes the
divisor from those moments.

Try **Spot a tiny signal** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
The [reference check](../benchmarks/tests/scaler_precision_reference.rs)
compares both boundaries and a subnormal example. The
[Lean checks](../proofs/Streaming.lean) use exact arithmetic in eighths
and prove invariance to nonzero integer unit changes. Floating-point
aggregation order can still change the estimated moments near the cutoff.

```sh
cargo xtask reference scaler_precision_reference
cargo xtask benchmark scale --train-rows 2000000 --threads 4 --repeats 11
RAYON_NUM_THREADS=1 cargo run --release --locked --example online_scaler
```

### How much does the precision check cost?

The first fix made a borrowed eight-feature update slower: **25.65 →
38.17 ns/row** across 24 alternating process pairs. The transform checked
all its answers before writing any of them. That kept a rejected row
from damaging the caller’s buffer, but calculated every divisor twice.

There is a cheaper check. The smallest positive `f64` is `2⁻¹⁰⁷⁴`.
Every valid divisor is at least its square root, `2⁻⁵³⁷`. If every
centered reading has magnitude at most `f64::MAX × 2⁻⁵³⁷`, no division
can overflow. The fast path checks this bound, then calculates the scores
once. For larger values it checks the actual divisions first. The
[boundary test](../tests/online_scaler.rs) accepts the last finite result
and rejects the next representable input in both directions.

Dense fits also avoid a complete preliminary scan. A nonfinite input
necessarily spoils a chunk mean; failed fits rescan to distinguish bad
data from overflow on finite values. The owned matrix transform now
centers and divides as it writes the output, without a preliminary copy.
A one-row `partial_fit` uses the same update as `partial_fit_one`.

Compare `fd90e3e` and `d75afe2` on the same data. Each pair uses fresh
processes; alternate which build runs first. The table gives the median
of each build’s process medians, then the median of **within-pair** ratios.

| Work | Original | With precision check and optimizations | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| Fit 2,000,000 × 16 | 8.475 ms | 5.113 ms | 1.65× | 8/8 |
| Transform 50,000 × 16 | 0.2325 ms | 0.1314 ms | 1.80× | 8/8 |
| One-row matrix transform + update | 124.29 ns/row | 45.50 ns/row | 2.74× | 24/24 |
| Borrowed transform + update | 25.43 ns/row | 18.75 ns/row | 1.36× | 24/24 |

The first two rows use four threads and 11 timed calls per process.
Median peak RSS rose slightly: 251.52 → 251.59 MiB for fitting and
264.01 → 264.09 MiB for transforming. Extra RSS was 0.60 → 0.68 and
6.14 → 6.19 MiB respectively. All 800,000 held-out values were
bit-identical across Rust builds. The maximum absolute difference from
scikit-learn was `1.97e-12` in both the [original](reliability/runs/scale-2m-before.json)
and [optimized](reliability/runs/scale-2m-after.json) comparisons.

The stream uses one thread and eight timed replays of 8,192 × 8 per
process, with eight additional borrowed-versus-borrowed controls. On the
optimized build the 192 control ratios had median 1.0003 and middle half
0.9972–1.0071. The [raw pairs](profiles/scale-matched.json) also retain
the slower precision-only build (`348b070`) and executable hashes.

## Can a rounded mean double the variance?

At `m = 1e15`, the next larger `f64` is `m + 0.125`. The midpoint of
those two numbers cannot be stored: it rounds down to `m`. The squared
deviations from that rounded mean are `0` and `0.015625`. Their average,
`0.0078125`, is **twice** the population variance. Try subtracting `m`
from both inputs first: the midpoint of `0` and `0.125` is representable.

The clue is that the residuals `d = x − mean` do not add up to zero.
For a block of `n` readings, use

```text
scatter = sum(d²) − sum(d)² / n
variance = scatter / n
         = (0.015625 − 0.125² / 2) / 2 = 0.00390625
```

The [Lean identity](../proofs/Streaming.lean) proves that this corrected
scatter is independent of the chosen center in exact arithmetic. The
[Rust implementation](../src/preprocessing/standard/moments.rs) collects
both sums in one pass over the deviations, using one extra vector per
active chunk. It divides first when squaring the sum would overflow.
Rounding of the means during a later merge is still possible; batch
boundaries can matter.

Which calculation should an estimator use? The
[four reference probes](../benchmarks/tests/moment_reference.rs) follow
scikit-learn 1.10.0. `StandardScaler` and `IncrementalPCA` correct the
residual sum. `GaussianNB` and dense `VarianceThreshold` use ordinary
deviations around the rounded mean. A cutoff of `0.005` therefore keeps
the high-offset feature and drops its zero-offset twin. The scaler’s
choice of a unit divisor is a separate decision.

```sh
cargo xtask reference moment_reference
cargo test --locked --test online_scaler
```

### What did the extra sum cost?

The [matched release builds](profiles/scale-corrected.json) use the same
2,000,000 × 16 training matrix, 50,000-row holdout, four threads and
11 timed calls per fresh process. The first correction cost about a
millisecond. Adding packed rows as slices avoids setting up an array
operation for every row while retaining the same order of additions.
Single columns and strided inputs keep the original reduction.

| Fit comparison | Median times | Median paired ratio | Second faster |
|---|---:|---:|---:|
| Original `bc75434` → correction `09cd4e1` | 5.325 → 6.348 ms | 0.84× | 0/4 |
| Correction `09cd4e1` → packed `7b391f7` | 5.924 → 4.747 ms | 1.25× | 8/8 |
| Original `bc75434` → packed `7b391f7` | 5.004 → 4.810 ms | 1.04× | 6/8 |

The packed implementation recovered the initial overhead. The smaller
difference from the original varied across pairs. Both had median fit
peak RSS of 251.56 MiB and all 800,000 held-out scores matched bit for
bit. The adjacent-number example above deliberately changes the fitted
variance; the generated sensors do not expose that rounding error.
The [separate pinned comparison](reliability/runs/scale-2m-corrected.json)
found a maximum absolute difference of `1.97e-12` from scikit-learn.

## Why does a variance of 100 show up as 20?

Fit `VarianceThreshold` on two training rows: `[-10, 1, 7]` and
`[10, 2, 7]`. For the first sensor, the mean is zero, so the squared
deviations are both 100. The distance from the lowest reading to the
highest is only 20. Which one does the selector report?

| Cutoff | Fitted statistics | Columns kept | New row `[3, 4, 99]` |
|---:|---|---|---|
| 0 | `[20, 0.25, 0]` | 0 and 1 | `[3, 4]` |
| 0.25 | `[100, 0.25, 0]` | 0 | `[3]` |
| 20 | `[100, 0.25, 0]` | 0 | `[3]` |

At zero, the [selector](../src/feature_selection/variance.rs) takes
`min(variance, maximum − minimum)` just like
[scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/feature_selection/_variance_threshold.py#L112-L122).
It is a safeguard for constants. For example, averaging three copies
of `0.1` can round the mean up by one representable step. The apparent
variance is about `1.93e-34`, but the range is exactly zero. A positive
cutoff skips the safeguard, so even `1e-36` can keep this column. With
any cutoff, equality drops a column. The test row never votes.

Try **Choose a cutoff** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
The [reference checks](../benchmarks/tests/variance_threshold_reference.rs)
compare fitted values, indices, held-out rows and empty selections.
[Lean](../proofs/Streaming.lean) verifies when the minimum is positive
and why a prefix covering every measured variance lets us skip the
remaining range scan. The proof uses exact integers, given the measured
variance and bounds.

### How much does the range check cost?

The [paired measurements](profiles/variance-range.json) use 2,000,000
training rows, 16 columns including four constants, four threads and
nine timed calls per worker. Each pair runs identical inputs in two
fresh processes, alternating build order across six rounds. Padded
storage leaves an unused `NaN` after each row. The wide spreads force
a full range scan at zero.

| Cutoff | Layout | Fit, old → new (ms) | Paired speedup | Transform, old → new (ms) |
|---:|---|---:|---:|---:|
| 0 | Packed | 53.035 → 6.826 | 7.77× | 0.634 → 0.631 |
| 0 | Padded | 23.771 → 7.610 | 3.12× | 1.219 → 1.227 |
| 1 | Packed | 52.611 → 4.218 | 12.49× | 0.337 → 0.351 |
| 1 | Padded | 23.720 → 5.030 | 4.68× | 1.052 → 1.054 |

The old build (`a0c3775`) checked each constant column separately, at
every cutoff. The new build (`f423dd5`) visits the columns together at
zero and skips that work for positive cutoffs. Fitting was faster in all
24 pairs. Median fit peak RSS rose by at most 0.12 MiB. The 50,000-row
holdout yielded 600,000 values at zero and 300,000 at one, all identical
bit for bit. Transform time varied; the positive, packed case was slower
in five of six pairs. See the [reproduction commands](../BENCHMARKS.md).

### Why did padding slow down selection?

The input has 16 readings per row in both layouts. With padding, the
next row starts 17 slots later. The previous selector validated across
the gaps with a scalar iterator, then assembled the result column by
column. The [shared projection](../src/feature_selection/projection.rs)
now visits each contiguous row once, checking all its readings and
copying the chosen values in order. It skips padding, **not** rejected
features. An infinity in a discarded sensor is still an error. Large
inputs split into row blocks. [Lean](../proofs/Streaming.lean) checks
that joining those blocks in order preserves the selection.

These are new comparisons of `f423dd5` and `47fe717`, with six
alternating process pairs per condition and the same 50,000-row holdout.
The [four-thread run](profiles/variance-projection.json) uses two million
training rows and nine calls per phase. The [single-thread control](profiles/variance-projection-1t.json)
uses 200,000 training rows and 13 calls. Compare builds within each run.

| Kept | Layout | Four threads (ms) | One thread (ms) |
|---:|---|---:|---:|
| 12 | Packed | 0.699 → 0.140 | 0.640 → 0.358 |
| 12 | Padded | 1.368 → 0.145 | 1.241 → 0.361 |
| 6 | Packed | 0.387 → 0.114 | 0.352 → 0.259 |
| 6 | Padded | 1.191 → 0.110 | 1.069 → 0.252 |

All 48 pairs favored the row-based transform. Every output matched bit
for bit. Median extra RSS for the transform stayed at 4.59 MiB for 12
columns and 2.31 MiB for six. Fit was a control: the four-thread paired
ratios ranged from 0.97× to 1.06×. The single-thread packed zero-cutoff
fit varied substantially even though the fit code was identical.

The [selector probes](../benchmarks/tests/selectors_reference.rs)
also compare the columns returned by RFE, RFECV, SelectFromModel and
SequentialFeatureSelector with scikit-learn on 50,000 held-out rows.

## Can a score recover the original reading?

Only if you know which scaler produced it. Learn from 8 and 12 °C.
The center is 10, the scale is 2, so 14 °C has score 2. Learn two more
readings, 18 and 22 °C, and the center becomes 15 with scale `√29`.
That same score now decodes to `15 + 2√29 ≈ 25.77 °C`.

```rust
let mut live = StandardScaler::fit(&array![[8.], [12.]])?;
let saved = live.clone();
let mut scores = saved.transform(&array![[14.]])?;
live.partial_fit(&array![[18.], [22.]])?;
let different = live.inverse_transform(&scores)?;
saved.inverse_transform_inplace(&mut scores)?;
assert_eq!(scores, array![[14.]]);
```

For a stored score `z`, changing the center from `m` to `n` and the scale
from `s` to `t` changes the decoded value by `(n − m) + z(t − s)`.
The [Lean proof](../proofs/Streaming.lean) gives this difference and the
exact round trip with the same snapshot. Floating point can still round
both operations. The [reference test](../benchmarks/tests/scaler_inverse_reference.rs)
starts with independent scores, so two mutually cancelling bugs in
encoding and decoding would not be enough to pass.

Both [matrix operations](../src/preprocessing/standard/matrix.rs) check
width, finite input and finite results before writing. A single column
cannot silently become two. The optional binding exposes the accepted
row count as `n_samples_seen_`; Rust uses `count()`. A failed update
leaves the snapshot intact. Try **Recover the units** in the playbook.

### Does reusing the matrix save time?

On this run it saved memory. With 2,000,000 training rows and 50,000 × 16
held-out values, **799,947 of 800,000** readings returned bit for bit.
The largest error was `1.42e-14`. Both modes produced identical outputs
in all [eight workers](profiles/scale-inverse.json).

| Decode scores | Median time | Peak RSS | Extra RSS |
|---|---:|---:|---:|
| New matrix | 0.0830 ms | 276.20 MiB | 6.23 MiB |
| In place | 0.0949 ms | 270.09 MiB | 0.13 MiB |

Each fresh worker reset its input from identical scores outside the timer.
The new matrix was faster in all four alternating pairs; the in-place
mode saved about one 6.1 MiB matrix. These are four-thread medians of
11-call medians with separate RSS warm-ups. Reproduce with
`cargo xtask profile-scaling --train-rows 2000000 --threads 4 --repeats 11 --rounds 4`.

The [forward regression check](profiles/scale-checked.json) compares
`d75afe2` with `bc75434`. Checking large inputs in parallel brought the
held-out transform from 0.1287 to 0.0724 ms (8/8 faster), with peak RSS
264.09 → 264.07 MiB. Reusing a one-row matrix no longer builds a scale
vector: 47.60 → 29.57 ns per transform and update (23/24 faster). Neither
the borrowed row nor the training pass showed a clear change. All
800,000 scores matched the earlier Rust build exactly.

## Does scanning eight queries at once change the nearest neighbors?

Compare `83d1363` and `74cd8c6` in separate builds, back to back per case:

```sh
cargo xtask benchmark mnist-knn --threads 8 --repeats 3
cargo xtask benchmark fashion-mnist-knn --threads 8 --repeats 3
cargo xtask benchmark covertype --threads 1 --repeats 9
```

| Held-out task | Rust inference before → after | Peak MiB before → after | Extra MiB before → after | Accuracy | scikit-learn time in second run |
|---|---:|---:|---:|---:|---:|
| MNIST 5-NN | 58.919 → 9.523 s | 728.80 → 729.94 | 2.73 → 3.91 | 0.968800 | 2.113 s |
| Fashion-MNIST 5-NN | 58.632 → 9.998 s | 728.88 → 731.61 | 2.31 → 5.59 | 0.855400 | 2.381 s |
| Covertype SGD | 12.135 → 7.277 ms | 260.89 → 260.89 | 7.19 → 7.16 | 0.712572 | 4.745 ms |

Raw trials (JSON): MNIST [before](reliability/runs/mnist-knn-before.json) /
[after](reliability/runs/mnist-knn.json), Fashion-MNIST
[before](reliability/runs/fashion-mnist-knn-before.json) /
[after](reliability/runs/fashion-mnist-knn.json), Covertype
[before](reliability/runs/covertype-before.json) /
[after](reliability/runs/covertype.json).

All labels matched scikit-learn in both builds. The images have 784
features, 60,000 training and 10,000 test rows. Each pass still compares
600 million pairs. A full matrix of `f64` distances would take 4.8 GB.
Instead the [scan](../src/neighbors/search.rs) packs eight queries by
feature (49 KiB per panel here), reuses each training value across lanes
and keeps at most `2k` candidates per lane. Only those candidates need
partitioning; the final five neighbors vote. This moves the vectorizable
loop across queries, leaving the addition order within each distance intact.
The [Lean identity](../proofs/Neighbors.lean) covers the lane calculation;
[Rust cases](../tests/neighbors.rs) exercise short panels, ties, layouts and
extreme norms. Layouts outside the fast path can still use scalar search.

### Is it worth optimizing the vote?

With MNIST in the verified cache, run `cargo xtask profile-neighbors`.
The [Rust profiler](../benchmarks/src/real/profile_neighbors.rs) reads digits
from the pinned scikit-learn package. It takes the first 32 held-out queries
from each split and runs one warm-up followed by seven single-thread trials
in rotating order. These are medians in **milliseconds per 32 queries**:

| Training set | Scalar distances | 8 lanes | 8 lanes, tile 256 | 8 lanes, tile 32 | Select five | Vote |
|---|---:|---:|---:|---:|---:|---:|
| Digits, 1,437 × 64 | 0.964 | 0.437 | 0.464 | 0.464 | 0.043 | 0.000310 |
| MNIST, 60,000 × 784 | 649.02 | 136.24 | 137.64 | 140.68 | 0.563 | 0.000240 |

Each tile reuses 256 or 32 training rows across four panels. Neither size
improved the median here. Distance computation dominated even after packing
the queries. All squared distances agreed exactly with scalar evaluation;
the selected IDs, distances and labels matched the public Rust estimators.

The profiler isolates the arithmetic: it packs queries before timing, stores
two fixed-size batches of squared distances for comparison and replay
(29.3 MiB total on MNIST), and averages 1,024 vote passes per trial. The
estimator combines distance and selection without these buffers. Use the
full paired runs above for end-to-end prediction and memory. An independent
[M1 Pro experiment by WamiqAdnan](https://github.com/dmoliveira/scikit-learn-in-rust/pull/36)
also tested widths beyond the current 1,024-feature limit.

An independent [Xeon 6975P-C x86 run](https://github.com/Utkarsh18818/scikit-learn-in-rust/blob/599ca4fec50e659a7508261f105e3eab8893d82c/docs/benchmarks/knn-profile-2026-12-14.txt)
also found its 32-row/64-feature tiled candidate slower than the ordinary panel
on both digits and MNIST. With one worker and five warmed trials on all 60,000
MNIST training rows and 257 held-out queries, scan-and-uniform-vote medians were
32.00 / 2.28 / 2.70 s for scalar / panel / tiled. Neighbor IDs and distances
matched scalar exactly, and labels agreed with scikit-learn. These kernel trials
use different query counts and timing boundaries from the 32-query arithmetic
probe above.

## How much do validation and allocations cost?

On 116,203 Covertype test rows, checking dense inputs once avoids six
rescans. Writing directly into seven output columns avoids seven temporary
vectors. The [allocation profile](profile-dense.md) separates these effects
and explains why smaller Ridge blocks and alternative tree traversal orders
were rejected. YearPredictionMSD (463,715 training rows, 90 features,
8,192-row updates, three repeats) took 402.9 / 361.3 ms to fit at one / two
threads with 13.92 / 13.45 MiB peak and 7.47 / 7.00 MiB extra. Both achieved
RMSE 9.510161 and maximum absolute prediction difference below 8e-12.
Compare [one worker](reliability/runs/year.json) with
[two](reliability/runs/year-t2.json).

## What stays bounded when training rows grow?

Use the same 500,000 test rows and one unshuffled binary SGD pass for
each prefix. Substitute `susy` for `higgs`, set `--threads` to 1 or 4,
and try `--train-rows 100000`, `--train-rows 1000000` or omit it for full.

```sh
cargo xtask benchmark higgs --batch-rows 8192 --threads 1 --repeats 3
```

| Data | Train rows | Shared preparation s, 1 / 4 | Rust fit ms, 1 / 4 | Peak + extra MiB, 1 thread | Peak + extra MiB, 4 threads | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| SUSY | 100,000 | 22.12 / 19.32 | 18.5 / 16.5 | 10.66 (4.19) | 9.58 (3.06) | 0.853242 |
| SUSY | 1,000,000 | 23.54 / 25.30 | 101.1 / 154.3 | 10.81 (4.31) | 10.81 (4.34) | 0.852666 |
| SUSY | 4,500,000 | 28.74 / 23.81 | 1,123.5 / 856.2 | 10.89 (4.41) | 9.56 (3.09) | 0.856877 |
| HIGGS | 100,000 | 60.79 / 37.52 | 18.7 / 10.2 | 12.50 (6.03) | 8.88 (2.41) | 0.669474 |
| HIGGS | 1,000,000 | 73.78 / 64.40 | 241.0 / 549.1 | 12.58 (6.11) | 10.81 (4.34) | 0.660482 |
| HIGGS | 10,500,000 | 73.26 / 237.66 | 2,541.9 / 6,892.1 | 12.66 (6.16) | 10.83 (4.34) | 0.666188 |

Search for HIGGS or SUSY in the [evidence dashboard](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/)
to inspect all twelve reports by training size and thread budget.
Parentheses show the part of the peak above the baseline. Probability
differences from scikit-learn were below 5e-15 throughout. Locating the
fixed test tail requires reading the compressed stream even with a short
training prefix. Disk reads and input conversion are outside estimator
timings. The held-out matrix is loaded separately for inference.

The update for row *i+1* depends on row *i*. Four workers are a budget,
not four independent models. The large variation in shared preparation,
especially on HIGGS, shows why these runs on a busy host cannot establish
parallel speedups. The stable fit memory footprint is the useful result.
When jobs **are** independent, such as CV folds, use a separate
[workspace bound](bounded-folds.md) and merge in index order.
