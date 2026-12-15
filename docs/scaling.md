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

### Can a copy change which sensor survives?

Repeat two rows 50,000 times: `[1e12, 0]` and `[1e12 + 1, 2]`.
Sensor A is always half a unit from its midpoint. Its exact population
variance is **0.25**. Sensor B has variance **1**. At a cutoff of 0.4,
we would expect to keep only B. Try **Change the layout** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook)
before looking at the last row.

| Training rows | A, row-major | A, column-major | Kept by rows / columns |
|---:|---:|---:|---|
| 5,000 | 0.250000 | 0.250000 | B / B |
| 35,000 | 0.387892 | 0.250000 | B / B |
| 40,000 | 0.400118 | 0.250000 | A and B / B |
| 100,000 | 0.456874 | 0.250000 | A and B / B |

The two copies contain identical values in identical rows. NumPy's
`nanvar` adds each column of a row-major table in row order. Once
the running total passes 2⁵³, neighboring representable totals are at
least two units apart. Some of the `+1` contributions disappear.
At 100,000 rows the estimated center is only `0.045166` above the
baseline. Call that difference `m`. The average squared distance is
`(m² + (1 − m)²) / 2 = 0.25 + (m − 0.5)²`. The extra spread comes from
the center error. Subtract the common baseline **before** adding and
both copies give 0.25.

For a column-major table or a single feature, the selector instead uses
a [balanced sum](../src/reduction.rs). This can still round: at 45,000
rows the result is `0.2500000149011612`. A missing reading contributes
zero to each sum and nothing to the count. Keeping its position in the
tree matters. The [dense selector](../src/feature_selection/variance/dense.rs)
deliberately uses ordinary squared deviations, unlike the
[corrected scaler](#can-a-rounded-mean-double-the-variance).

[Play all 20 sizes](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/variance-layout.html)
or [run the Rust notebook](../notebooks/variance-layout.ipynb).
In the [3D experiment](https://dmoliveira.github.io/scikit-learn-in-rust/#models/variance-layout),
P and Q have the same B reading. Once A passes the cutoff, their squared
distances to the row-order mean separate. The flat trough becomes a
bowl, even though the training distribution never changed.

The [pinned comparisons](reliability/runs/variance-layout-2026-12-16.txt)
check the fitted statistics and support exactly across 144 combinations
of size, layout, missing pattern and cutoff. A reversed, padded single
column also checks a tie and the next lower representable cutoff.
Two [Lean proofs](../proofs/Streaming.lean), `ordered_column_fold` and
`ordered_row_groups`, show that processing columns together and carrying
the accumulator through groups of rows preserve the update order. Neither
proof assumes associativity or guarantees that a rounded mean is exact.

#### Cost of keeping the addition order

The old parallel merge combined independent block means. It reported
0.381404 for A at 100,000 rows, dropping A even on the row-major input.
On a different, exactly representable control, both versions agree on
every statistic, index and selected value. These are medians in ms for
**two million rows × 16 sensors**, comparing `1d22e83` with `628cc65`.
Use each before/after pair together; the thread counts ran separately.

| Input | Threads | Cutoff | Packed fit | Padded fit |
|---|---:|---:|---:|---:|
| [Complete](profiles/variance-ordered-1t.json) | 1 | 0 | 24.262 → 11.499 | 29.119 → 11.933 |
| Complete | 1 | 1 | 14.613 → 7.301 | 19.397 → 7.555 |
| [Complete](profiles/variance-ordered-complete.json) | 4 | 0 | 7.478 → 10.688 | 9.042 → 10.704 |
| Complete | 4 | 1 | 4.451 → 8.845 | 5.914 → 8.980 |
| [750,000 NaNs](profiles/variance-ordered-missing.json) | 4 | 0 | 22.541 → 12.614 | 21.568 → 12.866 |
| 750,000 NaNs | 4 | 1 | 18.721 → 10.516 | 18.901 → 11.159 |

The ordered fit won all 24 single-thread pairs and all 24 pairs with
missing data. It lost all 24 complete, four-thread pairs. Extrema can
still run in parallel; merging separately rounded totals would change
the decision. Complete-data median peak fit RSS fell by 0.19–0.45 MiB.
Transform results varied on the independent 50,000-row holdout. For
example, with four threads at zero, the packed complete case went from
0.153 to 0.159 ms and the padded one from 0.160 to 0.148 ms. Each case
used six alternating pairs of fresh workers with nine calls per phase.
For cutoffs 0 and 1, the SHA-256 prefixes of the row-ordered output
were `30b7bac43c95` and `36dd26eaa146` on complete data, `d26488adc6ec`
and `0a95cdc50274` with NaNs. They matched across builds and layouts.

<details>
<summary>Which changes helped, and what happens if the first NaN arrives late?</summary>

1. The first layout-aware loop (`40492e3`) slowed the packed positive
   [complete fit](profiles/variance-layout-complete.json) from 4.033 to
   19.368 ms. The [missing control](profiles/variance-layout-missing.json)
   slowed from 17.558 to 18.605 ms.
2. Keeping each accumulator for four consecutive additions (`f404686`)
   improved all 32 paired fits against that loop. For the same packed
   case the medians were 18.624 → 7.129 ms
   [without NaNs](profiles/variance-fold-complete.json) and
   18.553 → 9.604 ms [with NaNs](profiles/variance-fold-missing.json).
3. The output buffer now temporarily saves the running sums. When the
   first NaN spoils a plain sum, only that block needs a retry with
   missing-value counts. Extrema use the same four-row loop. Against
   `3dff606`, which adds the new fixture to `f404686`, the zero-cutoff
   medians fell on both [complete](profiles/variance-retry-complete.json)
   and [intermittent](profiles/variance-retry-missing.json) inputs.
   Positive-cutoff times were mixed. These controls used four pairs
   with seven calls per phase and four threads.

Move all 750,000 omissions to the last 125,000 rows with
`--late-missing`. Six alternating pairs per case, seven calls per phase:
all 24 [late fits](profiles/variance-retry-late.json) improved. Packed
zero-cutoff fit fell from 18.963 to 11.883 ms; additional fit RSS was
0.281 MiB in both builds. Padded zero-cutoff transform rose from 0.164
to 0.183 ms in six of six pairs. Both builds kept the same held-out NaN
bits. See the [reproduction commands](../BENCHMARKS.md).

</details>

### Is an absent reading zero?

It depends on what the absence means. Imagine a sensor sends a `10`
and then falls silent. In a sparse count table an absent entry is a
**zero**. In a dense table a `NaN` marks a **missing observation**.

| Two rows | Observations used | Mean | Population variance | Statistic at cutoff 0 |
|---|---|---:|---:|---:|
| CSR, only the first row stores a 10 | 10, 0 | 5 | 25 | 10 |
| Dense, second row contains NaN | 10 | 10 | 0 | 0 |

The CSR column survives; the incomplete dense column does not. Both
selectors need at least one surviving column. An entirely missing dense
column reports NaN and drops out. There is another subtlety: a single
NaN makes the range undefined. For `[-10, 10, NaN]` the selector uses the
observed variance **100**, even at cutoff zero. The fully observed
`[-10, 10]` instead reports **20**. These rules come from `nanvar`,
`ptp` and `nanmin` in the pinned reference.

Try **Zero or missing?** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Before running the example, predict which mask will turn `[5, 4, 99]`
into `[0, 4, 0]`. Why does the last reading disappear in both cases?

Fit on training rows only. A new reading can change the output values
but cannot bring back a dropped sensor. `inverse_transform` puts the
retained columns back in their original positions and fills the gaps
with zeros. It cannot recover discarded values. Dense selection passes
through NaNs; dense inverse needs finite values. This library rejects
infinities even in discarded columns at transform time. The pinned
selector accepts them at that step. Sparse inverse preserves stored NaNs
and leaves the inserted zeros implicit.

### How many observations does a sparse column have?

`nnz` counts stored entries, including signed zeros and NaNs. The
variance divisor is **rows minus stored NaNs**. An empty row contributes
one zero to every column. Compare the two columns in the playbook's
**Count observations** example:

| Stored entries, then an empty row | Observations | Mean | Variance | Keep above 3.75? |
|---|---|---:|---:|---|
| NaN, 4 | 4, 0 | 2 | 4 | Yes |
| 0, 4 | 0, 4, 0 | 4/3 | 32/9 | No |

Use [`CsrMatrix::with_missing`](../src/csr.rs) and `fit_sparse` for
the first case. The resulting `CsrMatrix<true>` is a distinct type:
an estimator expecting finite CSR cannot accept it by accident.
`CsrMatrix::new` still requires finite entries. Both constructors
require sorted, distinct column indices per row. The bindings accept
SciPy CSR and CSC and combine duplicates before counting.

The [Lean proof](../proofs/Streaming.lean) `sparse_observation_count`
shows why this works: stored nonmissing entries plus implicit zeros
equal the number of rows minus stored NaNs. The divisor can be zero
only when every row explicitly stores a missing reading in that column.

### How much do missing readings cost?

In the [missing-data run](profiles/variance-missing.json), six of 16
columns lose one pair of readings in 16: **750,000 missing values**
across two million rows. Removing both readings from a pair preserves
the known mean and variance. The independent 50,000-row holdout has
NaNs in different positions. The first implementation (`b91eb05`)
skipped individual cells. The [revised loop](../src/feature_selection/variance/dense.rs)
(`43a5f33`) adds zero for a missing contribution and updates each
column’s observation count separately. It can work across adjacent
columns without changing the order in which each sensor is summed.
[Lean](../proofs/Streaming.lean) verifies that these counts, sums and
squared deviations agree with first filtering out missing observations.

| Cutoff | Layout | Fit (ms) | Paired speedup | Transform (ms) |
|---:|---|---:|---:|---:|
| 0 | Packed | 45.799 → 23.502 | 1.89× | 0.147 → 0.150 |
| 0 | Padded | 45.687 → 24.156 | 1.91× | 0.156 → 0.149 |
| 1 | Packed | 42.983 → 20.309 | 2.11× | 0.114 → 0.110 |
| 1 | Padded | 42.078 → 20.652 | 2.08× | 0.118 → 0.111 |

Six alternating pairs per case, seven calls per worker, four threads
available. Fit was faster in 24/24 pairs; median fit peak RSS rose by
at most 0.024 MiB. Transform changed little. All selected values,
including NaNs, matched bit for bit.

The [complete-data control](profiles/variance-finite.json) instead
compares `4300d44` (before missing-value support) to `43a5f33` with
nine calls per worker. The same fitted statistics, indices and holdout
digests were required. The packed zero-cutoff transform slowed in all
six pairs, from 0.148 to 0.153 ms. The other three transform medians
fell. Fit medians ranged from 4.31 to 9.25 ms in `43a5f33`. That version
used parallel block moments on complete data. The
[ordered comparison](#can-a-copy-change-which-sensor-survives) above
also covers a late first NaN.

### What does a trillion-byte matrix cost?

Two million rows of 65,536 `f64` readings would take 1,048,576,000,000
bytes in a dense array. The [sparse experiment](../benchmarks/examples/sparse_variance.rs)
stores **15,483,856 entries**. It draws one column per bank of sensors,
with eight banks, and leaves every 31st pair of rows empty. Opposite
readings make the training means zero. Counting each sensor's observations
gives an independent check on every variance. The 100,000 held-out rows
use a different seed and can vary even in discarded columns.

The [paired measurements](profiles/variance-sparse.json) compare the
first CSR implementation (`46d59d2`) with `7628250`. Both are native
Rust, on one thread. Each cell gives median milliseconds across six
alternating fresh-process pairs, seven calls per worker after a separate
memory pass. The positive cutoff is `72 / width`.

| Width | Cutoff | Kept | Fit (ms) | Select (ms) | Restore (ms) |
|---:|---|---:|---:|---:|---:|
| 4,096 | Zero | 3,584 | 48.36 → 22.77 | 3.38 → 1.24 | 3.02 → 0.28 |
| 4,096 | Positive | 1,536 | 38.76 → 17.68 | 2.40 → 1.77 | 1.20 → 0.12 |
| 65,536 | Zero | 57,344 | 63.09 → 30.07 | 3.58 → 1.47 | 3.07 → 0.34 |
| 65,536 | Positive | 24,576 | 51.32 → 22.49 | 2.80 → 2.11 | 1.29 → 0.15 |

All three phases were faster in all 24 pairs. The largest median fit
peak was **257.70 MiB**; fit peak increased by up to 0.64 MiB. Counting
the retained entries before allocating cut extra selection RSS from
15.10 to 11.16 MiB at the wider zero cutoff. Inverse peak RSS fell from
328.76 to 291.24 MiB there, though the increase *over its own starting
RSS* grew from 5.23 to 10.38 MiB. The process retains allocations across
phases, so those increments are not independent allocation counts.

The [fit](../src/feature_selection/variance/sparse.rs) visits stored
entries in row order and keeps each column's sums together. If `z` zeros
are implicit, they contribute `−z × mean` to the residual sum and
`z × mean²` to the sum of squares. Including both gives the corrected
scatter used by the sparse reference. The [inverse](../src/csr/columns.rs)
only changes column numbers. [Lean](../proofs/Streaming.lean) checks
the scatter identity and that the two column maps preserve exactly the
retained entries, given an inverse on those columns. The workers checked
every position and value bit for bit, including signed zeros.
[Run it yourself](../BENCHMARKS.md).

### Does storing NaNs change the cost?

Repeat the sparse experiment above with the **same row offsets and
column indices**. In training, replace a pair by NaNs when its column
`j` is not divisible by three and `(pair + j) % 13 == 0`. In the holdout,
use `(pair + 3*j) % 11 == 0`. The workers still know each mean is zero.
They independently count the nonmissing stored entries and divide
their sum of squares by the full row count less the stored NaNs.

One idea [made things worse](profiles/variance-sparse-mask.json).
Adding zero or one to a separate missing counter on every entry and
masking residuals slowed 21 of 24 fits. At 65,536 columns and zero
cutoff, fit went from 37.48 to 42.83 ms. We discarded that version.
The revised loop updates the separate counter only for a NaN, stores
the extrema alongside the sum and count, then uses the output buffer
for the range bounds. A stored NaN adds zero to both residual sums.

Each cell below compares fit medians in milliseconds from six matched
pairs per case, on one thread. The [NaN workers](profiles/variance-sparse-missing.json)
compare the initial missing-aware fit (`d20f612`) to `ec20a13`.
The [finite control](profiles/variance-sparse-complete.json) compares
the earlier finite-only fit (`7628250`) to the same final build.

| Width | Cutoff | Training NaNs | Held-out NaNs kept | With NaNs (ms) | Finite (ms) |
|---:|---|---:|---:|---:|---:|
| 4,096 | Zero | 793,288 | 61,410 | 25.23 → 23.97 | 20.95 → 19.86 |
| 4,096 | Positive | 793,288 | 26,602 | 21.86 → 23.97 | 16.82 → 16.83 |
| 65,536 | Zero | 794,204 | 61,950 | 36.76 → 29.31 | 28.66 → 24.70 |
| 65,536 | Positive | 794,204 | 26,524 | 26.23 → 25.10 | 21.22 → 21.20 |

At zero the revised fit was faster in **24/24 pairs** across both
inputs. The wider missing case used 3.10 instead of 4.11 MiB of extra
fit RSS. Positive cutoffs had no consistent gain (12/24 faster);
the narrower missing case had a higher median despite four faster pairs.
The largest median fit peak was 257.70 MiB. At the wider positive
cutoff the finite peak rose by 0.48 MiB; the benchmark's own new count
array adds 0.50 MiB at that width, including in the
[initial finite control](profiles/variance-sparse-finite.json).

Selection and restoration were mixed. The wider zero-cutoff NaN case
selected 100,000 rows in 1.50 instead of 1.42 ms and restored them in
0.33 ms in both builds. The output checks include the positions and
exact bits of all 61,950 retained NaNs.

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

## Whose units does a prediction use?

Imagine predicting flow, pressure and a set point. A score of zero might
mean 1.25 litres per second, 1,010 millibars or a setting of 42. A single
inverse transformation with one shared center cannot recover all three.
Fit the feature filter once, then learn the units of **each** response
from its own training column.

```rust
use sklearn_rust::{
    array, compose::{StandardTargetScaler, TransformedTargetRegressor},
    feature_selection::VarianceThreshold, linear_model::LinearRegression,
    multioutput::MultiOutputRegressor, pipeline::Pipeline,
};
let x = array![[1., 5.], [2., 5.], [3., 5.], [4., 5.]];
let y = array![[0.5, 980., 42.], [1., 1000., 42.],
               [1.5, 1020., 42.], [2., 1040., 42.]];
let line = TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);
let fit = Pipeline::new(VarianceThreshold(0.), MultiOutputRegressor::new(line))
    .fit(&x, &y)?;
assert_eq!(fit.transformer.indices(), &[0]);
let out = fit.predict(&array![[5., 500.]])?;
println!("{:.1}", out.row(0)); // [2.5, 1060.0, 42.0]
# Ok::<(), sklearn_rust::Error>(())
```

Why does the second reading of 500 have no effect? It was always 5
during training. Try **Restore each target** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Inspect `fit.estimator.estimators()[j].transformer` before looking at the
predictions. The [regression bridge from @wevonosky](https://github.com/dmoliveira/scikit-learn-in-rust/pull/175)
also lets a single `LinearRegression` follow a typed `ColumnTransformer`.
The multioutput wrapper takes a dense matrix and fits each estimator
separately. For plain least squares with several responses and no per-target
transformation, `LinearRegression.fit_multiple` shares one dense SVD.

### Why check the divisor as well as the answer?

Suppose the fitted line in training units is `w x + b`. Decoding with
center `m` and divisor `s` gives slope `s w` and intercept `m + s b`.
Every squared residual and the Ridge slope penalty scale by `s²`.
[`Baselines.target_line_units`](../proofs/Baselines.lean) proves that
identity for a one-feature line with an unpenalized intercept in exact
integer arithmetic. A mistaken divisor can cancel out of the final answer.

For the [two adjacent readings](#can-a-rounded-mean-double-the-variance)
near `1e15`, the old target scaler turned a difference of 0.125 into
1.414. The [target scaler](../src/compose/target.rs) now corrects the
scatter and uses the feature scaler's numerical constant bound. The
divisor is one, so the centered difference stays 0.125. At zero offset the
same difference becomes two standard deviations. The [column sum](../src/reduction.rs)
keeps the logical order even for reversed, padded vectors. Restarting the
sum every 8,192 values shifted a 100,003-row test mean by one representable
step. Reducing the whole column in a balanced tree removed that difference.

The [component checks](../benchmarks/tests/composition_reference.rs) compare
centers, divisors and every transformed value with scikit-learn. The
[pipeline comparison](../benchmarks/tests/multi_reference.rs) trains on
8,192 rows and checks 771 predictions from 257 independent queries, including
a constant response. [Recorded results](reliability/runs/targets-2026-12-16.txt).

### How much does target scaling cost?

The [matched workers](profiles/target-scale.json) isolate scaling from the
linear solve. They fit and transform two million targets, then decode 50,000
independent scores. Each training block has deviations of ±1, ±2, ±3 and
±4 around 2²⁶, so the variance is exactly 7.5. Padding inserts an unused
NaN between adjacent readings. Both builds produced identical scores and
decoded values on this control.

| Layout | Fit, ms | Transform, ms | Decode, ms | Fit peak RSS, MiB |
|---|---:|---:|---:|---:|
| Packed | 1.689 → 0.806 | 1.247 → 0.639 | 0.0299 → 0.0142 | 17.27 → 17.27 |
| Stride two | 2.834 → 0.837 | 1.497 → 1.201 | 0.0340 → 0.0286 | 32.53 → 32.55 |

All 36 matched phase comparisons were faster. A nonfinite target spoils
the first sum, so valid fits need no separate validation pass. The second
pass accumulates residuals and squares together. Transformations check
packed values in blocks. Median extra fit RSS increased from 16 to 32 KiB;
the forward output still added 15.28 MiB. These are medians of six
alternating pairs, 11 calls per fresh worker, one thread. Freeze the first
worker at `64e4619` and run the comparison at `31d2ad9`.

```sh
cargo xtask reference composition_reference
cargo xtask reference multi_reference
cargo run --release --locked -p sklearn-bench --example target_scale -- \
  --save-worker target/target-scale-control
cargo run --release --locked -p sklearn-bench --example target_scale -- \
  --baseline target/target-scale-control --rows 2000000 --threads 1 \
  --rounds 6 --repeats 11 --output target/target-scale-pairs.json
```

## Should moving the zero change a slope?

Suppose a sensor reports `[0, 2, 2]` and the responses are `[0, 3, 3]`.
The mean reading is `4/3`. Shift every reading by `2⁵³`: the next larger
double is `2⁵³ + 2`, so all three readings survive but the mean rounds
up to the larger reading. Subtract that rounded mean and the deviations
are `[-2, 0, 0]`. They should have been `[-4/3, 2/3, 2/3]`.

In [lesson 104](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook),
Lasso uses an unpenalized intercept
and `α = 4/9`. The centered cross-product is 4. The penalty subtracts
`3α = 4/3`, leaving `8/3`. Divide by the centered sum of squares:

| Computation | Sum of squares | Slope |
|---|---:|---:|
| Subtract the rounded mean | 4 | 2/3 |
| Subtract the origin, then the mean deviation | 8/3 | 1 |

The [Rust solver](../src/linear_model/coordinate/design.rs) splits the
subtraction for both features and targets. For a weighted fit it chooses
a reading with at least half the average weight. In exact arithmetic the
origin cancels. [`Coordinate.centered_coordinate`](../proofs/Coordinate.lean)
proves this after multiplying through by total weight. The proof concerns
the algebra, not floating-point rounding. Try a step of one instead of
two: once both readings have rounded to the same number, no solver can
recover the difference.

**What about a sparse sensor?** A stored reading in every row with
positive weight means we can center that column directly. Otherwise an
absent reading is a real zero. The solver keeps these zeros implicit and
tracks the constant correction separately. In a [five-row example](../tests/linear.rs)
one column contains a trillion-unit offset, another is a sparse indicator.
The old fit ran out of iterations even with an exactly representable mean:
subtracting two large residual products lost the small correlation. The
new fit converges and matches the local-origin slopes within `1e-10`.

Predictions still use the public coefficients and intercept in the input
units. Adding a very large product and a nearly opposite intercept can
lose digits. When possible, store local coordinates and use the same
training origin for future readings.

### How much does centering cost?

The [reference suite](../benchmarks/tests/coordinate_reference.rs)
adds an offset to three Gaussian features, then subtracts it from the
**stored values** to recover a matched control. The target is a noisy
linear combination of those local readings. The table shows the maximum
absolute change in a slope between origins, not the difference between
implementations. Both models used `α = 0.01`, `tol = 1e-10` and NumPy
`RandomState(0)`. Each fit was checked on 4,097 new rows.

| Model | Rows | Offset | Rust before → after | scikit-learn 1.10.0 |
|---|---:|---:|---:|---:|
| Lasso | 20,000 | 10⁹ | 1.41e-10 → 0 | 2.00e-15 |
| Lasso | 2,000 | 10¹² | 3.08e-5 → 0 | 1.23e-8 |
| ElasticNet | 20,000 | 10⁹ | 1.40e-10 → 0 | 1.89e-15 |
| ElasticNet | 2,000 | 10¹² | 3.06e-5 → 0 | 1.21e-8 |

At `10¹²`, the largest prediction gap against scikit-learn fell from
0.01367 to 0.001953 for both models. The [fifth check](reliability/runs/coordinate-2026-12-16.txt)
fits three responses with weights on 16,385 rows. It compares shifted
dense and CSR fits with scikit-learn in local units. For each multi-task
estimator and layout, all slopes were within `1e-9` and all 6,153
held-out scores within `0.004`.

For timing, the [48-worker report](profiles/coordinate-split.json)
uses **1,000,000 rows × 8 features**. Values are multiples of `1/8192`
so adding the offset is exact. Seeds 170 and 171 separate training data
from 32,769 queries. Weighted ElasticNet uses an L1 ratio of 0.5 and
masks every fifth row. Each worker also fits at the other origin outside
the clock and RSS sampler.

| Fit | Origin | Median ms | Peak RSS, MiB | Extra RSS, MiB |
|---|---:|---:|---:|---:|
| Lasso | 0 | 30.63 → 16.24 | 154.78 → 139.49 | 84.08 → 68.78 |
| Lasso | 10¹² | 30.20 → 16.30 | 154.78 → 139.48 | 84.08 → 68.78 |
| Weighted ElasticNet | 0 | 31.05 → 24.07 | 162.44 → 154.80 | 84.08 → 76.44 |
| Weighted ElasticNet | 10¹² | 30.84 → 24.49 | 162.44 → 154.80 | 84.08 → 76.44 |

All 24 matched pairs used less time and peak memory. Both builds took
four sweeps. The solver transposes tiles of at most 16,384 values (or
one wider row), then works on contiguous columns. Unweighted fits avoid
two row-length weight vectors. Weighted fits take square roots while
scaling, saving one vector. The maximum slope change fell from `1.29e-6`
and `3.17e-7` to zero. The corresponding largest prediction changes
were `0.00143` and `0.00179` after the fix.

Freeze the control at `8e03b16`, then compare at `4c36287` on the same
host. Each of six alternating rounds used one thread and five timed
calls per fresh worker after a separate RSS pass. Both executables and
each case's input are hashed. The coordinator checks ordinary slopes
across builds and prediction digests across repeats of each build.

```sh
cargo run --release --locked -p sklearn-bench --example coordinate_fit -- \
  --save-worker target/coordinate-raw
cargo run --release --locked -p sklearn-bench --example coordinate_fit -- \
  --baseline target/coordinate-raw --rows 1000000 --threads 1 \
  --rounds 6 --repeats 5 --output target/coordinate-split.json
RUST_TEST_NOCAPTURE=1 cargo xtask reference coordinate_reference
```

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
