# What does one observation cost?

You receive one row. Transform it with past data, predict, and put the
prediction aside. When its label arrives, score the **stored** prediction
before learning from the answer. Each step has its own cost. These small
Rust experiments measure the work a process does, excluding any wait for a
sensor, a label or the rest of a batch.

## Reproduce the measurements

```sh
RAYON_NUM_THREADS=1 cargo run --locked --release --example profile_online_classifier
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scaler
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scores
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_class_updates
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_rebase
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_probability
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_buffer
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo test --locked --release -p sklearn-cli --bin sklearn-rust profile_transport_probabilities -- --ignored --nocapture
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_rank
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_ap
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_log_loss
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_levels
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_thresholds
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_summary
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --features serde --example online_gaussian
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_errors
```

Measured on 15 December 2026, Apple M5 Pro, macOS 26.4.1 arm64, Rust
1.100.1 release, one Rayon thread. [First three examples](https://github.com/dmoliveira/scikit-learn-in-rust/commit/06b74e2) ·
[sections 4–6](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d6569ab) ·
[buffer, transport and rank implementations](https://github.com/dmoliveira/scikit-learn-in-rust/tree/3d4519e) ·
[average precision and log loss](https://github.com/dmoliveira/scikit-learn-in-rust/tree/95e250e) ·
[discrete ranking](https://github.com/dmoliveira/scikit-learn-in-rust/tree/fcfd2f9).
For each paired comparison, first run correctness checks. Start each measured
trial with the same inputs and state. Alternate A/B and B/A eight times
in total, interleaving eight controls running B twice. Balance which pair
runs first. Each cell under A and B is the median trial time in **ns per
row**. For throughput divide A’s time by B’s **within each pair**, then
report the median and quartiles of those ratios. The last column counts
pairs where B took less time.

For the [paired harness](../../examples/online_profile/mod.rs), set
`SKLEARN_PROFILE_PAIRS=1` to print every measurement after each group
of trials. `first_pair` says which pair ran first; `first_side` is the
order within both pairs. Left means A then B, and control 1 then 2.
Read `a_ns / b_ns` and `control_1_ns / control_2_ns` on the same row.
The middle two ratios give the median; the middle two in each half
give its quartiles.

Long-running experiments and development shared this machine. Clock
resolution, CPU scheduling and cache state matter even here. These are
local observations, with no CI speed threshold. Recheck the control
before interpreting small differences. The loops have different inputs
and cannot be added up to predict end-to-end latency.

### Check the arithmetic without timing anything

```sh
cargo xtask streams timings --read docs/streams/timing-transport.txt
cargo xtask streams timings --output target/checked-pairs.json
```

The first command reads one log. The second checks every archived
example with raw pairs, including [command-line CSV trials](README.md#what-if-the-sensor-file-contains-29-extra-columns)
and [replaying the whole recording](README.md#how-much-time-does-one-command-save),
and writes the [interactive data](timings.json)
to a new file. The reader requires eight balanced rounds per group,
including all controls. It computes the medians, quartiles and faster
counts from the unrounded times and checks the printed summaries.

Try **Transport loop · traffic** in the [lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#timing-panel).
Round 1 took 163.49 ns per row with an owned output and 133.90 with a
reused buffer: `163.49 / 133.90 ≈ 1.221×`. In round 2 the buffer ran
first, but the same division still puts the owned output on top. The
median of all eight ratios is **1.095×**. Dividing the two separate
median durations gives **1.108×** and loses the pairing.

Split those rounds by order: 1.080× with owned first versus 1.123×
with the buffer first. Both control medians round to 0.996×. There
are just four pairs in each order. Use these as a check on variation,
not an estimate of a causal order effect. A changed log also changes
its SHA-256 in the JSON; `streams verify` checks the full output bytes.

## 1. Predict a class without a score matrix

Train one ordered epoch of averaged logistic SGD on 512 dense rows.
Predict labels for 8,192 prepared 32-feature rows. A calls `predict` on
each 1×32 matrix. B calls `predict_one` on the borrowed row. Both pay for
input validation. B keeps only the best margin, breaking ties in favor of
the first sorted label. Both paths matched a single batch prediction for
every query. Use `decision_function_one` for the margins or
`predict_proba_one` for log-loss and modified-Huber probabilities.

| Seed · classes | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| 42 · 2 | 41.68 | 13.41 | 3.112 [2.953, 3.147] | 8/8 |
| 42 · 7 | 101.48 | 64.61 | 1.542 [1.480, 1.570] | 8/8 |
| 73 · 2 | 37.68 | 13.50 | 2.792 [2.779, 2.983] | 8/8 |
| 73 · 7 | 110.00 | 63.58 | 1.613 [1.534, 1.740] | 8/8 |

Matching B/B ratios in the same order: 1.000 [0.939, 1.001],
1.004 [0.979, 1.015], 1.001 [0.995, 1.003] and 1.012 [0.980, 1.035].
Seven classes require seven dot products; two classes need only one.
Avoiding the output allocation saves a smaller fraction as arithmetic grows.

## 2. Scale before learning

After 9 and 11 the population mean is 10 and standard deviation is 1.
A new reading of 110 is **100 standard deviations** above the previous
mean. If you update first, the same reading appears only **1.41** standard
deviations above the new mean. That difference changes the input your
model sees.

```rust
let mut output = [0.0; 8];
scaler.transform_one_into(&row, &mut output)?;
let prediction = model.predict_one(&output)?;
scaler.partial_fit_one(&row)?;
```

Keep the row in the coordinate system in which it was predicted. Updating
the scaler also changes those coordinates for future rows. For a model
with fixed coefficients, freeze the scaler after warm-up or convert the
prediction function to the new units.

The example uses 8,192 rows of eight features with a level shift halfway
through. A copies a prebuilt singleton into a reusable matrix, transforms
in place and updates on the raw singleton. B transforms the borrowed row
into reusable storage and updates from the same input. All transformed
rows and final counts, means and variances agreed exactly.

| Transform + update | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| Singleton → borrowed | 203.27 | 32.46 | 6.341 [5.603, 7.207] | 8/8 |
| Borrowed → borrowed | 29.51 | 31.78 | 0.984 [0.789, 1.082] | 3/8 |

For the later precision change, see the
[matched runs with the same eight-feature stream](../scaling.md#how-much-does-the-precision-check-cost).
Those runs also compare separate builds of the borrowed path.

## 3. Score a skewed stream

The 131,072 labels use three IDs (3, 71 and 1,000,003), with about 90%
in the majority class, seed 79. The metric needs three counters per
observed label, independent of the largest ID. Rebuilding two one-element
arrays every time costs more than handing the scorer two integers. If
batches of 256 already exist, scoring those can be faster again.

| Score updates | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| Construct singleton arrays → scalar | 39.74 | 6.69 | 6.020 [5.717, 6.502] | 8/8 |
| Scalar → scalar | 6.58 | 6.86 | 0.986 [0.916, 1.188] | 4/8 |
| Scalar → prebuilt batches | 6.49 | 4.96 | 1.321 [1.251, 1.353] | 7/8 |
| Batches → batches | 5.45 | 5.14 | 1.055 [0.966, 1.119] | 5/8 |

The exact counts matched the one-batch result in every trial. Macro F1
was **0.851880**; weighting each label by its actual support gave
**0.922281**. A label appearing only in predictions contributes zero
to macro F1, but has no weight in the support-weighted score. Merge
counts first: averaging separate batch F1 scores can give a different
answer.

With the `serde` feature, `ClassificationStats` can resume from saved
counts. Consider a stream with only one mistake. A label cannot be both
the missed truth and the incorrect prediction on that same row. The
loader checks that the two counts for each label sum to at most the total
mistakes. [`one_label_errors`](../../proofs/Streaming.lean) proves the
bound for any ordered list of actual and predicted labels.

## 4. Learn from the answer

Declare the full list of possible labels, even if the first row only
shows one of them. On a continuing `partial_fit_one`, one binary model
or all the one-vs-rest models need updating. With constant-rate log loss,
unit weights, no averaging and no penalty, Rust checks every proposed
change before writing any of them. An error in the last class cannot leave
the first one half a step ahead. Small class sets keep the temporary
steps on the stack. Initialization, extreme values and other configurations
use the general solver.

The first row initializes the classifier. Then replay **2,048** prebuilt
rows at rate 0.05 with intercept. A calls the general `partial_fit` on
each singleton. B borrows each row and label. Every measured replay
reproduced the general solver’s exact class order, weights, intercepts,
sample and iteration counts and stopping reason. B finished faster in all
eight pairs for every configuration.

| Seed · features · classes | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| 42 · 8 · 2 | 226.98 | 38.70 | 5.879 [5.590, 6.022] | 1.003 [0.991, 1.030] |
| 42 · 8 · 7 | 6,215.83 | 191.67 | 32.260 [31.582, 32.852] | 1.000 [0.978, 1.023] |
| 42 · 128 · 2 | 665.25 | 243.25 | 2.713 [2.683, 2.834] | 1.008 [0.989, 1.022] |
| 42 · 128 · 7 | 9,175.52 | 1,618.03 | 5.627 [5.191, 5.693] | 0.999 [0.956, 1.025] |
| 73 · 8 · 2 | 213.43 | 40.73 | 5.251 [5.077, 5.361] | 1.009 [0.970, 1.039] |
| 73 · 8 · 7 | 6,749.40 | 197.00 | 33.840 [32.914, 35.234] | 1.034 [0.996, 1.074] |
| 73 · 128 · 2 | 634.79 | 230.09 | 2.743 [2.713, 2.780] | 1.001 [0.983, 1.035] |
| 73 · 128 · 7 | 7,834.32 | 1,592.35 | 4.923 [4.741, 5.184] | 1.009 [0.987, 1.025] |

The largest differences occur with seven very short models. The general
path sets up a parallel iterator and constructs replacement state for each
call. The borrowed path updates fitted storage directly. The comparison
includes all of those differences; it cannot isolate the cost of an
allocation or predict speed on a large multi-row batch.

## 5. Keep the same prediction when units change

Take `b + w(x − m)/s`, and now standardize with mean `n` and scale `t`.
Substitute `x = n + t z` and regroup. The coefficient becomes `w t/s`;
add `w(n − m)/s` to the intercept for this coordinate. The
[Lean calculation](../../proofs/Streaming.lean) `rebase_coordinate`
clears the denominators to check the identity in exact arithmetic.
Columns inside the [variance error bound](../scaling.md#when-can-a-positive-variance-give-a-divisor-of-one)
use unit scale, even when their measured variance is positive.

```rust
let mut next = scaler.clone();
next.partial_fit_one(&row)?;
let converted = scaler.rebase_linear_model(&model, &next)?;
```

After five changes to the scaler, applying the old coefficients in the
new units moved predictions by up to **36.691052** on a held-out 21 × 21
grid. Converting the snapshot after each change reduced the largest
difference from the original prediction to **1.421 × 10⁻¹⁴**. This
preserves a prediction function. Future gradient steps depend on the
units and can still diverge.

For conversion alone, including allocating and dropping the snapshot,
the median of nine runs was 31.6 ns [30.8, 31.6] at eight features
(131,072 conversions per run), and 11,974.9 ns [11,969.6, 12,023.6]
at 4,096 features (256 per run). No scaler updates were timed.

## 6. The same decisions, different risks

On eight questions the same six decisions are correct. If every decision
has confidence 75%, the mean squared probability error is **0.1875**.
At 99% confidence it rises to **0.2451**. We saved very little on the
six correct predictions, and paid more for the two mistakes. A reliability
diagram for the second case shows 1% predicted against 25% observed in
one group and 99% predicted against 75% observed in the other.

`BinaryCalibration` tracks the original binary Brier loss independently
of the diagram. It keeps a count, positive count and compensated probability
sum in each uniform bin. Exact boundary ties go to the lower bin. Empty
bins have no mean. [`brier_bin_pair`](../../proofs/Streaming.lean)
shows why even two errors from one bin can contain variation that the
group means lose.

Replay 4,096 prepared rows 64 times with 20 bins (seed 83). Each
trial reproduced the count, Brier score and all 20 bin summaries.

| Probability updates | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| Scalar → batch | 5.84 | 3.97 | 1.458 [1.440, 1.469] | 8/8 |
| Batch → batch | 3.93 | 3.92 | 0.995 [0.984, 1.004] | 3/8 |

## 7. What survives a restart?

```sh
cargo run --locked --release --features serde --example online_classifier_restart
cargo run --locked --release --features serde --example online_calibration_restart
```

Try keeping only the most likely label. It cannot tell you which class
weights to update or how large the next learning step should be. In the
first example, class 73 arrives twice before either of the other classes.
Declare all three at the start. `SgdClassifierFit` stores the sorted
vocabulary, settings and separate solver states: each last iterate,
average, count, stop reason and clock. A previous full fit can have
different stopping epochs per class. Recording its row count lets the
reader check the clock differences even after later online updates.

On 15 December 2026, reloading before each of five predictions gave a
maximum probability difference of **zero** against uninterrupted Rust.
The JSON took 750–893 bytes without averaging. With averaging starting
on row 3, the last three snapshots also held the mean and took
1,202, 1,201 and 1,208 bytes.

One saved probability average also loses information. `BinaryCalibration`
retains the unbinned squared-error sum, each bin’s observation and positive
counts and its probability sum, including floating-point corrections.
`class_counts()` returns exact negative and positive counts per bin,
even if the observed fraction has rounded. The checked reader rebuilds
the boundaries and rejects impossible counts, probability support or
loss bounds. Many histories share the same aggregates.

| Bins | Empty JSON bytes | After 1,000 rows | After 100,000 rows |
|---:|---:|---:|---:|
| 1 | 128 | 203 | 199 |
| 10 | 767 | 1,149 | 1,196 |
| 100 | 7,157 | 10,073 | 10,759 |

Longer histories can change how many digits it takes to print a number.
The number of stored sums depends only on the bin count. For a lossless
JSON round trip use `serde_json` with `float_roundtrip`. Preserve the
future update and merge order. For a complete example with an unanswered
prediction, see the [CSV exercise](README.md#will-the-next-reading-change).

### What survives a change of settings?

Imagine a rain gauge that sends one number per day. On the first wet
day it sends 1, and on the first dry day 0. Count signals strictly above
zero. The station has saved **one wet hit and no dry hits**. Can you
tell whether the wet signal was 1 or 10 from those counts alone?

Raise the cutoff to 2. The next wet and dry signals, 1 and 2, both miss.
With half a hit and half a miss added per class, the chance of a hit is
1.5/3 on wet days and 0.5/3 on dry days. Wet and dry days are equally
common. A hit now gives a rain probability of **1.5/(1.5 + 0.5) = 75%**.
If you still have the raw readings, you can instead replay all four at
cutoff 2. Both classes then have zero hits and the forecast is **50%**.

[Scrub the two forecasts](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/rain-rule.html) ·
[Vary smoothing](https://dmoliveira.github.io/scikit-learn-in-rust/#models/rain-rule) ·
[Lean: `retained_hits`](../../proofs/NaiveBayes.lean)

In Python, change settings with `set_params` before the next `partial_fit`.
In Rust, pass the new configuration to the fitted model's
`partial_fit_with_config`. Which part of the calculation changes?

| Model | What changes | What the model keeps |
|---|---|---|
| Discrete naive Bayes | The new smoothing value adds a pseudocount to each accumulated count when computing probabilities. A Bernoulli cutoff applies to new rows and queries. | The class and feature counts. `CategoricalNB` can report a smaller latest-batch `n_categories_` while still recognizing older codes. |
| Birch | New root splits take the current radius and capacity. Children of other splits inherit their parent’s settings. | Existing nodes keep their own limits. |
| IncrementalPCA | Choose whitening at readout with `transform_with_whitening` and `inverse_with_whitening`. | The learned axes and rank. Changing the rank requires a new fit. |
| LatentDirichletAllocation | Batch size, estimated corpus size, learning schedule and document iteration limits. | The original priors, learned topics and random stream. |
| MiniBatchNMF | Penalties, stopping tolerance and iterations for fresh codes. | The dictionary, rank, loss, initial discount and transform iteration limit. |
| SGD | Penalty, rate, shuffle settings and whether to update the intercept. | The learning clock. Turning off intercept updates freezes the bias used by the solver; a running average can still move. |

#### Which SGD average?

Try two rows with `x = 1`, targets 4 and 3, no intercept, unit step size
and L1 penalty 1. The first step goes to 4 and shrinks to 3. The second
prediction is already 3, so its gradient is zero, but shrinkage still
takes the slope to 2.

* **Arithmetic mean:** Rust's `SgdPenalty::L1` gives (3 + 2)/2 = **2.5**.
* **Lazy sum:** scikit-learn 1.10 corrects the pending sum for the gradient
  but doesn't undo shrinkage on earlier pending terms. The last −1 also
  affects the first term, giving (2 + 2)/2 = **2**. The Python bindings
  and `SgdPenalty::ReferenceElasticNet(1.)` use this rule.

The [Lean identity](../../proofs/Coordinate.lean) `lazy_truncation_gap`
computes the difference in sums as pending scale × signed shrinkage.
A separate binary classifier rule matters even with no penalty. With an
all-zero row, squared loss, positive label and rate 0.5, two singleton
updates move the native intercept to 0.5 and 0.75. The mean is **0.625**.
Once an average is visible, the reference starts the next call with the
previous call's *starting* intercept, yielding **0.5** instead. For that
behavior in Rust, use `fit_with_reference_intercept` from the first call.

Moving the one-based averaging start changes the divisor at the current
sample clock. It cannot recover earlier individual steps. If averaging
was initialized, pausing it updates the visible slopes. Resuming uses
the saved standard and average intercepts, which did not move during the
pause. A model initialized without averaging needs a new fit to enable it.
PA-I skips zero-norm rows, so its averaging clock cannot be switched
or restarted this way. The [checkpoint tests](../../tests/checkpoints.rs)
exercise both sides of the start and rejected updates.

Run `cargo xtask reference continuation_reference` for the
[held-out comparisons](../../benchmarks/tests/continuation_reference.rs).

## 8. Reuse the probability output

Suppose class 1 means the next observation will change. Keep the
**number** you predicted until the label arrives. The buffer itself is
free to hold the next answer.

```rust
assert_eq!(model.classes(), &[0, 1]);
let mut probabilities = [0.; 2];
model.predict_proba_one_into(&row, &mut probabilities)?;
let chance_of_change = probabilities[1];
```

Allocate one slot per sorted class. A bad row, output length or loss
returns an error before writing. With `predict_proba_one` (A) the
caller gets a new vector. With `predict_proba_one_into` (B) the caller
supplies the output. Use the same averaged logistic classifier trained
on 512 rows in each pair. All **65,536** probability vectors matched
before timing. [All prediction pairs](timing-buffer.txt).

| Seed · features · classes | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| 42 · 3 · 2 | 42.13 | 22.99 | 1.851 [1.758, 1.875] | 1.036 [1.001, 1.127] |
| 42 · 3 · 7 | 105.70 | 77.66 | 1.357 [1.297, 1.519] | 0.999 [0.991, 1.039] |
| 42 · 32 · 2 | 53.03 | 30.20 | 1.756 [1.711, 1.921] | 0.948 [0.922, 1.020] |
| 42 · 32 · 7 | 171.48 | 124.79 | 1.336 [1.258, 1.376] | 0.993 [0.929, 1.018] |
| 73 · 3 · 2 | 40.61 | 24.58 | 1.695 [1.507, 1.761] | 0.995 [0.959, 1.072] |
| 73 · 3 · 7 | 111.26 | 77.61 | 1.441 [1.361, 1.513] | 0.964 [0.917, 0.996] |
| 73 · 32 · 2 | 53.27 | 31.59 | 1.624 [1.414, 1.741] | 0.993 [0.896, 1.055] |
| 73 · 32 · 7 | 160.39 | 126.69 | 1.258 [1.176, 1.354] | 1.008 [0.938, 1.078] |

What does that save in [the actual learning loop](../../cli/src/forecast/changes/profile.rs)?
Resolve a pending question, score decisions and probabilities, update
the model, build features and issue another prediction. Repeat the first
54 minutes of [accepted observations](../../benchmarks/fixtures/streams.jsonl)
1,024 times per trial, each pass with a new learner. Input parsing,
trace writing, checkpointing and waiting for observations are outside
the timer. [All transport pairs](timing-transport.txt).

| Feed · accepted / scored | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| Traffic · 36 / 23 | 152.54 | 137.65 | 1.095 [1.060, 1.150] | 0.996 [0.971, 1.022] |
| Bikes · 54 / 41 | 142.11 | 129.96 | 1.091 [1.049, 1.120] | 1.006 [0.970, 1.031] |

B took less time in all eight pairs in every row of both tables.
In an earlier run without the raw pair printout, the two loop ratios
were 1.085 and 1.107. Both runs show a much smaller gain than timing
prediction alone. Every issued probability, score report and byte of
the final checkpoints matched (2,965 bytes for traffic, 2,979 for bikes).

## 9. Keep the last 19 errors

At each answer, insert the absolute error. At the next issue, ask for
the 18th smallest of the last 19. A repeated error still counts twice.
This [forecast exercise](README.md#try-it-on-a-csv) saves the result
with the question, even if the queue changes before its answer.

```rust
use sklearn_rust::metrics::native::RollingErrorRank;

let mut recent = RollingErrorRank::new(19, 18)?;
for e in 1..=18 {
    recent.partial_fit_one(f64::from(e))?;
}
assert_eq!(recent.value(), None);
recent.partial_fit_one(19.)?;
assert_eq!(recent.value(), Some(18.));
recent.partial_fit_one(20.)?; // evicts 1
assert_eq!(recent.value(), Some(19.));
```

The queue stores receipt order. For windows up to 8,192 errors, a second vector stores the same errors
in sorted order. When full, find the positions of the outgoing and
incoming values and shift just the part between them. This costs O(W)
time in the worst case, O(1) per query and O(W) space. Windows range
from 1 to 65,536; the rank is explicit and one-based. With `serde`,
only the chronological values, parameters and count are saved. Lean’s
[`rolling_retention` and `rolling_at_issue`](../../proofs/Streaming.lean)
show why a retained suffix plus new answers suffices to recover exactly
the same ordered history as a full replay.

Both paths start full. A overwrites one ring entry, copies to preallocated
scratch space and selects rank `ceil(0.9 W)`. B updates the index and
reads its selected value. Each continuous stream (seed 89) has a second
version with only eight possible errors. All **212,992** results matched
before timing. B took less time in all eight pairs of each configuration.
[All update-and-query pairs](timing-rank.txt).

| Window · errors · timed answers | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| 19 · continuous · 65,536 | 131.67 | 52.94 | 2.491 [2.419, 2.524] | 0.984 [0.960, 1.068] |
| 19 · tied · 65,536 | 105.51 | 45.93 | 2.389 [2.181, 2.436] | 0.997 [0.969, 1.017] |
| 255 · continuous · 32,768 | 559.53 | 72.03 | 7.718 [7.414, 7.990] | 0.957 [0.930, 1.024] |
| 255 · tied · 32,768 | 504.52 | 71.19 | 7.048 [6.638, 7.725] | 1.002 [0.960, 1.087] |
| 4,095 · continuous · 8,192 | 6,145.94 | 261.84 | 23.294 [21.625, 25.126] | 1.064 [0.931, 1.105] |
| 4,095 · tied · 8,192 | 6,288.10 | 249.41 | 25.479 [22.626, 27.708] | 1.028 [0.971, 1.158] |

The comparison assumes one query **per update**. If a report needs
only one rank at the end of a long stream, a ring and a single selection
avoid the work of maintaining any index.

### What happens at 65,536 errors?

An error replacing the smallest value with the largest can move almost
the whole sorted array. For larger windows the [new index](../../src/metrics/rolling_error_rank/heaps.rs)
keeps two heaps. Think of rank 3 among five errors: put **1, 2, 2** on
the left and **2, 5** on the right. The largest on the left gives the
answer, even though 2 appears on both sides. If 1 expires and 9 arrives,
exchange it with the smallest on the right. Now the two groups contain
**2, 2, 2** and **5, 9**. The third error is still 2.

Each reading has a ring slot. An inverse map locates its heap position
on expiry, so we repair at most one path per heap. No expired entries
accumulate. Updates take O(log W) worst case and a rank query takes
O(1). The [Lean statement](../../proofs/Streaming.lean) `partition_rank`
assumes the two groups partition the live window, with the first group
of size k. It proves that its maximum is at rank k even with ties.

At `W = 65,536`, zero-based slot numbers and heap positions still fit in
16 bits. With an eight-byte error per slot the three buffers reserve
**768 KiB**, down from **1 MiB** with the sorted copy. Restoring the
heaps from chronological values costs O(W log W). We timed updates
and queries only.

| W · errors | Sorted ns | Current ns | Paired throughput [Q1, Q3] | Control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| 19 · continuous | 30.08 | 29.92 | 1.005× [0.967, 1.035] | 0.996× [0.970, 1.020] | 4/8 |
| 19 · tied | 28.96 | 28.76 | 1.012× [0.986, 1.027] | 1.010× [0.982, 1.023] | 5/8 |
| 4,095 · continuous | 141.52 | 142.23 | 1.005× [0.992, 1.009] | 1.009× [1.002, 1.023] | 5/8 |
| 4,095 · tied | 140.10 | 139.74 | 1.002× [0.989, 1.020] | 1.004× [0.988, 1.017] | 4/8 |
| 16,384 · continuous | 476.75 | 33.33 | 15.199× [14.009, 15.629] | 1.013× [0.997, 1.030] | 8/8 |
| 16,384 · tied | 469.62 | 24.96 | 18.759× [18.582, 18.925] | 1.012× [0.998, 1.026] | 8/8 |
| 65,536 · continuous | 2,574.00 | 37.01 | 69.996× [67.821, 71.418] | 1.040× [1.017, 1.372] | 8/8 |
| 65,536 · tied | 2,468.22 | 28.85 | 85.479× [83.811, 88.150] | 0.991× [0.951, 1.015] | 8/8 |

We kept the change under the [prespecified rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/118).
The four smaller cases still use sorted arrays and were close to the
controls. The 65,536 continuous control varied widely, but all eight
control medians stayed within 5% of one. The large gains apply to this
update-and-query loop. The 19-error weather bands still use sorted arrays.

To compare builds, compile the [same client](../../examples/online_rank/compare.rs)
at [A](https://github.com/dmoliveira/scikit-learn-in-rust/tree/cbc5252)
and [B](https://github.com/dmoliveira/scikit-learn-in-rust/tree/31b57db)
in separate checkouts:

```sh
cargo build --locked --release --features serde --example online_rank
# In B, with A checked out beside it:
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --features serde --example online_rank -- --baseline ../A/target/release/examples/online_rank
```

Each process restores a full window, warms a clone for 2,048 replacements,
then measures 65,536 replacements at the two smaller widths, 32,768 at
16,384 and 8,192 at 65,536. Select `ceil(0.9 W)` each time, with seed 116
and either uniform draws or `floor(8 × draw)`. All **344,064** selected
values matched bit for bit in the separate correctness runs. All 256
timed processes reproduced their expected checkpoint bytes.
[Every pair and control](timing-indexed.txt).

## 10. Rank questions even if no probability exceeds 50%

Suppose four forecasts are 40%, 30%, 30%, 10% and their answers are
**change, repeat, change, repeat**. At 40%, the first question is right.
At 30%, two of the three selected questions are right. The two 30%
forecasts enter **together**, regardless of file order. Each threshold
finds half of all changes, so average precision (AP) is
`½ × 1 + ½ × ⅔ = 5/6`. The last threshold adds no positives. A constant
score admits everyone at once and gives the prevalence, here 1/2.

`metrics::native::average_precision_score` accepts finite scores, including
negative margins, and binary labels. It returns zero when all labels are
negative. [Lean](../../proofs/Streaming.lean) checks the grouped precision
bound and the constant-score identity for a nonzero number of positives.

The [example](../../examples/online_ap.rs) scores 4,096 rows with 208
positives, seed 91. A discovers the distinct thresholds and counts every
row afresh at each. B sorts once, then scans tied groups. Both include
threshold discovery and use O(n) temporary storage. A spends O(nk) on
recounting for k thresholds after sorting; B takes O(n log n) in total.
These are two Rust algorithms on prepared inputs. The large ratio for
continuous scores illustrates the cost of repeated counting.

| Scores · AP | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| Continuous · 0.434880 | 11,364.51 | 22.36 | 506.204 [405.757, 578.684] | 0.997 [0.859, 1.061] |
| Rounded down to eight levels · 0.408032 | 31.74 | 7.94 | 3.500 [2.883, 4.005] | 0.994 [0.812, 1.024] |

B was faster in 8/8 pairs in both cases. [All AP pairs](timing-ap.txt).
Rounding the scores made computation cheaper here and also **changed
the ranking**. It is a different prediction, even for the same rows.

## 11. How expensive is a confident mistake?

A 90% chance of change followed by a repeat costs `0.9² = 0.81` in
Brier loss or `−ln(0.1) ≈ 2.303` nats in log loss. Raise confidence to
99% and those become `0.9801` and `4.605`. At 100%, Brier reaches one.
To keep the logarithm finite, `metrics::native::binary_log_loss` clips
the probability of the **observed** class to `[ε, 1 − ε]`, where `ε` is
`f64::EPSILON`. This caps each log loss at about 36.044 nats.

For a long stream, `BinaryLogLoss` keeps a count and a compensated sum.
`partial_fit_one`, `partial_fit` and `merge` need constant state. To
combine shards, add their sums and counts before dividing. A one-row
shard with loss 4 and a nine-row shard with mean loss 0.2 give a mean
of `(4 + 9 × 0.2)/10 = 0.58`, not `2.1`. The [Lean identity](../../proofs/Streaming.lean)
`shard_mean_gap` checks this weighting in exact arithmetic. The numerical
tests exercise floating-point accumulation and restart.

The [example](../../examples/online_log_loss.rs) scored 131,072 forecasts
with 3,399 positives, seed 92. A calls the scalar method. B uses prebuilt
256-row batches. Both returned **0.062951950 nats** with identical counts
and scores in every trial.

| Input | A | B | Throughput ratio [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| Single row vs 256 | 14.04 | 7.31 | 1.818 [1.764, 1.926] | 0.995 [0.933, 1.006] |

B was faster in 8/8 pairs. [All log-loss pairs](timing-log_loss.txt).
This excludes assembling batches or waiting for labels. Scoring a saved
batch preserves its probabilities, while delaying **training** can change
the next forecasts. Try [both metrics on transport data](README.md#how-much-history-should-we-keep).

## 12. When does counting preserve the exact ranking?

The [recent-history forecast](README.md#how-much-history-should-we-keep)
predicts `(k + 1) / 34` after 32 answers. There are 33 possible values of
`k`. For two such forecasts, the one with more changes always ranks
higher. Equal counts give equal probabilities. Using the count as the
score preserves both the order and every tie. This shortcut fails during
warm-up: two changes out of four and two out of 32 have the same count
but different probabilities.

```rust
use sklearn_rust::metrics::native::DiscreteBinaryRanking;

let mut scores = DiscreteBinaryRanking::new(33)?;
// A repeat, then two changes. The first two questions were tied.
for (changed, earlier_changes) in [(0, 8), (1, 8), (1, 23)] {
    scores.partial_fit_one(changed, earlier_changes)?;
}
assert_eq!(scores.roc_auc_score()?, 0.75);
let ap = scores.average_precision_score()?;
assert!((ap - 5.0 / 6.0).abs() < 1e-12);
```

One positive outranks the negative; one ties. That gives ROC AUC
`(1 + ½) / 2`. For average precision, the first change appears at
precision 1 and the second at precision 2/3. Tied rows enter together.
If the questions arrive on different machines, merge counts at every
level **before** calculating either metric.

`DiscreteBinaryRanking` stores two counters per level: 528 bytes of
counters for 33 levels on this 64-bit machine, plus a row count and
vector metadata. Each update changes one counter and the total. Each
metric visits the levels once. The [example](../../examples/online_levels.rs)
compares two native sort-based calls with building a fresh count table
and scoring both metrics. Both representations are ready before timing.
It uses seed 95 and 65,536 synthetic answers. In each case about 5% of
scores follow the label exactly; the rest are uniformly sampled levels.

| Levels | Two sorts A | Count + scan B | Paired throughput [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| 33 | 11.16 | 0.80 | 14.054× [13.901, 15.254] | 1.003× [0.994, 1.042] |
| 256 | 14.43 | 0.81 | 17.651× [16.939, 18.540] | 1.014× [0.961, 1.133] |

Counting was faster in all eight pairs in each case. Both implementations
returned the same AP and AUC on each input: 0.059925 and 0.543251 at 33
levels, 0.077761 and 0.542595 at 256. The two inputs use different
random scores. These timings say nothing about which predictor is better.
[All ranking pairs](timing-levels.txt).

### How many false alarms come with one more hit?

Continue the three-question example above:

```rust
for t in scores.confusion_matrix_at_thresholds() {
    println!("At least {}: {} hits, {} false alarms, {} missed changes",
             t.level, t.true_positives, t.false_positives, t.false_negatives);
}
```

At level 23 we get one hit, no false alarms and one missed change. At
level 8 both tied scores enter. We gain the second hit **and** a false
alarm. The iterator visits observed thresholds in descending order. It
keeps only a few running counts beyond the existing table, taking
`O(levels)` time and no additional allocation. For the [live-data
exercise](README.md#when-would-you-call-a-change), remember that the
slider uses a strict cutoff while the iterator includes the current level.

The [benchmark](../../examples/online_thresholds.rs) starts with the
same 65,536 integer scores and labels as the ranking test above. A copies
the pairs, sorts once and scans groups of equal scores. B allocates a
fresh ranking, records each answer and scans its levels. Both paths
materialize the same output vector. Each timing covers 16 complete
tables. We check every level and all four counts after stopping the timer.

| Observed levels | Sort + scan A (ns/row) | Count + scan B (ns/row) | Paired throughput [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| 33 | 5.36 | 0.65 | 8.278× [7.797, 8.681] | 1.007× [0.968, 1.032] |
| 256 | 7.42 | 0.55 | 13.374× [12.200, 13.651] | 1.002× [0.993, 1.037] |

Counting was faster in 16/16 [comparison pairs](timing-thresholds.txt).
Each input contained 3,179 positives. The count table is small because
the scores were already integers with few possible values. Rounding
arbitrary probabilities to fit this table could create ties and change
which decisions are possible.

The [reference](../../benchmarks/tests/online_levels_reference.rs)
compares every threshold with scikit-learn on 20 prefixes after merging
and reloading counts. The [transport check](../../benchmarks/tests/stream_reference/changes/compare.rs)
uses the unrounded probabilities. The [Rust tests](../../tests/online_levels.rs)
also count the four outcomes directly in all 1,296 four-row streams over
three levels and two classes.

## 13. Can a perfect prediction overflow a score?

Imagine two flat stretches at `−10²⁰⁰` and `+10²⁰⁰`, separated by a
long gap. Predict the previous value within each stretch. Discard the
question spanning the gap. Every scored forecast is correct: the MAE
and RMSE are zero. But even with just one scored observation on each
side, the sum of squared distances from the mean is `2 × 10⁴⁰⁰`.
That won't fit in a 64-bit float. The scatter matters for R².

`RegressionStats` now checks the summary before committing a change.
If even the last output fails, all earlier outputs and the row count
stay where they were. The CSV command reports the bad row and leaves
the previous checkpoint usable. Try
`cargo test --locked -p sklearn-cli --test workflow a_gap_can_hide_overflow`.

The [timing example](../../examples/online_summary.rs) takes the 35
consecutive pairs from [Fintraffic](../../cli/examples/traffic.csv)
and repeats them 16,384 times, without scoring across the wrap. Each
process warms up for 512 passes, then times **573,440** individual
updates to a fresh state. The clock excludes CSV parsing, process
startup and the final comparison of seven metrics. All seven must agree
exactly across the binaries. For example, the mean absolute difference
was 22.285714 vehicles/hour.

The command at the top runs the same build on both sides. To repeat
the comparison, build the example at [9cffe96](https://github.com/dmoliveira/scikit-learn-in-rust/commit/9cffe96)
in a separate checkout and supply its path after `-- --baseline`.
The checked build used [4f4e2e5](https://github.com/dmoliveira/scikit-learn-in-rust/commit/4f4e2e5).
Keep the example CSV available in each checkout.

| Recording | Original A | Checked B | Paired throughput [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| [First](timing-summary.txt) | 23.04 | 37.96 | 0.595× [0.425, 0.833] | 0.757× [0.514, 1.054] |
| [Repeat](timing-repeat.txt) | 7.03 | 7.09 | 0.984× [0.967, 1.001] | 0.999× [0.975, 1.025] |

The checked build was faster in 1/8 and 2/8 pairs respectively. On the
first run, even the **same** checked build varied widely against itself.
We [announced one repeat](https://github.com/dmoliveira/scikit-learn-in-rust/issues/96#issuecomment-7721852507)
with the same two binaries after the competing builds ended. Its control
was closer to one, and the observed checking cost was small relative to
the variation. Both recordings are here: neither supports a precise
estimate for a different machine.

Finite stored totals do not put every possible score in range. A
zero-mass shard can be merged but cannot be scored on its own. R²
needs at least two rows, and a tiny denominator can still make a ratio
overflow. Choose units before fitting. Rescaling a stream partway through
would mix quantities in different units.

### Is there a cheaper way to check each answer?

We kept the checks and tried a [direct update](https://github.com/dmoliveira/scikit-learn-in-rust/commit/4085d10)
for an existing one-output summary. Stage a copy on the stack, compute
the same weighted moments, evaluate the independent field checks together
and commit only on success. New states and differently shaped batches
still take the general path. Here **both** builds reject overflow.

| Recording | Checked A | Direct B | Paired throughput [Q1, Q3] | B/B control [Q1, Q3] |
|---|---:|---:|---:|---:|
| [First](timing-direct.txt) | 6.88 | 6.42 | 1.078× [1.063, 1.097] | 1.016× [0.993, 1.033] |
| [Repeat](timing-direct-repeat.txt) | 6.86 | 6.49 | 1.052× [1.047, 1.077] | 0.999× [0.976, 1.009] |

The direct path was faster in all 16 pairs. Both runs met the
[rule set before timing](https://github.com/dmoliveira/scikit-learn-in-rust/issues/99#issuecomment-7722094967).
The absolute difference here is less than half a nanosecond per row.
It took many repetitions to see it; the experiment excludes model
updates, CSV parsing and I/O. Both binaries gave identical final
metrics. The test also compares serialized bytes with single-row batch
updates, including weighted history and recovery after rejected inputs.

## 14. Learn a class distribution one answer at a time

When the latest reading is 60, how typical is that value before a change?
How typical before a repeat? Gaussian naive Bayes estimates a mean and a
variance per input **within each class**. It also tracks the overall
variance of each input to keep a constant feature from dividing by zero.

```rust
use sklearn_rust::naive_bayes::GaussianNB;

let mut fit = GaussianNB::fit_one(&[0.010, 0.2, 1.], 1)?;
fit.partial_fit_one(&[0.012, 0., 0.], 0)?;
assert_eq!(fit.classes(), [0, 1]);
let mut p = [0.; 2];
let row = [0.010, 0.1, 1.];
fit.predict_proba_one_into(&row, &mut p)?;
let chance_of_change = p[1]; // save before seeing the next measurement
fit.partial_fit_one(&row, 0)?; // the next measurement repeated
# Ok::<(), &'static str>(())
```

The output needs one slot per **observed** class, always in ascending
label order. When a new label arrives, check the column order and resize
once. Updating a known label and filling the supplied output use borrowed
rows without allocating. Both a row and a batch must pass the class and
overall moment checks before an update takes effect. See
[`gaussian_append`](../../proofs/Streaming.lean) for the exact identity.

The [first measurement](https://github.com/dmoliveira/scikit-learn-in-rust/tree/0ad2b6f)
compares predicting then learning from an already prepared one-row matrix
with borrowing the row and reusing the output. The traffic example uses
level, rate of change and time gap. After 10 warm-up examples, it repeats
24 prepared questions 2,560 times. It never infers a change between
passes. The wider run uses 32 warm-up rows per class, then 8,192 updates.

| [Raw pairs](timing-gaussian.txt) | Matrix A | Borrowed B | Paired throughput [Q1, Q3] | B/B control | Faster |
|---|---:|---:|---:|---:|---:|
| Traffic · 3 inputs, 2 labels | 483.65 | 88.58 | 5.483× [5.433, 5.559] | 0.999× | 8/8 |
| Seed 73 · 32 inputs, 7 labels | 1,369.13 | 1,348.20 | 1.011× [1.007, 1.026] | 1.000× | 8/8 |

For the wider case the paired median barely exceeds the control’s upper
quartile (1.011× rounded). The first borrowed implementation calculated
every likelihood twice to keep the caller’s output intact if a late
class overflowed. As the number of inputs and classes grows, that work
can cost as much as the allocations it saves.

### Can we check all scores in one pass?

For up to eight classes we can keep the unnormalized scores in 64 bytes
on the stack. Only after every score passes the finite check do we touch
the caller's slice. Larger class sets still use the two passes. A test
arranges for **only the last score** to overflow, then retries on a
strided input with ties. It exercises both sides of the cutoff.

Build the same [comparison example](../../examples/online_gaussian/compare.rs)
in two checkouts, [before](https://github.com/dmoliveira/scikit-learn-in-rust/tree/c625472)
and [after](https://github.com/dmoliveira/scikit-learn-in-rust/tree/0c8b24b).
Use the first command in the earlier checkout, the second in the later
one, replacing the last argument with the first executable's path:

```sh
cargo build --locked --release --features serde --example online_gaussian
SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --features serde --example online_gaussian -- --baseline ../before/target/release/examples/online_gaussian
```

| [Raw pairs](timing-likelihood.txt) | Before | After | Paired throughput [Q1, Q3] | B/B control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| Traffic · 2 labels | 85.03 | 63.85 | 1.334× [1.304, 1.352] | 1.004× [1.001, 1.013] | 8/8 |
| Seed 73 · 7 labels | 1,341.82 | 754.27 | 1.777× [1.772, 1.783] | 0.998× [0.991, 1.004] | 8/8 |
| Seed 73 · 9 labels | 1,680.15 | 1,680.62 | 1.003× [0.996, 1.008] | 0.997× [0.995, 1.004] | 4/8 |

Each trial used a new process, excluding launch, setup, 2,048 warm-up
iterations and serialization. Both paths borrow rows. They agreed on
every probability bit and on the final checkpoint bytes (616, 10,635
and 13,288 respectively). The seven-class result passed the
[rule set before timing](https://github.com/dmoliveira/scikit-learn-in-rust/issues/103):
median above 1.10×, Q1 above 1×, faster in at least seven pairs, and
neither other median below 0.97×. We kept it. The nine-class difference
was within control variation. These timings concern computation on
prepared rows, not the quality of the forecasts.

### When can a sensor erase a prediction?

Train on four identical readings and labels 0, 1, 1, 1. The two classes
have the same mean and smoothed variance. A new reading is equally
likely under either class, so the probability of class 1 should still
be **3/4**. Try it with a reading that differs from every training row:

```sh
cargo run --locked --example gaussian_offset
```

With the variance floor near `2.23 × 10⁻³⁰⁸`, a reading of 0.1 after
training on zeros contributes a log penalty of about `−2.25 × 10³⁰⁵`
to both classes. At that magnitude, adding `ln(3)` makes no difference
in `f64`. Even subtracting the largest score before exponentiation
cannot recover information that is already gone.

| Probe · probability of class 1 | [Earlier](https://github.com/dmoliveira/scikit-learn-in-rust/tree/9bcc8b9) | [Corrected](https://github.com/dmoliveira/scikit-learn-in-rust/tree/117934d) |
|---|---:|---:|
| Identical training inputs · query 0.1 | 0.500000000 | 0.750000000 |
| Varying sensor at 0.25 · constant sensor at 0 | 0.624447919 | 0.624447919 |
| Same signal · second sensor at 10,000 | 0.999664650 | 0.624447919 |
| Same signal · second sensor at 100,000,000 | 0.500000000 | 0.624447919 |

Cancel the common factor **before** summing log likelihoods. The
[identity](../../proofs/Streaming.lean) `common_sensor_likelihood` checks
that `ca/(ca+cb) = a/(a+b)` for a positive common factor and positive
total. A sensor that is constant only within a class can still distinguish
classes. We check the class means and scatters too, since squaring tiny
differences can round to zero. The input and full distance must still be
finite. A later change in a training column makes it informative again.

How much did this cost? We compared the same staged scorer from the
preceding table against the fix, using the same workloads and new trials.
Each of the **77,824 probability vectors** and three final checkpoints
agreed byte for byte on these varying inputs.

| [Raw pairs](timing-constant.txt) | Earlier ns | Corrected ns | Throughput [Q1, Q3] | B/B control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| Traffic · 2 labels | 106.03 | 110.31 | 0.942× [0.886, 0.967] | 1.013× [0.994, 1.051] | 1/8 |
| Seed 73 · 7 labels | 1,288.69 | 1,409.10 | 0.911× [0.886, 0.944] | 1.012× [1.001, 1.035] | 0/8 |
| Seed 73 · 9 labels | 2,486.74 | 2,648.51 | 0.933× [0.926, 0.964] | 0.990× [0.957, 1.018] | 0/8 |

The fix cost throughput in 23 of 24 pairs. The same binary took different
times here and in the preceding experiment. Compare the builds within each
pair. These workloads measure the cost of checking for constant inputs;
the offset example separately checks that cancellation works.

### How often should we check for a constant column?

Once per **row** is enough. The global scatter is already available to
set the smoothing scale. If every feature varies, use the ordinary
likelihood loop for each class. Otherwise check for a common term before
adding penalties. Both paths validate the scores before writing output.

We [set a rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/107)
before timing [one candidate](https://github.com/dmoliveira/scikit-learn-in-rust/commit/27c8258)
against the corrected version above. Require at least 1.05× median
throughput with the first quartile above 1× on seven labels, and at
least 0.97× median on each other input. The runner also compared every
probability and the complete saved models byte for byte.

| [Raw pairs](timing-varying.txt) | Corrected ns | Per row ns | Throughput [Q1, Q3] | B/B control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| Traffic · 2 labels | 153.26 | 151.62 | 1.027× [0.996, 1.073] | 1.104× [1.033, 1.133] | 6/8 |
| Seed 73 · 7 labels | 1,680.22 | 1,633.72 | 1.060× [1.011, 1.074] | 1.013× [0.951, 1.092] | 7/8 |
| Seed 73 · 9 labels | 2,749.34 | 2,642.44 | 1.079× [1.064, 1.087] | 1.049× [0.995, 1.068] | 8/8 |

We kept this change. All 77,824 probability vectors and the three final
states matched. The same-build control on traffic moved more than the
comparison, and the seven-label control spanned the measured ratio.
These numbers support a decision on this machine, not a precise speedup.
They say little about time spent on genuinely constant columns.

## 15. Can squaring a small error hide it completely?

Imagine two forecasts that both miss by `1e−170`. Squaring in `f64`
gives zero. The mean square is too small to store, but the root mean
square is **1e−170**. At the other end, two errors of `1e154` each have
squares near `1e308`. Adding those squares first gives infinity even
though their mean fits. The order of operations matters.

The [batch scores](../../src/metrics/batch_errors.rs) use the original
summation order on ordinary inputs. A nonfinite input necessarily makes
the reduction nonfinite, so there is no need for a separate validity
scan on a successful ordinary pass. An exceptional result triggers a
second pass that checks each input, changes units by a power of two and
compensates for rounding. To avoid overflowing a difference, scale the
two readings down **before** subtracting. For tiny errors, subtract
first so identical large readings cancel. Take the square root in the
new units before restoring the scale. The method uses constant space.

At the upper limit `M = f64::MAX`, absolute errors `M − d` and `M + d`
average to `M`. Their mean square is `M² + d²`, so the RMSE exceeds the
limit even for the smallest positive `d`. A [fixed array of integer
digits](../../src/metrics/batch_errors/ceiling.rs) checks the exact
side of that boundary when a result rounds to the ceiling. An overflow
of the requested score is an error. The ordinary sums still round and
can lose small contributions in mixed-scale data. See `error_units`,
`rms_units` and `rms_at_ceiling` in [Lean](../../proofs/Streaming.lean).

### What does the extra protection cost on traffic data?

The [example](../../examples/online_errors.rs) repeats the 35 adjacent
pairs of [Fintraffic readings](../../cli/examples/traffic.csv) to make
262,144 forecasts, always using the preceding reading. It skips the
transition from the end of the file to the start. Both methods validate
the inputs. Each timed side runs 32 complete scores on the prepared
vectors. These are warm batch costs per pair of readings.

| [Raw pairs](timing-errors.txt) | Original ns | Checked ns | Throughput [Q1, Q3] | B/B control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| MAE | 1.35 | 0.63 | 2.142× [2.122, 2.158] | 1.000× [0.998, 1.006] | 8/8 |
| MSE | 1.34 | 0.64 | 2.114× [2.096, 2.131] | 0.998× [0.994, 1.003] | 8/8 |
| RMSE | 1.35 | 0.64 | 2.107× [2.102, 2.129] | 1.004× [1.001, 1.006] | 8/8 |

All three scores matched exactly: MAE 22.285767, MSE 785.834473 and
RMSE 28.032739, rounded here. Avoiding a separate scan helped on this
machine. These measurements exclude file reading and do not time the
exceptional path or the streaming summary in section 13.

## Independent checks

```sh
cargo test --locked --features serde --test online_classifier --test online_scaler --test online_scores
cargo xtask reference online_classifier_reference
cargo xtask reference online_scaler_reference
cargo xtask reference online_scores_reference
cargo test --locked --features serde --test online_class_updates --test online_rebase --test online_probability
cargo xtask reference online_class_updates_reference
cargo xtask reference online_rebase_reference
cargo xtask reference online_probability_reference
cargo test --locked --features serde --test online_classifier_restart --test online_calibration_restart
cargo xtask reference online_classifier_restart_reference
cargo test --locked --features serde --test online_rank
cargo xtask reference online_rank_reference
cargo test --locked --features serde --test online_ap --test online_log_loss
cargo xtask reference online_ap_reference
cargo xtask reference online_log_loss_reference
cargo test --locked --features serde --test online_levels --test regression_metrics --test checkpoints
cargo xtask reference online_levels_reference
cargo xtask reference online_summary_reference
cargo test --locked --features serde --test online_gaussian
cargo xtask reference online_gaussian_reference
cargo test --locked --test batch_errors
cargo xtask reference batch_errors_reference
```

The [recorded checks](../reliability/runs/online-2026-12-15.txt) use
scikit-learn 1.10.0 through PyO3. They compare 28 binary and multiclass
queries against fresh ordered training prefixes, nine transforms and
updates after two initial rows, and six cumulative score checkpoints over
two imbalanced 697-row streams. The latter reload Rust state before
checking per-class precision, recall, F1, support, aggregate F1 and
accuracy. These check numerical agreement on specific cases, separately
from the timings.

The remaining checks compare ordered classifier updates at 42 boundaries
across six streams with a weighted batch in the middle. Four held-out
probes at each of eight scaler updates agree with a frozen scikit-learn
regression, using both implementations’ transformed coordinates. For the
probability restart check, compare three 503-row streams after 2, 6, 57,
60 and 503 answers. Use 10, 7 and 49 bins, including empty bins, exact
boundaries and the representable values directly on either side. All 15
restored scores, populated bins and class counts agreed with scikit-learn
and NumPy. The classifier restart check compares 16 ordered updates in
two- and three-class streams against an uninterrupted weighted classifier.
Predicted labels and class order agreed exactly; absolute differences in
the margins and probabilities were below `1e-12`.

The row classifier check also compares the reused output with the
owned vector and scikit-learn, for both log loss and modified Huber.
The rank check independently builds and sorts **43,480** complete
sliding windows with NumPy 2.3.5, including endpoint ranks, ties and
restarts. For windows of 8,193, 16,384 and 65,536 errors, we also
checked three ranks at eight boundaries on two input streams, including
a restart after wraparound. All 144 additional ranks agreed exactly.

Average precision agreed with scikit-learn to absolute error below
`1e-12` on 11 rankings, including both signs of zero, reversed scores,
ties, extreme margins and one-class inputs. Direct enumeration also
checked 4,096 four-row cases. Log loss agreed within `1e-12` relative
error at 14 prefixes of two 4,104-row streams, including single classes,
exact zero and one, scalar updates, batches and merged, reloaded shards.

The regression check reloaded the summary after 3, 5, 11, 23 and 35
traffic transitions. It compared seven metrics for one scalar output
and two weighted outputs against scikit-learn on the complete prefix.
All 105 values agreed to `1e-12 × max(1, |reference|)`. The second
weighted target subtracts 120, so some readings are exactly zero.

The ranking check compared 20 reloaded prefixes against scikit-learn:
7, 8, 73, 513 and 4,096 answers with 1, 3, 33 and 256 levels. The
merged counts matched the reloaded counts exactly. AP and defined AUC
agreed within `1e-12`; with one class Rust returns an AUC error where
scikit-learn warns and returns NaN. An exhaustive Rust check covered all
1,296 sequences of four binary labels paired with three possible levels.
See `level_count_merge`, `level_pair_partition` and `recent_level_order`
in the [Lean proofs](../../proofs/Streaming.lean).

For GaussianNB, four probes at six reloaded prefixes agreed with fresh
scikit-learn fits within `1e-12`, including insertion of a label between
two existing classes. Rust adds `1e-9` times the largest population
variance over **all** earlier rows, floored at the smallest positive
normal `f64`. Scikit-learn’s `partial_fit` computes the smoothing term
on the incoming batch, which has zero variance for a singleton. Fresh
prefix fits compare the same smoothing rule on these nonconstant data.
For the constant-sensor check, we fitted the reference on the informative
column alone. After each of three restarts, both Rust paths matched the
four probes at five offsets through `10¹²` within `1e-12`. With no varying
column, scikit-learn's smoothing would be zero, so we used the empirical
prior as the reference for that case.

For batch regression errors, seven traffic prefixes at four scales gave
84 comparisons to scikit-learn. All agreed within `5e−15` relative
error. The [extreme-input check](../../benchmarks/tests/batch_errors_reference.rs)
converts the original binary64 values exactly to decimals and evaluates
the formulas at 2,500 digits of precision. In 309 comparisons it checks
overflow before rounding, exact zero when expected, and agreement within
five representable steps for positive finite scores. This checks the
formulas even where a direct float64 reference loses the answer.
