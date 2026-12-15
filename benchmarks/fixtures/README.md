# Streaming development sample

## Compare two builds in seconds

```sh
cargo xtask streams bench --output target/before.json
# Make the optimization, then:
cargo xtask streams bench --compare target/before.json --require-equivalent --output target/after.json
```

The second command fails if the forecast scores or synthetic drift results
change. For a model experiment, allow scores to move:

```sh
cargo xtask streams bench --eta 0.1 --compare target/before.json
```

The output shows candidate minus baseline errors (negative is better),
labels until recovery, median throughput and median per-trial p50/p95/p99
in nanoseconds. A speed ratio above 1 means more rows per second. The JSON
keeps individual trials and the environment. Use a new output file for each
run, the same checkout settings, machine and repeat count (default seven).
Timing is descriptive; CI checks deterministic forecasts without speed gates.

To review the saved optimization experiment without timing anything:

```sh
cargo xtask streams compare docs/streams/before.json docs/streams/after.json --require-equivalent
```

### One iteration: avoid unused shuffle state

Ordered updates and singleton batches need no permutation. The earlier code
still initialized a 624-word random generator on each call. Compare
[c2095ea](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c2095ea)
to [bd8fe19](https://github.com/dmoliveira/scikit-learn-in-rust/commit/bd8fe19).
Both runs used `--repeats 11`, `RAYON_NUM_THREADS=1`, release builds on one
Apple M5 Pro and the default learning rate 0.05. The first trial was discarded
in each run. [Before](../../docs/streams/before.json) · [After](../../docs/streams/after.json).

| Workload | Median rows/s before → after | Update p99 before → after | Prediction p99 before → after |
|---|---:|---:|---:|
| Sensor loop | 768,819 → 1,392,114 | 1,567 → 335 ns | 42 → 125 ns |
| Seeded load | 724,713 → 1,402,462 | 1,503 → 251 ns | 42 → 125 ns |

Both sets of forecast scores and all 24 drift windows matched exactly.
The prediction p99 increased in these runs. These are separate processes on
a shared machine; a clock tick and OS scheduling matter at this scale.
The nine-hour paced experiment uses the earlier implementation.

**Try a parameter change.** At `--eta 0.1`, recovery took 256 labels instead
of 384. Traffic MAE fell 0.041 vehicles/h, but traffic RMSE rose 0.370 and
bike MAE rose 0.031. A faster recovery is not a universal improvement.
Try `cargo xtask streams drift --repeat-seeds` to compare recovery and
final errors [on 32 paired draws](../../docs/streams/README.md#does-a-larger-step-help-on-other-draws).

### Are we measuring the change or the machine?

Even with identical inputs an idle processor and a busy one can give very
different timings. First compare the same binary with itself. Then alternate
two release binaries: A then B, B then A, and repeat. The default `paired`
command is a same-build control. To check an edit, build a baseline in a
separate target directory **before editing**:

```sh
cargo build --locked --release -p sklearn-bench --bin sklearn-bench --target-dir target/a
# Edit the solver, then:
cargo xtask streams paired --baseline target/a/release/sklearn-bench --output target/paired.json
cargo xtask streams pairs target/paired.json
```

Each process discards one warm-up and keeps five trials by default. Compare
the median throughput of B divided by that of A **within each pair**. Report
the median ratio and the medians of the lower and upper halves. Tail changes
are medians of within-pair differences of per-process median p99s. Starting
processes, compilation and loading files are outside the timers. The runner
checks the binary hashes before and after, and requires all processes to
agree on workload, environment, error scores and drift results.

**Measured repeat.** We built `c2095ea` and `bd8fe19` in separate checkouts
on the same M5 Pro, using `cargo build --release --locked -p sklearn-bench
--bin sklearn-bench`. Set `--pairs 8 --repeats 7` and pass their executable
paths as `--baseline` and `--candidate`. For the control use the optimized
binary twice. Each entry is the median [lower, upper quartile] of eight
ratios. The last column counts pairs in which the second build was faster.

| A → B | Sensor loop | Seeded load | Wins (sensor / seeded) |
|---|---:|---:|---:|
| [Optimized → same](../../docs/streams/control.json) | 0.999 [0.993, 1.009] | 1.006 [1.000, 1.011] | 4 / 6 |
| [Original → optimized](../../docs/streams/paired.json) | 9.336 [8.754, 9.659] | 9.126 [8.865, 9.223] | 8 / 8 |

Median paired update p99 fell 3,064 ns on the sensor loop and 3,117 ns on
the seeded load. Median prediction p99 differences were zero. These runs
were later on the same shared host as the first two-process comparison.
Both experiments favor the update change; their effect sizes differ. A
near-one control measures noise during that run only. It cannot establish
a portable speedup or predict waiting time on a scheduled stream.

```sh
cargo xtask streams pairs docs/streams/control.json
cargo xtask streams pairs docs/streams/paired.json
```

### Second iteration: predict a single row

For a single dense observation, `fit.predict_one(row)` returns the scalar
directly. The [previous loop](https://github.com/dmoliveira/scikit-learn-in-rust/commit/06f2fd9)
allocated a one-element vector for each online and frozen prediction.
The [new loop](https://github.com/dmoliveira/scikit-learn-in-rust/commit/24067f9)
borrows the same row. Both check the inputs. In that iteration feature
generation and model updates still allocated.

Use the same build commands as above at `06f2fd9` and `24067f9`, this time
with `--pairs 8 --repeats 7` for both comparisons. Use the new executable
twice for the control. Both ran on the same shared M5 Pro with Rust 1.100.1.

| Median B/A [quartiles] | Sensor loop | Seeded load | Wins (sensor / seeded) |
|---|---:|---:|---:|
| [Scalar → same](../../docs/streams/scalar-control.json) | 0.997 [0.994, 1.008] | 0.999 [0.995, 1.002] | 3 / 3 |
| [Vector → scalar](../../docs/streams/scalar-paired.json) | 1.127 [1.118, 1.136] | 1.082 [1.071, 1.086] | 8 / 8 |

The [standalone baseline](../../docs/streams/scalar-before.json) and
[standalone candidate](../../docs/streams/scalar-after.json) gave 6,042,132
→ 7,488,702 readings/s and 6,140,067 → 7,142,564 seeded rows/s across seven
trials each. In both studies, median prediction and update p99 changes
were zero. Some individual predictions read **0 ns**: the clock did not
advance between reads. Use total work over elapsed time for this comparison.
All forecast scores and drift windows matched. Both long paced runs started
before this second change.

```sh
cargo xtask streams compare docs/streams/scalar-before.json docs/streams/scalar-after.json --require-equivalent
cargo xtask streams pairs docs/streams/scalar-control.json
cargo xtask streams pairs docs/streams/scalar-paired.json
```

### Sparse events: update now or wait for 64 labels?

```sh
cargo xtask streams sparse --output target/sparse.json
cargo xtask streams sparse --read docs/streams/sparse-before.json
cargo xtask streams sparse --compare target/sparse.json --output target/sparse-next.json
```

The [sparse benchmark](../../benchmarks/src/streams/sparse.rs) changes
the number of possible features without increasing the number stored in
each row. The [generator](../../benchmarks/src/online/sparse.rs) chooses
one column in each of 16 equal bands. Values are uniform on `[-1, 1)`.
The label is `0.25 + first value − 0.5 × second value` plus uniform noise
in `[-0.02, 0.02)`. Seed 42 keeps values and labels fixed across widths.
At each width both paths receive the very same compressed sparse rows
(CSR), in the same order.

Start with 64 examples, then time 2,048 more. Use squared loss, a fitted
intercept, rate 0.05, no regularization, shuffling or averaging. Alternate
one row per `partial_fit` call and 64 rows per call. Discard one pair and
keep eight, reversing the order for each pair. Each trial must end with
identical coefficients, intercept and sample count. `--read` replays the
64-row path and checks the saved SHA-256 of this state. The independent
`cargo xtask reference stream_reference` check compares Rust single events
with scikit-learn's CSR batches at **every** 64-row boundary.

Elapsed time includes calling and timing the updates. It excludes input
construction, warm-up, model cloning, prediction and checks. The p99 is
per **call**, so for the 32 batch calls the nearest rank is the maximum.
The medians below use the [first recording](../../docs/streams/sparse-before.json)
on a shared M5 Pro. Ratios are within-pair throughput, batch divided by
single, with the medians of the lower and upper halves in brackets.

| Columns | Single ns/row | Batch ns/row | Single / batch p99 ns | Batch throughput ratio |
|---:|---:|---:|---:|---:|
| 64 | 140.5 | 53.9 | 189 / 4,020 | 2.55 [2.52, 2.63] |
| 4,096 | 3,263.8 | 101.6 | 4,383 / 8,104 | 31.44 [30.63, 31.83] |
| 65,536 | 54,552.0 | 898.7 | 106,495 / 66,458 | 60.36 [58.42, 61.44] |

The original solver copied and scanned the full coefficient vector per
call, even for just 16 entries. Batching amortized this cost. But at one
label per second, the first label in a block waits 63 seconds for the
last. Predictions made during that wait can differ even when the states
agree after the block. These timings measure active work only.

### Third iteration: update only the stored entries

For fitted `SGDRegressor` models, compare [the baseline](https://github.com/dmoliveira/scikit-learn-in-rust/commit/363b956)
with [the sparse step](https://github.com/dmoliveira/scikit-learn-in-rust/commit/918db20).
Run the same `cargo xtask streams sparse` command at both revisions. The
first comparison ran old then new; the repeat ran new then old. Each file
contains its own eight single/batch pairs. The speedups below compare
**separate processes** using the ratio of median time per row, old/new.

```sh
cargo xtask streams sparse --read docs/streams/sparse-after.json --compare docs/streams/sparse-before.json
cargo xtask streams sparse --read docs/streams/sparse-repeat-after.json --compare docs/streams/sparse-repeat-before.json
```

| Columns | New single ns/row | New batch ns/row | New single / batch p99 ns | Single speedup, first / repeat | Batch speedup, first / repeat |
|---:|---:|---:|---:|---:|---:|
| 64 | 46.0 | 51.0 | 42 / 3,396 | 3.05× / 4.32× | 1.06× / 1.54× |
| 4,096 | 46.3 | 99.9 | 42 / 6,542 | 70.48× / 69.14× | 1.02× / 1.09× |
| 65,536 | 57.7 | 881.2 | 42 / 67,479 | 944.96× / 905.47× | 1.02× / 1.01× |

[First candidate](../../docs/streams/sparse-after.json) ·
[Repeat candidate](../../docs/streams/sparse-repeat-after.json) ·
[Repeat baseline](../../docs/streams/sparse-repeat-before.json).
The active update loop now favors single events at all three widths.
The wide batch p99 rose from 66,458 to 67,479 ns in the first comparison
and fell from 71,334 to 62,708 ns on repeat. The batch algorithm itself
did not change. Very short calls approach the clock's resolution. Compare
total time over many updates rather than extrapolating from a 42 ns timer
reading. The large ratios apply only to this sparse update workload.

Why does it work? With no penalty or averaging, an absent coordinate adds
zero to the prediction and gets a zero update. CSR columns are unique.
The solver can compute the step, check every proposed change, then commit
only the stored coordinates. A conservative coefficient bound protects
the norm overflow check. The first eligible event after a general solver
call checks that bound across the model. Subsequent updates cost work
proportional to the stored entries. Model storage still scales with width.
The fast path requires one unweighted CSR row, squared loss and a constant
rate. The next iteration extends this to dense rows.

### Fourth iteration: reuse the fitted dense coefficients

Can we keep the same error handling without cloning the model on every
label? First compute the step from the original weights. Before changing
anything, check each proposed coefficient and the intercept. Each column
appears at most once, so the solver can safely repeat the calculation and
write in place. Dense inputs use the full intercept step. Compressed rows
use 1% of it, as before. Other configurations and extreme values use the
general solver.

Compare [before](https://github.com/dmoliveira/scikit-learn-in-rust/commit/a9a79d2)
and [after](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d8e1e78)
on the same M5 Pro. As with the second iteration, run `streams paired`
with `--pairs 8 --repeats 7` and use the candidate twice as a control.

| Median B/A [quartiles] | Sensor loop | Seeded load | Wins (sensor / seeded) |
|---|---:|---:|---:|
| [Candidate → same](../../docs/streams/dense-control.json) | 0.999 [0.977, 1.006] | 1.001 [0.980, 1.012] | 4 / 5 |
| [Clone → reuse](../../docs/streams/dense-paired.json) | 1.284 [1.271, 1.299] | 1.306 [1.301, 1.316] | 8 / 8 |

The median paired change in update p99 was −2 ns for the sensor loop and
−43 ns for the seeded load. Prediction p99 differences were zero. The
[standalone baseline](../../docs/streams/dense-before.json) and
[candidate](../../docs/streams/dense-after.json) showed smaller gains:
6,965,883 → 7,648,071 readings/s and 6,597,639 → 7,336,598 generated
rows/s. Scores and all 24 drift windows matched. The results describe
active loops on this host, not end-to-end sensor latency.

```sh
cargo xtask streams compare docs/streams/dense-before.json docs/streams/dense-after.json --require-equivalent
cargo xtask streams pairs docs/streams/dense-control.json
cargo xtask streams pairs docs/streams/dense-paired.json
```

**Check the shared sparse code too.** The [baseline](../../docs/streams/dense-sparse-before.json)
and [candidate](../../docs/streams/dense-sparse-after.json) gave single-event
throughput ratios of 1.112, **0.910** and 1.075 at 64, 4,096 and 65,536
columns. In the reverse-order repeat ([candidate](../../docs/streams/dense-sparse-repeat-after.json),
[baseline](../../docs/streams/dense-sparse-repeat-before.json)) those ratios
were 1.867, 1.894 and 2.295. Even the unchanged batch loop measured
1.918–1.966× faster in that repeat. The shared host varied substantially;
these separate runs do not settle small regressions. All coefficients,
intercepts and sample counts matched the original fingerprints.

### Fifth iteration: borrow the input row too

The model can now learn directly from a slice or an ndarray row and one
number. The [previous release](https://github.com/dmoliveira/scikit-learn-in-rust/commit/826ea00)
constructed a matrix and a target vector for each training pair. The
[new release](https://github.com/dmoliveira/scikit-learn-in-rust/commit/61abe64)
keeps two or three features inside each pending forecast. The seeded
generator returns an array and a scalar. Ordinary steady-state updates
in these loops reuse the fitted coefficients; the first fit, frozen
snapshot, queue storage and general solver can still allocate.

For a minimal example, run `cargo test --locked --doc partial_fit_one`.
Predict before revealing the label:

```rust
use sklearn_rust::linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate};

let options = SgdOptions {
    learning_rate: SgdRate::Constant(0.05),
    penalty: SgdPenalty::None,
    ..Default::default()
};
let mut model = SGDRegressor { options, ..Default::default() }
    .partial_fit_one(&[1., 0.], 2.)?;
let next = [0., 1.];
let prediction = model.predict_one(&next)?;
model.partial_fit_one(&next, 3.)?;
```

The timing boundaries are the same: total throughput includes constructing
the input and label. Individual prediction and update clocks start after
their inputs are ready. Repeat the fourth iteration’s `--pairs 8 --repeats 7`
protocol on the same M5 Pro. The machine also ran collection, scheduled
load and wait and burst experiments.

| Median B/A [quartiles] | Sensor loop | Seeded load | Wins (sensor / seeded) |
|---|---:|---:|---:|
| [Candidate → same](../../docs/streams/borrowed-control.json) | 1.006 [0.998, 1.012] | 0.999 [0.992, 1.002] | 6 / 3 |
| [Owned → borrowed](../../docs/streams/borrowed-paired.json) | 1.179 [1.169, 1.192] | 1.133 [1.128, 1.146] | 8 / 8 |

Paired median update p99 changed by **+2 ns** on sensors and **0 ns** on
generated rows. Both prediction changes were zero. The [standalone baseline](../../docs/streams/borrowed-before.json)
and [candidate](../../docs/streams/borrowed-after.json) showed only about
1% more throughput: 9,444,685 → 9,554,462 accepted readings/s and
9,125,142 → 9,248,552 generated rows/s. Sensor update p99 rose from 83
to 125 ns in that comparison. All scores and drift windows matched. Use
the paired results to judge this host, rather than assuming every run
will see the same throughput gain or a lower per-call tail.

```sh
cargo xtask streams compare docs/streams/borrowed-before.json docs/streams/borrowed-after.json --require-equivalent
cargo xtask streams pairs docs/streams/borrowed-control.json
cargo xtask streams pairs docs/streams/borrowed-paired.json
```

### What each trial measures in `streams bench`

- **Sensor loop:** read and check the log once, then measure whole passes
  from fresh models. Count accepted readings. Time includes rejected polls,
  feature construction, delayed labels, scoring, frozen forecasts and
  instrumentation. Only the original issue times inform label eligibility.
  The reported model latencies are new measurements on this build.
- **Seeded load:** generate 32,768 new rows after 512 warm-up labels. Each
  row has two features and a changing target rule. Predict, score and update
  without waiting for a clock or computing a second baseline forecast.
- Both workloads discard a warm-up trial and alternate order. The RSS column
  is process memory sampled at the end of a trial. Percentiles are histogram
  bin ceilings capped at the measured maximum (at most 3.125% rounding).
  Very short predictions approach the resolution of the host clock.

## Inputs

`streams.jsonl` is a fixed 54-minute sample, 21:10–22:03 UTC on 14 December
2026. `cargo xtask streams bench` replays these 126 polls offline, including
the 26 duplicate timestamps. The fixture is deliberately small so a developer
can rerun it often. Repeating it for timing does not add new observations.
There are 23 traffic and 41 bike targets after warm-up. The ten distinct
weather readings exercise delayed updates but are insufficient to score
the frozen comparison. Do not tune on this sample and call it a test set.

The records combine the following observations with our receipt times,
forecasts and telemetry. Data retain their source terms:

- [NOAA / NOS / CO-OPS, The Battery, NY](https://tidesandcurrents.noaa.gov/stationhome.html?id=8518750).
  Selected preliminary air temperatures (°C). US Government material in the
  public domain, supplied as is. [Disclaimer](https://tidesandcurrents.noaa.gov/disclaimers.html).
  Our forecasts are not official NOAA products.
- Source: **Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/)**,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sampled
  [Espoo station 20002](https://tie.digitraffic.fi/api/tms/v1/stations/20002/data),
  sensor 5116, converting measurement timestamps to UTC. Five-minute rolling
  vehicle flow expressed in vehicles/hour.
- Contains data under the [Norwegian Licence for Open Government Data 2.0](https://data.norge.no/nlod/no/2.0)
  distributed by [Oslo City Bike](https://oslobysykkel.no/en/open-data/realtime).
  Summed available bikes at installed stations per GBFS snapshot.
