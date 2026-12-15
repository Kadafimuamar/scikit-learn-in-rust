# Measuring Rust machine learning

## Native Rust vs Python scikit-learn

[Interactive charts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/) ·
[All scores and ratios](docs/benchmarks/README.md) ·
[CSV](docs/benchmarks/report.csv) · [Raw trials and environment](docs/benchmarks/report.json) ·
[Learner evidence dashboard](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/) · [Scaling lessons](#scaling-lessons) ·
[Streaming lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/)

From a checkout with stable Rust and [uv](https://docs.astral.sh/uv/), run:

```sh
cargo xtask benchmark all
```

Open **`target/benchmarks/all/index.html`** directly in a browser. It contains
the measurements, so you can share the HTML file offline. `README.md` has
the tables printed to the terminal, `report.csv` has one row per experiment
and engine, and `report.json` retains every timing, the two RSS baselines,
hardware, versions and settings. The charts let you switch between training,
inference, RAM, throughput and quality. Bar lengths compare the two engines
**within a row**. Use the numbers to compare different workloads.

```sh
cargo xtask benchmark all --quick --repeats 2
cargo xtask benchmark digits
cargo xtask benchmark forest --threads 4 --seed 7 --repeats 9
cargo xtask benchmark all --threads 4 --output target/benchmarks/four-threads
cargo xtask benchmark --help
```

To vary the **scale** experiment, pass `--train-rows` from 1,000 to
2,000,000. The default is 200,000. The generated training prefix grows
independently of the 50,000 held-out sensor rows. Start with the
[precision and performance checks](docs/scaling.md#when-can-a-positive-variance-give-a-divisor-of-one).

For the inverse operation, run a native pair of fresh workers with a new
output matrix and a reusable buffer. Reverse worker order on alternate
rounds. The [round-trip check](docs/scaling.md#can-a-score-recover-the-original-reading)
compares every held-out value and checks that the two paths agree bit for bit.

```sh
cargo xtask profile-scaling --train-rows 2000000 --threads 4 --repeats 11 --rounds 4 --output target/scale-inverse.json
```

For [variance-based feature selection](docs/scaling.md#why-does-a-variance-of-100-show-up-as-20),
compare identical sensor readings with and without a padding slot per row.
No downloads are needed. Run the first command before editing the estimator,
then use the saved worker as a control. For a single build, omit `--baseline`.

```sh
cargo run --release --locked -p sklearn-bench --example variance_threshold -- --save-worker target/mask-before
cargo run --release --locked -p sklearn-bench --example variance_threshold -- --train-rows 2000000 --threads 4 --repeats 9 --rounds 6 --baseline target/mask-before --output target/mask.json
```

Each fresh worker checks the indices and every selected value in a fixed
50,000-row holdout. The coordinator checks the fitted statistics against
the known spreads, verifies the worker hashes before and after the run,
and compares output digests across layouts and builds. Only a baseline
may report uncapped variances at zero. Choose new file names for each run.

For [missing readings](docs/scaling.md#is-an-absent-reading-zero), add
`--missing` to the second command and choose a fresh output path. The
worker omits one in 16 training pairs for every third sensor and checks
held-out NaNs by bit pattern. Use `--late-missing` instead to move the
outage to the last 125,000 rows of the two-million-row run. Both workers
must support the chosen pattern. [Compare both patterns and layouts](docs/scaling.md#can-a-copy-change-which-sensor-survives)
and check near-cutoff decisions with `cargo xtask reference variance_threshold_reference`.

For [sparse storage](docs/scaling.md#what-does-a-trillion-byte-matrix-cost),
the following experiment checks training statistics, both column maps,
empty rows and stored signed zeros. It never constructs a dense control.

```sh
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --save-worker target/csr-mask-before
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --train-rows 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/csr-mask-before --output target/csr-mask.json
cargo run --release --locked -p sklearn-bench --example sparse_variance -- --missing --train-rows 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/csr-mask-before --output target/csr-missing.json
cargo xtask reference variance_threshold_reference
```

For the sparse `--missing` run, both workers must support stored NaNs.
The same locations are stored as in the finite run. Some pairs now
contain NaNs, others remain complete. Check each variance against the
known spread and the [per-column divisor](docs/scaling.md#how-many-observations-does-a-sparse-column-have).
The report counts missing training entries and retained held-out NaNs.

For [cosine similarity](docs/cosine.md), measure all 1,179,648 pairs of
768 queries and 1,536 reference rows. The ordinary dense case and four
representations of a second, sparse sample use independent seeds for each
side. Every worker checks every similarity against small-integer dot
products after timing. Compare the same case across builds.

```sh
cargo run --release --locked -p sklearn-bench --example cosine -- --save-worker target/cosine-control
cargo run --release --locked -p sklearn-bench --example cosine -- --rows 768 --threads 4 --repeats 7 --rounds 6 --baseline target/cosine-control --output target/cosine.json
cargo xtask reference cosine_reference
```

For [sparse Euclidean distances](docs/sparse-distances.md), save the
first worker at `cb23d34`, then run `b435bc9` with that frozen binary.
Both process the same ordinary-scale coordinates. The worker checks
digests of every merge and height, class distribution and held-out
probability. Test extreme units separately against the dense reference
in safe units. No dataset download is required.

```sh
cargo run --release --locked -p sklearn-bench --example sparse_distances -- --save-worker target/distance-control
cargo run --release --locked -p sklearn-bench --example sparse_distances -- --rows 4096 --queries 2048 --rounds 4 --threads 4 --repeats 3 --baseline target/distance-control --output target/sparse-distances.json
cargo xtask reference sparse_distance_reference
```

For [false discovery control](docs/selection.md), start with the same
two million p-values per family. The two cases vary the fraction of
small p-values. The timer excludes score generation and copying the
two owned vectors; the memory measurement includes those copies. Each
worker checks its ordered indices against a full sort after timing.

```sh
cargo run --release --locked -p sklearn-bench --example select_fdr -- --save-worker target/fdr-before
cargo run --release --locked -p sklearn-bench --example select_fdr -- --features 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/fdr-before --output target/fdr.json
cargo xtask reference univariate_reference
```

For [score ranking](docs/selection.md#which-sensors-win-a-tie), compare
top ten, top tenth and the 10% selector on continuous and tied scores.
Save the first worker before switching revisions. The runner checks all
selected indices against a stable full sort outside the timing and RSS passes.

```sh
cargo run --release --locked -p sklearn-bench --example rank_selection -- --save-worker target/rank-before
cargo run --release --locked -p sklearn-bench --example rank_selection -- --features 2000000 --threads 1 --repeats 7 --rounds 6 --baseline target/rank-before --output target/rank.json
cargo xtask reference rank_reference
```

The [Rust coordinator](benchmarks/src/main.rs) uses `uv` to provision CPython
3.12 and the [pinned reference packages](benchmarks/requirements.txt) in
`benchmarks/.venv/`, separate from Cargo's build cache. The first run may
download the interpreter and wheels. Before launching the digits comparison,
the coordinator checks for the bundled dataset and reinstalls the pinned
scikit-learn wheel if it is missing. PyO3 needs a Python build with a
linkable shared library. Only the
[reference worker](benchmarks/src/reference.rs) embeds CPython; it calls
upstream scikit-learn directly. The [native worker](benchmarks/src/native.rs)
calls this crate with its default features. Both executables are built in
release mode. No Python setup is needed for `cargo xtask benchmark` alone.

### Comparing two native builds

Use `cargo xtask profile-summary` to read a paired JSON report without
repeating the experiment. Try the [stacking trace](docs/bounded-folds.md#how-much-does-reusing-the-split-save)
where one change won three out of four pairs but lost on the overall median:

```sh
cargo xtask profile-summary docs/profiles/stacking-kfold.json
```

Read the **evidence** first. The command flags changed fields outside the
timings. It rejects incomplete or duplicated pairs, mismatched input or
index hashes where supplied, inconsistent trial and RSS summaries, and
identical executable hashes. Some older reports store outcomes only once,
at the top level. In that case read the experiment's own agreement checks.

Each table gives one vote to each round. **Paired change** is the median
of `current − baseline` for the same job and round. It can differ from
subtracting the two medians. Check the lower / equal / higher counts
alongside the time, peak RSS and extra RSS columns. The command reads
the `builds` and `runs` format, not the Rust vs Python `report.json`.

### What does a validation plan cost during fit?

The [weighted LassoCV worker](benchmarks/examples/validation_plans.rs)
fits the same five uneven folds as an integer and as explicit indices.
A third case shuffles the rows before splitting. Use the
[measured results and memory breakdown](docs/bounded-folds.md#how-many-copies-does-a-fold-need)
to compare the three. The timer starts **after** building the index lists
and includes validation and the final refit. There is no download.

```sh
cargo xtask profile-summary docs/profiles/cv-combined-dense.json docs/profiles/cv-combined-sparse.json
cargo xtask reference selection_reference
```

To reproduce with fresh workers, run the first command at `3395d82`
and the next two at `1e4ce0a`, keeping the saved worker accessible.
Use new output paths. Omit `--baseline` for a single-build run.

```sh
cargo run --release --locked -p sklearn-bench --example validation_plans -- --save-worker target/cv-original
cargo run --release --locked -p sklearn-bench --example validation_plans -- --baseline target/cv-original --rows 200003 --threads 4 --repeats 5 --rounds 6 --output target/cv-dense.json
cargo run --release --locked -p sklearn-bench --example validation_plans -- --baseline target/cv-original --rows 200003 --threads 4 --repeats 5 --rounds 6 --sparse --output target/cv-sparse.json
```

### Selection inside each fold

[Read the exercises and results](docs/selection.md#which-rows-should-a-selector-hold-out).
For the native comparison, save the worker at `3e432ec` and run the
comparison at `618d023`. Both use stratified labels. Forward and backward
selection take two steps; RFECV visits every width. A worker checks
selection scores, rankings, indices and a digest of all 50,000 test calls.

```sh
cargo run --release --locked -p sklearn-bench --example selector_folds -- --save-worker target/folds-before
cargo run --release --locked -p sklearn-bench --example selector_folds -- --rows 100000 --threads 1 --repeats 3 --rounds 4 --baseline target/folds-before --output target/folds.json
cargo xtask reference selectors_reference
```

For the [binding comparison](benchmarks/examples/rfecv_binding.rs),
provision the pinned environment with the reference command above. Each
executable embeds its revision's `feature_selection.py`. Save the first
at `748464b` and compare at `2e8357f`, sharing one compiled Rust extension.
Use separate Cargo target directories for separate checkouts, passing
absolute paths to the frozen worker and extension if needed. On Linux
replace `.dylib` with `.so`. Match the Python runtime and cap BLAS threads.

```sh
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example rfecv_binding -- --extension target/release/lib_native.dylib --save-worker target/rfecv-before
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example rfecv_binding -- --extension target/release/lib_native.dylib --rows 32768 --threads 1 --repeats 3 --rounds 4 --baseline target/rfecv-before --output target/rfecv.json
```

Check for **different** executable and selector hashes and an identical
shared-package hash. Step one and minimum width two keep the same 15
candidates on both sides. Support, ranks and the prediction digest must
agree. Steps that skip widths have a separate pinned correctness check.

### Ordinal encoding

The [array comparison](benchmarks/examples/ordinal_binding.rs) isolates
two entry points into one Rust extension. Save the list worker at
`7355703`. Build the extension and run the comparison at `e333894`.
Use the same pinned environment for both builds. On Linux use `.so`.

```sh
# At 7355703, provision the pinned environment and freeze the baseline.
cargo xtask reference preprocessing_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example ordinal_binding -- --extension target/release/lib_native.dylib --save-worker target/ordinal-lists
# At e333894, check parity and run both wrappers with this extension.
cargo xtask reference ordinal_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example ordinal_binding -- --extension target/release/lib_native.dylib --rows 262144 --threads 1 --repeats 5 --rounds 6 --baseline target/ordinal-lists --output target/ordinal-arrays.json
```

Both workers embed `preprocessing.py`.
They check the remaining package and extension hash, independent training
and query seeds, and each of the 65,537 × 8 codes against the generating
rule. See [the measurements and inverse-code caveats](docs/ordinal.md).

### Feature dictionaries

The [paired dictionary workers](benchmarks/examples/dictionary_binding.rs)
share a compiled Rust extension. One wrapper copies numeric dictionaries
in Python and converts a dense table to SciPy CSR. The other passes
numeric records straight to Rust and returns the three compressed arrays.
Both request the same output format explicitly. The dense control has
16 columns and the sparse case has 4,096.

| Output | Fit, ms | Fit peak RSS, MiB | Transform, ms | Transform peak RSS, MiB |
|---|---:|---:|---:|---:|
| Dense | 25.39 → 12.50 | 108.86 → 96.41 | 5.95 → 3.38 | 94.70 → 91.38 |
| CSR | 24.29 → 12.53 | 129.35 → 116.64 | 148.49 → 6.60 | 625.77 → 109.94 |

The [24 workers](docs/profiles/dictionary-direct.json) used 65,536 training
records and 16,385 independent queries (seeds 174 and 175). Each known
row names one sensor in each of four disjoint ranges. Every 17th query
has no known keys and every ninth includes an unknown key. The workers
checked all 61,684 known values and their positions against the generating
rule, including all row boundaries for CSR. The [reference check](benchmarks/tests/dictionary_reference.rs)
also compares negative zeros bit for bit with scikit-learn.

Fit and transform time and process peak RSS fell in all six alternating
pairs per case, with five timed calls per worker and a separate memory
pass. The wide transform avoided a 512 MiB dense allocation. Extra RSS
over the transform's own starting point fell from 512.50 to 0.49 MiB for
CSR but **rose from 2.33 to 2.50 MiB** for the dense control. The baseline
already includes the input records, fitted vocabulary and allocator reuse.

```sh
# Freeze the wrapper at 0d3baa2. Use .so on Linux.
cargo xtask reference preprocessing_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example dictionary_binding -- --extension target/release/lib_native.dylib --save-worker target/dictionary-dense
# At a3ae753, check the reference and run both wrappers with the same extension.
cargo xtask reference dictionary_reference
PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo build --release --locked -p sklearn-rust-python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1 PYO3_PYTHON="$PWD/benchmarks/.venv/bin/python" cargo run --release --locked -p sklearn-bench --features reference --example dictionary_binding -- --extension target/release/lib_native.dylib --rows 65536 --threads 1 --repeats 5 --rounds 6 --baseline target/dictionary-dense --output target/dictionary-direct.json
```

### Can a binary sampler reuse a batch without changing the next draw?

The [pixel worker](benchmarks/examples/rbm_pixels.rs) generates 32,771
binary 16 × 16 images with a noisy vertical stripe. It fits 48 hidden
units for one ordered epoch at rate 0.01, then transforms 4,097 new
images. Seeds 158 and 159 separate training and queries. Both batch
sizes leave three rows at the end, but the persistent chain retains
the configured number of rows.

The [first change](docs/profiles/rbm-borrowed.json) (`1731b35` → `9c841be`)
borrowed each batch, reused the probabilities for samples and staged
the next weights in the positive gradient. It saved memory but **slowed
all 12 fits**: 152.148 → 159.337 ms with 16 rows, and 126.149 → 141.192 ms
with 256. The [next change](docs/profiles/rbm-blocks.json) processes
independent pairs of MT19937 words between twists, computes the sigmoid
with one exponential of a nonpositive argument and fuses the weight update.

| Batch | Fit ms | Extra fit MiB | Transform ms | Transform peak MiB |
|---:|---:|---:|---:|---:|
| 16 | 151.371 → 132.720 | 0.703 → 0.563 | 2.422 → 2.216 | 77.672 → 76.445 |
| 256 | 125.882 → 113.746 | 2.828 → 1.813 | 2.310 → 2.251 | 79.078 → 76.945 |

Each row compares `1731b35` with `37529eb` on an Apple M5 Pro, macOS
arm64, Rust 1.100.1, 16 December 2026. Medians of six fresh workers
per build and batch size, reversing both orders each round. Each worker
profiles memory separately and times three calls per phase. Fit time
fell in 12/12 pairs, peak fit RSS in 10/12 and transform time in 10/12.
Across both experiments, all 48 workers agreed on the input, parameters,
chain and held-out activation hashes for their batch size. The
[generator test](src/mt19937.rs) also compares the next uniform draw
after starting at odd offsets and crossing multiple twists.

```sh
# At 1731b35:
cargo run --release --locked -p sklearn-bench --example rbm_pixels -- --save-worker target/rbm-original
# At 37529eb (or 9c841be to reproduce the regression):
cargo run --release --locked -p sklearn-bench --example rbm_pixels -- --baseline target/rbm-original --rows 32771 --rounds 6 --repeats 3 --threads 1 --output target/rbm-results.json
```

### Does a large vocabulary need a different update?

Each [Rust worker](benchmarks/examples/discrete_batches.rs) learns from
eight consecutive batches of 32,768 sparse documents. Each document has
eight stored terms and one of twelve labels. The first term carries a
noisy class signal. Seed 174 generates training data and 175 generates
16,385 independent queries. Smoothing stays at 0.75.

The first revision (`3fe7177`) reused likelihood buffers, cached logarithms
of common smoothed counts and split work by class. It helped the wide
tables with [four threads](docs/profiles/discrete-reuse.json) and
[one thread](docs/profiles/discrete-reuse-serial.json), but **all 18
[128-term pairs](docs/profiles/discrete-reuse-narrow.json) regressed**
in both time and peak RSS. A minimum chunk size still starts the worker
pool. The next revision (`2e2de20`) runs tables below 32,768 entries or
with one class on the calling thread. Sorted labels `0..k` also index the
counts directly; gapped labels still use binary search.

| Terms · threads | Method | Eight batches, ms | Peak RSS, MiB | Faster pairs |
|---|---|---:|---:|---:|
| [128 · 1](docs/profiles/discrete-compact-narrow.json) | Multinomial | 2.035 → 1.855 | 38.406 → 38.375 | 5/6 |
| 128 · 1 | Bernoulli | 1.813 → 1.536 | 38.430 → 38.391 | 6/6 |
| 128 · 1 | Complement | 2.065 → 1.787 | 38.383 → 38.391 | 6/6 |
| [65,536 · 1](docs/profiles/discrete-compact-serial.json) | Multinomial | 34.205 → 12.827 | 62.430 → 57.016 | 6/6 |
| 65,536 · 1 | Bernoulli | 50.287 → 14.097 | 74.469 → 62.523 | 6/6 |
| 65,536 · 1 | Complement | 28.445 → 22.203 | 62.945 → 57.508 | 6/6 |
| [65,536 · 4](docs/profiles/discrete-compact.json) | Multinomial | 31.802 → 8.363 | 62.438 → 57.055 | 6/6 |
| 65,536 · 4 | Bernoulli | 48.022 → 7.951 | 74.453 → 62.609 | 6/6 |
| 65,536 · 4 | Complement | 25.245 → 13.671 | 62.930 → 57.578 | 6/6 |

Measured 16 December 2026 on an Apple M5 Pro, macOS arm64, Rust 1.100.1.
Each entry compares the original `a2fab09` with `2e2de20`. Take the median
of six fresh workers per build and case, each with a separate memory pass
and five timed fits. Reverse both build and method order each round. All
36 wide pairs used less peak RSS. **Compact memory was mixed**: peak RSS
rose slightly for Complement and median extra RSS above the starting
point rose by 0.008–0.055 MiB across the three methods.

For each case the input, fitted count and log tables, and held-out
probability hashes agreed bit for bit across builds. Each worker also
checked its streamed fit against a single fit on the same integer counts.
The [independent reference](benchmarks/tests/continuation_reference.rs)
changes settings between calls and includes fractional counts.

```sh
# Freeze these two builds with the same Cargo profile and target directory.
# At a2fab09:
cargo run --release --locked -p sklearn-bench --example discrete_batches -- --save-worker target/discrete-original
# At 2e2de20:
cargo run --release --locked -p sklearn-bench --example discrete_batches -- --save-worker target/discrete-compact
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 128 --threads 1 --rounds 6 --repeats 5 --output target/discrete-compact-narrow.json
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 65536 --threads 1 --rounds 6 --repeats 5 --output target/discrete-compact-serial.json
target/discrete-compact --baseline target/discrete-original --batch-rows 32768 --width 65536 --threads 4 --rounds 6 --repeats 5 --output target/discrete-compact.json
```

### Continuous learning

For a short edit–measure cycle, save a baseline, change the implementation,
then measure the same ordered inputs. No live feed, Python or external
dataset is needed. Use new filenames for each iteration.

```sh
cargo xtask streams bench --output target/before.json
cargo xtask streams bench --compare target/before.json --require-equivalent --output target/after.json
cargo xtask streams bench --compare target/before.json --eta 0.1
cargo xtask streams drift --repeat-seeds
cargo xtask streams drift --batches
cargo xtask streams drift --alarms
cargo xtask streams sparse
```

`--require-equivalent` checks for identical scores and drift windows. Omit
it when intentionally changing the model. See the [development sample and
measured optimizations](benchmarks/fixtures/README.md). `sparse`
compares immediate and batched CSR updates with 16 stored features per
event at three different model widths. To experiment
on more data, use `--capture docs/streams/capture` for both runs.
`cargo xtask streams holdout` chooses a rate on the development prefix and
checks it on later forecasts. `cargo xtask streams traffic` compares
a five-minute lookback with the original features on the same later traffic
targets from minute 180. `cargo xtask streams horizon` tests a different
target: traffic and bike readings measured 300–390 seconds after issuance,
scoring issues from minute 240. `cargo xtask streams intervals` and
`cargo xtask streams changes` evaluate forecast bands and change
probabilities from minute 300. `cargo xtask streams drift --alarms`
tests the cost of starting over after two high-error windows, including
false alarms. `cargo xtask streams paired` runs a
same-build control; pass `--baseline` with the path to an earlier
`sklearn-bench` release executable to alternate two builds.

For a small batch exercise, run `cargo run --locked -p sklearn-bench --example traffic`.
Fit five models on two prefixes and [compare their forecasts on the same 11 issues](docs/streams/README.md#five-frozen-models-on-one-road).
The optional `cargo xtask reference sensor_reference` checks both fits against scikit-learn.

Read the [overnight scorecard](docs/streams/SCORES.md) or regenerate
it with `cargo xtask streams scorecard`. Each follow-up row
compares two methods on the same answers. The last-32 frequency, GaussianNB
and learned blend start scoring at different times. Use the
[cutoff guide](docs/streams/README.md#which-readings-count) before comparing
scores. To inspect each answer, [rebuild the observation studies](docs/streams/README.md#reproduce-the-evidence).
For the [workflow timing](docs/streams/README.md#how-much-time-does-one-command-save),
we compared ten fresh processes with one on the same checked input.

Run `cargo xtask streams verify` to check the archived NYC air temperatures,
Espoo traffic and Oslo bike totals, reproduce a known change in distribution,
and check the load measurements offline. `cargo xtask streams --help` lists
the opt-in experiments. Only `capture` calls the public feeds.
For a local HTML file, use `cargo xtask streams view docs/streams/capture
--output target/replay.html`. The command also accepts an immutable
`streams preview` directory while longer experiments are running.
See [sources, settings and limitations](docs/streams/README.md) or
[step through a forecast](https://dmoliveira.github.io/scikit-learn-in-rust/streams/).

### Bounded ensemble fitting

`cargo run --release --locked -p sklearn-bench --example voting_regressor`
compares widths 1, 2 and 4 in fresh processes. The thread pool stays at
four workers. Check both fit time and [peak memory by phase](docs/bounded-folds.md#does-fitting-more-members-at-once-help)
before deciding how many fits to run together.

For hard classification, [how many totals does a vote need?](docs/bounded-folds.md#how-many-totals-does-a-vote-need)
compares two and 128 classes on the same number of queries. This isolates
vote aggregation: each member reads one column of precomputed predictions.

```sh
cargo run --release --locked -p sklearn-bench --example hard_votes -- \
  --queries 262144 --threads 1 --rounds 6 --repeats 5 --output target/votes.json
```

To compare changes, first run the example on the earlier checkout with
`--save-worker target/hard-votes-before` in place of the measurement flags.
Give the second build its own Cargo target directory and pass `--baseline`
with the absolute path to the saved worker. The driver reverses both case
and worker order each round. It checks the executable hashes, a separate
ordered-map tally on every row and the input and output digests.

For stacking, use the [YearPredictionMSD](#opt-in-public-datasets) cache.
`cargo xtask profile-stacking` verifies the archive, prepares the official
split once, then checks every refitted feature and prediction across fresh
workers. [Read the results](docs/bounded-folds.md#sharing-a-fold-across-models)
before choosing training and prediction widths. For a short run:

```sh
cargo xtask dataset fetch year
cargo xtask profile-stacking --train-rows 10000 --rounds 1 --repeats 3
```

To compare two implementations of the same folds, freeze the first build
with `cargo xtask profile-stacking --save-worker target/stack-before`.
After the change, run `cargo xtask profile-stacking --baseline target/stack-before
--rounds 4 --output target/stack-pairs.json`. Each round reverses both width
and build order. The report records worker hashes and requires bit-for-bit
agreement across builds and widths. Use fresh paths for both files.

### Weighted batches

`cargo run --release --locked -p sklearn-bench --example sample_weight -- --threads 1`
measures regression summaries, power-zero deviance and a single SGD update
pass. [Compare two million rows](docs/sample-weights.md#two-million-rows)
with mixed weights, one contributor or none. The last case uses a separate
control that already rejects all-zero vectors before fitting.

[`kernel_projection`](docs/sample-weights.md#predicting-after-a-zero-fit)
measures held-out prediction after a scalar-zero fit and after editing
one or all coefficient rows. All three cases check the exact product.

### Coordinate descent at two origins

Does adding `10¹²` to every reading change a fitted slope? The
[million-row study](docs/scaling.md#how-much-does-centering-cost)
times Lasso and weighted ElasticNet on eight features, then checks
32,769 independent predictions at both origins. The [paired workers](benchmarks/examples/coordinate_fit.rs)
compare Rust builds. `cargo xtask reference coordinate_reference`
checks the two estimators and their multi-task variants against scikit-learn.

### One-class sigmoid SVM

`cargo run --release --locked -p sklearn-bench --example sigmoid -- --threads 1`
times fitting and scoring 512 independent queries. Compare 8 and 32
features, with and without a row cache. The [8,192-row experiment](docs/svm.md#how-much-should-we-cache)
checks the support expansion and all held-out decisions across builds.

### Gaussian process factors

The [factor study](docs/gaussian-process.md) compares a fixed three-feature
RBF fit with its previous implementation, then does the same for two
normalized targets, per-row noise and two restarts. Exact fitting costs
cubic time in the number of training rows. Freeze the older worker first:

```sh
cargo run --release --locked -p sklearn-bench --example gp_factors -- --save-worker target/gp-before
```

Build the candidate separately. Use its own target directory if using
another checkout, and pass the path to the frozen worker:

```sh
cargo run --release --locked -p sklearn-bench --example gp_factors -- --baseline target/gp-before --rows 2048 --optimized-rows 384 --threads 1 --repeats 3 --rounds 4 --output target/gp-reuse.json
cargo xtask reference gp_reference
```

Each worker times fit, 257 posterior means and standard deviations, then
one new call for the first query. The coordinator checks exact digests
across workers, including the joint covariance for the single-target fit.
The reference suite checks scikit-learn separately. To see the raw
balanced-label variances and inspect [the triangular-factor check](docs/gaussian-process.md#what-can-a-tie-teach-us),
use `RUST_TEST_NOCAPTURE=1 cargo xtask reference gp_reference`.

### Target units

`cargo run --release --locked -p sklearn-bench --example target_scale -- --threads 1`
measures fitting, transforming the training targets and decoding 50,000
independent scores. The [two-million-row comparison](docs/scaling.md#whose-units-does-a-prediction-use)
checks the same known moments and all outputs on packed and strided columns.

### Opt-in public datasets

```sh
cargo xtask dataset list
cargo xtask dataset fetch covertype
cargo xtask dataset verify covertype
```

`list` shows the sources, download sizes and SHA-256 pins. `fetch` streams
one named dataset over HTTPS into `target/datasets/`, checks the length and
digest, then atomically installs each file. It reuses valid files and repairs
corrupted ones. `verify` checks the cache offline. For single-file datasets,
`cargo xtask dataset import NAME ARCHIVE` verifies your own local copy against
the same pin before installing it. `cargo xtask benchmark all`
and CI do not download these datasets. Data files stay outside Git.

For named public runs, shared preparation includes reading, decoding,
feature construction and staging inputs. The coordinator samples its own
peak and incremental RSS during that pass. Download, verification and
reference setup precede it. Worker clocks and memory are measured separately.

[Covertype](https://doi.org/10.24432/C50K5N) by Jock Blackard, UCI Machine
Learning Repository (1998), is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The compressed file uses the same SHA-256 pin as scikit-learn's `fetch_covtype`.

#### Covertype: how much does a larger training set help?

```sh
cargo xtask benchmark covertype --quick --repeats 3 --output target/benchmarks/cover-1k
cargo xtask benchmark covertype --train-rows 100000 --repeats 3 --output target/benchmarks/cover-100k
cargo xtask benchmark covertype --repeats 3 --output target/benchmarks/cover-full
cargo xtask benchmark covertype --threads 4 --repeats 3 --output target/benchmarks/cover-parallel
```

One seeded permutation assigns each record a rank. Ranks below 464,809
form the training pool. Choose a prefix (`--quick` means 1,000 rows) and
always test on the last 116,203 ranks. The ten quantitative columns use
training means and scales; 44 wilderness and soil indicators remain binary.
Both engines see the same ordered rows for one epoch of averaged one-vs-rest
logistic SGD. The dummy always predicts the most frequent **training** class.
[Lean checks why this minimizes training mistakes](proofs/Baselines.lean).
Compare accuracy to balanced accuracy and macro F1 over all seven classes:
common cover types can mask poor rare-class recall. Nearby sites can appear
in both splits, so this measures random holdout performance, not transfer
to a new geographic region.

The Rust coordinator verifies, parses and preprocesses the data once. It
stages temporary native-endian arrays under `target/` (about 243 MiB for
full Covertype) and keeps test labels outside both workers. The clocks and
worker RSS exclude preparation. The comparison tests the estimators on
identical inputs; it does not independently validate the preprocessing.

#### Adult Income: what happens to missing and unseen categories?

```sh
cargo xtask dataset fetch adult
cargo xtask benchmark adult --repeats 3
cargo xtask benchmark adult-hist --seed 42 --threads 1 --repeats 3
```

[Adult](https://doi.org/10.24432/C5XW20) by Barry Becker and Ronny Kohavi
(UCI, CC BY 4.0) has an official 32,561/16,281 split. Fit a scaler on the
six numeric predictors (including `fnlwgt` as an input, not a weight) and a
one-hot encoder on eight categorical columns, both using only the training
file. Keep `?` as its own category. An unseen category gives an all-zero
block. The result has 108 columns. Compare logistic regression with constant
training class probabilities. F1 uses `>50K` as positive. These labels
describe a historical US census sample, not current or individual prospects.

#### Bike Sharing: can a calendar predict a future year?

```sh
cargo xtask dataset fetch bike
cargo xtask benchmark bike --repeats 3
cargo xtask benchmark bike-hist --seed 42 --threads 1 --repeats 3
```

[Bike Sharing](https://doi.org/10.24432/C5W894) by Hadi Fanaee-T (UCI,
CC BY 4.0) records hourly rentals in Washington, DC. Fit Ridge on 8,645
observed hours from 2011 and predict all 8,734 observed hours of 2012
without updating. Use hour crossed with working-day status, month, weekday
and holiday. Exclude IDs, realized weather and the counts `casual` and
`registered`: **their sum is the target**. Compare RMSE, MAE and R² to the
2011 mean. A random split would hide changes in ridership over time.

The `-hist` cases swap the linear estimator for a histogram gradient
booster on the same dense inputs: 40 stages, learning rate 0.1, at most
64 bins and 15 leaves, minimum leaf size 20, L2 penalty 1 and no early
stopping. On one Apple M5 Pro thread (seed 42, three trials), both engines
scored **86.50%** on Adult, with log losses 0.301848. Correcting the
[cut locations](docs/sample-weights.md#what-determines-the-cut) reduced
the largest probability difference from [0.00489](docs/reliability/runs/adult-hist.json)
to **5.23e-9**. Bike RMSE was **156.14** in both, worse than Ridge
(149.36) but better than the constant baseline (227.81). The largest
prediction difference was 1.15e-6 rentals.

| Workload | Fit ms, Rust / scikit-learn | Prediction ms | Fit peak MiB | Extra fit MiB |
|---|---:|---:|---:|---:|
| [Adult, 108 inputs](docs/reliability/runs/adult-hist-blocks.json) | 828.63 / 465.00 | 13.65 / 22.86 | 39.28 / 161.75 | 5.22 / 10.31 |
| [Bike, 68 inputs](docs/reliability/runs/bike-hist-blocks.json) | 223.96 / 67.71 | 12.41 / 11.45 | 12.92 / 130.69 | 1.66 / 1.86 |

These are `b2ab6fd` results. Process peaks include different runtime
overheads. Rust fits remain slower than scikit-learn. Compared with the
corrected `a674098` controls on [Adult](docs/reliability/runs/adult-hist-cdf.json)
and [Bike](docs/reliability/runs/bike-hist-cdf.json), Rust fit times fell
from 2,696.19 and 787.86 ms. Prediction times **rose** from 12.01 and
11.38 ms. These are separate runs with identical settings, scores and
maximum gaps. They do not isolate a cause for the prediction difference.

#### How much work can four histograms share?

The [training worker](benchmarks/examples/histogram_fit.rs) uses 262,144
rows × 8 columns with NaNs and a separate 32,769-row query set. Both cases
use explicit weights. In the second, every fifth training row introduces
a third label with zero mass. It still occupies a probability column.
Fit eight stages with at most 12 leaves, without early stopping.

```sh
# Save the corrected a674098 build, then run the second command at b2ab6fd.
cargo run --release --locked -p sklearn-bench --example histogram_fit -- --save-worker target/histogram-cdf
cargo run --release --locked -p sklearn-bench --example histogram_fit -- --rows 262144 --threads 1 --rounds 6 --repeats 5 --baseline target/histogram-cdf --output target/histogram-blocks.json
```

| Labels | Fit ms, before → after | Fit peak MiB | Extra MiB | Correct / 32,769 |
| --- | ---: | ---: | ---: | ---: |
| Binary | 165.97 → 127.91 | 41.84 → 39.56 | 19.83 → 17.55 | 28,761 |
| Three, middle label masked | 303.91 → 235.13 | 49.94 → 47.67 | 27.92 → 25.65 | 28,811 |

The [24 fresh workers](docs/profiles/histogram-blocks.json) alternate
build and case order. Times are medians of six worker medians, each
from five calls after a separate memory pass. Fit time and peak RSS fell
in all 12 pairs. The worker checks executable hashes and matches the
inputs, cuts, tree nodes, losses, feature importances, labels and
probabilities bit for bit within each case.

The [split search](src/ensemble/histogram/tree.rs) reads a row’s
derivatives once per four columns while preserving the order of additions
to each bin. Independent left and right sums protect a light child from
subtraction error. The first tree uses its derivatives directly. Later
class trees share the same pre-stage scores. See [how missing values
choose a branch](examples/histogram_boosting.rs).

#### Can several trees share a prediction step?

On Bike, many trees ask the same question about an hour or weekday.
The [batch predictor](src/ensemble/histogram/batch.rs) answers each
distinct question once for 64 rows, packing the answers into one word.
The key includes the missing-value direction: two splits at 0.5 can
agree everywhere except on NaN. A node sends its active bits left by
intersecting with the answer word, and right by intersecting with the
complement. Each row still gets one leaf value per tree in the original
order. [Lean](proofs/Baselines.lean) checks that routing invariant given
the split decisions, including the inactive bits in a short final batch.

An [earlier trial](docs/profiles/histogram-tiled.json) changed only the
order of traversal over tiles of rows. It improved Bike prediction from
11.36 to 9.40 ms but slowed Adult from 10.74 to 17.91 ms. Both peak
memory medians rose. We discarded it and tested the shared comparisons
against the same baseline in a fresh set of pairs.

The plan covers at most 64 trees at a time. Small requests (under 256
rows or eight trees), strided inputs, models with a tree larger than
32 leaves, and staged predictions use individual row walks.

Use the verified Adult and Bike files above. Save the first worker at
`a14faec`, then compare at `426c875` in the same checkout:

```sh
cargo xtask profile-histogram --save-worker target/hist-public-base
cargo xtask profile-histogram --baseline target/hist-public-base --rounds 6 --repeats 5 --output target/hist-public-masks.json
```

| Holdout | Prediction ms, walks → masks | Speedup | Prediction peak MiB | Fit ms | Fit peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adult, 16,281 people | 10.803 → 2.691 | 4.01× | 53.23 → 53.41 | 830.75 → 830.86 | 39.23 → 39.54 |
| Bike, 8,734 hours | 11.043 → 0.626 | 17.64× | 17.74 → 17.80 | 223.24 → 224.14 | 12.88 → 12.88 |

The [24-worker report](docs/profiles/histogram-masks.json) uses the
same 40-stage settings as the reference runs. The [coordinator](benchmarks/src/real/profile_histogram.rs)
hashes the prepared inputs and both executables before and after, reverses
case and build order each round and checks all 32,562 probabilities
and 8,734 forecasts bit for bit. Medians summarize six one-thread
workers per build and case, each timing five calls after a separate
memory pass. The masks reduced prediction time in all 12 pairs.
Median extra prediction RSS rose by 0.016 MiB on each dataset. The
0.5 ms RSS sampler can miss short-lived allocations. Fit medians rose
by less than 0.5%. These timings compare Rust builds on this host;
the earlier scikit-learn measurements came from a separate run.

#### Poker Hand: evaluate a million predictions in small batches

```sh
cargo xtask dataset fetch poker
cargo xtask benchmark poker --repeats 3
```

[Poker Hand](https://doi.org/10.24432/C5KW38) by Robert Cattral and Franz
Oppacher (UCI, CC BY 4.0) has 25,010 training hands and 1,000,000 test
hands. A depth-12 decision tree sees the original five suit/rank pairs.
The loader rejects impossible cards, duplicates and out-of-range labels.
The two trees can break equal-gain ties differently.

Inference time sums the 123 prediction calls per pass (122 × 8,192 rows
plus 576). File I/O, conversion and scoring are outside the clock. Sampled
RSS covers the whole pass, including batch buffers. Temporary files use
about 82 MiB. [ClassificationStats](src/metrics/classification_stats.rs)
combines per-class counts before computing global scores; [Lean checks
count addition](proofs/Baselines.lean). Never average batch F1s.

Check the class counts alongside accuracy: the two commonest hands make up
over 92% of the test set, while only three examples belong to class 9.
Splitting on one card at a time makes it difficult to learn relationships
across positions. Macro F1 gives each class equal weight, exposing this
limitation even when the two trees agree on most predictions.

#### YearPredictionMSD: does training memory have to grow with the data?

```sh
cargo xtask dataset fetch year
cargo xtask benchmark year --train-rows 1000 --batch-rows 1024 --repeats 3 --output target/benchmarks/year-small
cargo xtask benchmark year --train-rows 100000 --batch-rows 1024 --repeats 3 --output target/benchmarks/year-medium
cargo xtask benchmark year --repeats 3 --output target/benchmarks/year-dense
cargo xtask benchmark year --batch-rows 1024 --repeats 3 --output target/benchmarks/year-stream
cargo xtask benchmark year --batch-rows 8192 --repeats 3 --output target/benchmarks/year-wide
```

[YearPredictionMSD](https://doi.org/10.24432/C50K61) by Thierry Bertin-Mahieux
(UCI, CC BY 4.0) uses 90 timbre features per song. Preserve the official
artist-disjoint boundary: use a prefix of the first 463,715 rows, skip any
unused training rows, then test on the final 51,630. No shuffling. Predict
years directly and compare with the mean release year in the chosen prefix.
Budget about 202 MiB for the ZIP and 360 MiB of temporary space for a full run.

Both engines use Ridge with an intercept and α = 1. Without `--batch-rows`
both train in memory. With it, Rust accumulates [centered cross-products](src/linear_model.rs)
one chunk at a time and solves once; scikit-learn Ridge always trains on
the full selected matrix. The streamed timer sums the updates and final
solve, excluding reads. Compare Rust runs against the same dense reference
and check the maximum prediction gap alongside peak RSS. The [merge
identity](proofs/Streaming.lean) holds in exact arithmetic; changing chunk
size may still change rounding. Test prediction uses the same dense holdout.

#### HIGGS: train one pass over 10.5 million events

```sh
cargo xtask dataset fetch higgs
cargo xtask benchmark higgs --quick --repeats 3 --output target/benchmarks/higgs-1k
cargo xtask benchmark higgs --train-rows 100000 --repeats 3 --output target/benchmarks/higgs-100k
cargo xtask benchmark higgs --train-rows 1000000 --repeats 3 --output target/benchmarks/higgs-1m
cargo xtask benchmark higgs --repeats 3 --output target/benchmarks/higgs-full
```

[HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) by Daniel Whiteson
(UCI, CC BY 4.0) contains 11 million simulated particle-physics events.
Budget **6 GiB free** for the 2.62 GiB gzip file and up to 2.46 GiB of
temporary arrays. Its SHA-256 matches the [TensorFlow Datasets pin](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/higgs.txt).
Even a quick run reads and validates the whole archive: the last 500,000
events always form the test set. The separate preparation time covers
decoding, validation, staging and the training prior, excluding download
and checksum verification.

Both implementations use the 28 features as supplied, with no fitted
rescaling or shuffling. They declare both classes on the first `partial_fit`
and keep the same model and sample clock for one pass. A fresh model
starts each trial. Default `--batch-rows 8192` needs about 1.8 MiB per
training batch of features and labels. Timing sums estimator calls only.
Worker peak RSS includes data buffers, runtime and model memory. Prediction
uses the fixed dense test matrix (about 107 MiB); scoring retains 500,000
probability pairs per engine and sorts test scores for exact [binary ROC
AUC](src/metrics.rs). Equal scores receive half credit. Only training is
out of core. Compare both log loss and AUC to the constant training prior.

**Averaging experiment.** Run `cargo xtask benchmark higgs --average`
to average the iterates in both engines. This is a separate diagnostic:
with averaging, scikit-learn 1.10.0 can resume binary `partial_fit` from a
stale unaveraged intercept. In a [zero-feature-value example](tests/stochastic.rs)
with eight positive labels, the mean of eight logistic intercept updates
is about 0.02237. Rust returns it for batches of 1, 4 or 8. The pinned
reference returns 0.005, 0.01247 and 0.02237 respectively. The default
online comparison disables averaging in both engines. Inspect the maximum
probability gap, not just aggregate accuracy.

#### SUSY: how much do the ten derived features help?

```sh
cargo xtask dataset fetch susy
cargo xtask benchmark susy --low-level --repeats 3 --output target/benchmarks/susy-low
cargo xtask benchmark susy --repeats 3 --output target/benchmarks/susy-all
cargo xtask benchmark susy --batch-rows 1024 --repeats 3 --output target/benchmarks/susy-small
cargo xtask benchmark susy --seed 7 --repeats 3 --output target/benchmarks/susy-seed
```

[SUSY](https://doi.org/10.24432/C54606) by Daniel Whiteson (UCI, CC BY
4.0) has 4,500,000 training events followed by 500,000 test events.
Allow 2 GiB for the 880 MiB download and temporary files. Every run
validates the binary target and all 18 predictors. `--low-level` retains
only the first eight detector measurements. The remaining ten features
are functions of those measurements, which can help a linear classifier
use nonlinear relationships. Compare ROC AUC and log loss against the
same training prior on exactly the same rows.

Use the HIGGS protocol above: one unshuffled, unaveraged logistic SGD
pass, with 8,192 rows per update by default. Varying the chunk size
tests whether training resumes correctly. Changing the seed is a
negative control: with fixed input order and zero initialization it
should have no effect. These runs do not estimate variation across splits.

#### Criteo: how much does the categorical hash width matter?

```sh
cargo xtask dataset fetch criteo
cargo xtask dataset verify criteo
cargo xtask benchmark criteo-small --train-rows 1000000 --batch-rows 8192 --repeats 3
cargo xtask benchmark criteo --train-rows 1000000 --batch-rows 8192 --repeats 3
```

Use Criteo's [Display Advertising Challenge research release](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/)
(`dac-v1`, assembled by Olivier Chapelle, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).
The [Figshare archive](https://doi.org/10.6084/m9.figshare.5732310.v1)
is 4,576,820,670 bytes. The SHA-256 pin comes from the same-size
[Recommenders mirror](https://huggingface.co/datasets/Recommenders/criteo/blob/1d462d3f6add11c4b4d5b7567da59a3311ee909e/dac.tar.gz).
If you already have `dac.tar.gz`, run
`cargo xtask dataset import criteo /path/to/dac.tar.gz` instead of `fetch`.

The [release notes](https://github.com/tneller/criteo/blob/master/readme.txt)
describe seven days in chronological order, with clicks and non-clicks
subsampled at different rates. The last 500,000 of 45,840,617 labeled
`train.txt` rows are the fixed test suffix, not a known calendar day.
The competition's `test.txt` has no labels. Choose a training prefix of
1,000 (`--quick`) through 45,340,617 rows (default). Even quick runs
stream and validate the entire labeled file inside the gzip tar archive.

`criteo-small` uses 65,536 buckets and `criteo` uses 1,048,576.
The [reader](benchmarks/src/real/criteo.rs) hashes `C1=value` through
`C26=value` with signed Murmur3, sums collisions and drops zeros.
The following 13 columns are signed `log1p(abs(x)) / 10` clipped to
±1. Missing fields contribute nothing. Budget **12 GiB free** for the
archive and at most 6.71 GiB of temporary inputs: 26 packed bucket/count
words, 13 `f32` values and one label byte for training rows only.

Both engines decode identical `f64` CSR batches for training and prediction
(`--batch-rows` defaults to 8,192, maximum 65,536). They run one unshuffled,
unaveraged logistic `partial_fit` pass with L2 α = 0.0001 and constant
η = 0.01. Timing and throughput cover estimator calls; decoding, CSR
conversion and scoring are outside the clocks. Compare log loss and ROC
AUC against the selected training prefix's click rate. The reported
prevalences describe the sampled release, not live traffic.

#### MNIST and Fashion-MNIST: how does the same classifier handle different images?

```sh
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
cargo xtask benchmark mnist --threads 8 --repeats 3
cargo xtask benchmark fashion-mnist --threads 8 --repeats 3
cargo xtask benchmark mnist-knn --threads 8 --repeats 3
cargo xtask benchmark fashion-mnist-knn --threads 8 --repeats 3
cargo xtask benchmark mnist-mlp --repeats 3
cargo xtask benchmark fashion-mnist-mlp --repeats 3
```

The first two runs use one epoch of averaged, unshuffled one-vs-rest
logistic SGD. The `-knn` runs use exact Euclidean search with five
uniform votes. Each full k-NN pass compares **600 million pairs**. Try
`--quick` first (1,000 training images), or `--train-rows 10000` for
an intermediate step. Set `--output` to keep separate reports.

The `-mlp` cases use the same pixels and split. See the
[three-epoch learning and memory comparison](docs/mlp.md) and the
[controlled exact-neighbor comparison](docs/scaling.md).

For a matched Rust comparison, freeze the earlier build in its own
checkout, then pass the absolute path of that file to the later build.
Use a separate Cargo target directory per checkout. A same-hash pair is
a repeatability check, not evidence of a change.

```sh
cargo xtask profile-mlp --save-worker target/mlp-before
# In the later checkout, set BEFORE to the frozen executable's absolute path.
cargo xtask profile-mlp --baseline "$BEFORE" --rounds 4 --repeats 3 --output target/digits-mlp.json
cargo xtask profile-mlp --baseline "$BEFORE" --fashion --rounds 4 --repeats 3 --output target/fashion-mlp.json
```

The [profiler](benchmarks/src/real/profile_mlp.rs) checks the dataset,
prepares one shared split, alternates fresh workers and rechecks both
executable hashes at the end. Each worker profiles memory separately,
then times three fits and three calls to `predict_proba`. It checks all
probability rows and returns SHA-256 digests of the parameters and test
probabilities. Both digests and the predicted labels must agree across
workers. The three losses must repeat within a build; compare the stored
curves across builds when the loss definition is the same. Use
`--train-rows 1000` for a smaller control with the full test set.

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by LeCun,
Cortes and Burges contains handwritten digits. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
by Xiao, Rasul and Vollgraf (Zalando SE, [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE))
contains clothing and accessories. The download pins match TensorFlow
Datasets. Allow about 42 MiB for both downloads and 420 MiB for a full
temporary split. The [IDX reader](benchmarks/src/real/idx.rs) checks
magic numbers, counts, 28 × 28 dimensions, payload lengths and class
IDs before converting pixels to `f64` divided by 255. [Lean checks the
distance scaling identity](proofs/Neighbors.lean) in exact arithmetic;
floating-point ties at the fifth neighbor can still affect predictions.

Use the original 60,000 training images or a prefix. All 10,000 official
test images stay in file order. k-NN receives at most 256 queries per
call, including a final 16-row batch. Timing covers all 40 calls. The
fitted model retains the training images. Compare per-class error counts
with each class's test count and the training majority. For Fashion-MNIST,
IDs 0–9 mean T-shirt/top, trouser, pullover, dress, coat, sandal, shirt,
sneaker, bag and ankle boot.

#### RCV1-v2: one document can have several topics

```sh
cargo xtask dataset fetch rcv1
cargo xtask benchmark rcv1 --repeats 3
```

This experiment uses derived research data from **Reuters Corpus, Volume 1
(Reuters Ltd.)**, corrected and vectorized by [Lewis, Yang, Rose and Li
(2004)](https://jmlr.org/papers/v5/lewis04a.html). Credit Reuters and
the LYRL2004 collection when publishing results. The six files are the
[scikit-learn RCV1-v2](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_rcv1.html)
Figshare mirrors of the vectors and topic judgments. For original stories
and their separate access agreements, see [NIST](https://trec.nist.gov/data/reuters/reuters.html).
Allow 2 GiB of disk for the compressed inputs and temporary CSR arrays.

The [reader](benchmarks/src/real/rcv1.rs) joins labels to document IDs,
rejecting duplicates, missing judgments and invalid sparse indices. Train
on the LYRL2004 training file (23,149 documents), then predict the four
test parts in order (781,265 documents). Keep the supplied log TF-IDF
weights and 47,236-column vocabulary. This tests learning on published
features, not fitting a text vectorizer on raw training documents.

Both workers train a separate averaged logistic SGD model for each of
four broad topics: CCAT (corporate/industrial), ECAT (economics), GCAT
(government/social) and MCAT (markets). A document can match any subset.
Each model uses five unshuffled passes. The dummy predicts each topic's
training majority. Micro F1 pools counts across topics; macro F1 weights
all four equally. The scores describe this subset, not all 103 topics.

Rust and SciPy read one sparse split at a time. The reports divide sampled
worker peak bytes by the corresponding number of nonzeros. This includes
runtime and model overhead as well as CSR storage. Conversion into each
library's CSR layout occurs before the clock and sampling. [Lean verifies
that skipping zero terms preserves the exact dot product](proofs/Coordinate.lean).

#### Centered PCA on Reuters documents

Use the same [Reuters research data](#rcv1-v2-one-document-can-have-several-topics),
without topic labels as features. The native [PCA profiler](benchmarks/src/real/profile_pca.rs)
verifies all six files, fits eight axes on the official training split and
transforms every held-out document. Then it transforms the first 256 test
documents individually, checking every score against the batch by its bits.

```sh
cargo xtask dataset verify rcv1
cargo xtask profile-pca --threads 4 --rounds 1 --repeats 3
```

To compare two revisions, freeze the older worker with
`cargo xtask profile-pca --save-worker target/pca-before`. Build the new
revision with its own Cargo target directory. Pass the path to the frozen
worker in place of `target/pca-before` if using separate checkouts.

```sh
cargo xtask profile-pca --baseline target/pca-before --threads 4 --rounds 4 --repeats 3 --output target/pca-pairs.json
cargo xtask reference pca_reference
cargo xtask reference geometry_reference
```

The coordinator rejects identical executables and checks their hashes
again after the last round. It requires identical SHA-256 digests for
the fitted values and the 6,250,120 scores. File preparation, query
construction, result hashing, orthogonality and retained-energy checks
run outside the timers. Each phase samples RSS separately on the first
call. For sparse projection that first call also prepares the offset;
the timing trials reuse it. The singleton phase includes 256 result
allocations, with the full query and batch scores still in memory.
[Read the measurements and the independent checks](docs/centered-pca.md).

#### NYC yellow taxis: predicting March trip duration at pickup

```sh
cargo xtask dataset fetch taxi
cargo xtask benchmark taxi-feb --repeats 3
cargo xtask benchmark taxi --repeats 3
```

Use the January–March 2024 [NYC Taxi and Limousine Commission yellow
trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
under [NYC Open Data terms](https://opendata.cityofnewyork.us/overview/#termsofuse).
TLC publishes vendor submissions and does not guarantee their accuracy.
The cache pins all three Parquet files by size and SHA-256. Allow 1.5 GiB
of disk including temporary files. `taxi-feb` learns from February alone;
`taxi` adds January. Both predict on the same March trips.

The [Rust reader](benchmarks/src/real/taxi.rs) streams 8,192 rows at a
time from three nullable columns: `tpep_pickup_datetime` and
`tpep_dropoff_datetime` (local INT64 timestamps in microseconds) and
`PULocationID` (INT32). Reject nulls, pickups outside the named month,
unknown zones (outside 1–263), durations outside 1–120 minutes, trips
touching the skipped March 10 hour, and training trips ending at or after
March 1. Reports count rejected rows by split. These scores describe
filtered, completed trips, excluding very long rides.

Only pickup information enters Ridge: daily and half-daily sine/cosine
pairs, six weekday indicators (Monday as reference) and three airport
origin flags (Newark, JFK, LaGuardia). Drop-off time supplies the target
and eligibility check. Compare the historical **training mean** to both
models in minutes, including the [nearest-rank P95](proofs/Baselines.lean)
of absolute errors. Rust fits in 8,192-row updates by default (adjust with
`--batch-rows`); scikit-learn fits a dense array. Both predict on a dense
March matrix. The coordinator retains labels for exact quantile scoring.

#### MovieLens 25M: how well can simple user and movie biases predict later ratings?

```sh
cargo xtask dataset fetch movielens
cargo xtask benchmark movielens --repeats 3
```

For an existing [GroupLens archive](https://grouplens.org/datasets/movielens/25m/),
replace `fetch` with `cargo xtask dataset import movielens /path/to/ml-25m.zip`.
Follow the [MovieLens 25M research terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html):
acknowledge GroupLens and [Harper & Konstan (2015)](https://doi.org/10.1145/2827872),
imply no endorsement and obtain permission for commercial use or redistribution.
No ratings are published with the reports.

The [reader](benchmarks/src/real/movielens.rs) uses **timestamps**, because
the CSV is ordered by user and movie. Learn from 23,799,461 ratings before
2019-01-01 UTC. Evaluate on all 1,200,634 later ratings, including new users
and titles, with no holdout updates. Give each training user and movie its
own column. Each CSR row has at most two unit entries. Both workers see the
same seeded training permutation and run three epochs of averaged L2 SGD
on deviations from the global training mean, without an intercept.

The prediction in stars is `mean + user_bias + movie_bias`. An unseen ID
adds zero; if both are unknown this gives the global mean. [Subtracting
the mean from both sides preserves the error](proofs/Baselines.lean).
No clipping or rounding is applied. Compare RMSE and MAE with three
training-only baselines: global, per-user and per-movie means. The latter
two fall back to the global mean for unseen IDs. Cold counts are test
**rows**, not distinct IDs. This evaluates rating prediction, not ranking.
Allow 1 GiB of disk and several GiB of RAM; each worker loads the sparse
training matrix, never a dense user-by-movie table.

### Scaling experiments

The [scaling guide](docs/scaling.md) compares matched revisions on
Covertype and both image sets, then varies sample count and thread budget
at a fixed streaming batch size. [Dense kernel measurements](docs/profile-dense.md)
break down allocations, blocking and tree traversal on smaller fixtures.

### Seven default experiments

The same [Rust data generator](benchmarks/src/data.rs) runs in both workers.
Six workloads simulate use cases with seeded `f64` data. The seventh uses
the [UCI handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
bundled with scikit-learn. Synthetic training and test rows use independent
random streams. For digits, one seeded permutation supplies disjoint splits.
`--quick` caps synthetic inputs at 2,048 training and 256 test rows, keeping
the full digits split.

| Case | Question | Train / test × features | Held-out checks |
|---|---|---:|---|
| `ridge` | Predict noisy linear energy demand | 100,000 / 20,000 × 16 | RMSE, MAE, R² |
| `logistic` | Estimate churn probability under class imbalance | 50,000 / 10,000 × 12 | Log loss, accuracy, positive-class F1, balanced accuracy |
| `digits` | Classify 8 × 8 images by five nearest neighbors | 1,437 / 360 × 64 | Accuracy, macro F1 over ten classes, balanced accuracy |
| `kmeans` | Recover four overlapping delivery zones | 40,000 / 10,000 × 2 | Adjusted Rand index (ARI), cluster purity |
| `scale` | Standardize sensors with different offsets and gains | 200,000 / 50,000 × 16 | Worst absolute column mean and deviation of population SD from one |
| `kde` | Estimate the density of standard Gaussian sensor readings | 10,000 / 512 × 4 | Mean log density, MAE against the known log density |
| `forest` | Predict nonlinear house prices using 16 depth-limited trees | 10,000 / 2,000 × 8 | RMSE, MAE, R² |

### What this early run shows

Apple M5 Pro, 64 GiB, macOS arm64, rustc 1.100.1, CPython 3.12.16,
scikit-learn 1.10.0, NumPy 2.3.5, SciPy 1.18.1. Seed 42, **one thread per
engine**, median of seven timed calls. Each cell is **Rust / Python**.
Times are per batch; memory is sampled peak process RSS.

| Workload | Fit ms | Inference ms | Fit MiB | Test MiB |
|---|---:|---:|---:|---:|
| Energy demand | 2.574 / 2.272 | 0.072 / 0.099 | 19.88 / 141.09 | 22.48 / 143.59 |
| Customer churn | 8.869 / 7.828 | 0.095 / 0.110 | 12.44 / 122.47 | 12.53 / 122.50 |
| Handwritten digits | 0.021 / 0.140 | 3.544 / 1.095 | 8.41 / 119.95 | 8.91 / 120.62 |
| Delivery zones | 1.178 / 2.073 | 0.044 / 0.084 | 8.06 / 126.66 | 8.14 / 126.66 |
| Sensor calibration | 2.264 / 8.113 | 0.362 / 0.743 | 30.98 / 155.86 | 43.31 / 168.11 |
| Sensor density | 0.008 / 1.013 | 26.186 / 114.252 | 6.91 / 119.09 | 7.14 / 119.17 |
| House prices | 116.819 / 289.177 | 1.271 / 2.048 | 9.84 / 126.75 | 10.73 / 127.30 |

- **Digits:** both predicted the same labels and got 351 of 360 right
  (97.5%). Rust fit faster, but Python classified the batch about 3.2×
  faster. How often you refit matters.
- **Scaling:** the largest difference in transformed values was below `5e-13`.
  Both processes grew by **6.125 MiB** during the test call despite very
  different total footprints.
- **Forests:** Rust and Python achieved R² of **0.8240** and **0.8221**.
  A shared seed does not produce the same bootstrap draws in different
  random number generators. The RMSE between predictions was 6.87, distinct
  from either model's RMSE against the test targets.

### What changed in Rust

Compare the [first snapshot](https://github.com/dmoliveira/scikit-learn-in-rust/blob/87a4d2a/docs/benchmarks/report.json)
with the [new trials](docs/benchmarks/report.json). These are two Rust runs
on the same machine and split, using the settings above. Small differences
can reflect system load or allocator reuse.

| Rust workload | Earlier → current median | What to study |
|---|---:|---|
| k-NN prediction | 20.326 → 3.544 ms | [Scan eight queries together](src/neighbors/search.rs) without storing all pairwise distances. Check [ties and extreme norms](tests/neighbors.rs). |
| Binary logistic fit | 33.313 → 8.869 ms | [Share one exponential](src/logit.rs) between loss and gradient, then [merge gradients in a fixed order](src/linear_model/logistic.rs). |
| Churn probabilities | 0.440 → 0.095 ms | Write both probabilities directly. The [tail tests](tests/classify.rs) cover confident predictions where subtracting from one loses precision. |
| K-means fit | 2.567 → 1.178 ms | [Reuse assignments](src/cluster/centroid.rs) and check whether any label changed. Both implementations found the same partition. |
| Ridge fit | 3.376 → 2.574 ms | [Center one block at a time](src/linear_model.rs) using the shard means. Check the result against [an independent SVD solve](tests/stream.rs). |

### Scaling lessons

The [sensor scaling run](docs/benchmarks/report.json) fits `StandardScaler` on
200,000 rows and checks 50,000 held-out rows. Its diagnostics are the worst
absolute transformed-column mean and the largest population-standard-deviation
deviation from one. They describe this finite test split; exact zero is not an
expected outcome.

The [centered-merge identity](proofs/Streaming.lean) is useful when deriving
streaming sufficient statistics: shard means can be reconciled with a
cross-product correction, avoiding a second pass over all rows. It is an exact
algebraic identity, not a statement about floating-point execution or the
benchmark result. The proof does not establish that an implementation meets
its assumptions, nor does it cover rounding, overflow, missing values or
solver tolerances. Use numerical tests and measurements for those questions.

For a math exercise, compare the [per-query sum](proofs/Neighbors.lean),
[binary residual](proofs/Coordinate.lean) and [centered cross-products](proofs/Streaming.lean)
with their Rust loops. Lean checks the identities; the numerical tests
exercise rounding, memory layouts and solver tolerances.

### How the comparison works

1. **Isolation.** Each experiment runs one fresh process per implementation,
   sequentially, alternating which engine goes first. `--threads` sets the
   Rayon, BLAS and OpenMP thread limits and the Python forest job count.
   This is a requested budget, not CPU affinity. Some operations are serial.
2. **Time.** Each phase has one profiled warm-up. The [same Rust clock](benchmarks/src/lib.rs)
   then measures fitting a fresh model or inference on the final fitted
   model. For batched runs it sums the estimator calls for a complete pass.
   Inference uses `predict`, `predict_proba` for binary probability models,
   `transform` for scaling and `score_samples` for density. Estimator
   validation, internal copies and result allocation count. Startup, imports,
   generating arrays, moving them into NumPy, dropping prior results, extracting
   predictions and scoring are outside the timers. Throughput is rows divided
   by median seconds. Ratios use Python time divided by Rust time.
3. **RAM.** A separate thread samples the worker's current resident set before,
   during (about every 0.5 ms) and immediately after the first call, with the
   output still alive. Sampling stops before timed trials. Peak includes
   runtime, libraries, inputs and allocator pages; extra is peak minus that
   phase's baseline. The test phase starts after releasing caller-owned training
   inputs, with the fitted model and any dense test input present. For
   streamed inputs, batch buffers are allocated during the pass. Models may retain
   data, and allocators can retain pages. A zero increase can reflect reuse
   or a missed short peak. This measures the worker, not the whole machine,
   helper processes or serialized model size.
4. **Quality.** [One Rust scorer](benchmarks/src/quality.rs) evaluates both
   outputs against the same held-out truth. A separate column compares outputs
   to each other. For instance, the two K-means partitions agree perfectly
   (ARI 1) but achieve ARI 0.770 against the generating zones. Cluster names
   do not matter; [Lean checks the pair-count identity](proofs/Baselines.lean).
   Scaling diagnostics on unseen rows need not be zero.

The [settings table](docs/benchmarks/README.md#relative-time-and-prediction-agreement)
records matching hyperparameters. Implementations can do different work:
the exact Rust KDE scans the stored rows, while scikit-learn builds a tree.
K-means uses the same four initial centers and one Lloyd run. Distance ties
at a neighbor cutoff can change labels. Repeats measure timing variability on
one split. Rerun with other seeds, thread budgets and hardware before drawing
conclusions about a different workload.

## Native Rust

```sh
cargo xtask benchmark --rows 250000 --repeats 7
```

The [Rust benchmark](examples/benchmark.rs) creates seeded `f64` inputs
outside the timer, warms each estimator once and reports median elapsed
time for fitting and returning the output. On an Apple M5 Pro, macOS arm64,
with 18 Rayon threads, a release build measured:

| Median of 7 trials | Native Rust |
|---|---:|
| StandardScaler · fit + transform | 3.311 ms |
| Ridge · fit + predict | 0.950 ms |
| Gaussian KernelDensity · fit + score | 4.757 ms |

Scaling and ridge use 250,000 × 16 inputs. Ridge predicts 512 rows.
KDE uses the first 10,000 training rows and scores 512 queries. Set
`RAYON_NUM_THREADS` before launching to compare thread counts.

## Earlier Python interface comparison

One local run on an Apple M5 Pro, macOS arm64, 18 logical CPUs. Python 3.12.16,
NumPy 2.5.5, scikit-learn 1.10.0, rustc 1.100.1, release build. Both libraries
used their default thread settings. These are **wall times for these workloads**,
not equal-thread comparisons or a general speed guarantee.

| Median of 7 trials | scikit-learn | Rust via Python | sklearn / Rust |
|---|---:|---:|---:|
| StandardScaler · fit + transform | 14.18 ms | 3.90 ms | 3.63× |
| Ridge · fit + predict | 6.14 ms | 1.65 ms | 3.73× |
| Gaussian KernelDensity · fit + score | 116.80 ms | 4.63 ms | 25.20× |

This separate run generated seeded, dense `float64` data outside the timer,
checked outputs against scikit-learn, then alternated call order. The timings
include input copies at the NumPy boundary, training and returning the output.
Scaling and ridge use 250,000 × 16 training matrices. Ridge predicts 512 new
rows. KDE uses 10,000 training rows and 512 queries in 16 dimensions. The
Rust KDE does an exact parallel scan; scikit-learn defaults to a tree. Lower
dimensions, larger training sets or approximate search may favor the tree.

The two runs used different random generators and interfaces. The ratios in
this table use only the paired, alternating Python calls.

## When rows outgrow memory

```sh
cargo run --release --locked --example stream
```

This example generates a million rows in chunks of 8,192, trains a single
ridge model, and checks a fresh prediction. Peak resident memory measured
4,128,768 bytes locally. The full 1,000,000 × 16 input alone would occupy
128,000,000 bytes. The generator, temporary arrays and allocator all affect
RSS. This example measures a single Rust process, not Python.

Ridge retains a centered Gram matrix and a right-hand side, requiring **O(p²)**
state for `p` features. Large, narrow batches are split into at most 64 shards.
Training costs O(np² + p³); streaming helps with row count, not extremely wide
data. Consider sparse operations or SGD for high-dimensional features.

## A million rows of sparse preprocessing

```sh
cargo run --release --locked --example wide_preprocessing
```

The [Rust example](examples/wide_preprocessing.rs) permutes a million
distinct values in (0, 1). It fits two maps to the endpoints, then times
their transforms, including allocation and CSR validation. A local macOS
arm64 run with rustc 1.100.1 measured these medians after one warm-up:

| Transform | Columns | Stored entries | CSR buffers | Dense `f64` equivalent | Median of 7 |
|---|---:|---:|---:|---:|---:|
| Cubic splines | 100,003 | 4,000,000 | 71.63 MiB | 800.024 GB | 54.957 ms |
| One-hot uniform bins | 100,000 | 1,000,000 | 23.26 MiB | 800.000 GB | 19.242 ms |

The example checks that each row sums to one. Buffer sizes use the allocated
capacities of the values, column indices and row offsets. They exclude the
input, fitted map and other process memory. The dense sizes are calculated.

Finally, the same input serves as a million unique category IDs for
leave-one-out target encoding. Each category disappears from its own
training fold, so its expected encoding is the mean of the other 999,999
targets. Fitting the map and returning all cross-fitted values took
**101.052 ms** (median of seven); the largest absolute error was
**2.442 × 10⁻¹³**. Prefix and suffix moments avoid a table with a
trillion category–fold pairs.

## A wide text vocabulary

```sh
cargo build --release --locked --example sparse_text
/usr/bin/time -l target/release/examples/sparse_text  # macOS; use -v on Linux
```

The [synthetic corpus](examples/sparse_text.rs) has 100,000 short documents
and 50,003 distinct terms. Each document uses only three terms. The CSR
matrix stores **300,000 values** and their indices, plus row offsets.
An equivalent dense `f64` array would take 40,002,400,000 bytes (37.26 GiB).

One local run on the machine above used **27,754,496 bytes (26.47 MiB) peak
RSS** for the Rust process, including generating strings, fitting TF-IDF,
training a two-class multinomial model and predicting three held-out labels.
The dense number is an allocation calculation, not a measured comparison.
Vocabulary size, document length and class count all matter: the classifier
still stores dense counts and weights for each class × feature.

## Clustering a million sparse rows

```sh
cargo build --locked --release --example cluster_stream
/usr/bin/time -l target/release/examples/cluster_stream  # macOS; use -v on Linux
```

The [mini-batch example](examples/cluster_stream.rs) generates 1,000,000
synthetic documents in batches of at most 8,192. Each row has four nonzero
terms among 16,384 features: one strong topic signal and three random
terms. One local run took **0.41 s** and used **9,486,336 bytes (9.05 MiB)
peak RSS**, including data generation, 123 updates and 1,024 fresh predictions.
The eight clusters recovered the eight topics up to a permutation. Mean
squared distance to the nearest center was 2.9993 on the fresh rows.

The retained center matrix is dense, so its size depends on the number
of clusters and features. `compute_labels` is off here. The synthetic
topics are well separated, and the example does not retain earlier batches.

## A million sensor readings with BIRCH

```sh
cargo build --locked --release --example birch_stream
/usr/bin/time -l target/release/examples/birch_stream  # macOS; use -v on Linux
```

The [BIRCH example](examples/birch_stream.rs) generated 1,000,000 two-coordinate
readings from 64 simulated sensors at four sites. With 4,096 rows per batch,
branching factor 6 and radius threshold 0.055, the tree retained **80 leaf
summaries**. A sensor can contribute to more than one leaf as the tree grows.
The final Ward pass grouped the summaries into four sites. All 2,048 new
readings mapped to the correct site up to a permutation of the labels.

One macOS run, including generation and prediction, took **0.40 s** and used
**2,998,272 bytes (2.86 MiB) peak RSS**. These sites are deliberately well
separated. With a small threshold or widely dispersed observations, the tree
can retain a summary for every row, and Ward needs quadratic working space
in the number of summaries. The example defers Ward until the stream ends.

## A t-SNE map of sparse rows

```sh
cargo run --release --locked --example sparse_tsne
cargo run --release --locked --example sparse_tsne -- --check-layout
cargo xtask reference geometry_reference
```

The [Rust example](examples/sparse_tsne.rs) places 4,096 observations on
eight separate rings. Each row has three stored values in a space of
1,000,000 possible features. The CSR input holds 12,288 entries; a dense
`f64` copy would take 30.5 GiB.

The optional layout check drops the 999,990 columns that are identically
zero, keeping the other ten in order. After the timed fit it runs the
same seed on this dense control. A four-thread run matched all 8,192
coordinates bit for bit, the iteration count and KL divergence. For
[independent comparisons](docs/sparse-distances.md#why-compare-a-t-sne-map-before-drawing-it),
the reference suite checks both kinds of affinity on 256 rows, scores
two independently trained maps of 512 digits and checks average linkage
with four Minkowski powers. It uses the pinned local digits dataset.

One run on the machine above took **417.54 ms** for 500 Barnes–Hut iterations
including initialization and neighbor search. Perplexity 25 retains 76
neighbors per row before symmetrization. The final approximate KL divergence
was 0.4735. Trustworthiness at ten neighbors, measured separately, rounded
to 1.000000 on these deliberately simple rings.

The tree approximates repulsion in the two-dimensional map. Finding the
initial neighbors still scans all pairs of sparse rows, and the separate
trustworthiness calculation ranks original distances for every observation.
Exact t-SNE additionally retains all nonself affinities and recomputes all
pairwise forces at every iteration.

## A million local density estimates

```sh
cargo build --locked --release --example local_outliers
/usr/bin/time -l target/release/examples/local_outliers  # macOS; use -v on Linux
```

The [LOF example](examples/local_outliers.rs) generates a million seeded
uniform points in two dimensions, builds an exact KD-tree, fits Local
Outlier Factor at `k=20` and checks two novelty predictions. One local run
on the machine above took **1.39 seconds** with **62,652,416 bytes (59.75 MiB)
peak RSS**, including data generation. This is a single-process measurement
with default Rayon threading.

The implementation queries each training row three times: first for its
k-th distance, then for its density, then to compare it to nearby densities.
Retained statistics are linear in row count. Keeping all 20 million edges
as `usize`/`f64` pairs would alone occupy 305 MiB on this machine. Very wide
or duplicate-heavy datasets may still require quadratic distance work.

## Covariance from shifted batches

```sh
cargo build --locked --release --example covariance_stream
/usr/bin/time -l target/release/examples/covariance_stream  # macOS; use -v on Linux
```

The [streaming example](examples/covariance_stream.rs) generates one million
16-feature rows in 1,000 batches. Changing the batch means exercises the
re-centering terms in the third and fourth moments. After the last update,
it computes empirical and Ledoit–Wolf estimates from the same state, checks
trace preservation and checks a variance against its generating distribution.
One local run used **2,326,528 bytes (2.22 MiB) peak RSS** including the
generator. A dense copy of all observations would occupy 122.07 MiB. State
grows quadratically with feature count, independently of the row count.

## A million nonlinear training rows

```sh
cargo build --locked --release --example kernel_stream
/usr/bin/time -l target/release/examples/kernel_stream  # macOS; use -v on Linux
```

The [random Fourier example](examples/kernel_stream.rs) trains two ridge
models on 250 batches of 4,000 uniform points in [−1, 1]². The noiseless
target is `sin(3x) cos(2z)`. One model uses the original coordinates; the
other reuses 64 seeded random features with `gamma=1`. On 10,000 fresh
points their R² scores were **0.349156** and **0.999670**, respectively.
The entire process, including generation and evaluation, used **23,248,896
bytes (22.17 MiB) peak RSS** in one local run. Storing all 64-feature rows
at once would require 488.28 MiB for the transformed values alone.

The map approximates an RBF kernel. Accuracy depends on the target, feature
count, seed and bandwidth. Exact kernel ridge would need a square training
matrix, so this example compares two streaming models instead.
