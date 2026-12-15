# Reliability evidence inputs

`curated.json` is an explicit allowlist keyed by the same `module` and `name`
as `../estimators.json`. Each estimator may contain:

| Field | Meaning |
|---|---|
| `source` | Optional repository-relative source paths. By default the same Rust declaration scan as `catalog` links core definitions. |
| `tests` | Repository-relative test file paths. A test-file link is not a test result. |
| `theorems` | Objects with a Lean `path`, exact declaration `name` and plain-language `scope`. The validator checks the declaration text. Run `cargo xtask proofs` to build the proofs and validate the dashboard together. |
| `benchmarks` | Objects with the exact `case` identifier from a report. Optional `report` selects an archived `docs/reliability/runs/<name>.json`; when omitted it uses `../benchmarks/report.json`. Include `revision` for a matched before/after comparison. The report's estimator name must match the inventory entry. |
| `checks` | Dated outcomes. Each requires a Rust `test` function, `status` (`passed` or `failed`), ISO date, tool/library `version`, positive `samples` (training rows), `options`, exact `cargo xtask reference SUITE` command and raw test output `report`. The test must exist in a listed suite and its result line must match the log. |

All paths are checked offline and must resolve to files inside the checkout.
Archived reports are restricted to `docs/reliability/runs/`. Benchmark
metadata (run date, runtime/reference versions, train/test/features, seed,
threads, repeats, optional training prefix, batch size and averaging option)
comes from the referenced raw report; the dashboard links it directly. The
quality table uses all recorded scores, with Rust, upstream and optional
dummy values shown alongside the output comparison. A missing
dummy is labeled “Not reported,” never inferred. Reproduction commands are
derived from the job fields; run them at the indicated commit when comparing
revisions. `--average` is emitted only when averaging is
enabled, while false is the CLI default. Full method and limitations are
documented in [`../../BENCHMARKS.md`](../../BENCHMARKS.md). Timings are
checked against the individual trials. The peak and incremental RSS include
the model worker, while shared dataset preparation runs in a separate process.

`evidence.json` is generated from the curated map, estimator inventory, and
benchmark report. Run `cargo xtask reliability --write` after editing inputs.
Run `cargo xtask reliability` to check references and confirm generated data
is current. The status counts are deliberately exclusive: an uncurated path
is `unknown`; a curated path without an explicit result is `untested`.
Take the most recent dated result for each suite and test name. Any failure
in that set means `failed`; otherwise a nonempty set means `passed`.
“Imported” counts curated paths, not positive results.

The December 14, 2026 [reference log](runs/reference-2026-12-14.txt)
records `cargo xtask reference`. A check can cover multiple estimators;
the number of paths and the number of tests are different. The named
commands rerun individual suites. Historical results document those
fixtures at that date; regenerating the index does not rerun them.
Record a fresh dated log and update the associated mappings to publish
new outcomes. See [coverage](../coverage.md) for option boundaries and
[scaling](../scaling.md) for how to read the memory measurements.

`cargo xtask reference continuation_reference` checks
[eleven estimators in eight comparisons](runs/continuation-2026-12-16.txt).
Each receives a batch under different settings. The tests compare learned
state and fresh predictions or transforms with the same sequence of calls
in scikit-learn 1.10.0. The [rain gauge example](../streams/online.md#what-survives-a-change-of-settings)
explains why replaying every row with the final settings would answer a
different question.

For `DictVectorizer`, `cargo xtask reference dictionary_reference`
checks [stored values and row boundaries](runs/dictionary-2026-12-16.txt)
on 16,385 new records. A dense comparison alone cannot distinguish an
absent key from a stored zero.

For coordinate descent, `cargo xtask reference coordinate_reference`
checks [five change-of-origin cases](runs/coordinate-2026-12-16.txt)
across four estimators. See [the three-reading example](../scaling.md#should-moving-the-zero-change-a-slope)
for the arithmetic and [the measured slope changes](../scaling.md#how-much-does-centering-cost).

For histogram boosting, reproduce the [eight comparisons](runs/histogram-2026-12-16.txt)
with `cargo xtask reference histogram_reference`. The [fourth row](../sample-weights.md#can-a-row-with-zero-weight-unlock-a-split)
explains why a masked reading can change the predictions. Lean checks the
weighted sum, the integer rank calculation and the routing of 64 queries
given the decisions at each split. The reference tests exercise floating-point
cuts, seeded draws and missing-value routing.
For Adult and Bike, `a674098` is the corrected binning control and
`b2ab6fd` changes the training loop. The earlier reports are retained
to show the effect of the cut correction on held-out predictions.
The [paired prediction study](../../BENCHMARKS.md#can-several-trees-share-a-prediction-step)
compares two Rust executables against each other on those holdouts.

For the streaming experiments, start with the [one-row checks](runs/online-2026-12-15.txt)
and the [benchmark notes](../streams/online.md). Some checks cover metrics
or order statistics rather than an estimator, so they appear in the log
without adding an import to the dashboard. The [field guide](../streams/README.md#which-readings-count)
explains when the different forecast comparisons start.

The [overnight reference and restart log](runs/streams-2026-12-15.txt)
uses the [completed recording](../streams/capture/manifest.json), including
the eight-minute gap. Here a training row is an eligible answered question:
88 for weather, 387 for traffic and 590 for bikes. The two classification
models use only the 977 transport answers. Each model sees a separate
history per feed. The [scorecard](../streams/SCORES.md) uses smaller counts
because warm-up and earlier issues train without contributing to the score.

The [traffic exercise](../streams/README.md#five-frozen-models-on-one-road)
uses the first 12 and 24 answered questions from the same small CSV.
The [five checks](runs/sensor-2026-12-15.txt) report 24 training rows:
the shorter prefix is contained in the longer one. Agreement with a
reference and lower prediction error are two different questions.
