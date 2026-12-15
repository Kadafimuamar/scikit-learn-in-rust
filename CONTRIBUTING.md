# Contributing

Pick a model in the [inventory](docs/estimators.json). Start with a small
example where you know what should happen. Add a failure case or an independent
reference comparison. Keep commits focused on one feature.

If you’re new here, a small example, a clearer explanation or a reproducible
counterexample is a useful contribution. Check the
[open issues](https://github.com/dmoliveira/scikit-learn-in-rust/issues)
and leave a short note about what you’re trying so others can coordinate.
For an experiment, name the question, the baseline and what would count
as an improvement before running the comparison.

## Local checks

Use stable Rust and system OpenBLAS for `full`. All project commands are
Rust binaries. `cargo ml --help` lists the [CSV commands](cli/src) and
`cargo xtask --help` lists the commands in [tools/src](tools/src).
Install [elan](https://github.com/leanprover/elan) for the pinned Lean proofs.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --exclude sklearn-rust-python --all-targets --all-features -- -D warnings
cargo test --locked
cargo test --locked --features full,serde
cargo test --locked -p sklearn-cli
cargo test --locked -p sklearn-bench
cargo xtask catalog
cargo xtask terrain
cargo xtask proofs
```

`cargo xtask proofs` runs `lake build` with the project's pinned Lean
toolchain and checks the [evidence dashboard](docs/reliability/README.md),
including the links from estimators to theorem declarations.

`cargo xtask catalog` checks both feature sets by compiling external imports.
It builds `full` to populate Cargo's offline cache. Use `--write`
to update the source and binding flags in the pinned inventory, including
after changing `__all__`. Keep the README totals synchronized. A matching
import is a first check; compare behavior before claiming equivalence.
For clusters, compare partitions rather than IDs.

The optional Python reference suite checks the inventory against upstream
discovery, runs the Python lesson snippets and compares numerical behavior:

```sh
uv venv --python 3.12
uv pip install . pytest scikit-learn==1.10.0 'numpy>=2.3,<2.4'
uv run --no-project pytest -q tests
```

## Bounded input regressions

The [input cases](tests/input_fuzz.rs) enumerate small CSR layouts and
classification outcomes, check failed updates, and truncate checkpoints
at every byte. The [IDX tests](benchmarks/src/real/idx.rs) exercise
compressed streams in memory. Run them offline after caching dependencies:

```sh
cargo test --locked --offline -j 2 --features serde --test input_fuzz
cargo test --locked --offline -j 2 -p sklearn-bench --bin sklearn-bench compressed_idx
```

Minimize new failures to an explicit input or fixed seed. Keep the regression
in the ordinary test suite so CI never needs a public dataset.

## Compare Rust and scikit-learn

`cargo xtask reference` runs the opt-in Rust comparison tests serially using
the pinned benchmark environment. Use `cargo xtask reference solver_reference`
to run just the [linear solver checks](docs/solver-stress.md). The runner uses
`uv` to install the reference packages and PyO3 to call the upstream models.

With `uv` installed, `cargo xtask benchmark all --quick --repeats 2` runs the
seven paired experiments on small inputs. The [integration test](tools/tests/benchmarks.rs)
runs that command and checks numerical agreement and report contents without
setting timing thresholds:

```sh
cargo test --locked -p xtask --test benchmarks -- --ignored
```

For a new public snapshot, run `cargo xtask benchmark all --publish` on an
otherwise idle machine. Review the generated tables, CSV and JSON under
`docs/benchmarks/` and update the [benchmark guide](BENCHMARKS.md).
Keep early performance results out of the main README. Staging uses this saved run, so CI and
local previews show the same measurements.

## Try one streaming experiment

Start with the [36-reading traffic exercise](docs/streams/README.md#try-your-own-csv).
The data is in the checkout. Try to predict the next value without
learning from it first:

```sh
cargo ml forecast cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180
cargo xtask streams scorecard
```

The first command uses only the order and measurement times in the small
CSV. The second replays all three sources with the original issue times.
Pick one row of the scorecard. Can you explain its answer count? For
example, an update can train the model during warm-up without earning
a score.

| What changed? | Focused check |
|---|---|
| Forecast timing or scoring | `cargo test --locked -p sklearn-bench --bin sklearn-bench streams::` |
| CSV parsing or restart | `cargo test --locked -p sklearn-cli --test stream_series` |
| A study or its archived evidence | `cargo xtask streams verify` |
| Agreement with scikit-learn | `cargo xtask reference stream_reference` |

For a speed change, [save a before/after pair](benchmarks/fixtures/README.md)
using identical observations. Share the commands, revision, thread count,
score differences and slower cases too. Timings in a replay belong to
the recording host; use `streams bench` to measure your checkout.
New observations and multi-hour trials are opt-in.

## Preview the playbook

```sh
cargo xtask site
cargo xtask lessons
cargo xtask serve 8000
```

Visit `http://127.0.0.1:8000/`. Staging builds the Rust API, checks every
estimator link, runs the visual notebooks and caches the Three.js archive
under `target/`. The Rust builder checks the SHA-512 pin in `package-lock.json`
before extracting just two browser modules and their MIT license. It runs
`examples/forest_surface.rs` to export tree splits and leaf values for the forest
and gradient boosting labs, plus the winning bins and scores at seven probes
for every signed voting weight. `examples/kernel_surfaces.rs` exports RBF coefficients
for kernel ridge and kernel PCA, plus the graph distributions and an
independent prediction for the label spreading lab at each slider setting.
`examples/imputation_surface.rs` supplies the partial observations and five
reference queries per setting of the KNN imputation lab.
`examples/uncertainty_surface.rs` exports the Bayesian ridge posterior and
five independent standard deviation checks per set of training pairs.
`examples/validation_surfaces.rs` trains the ridge, logistic and quantile
labs. Its leave-one-out probes refit on the other 16 rows to check the
deleted residuals independently of the fast solver.
`examples/online_surfaces.rs` exports successive SGD updates, novelty scores,
an ICA filter and sensor likelihoods. The browser checks each slider position
against predictions from the corresponding fitted Rust model.
`examples/nonnegative_surfaces.rs` fits a spectrogram at four ranks and
updates a pickup map at 21 memory settings. Its probes use the complete
Rust reconstructions to check the compact factors used by Three.js.
It also exports topic proportions for 289 notes at each prior setting;
the browser checks entropy against both posterior columns in Rust.
`examples/sparse_surfaces.rs` learns five image patterns and fits sparse
principal axes to 1,089 temperature sensors. The browser combines the
atoms and expands the nonzero loadings, checking each slider setting.
`examples/marginal_surfaces.rs` fits delivery quantiles and a rainfall
power map. The viewer recomputes the ranks and transformed heights from
the landmarks and exponent, then checks them against Rust predictions.
`examples/feature_surfaces.rs` fits terrain bands, hourly and weekly spline
bases, and café target means. Browser probes check bucket boundaries, cycle
wrapping and prior smoothing at every slider setting.

`cargo xtask lessons` drives Chrome directly, checks desktop and mobile layouts,
animation controls, chart frames, notebook downloads, the WebGL-free fallback
and PNG exports, then compiles and runs the rendered Rust snippets.
Set `CHROME_PATH` if Chrome or Chromium is outside the default
location. Use `cargo xtask live` to compare the published site with the checkout.

`cargo xtask figures` exports all default PNGs and WebP previews into
`target/figures`. Pass model IDs to render a subset. `cargo xtask cover`
renders the README banner there. To publish new art, run:

```sh
cargo xtask figures --write kernel-ridge kernel-pca
cargo xtask cover --write
cargo xtask terrain --write
cargo xtask site
```

The bundled Space Grotesk and IBM Plex Mono fonts are distributed under the
[Space Grotesk](docs/space-OFL.txt) and [Plex](docs/plex-OFL.txt) OFL licenses.

### Edit a visual notebook

Edit the `.ipynb` cells in [notebooks](notebooks/README.md). Keep a single
question, three steps and one experiment. Build a `frames` vector of
`sklearn_notebooks::Chart` values and call `.show()` on the settings to
save. Use `cargo xtask notebooks --write` to refresh the inline SVGs and
stdout, then `cargo xtask site` to preview. The default `cargo xtask notebooks`
checks saved outputs and writes the readers and frame data to `target/notebooks`.

The Rust runner compiles each notebook's cells in sequence in a downstream
crate, replacing the Evcxr `:dep` line with a local Cargo dependency. Give
variables shared across cells explicit types and check **Run All** in a fresh
Rust kernel: Evcxr infers types one cell at a time. Register new books in
`tools/src/notebooks.rs` and add a matching card in `docs/index.html`.
