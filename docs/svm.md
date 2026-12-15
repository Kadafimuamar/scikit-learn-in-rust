# Why update two support vectors at a time?

For the kernel SVM, write `a` and `b` for two **signed** coefficients.
An unregularized bias requires their total to stay fixed. Moving to
`a + t, b - t` preserves that total. Clip the nonnegative step to the
smaller of the room above `a` and the mass available below `b`. In
[`Kernels.smo_feasible`](../proofs/Kernels.lean), both box constraints
then hold after the update.

Twice the change in the minimized dual objective is
`(Kaa + Kbb - 2 Kab) t² - 2 gap t`, where `gap` is the difference
of the two negative gradient components. With positive curvature the
unconstrained minimum is `gap / curvature`. With zero curvature and a
positive gap, move to the bound. `Kernels.smo_change` proves the
expansion; [duplicate observations](../tests/svm_kernel.rs) exercise
the zero-curvature case in Rust. Neither identity proves convergence.

```rust
use sklearn_rust::{array, svm::SVC};
let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
let y = array![2, 7, 7, 2];
let mut svc = SVC::new(10.);
svc.options.cache_bytes = 32; // one row of four f64 entries
let fit = svc.fit(&x, &y)?;
assert!(fit.models[0].status.converged);
assert_eq!(fit.predict(&x)?, y);
# Ok::<(), sklearn_rust::Error>(())
```

Try `max_iter = 1` and inspect `status.violation` instead of assuming
the returned fit is stationary. `SVC` and `NuSVC` use pairwise models;
`SVR`, `NuSVR` and `OneClassSVM` use related dual constraints. Kernel
rows are cached within `cache_bytes` (default 8 MiB); too small a budget
streams values. This excludes model storage and linear-sized solver state.
Precomputed kernels require the caller to supply the Gram matrix.
`LinearSVC` and `LinearSVR` instead optimize one coordinate at a time and
regularize the synthetic intercept feature. All seven accept dense and
CSR input. Kernel probability calibration and the full libsvm/liblinear
option sets are outside this implementation.

## What if the curve bends down?

[Play the two-row notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/sigmoid-step.html)
or [rotate the fitted scores](https://dmoliveira.github.io/scikit-learn-in-rust/#models/sigmoid-step).
At ν = 0.5 the two rows share one unit of dual weight. Start with all of it
on A = (2, 0). How much should move to B = (1, 0)?

```rust
use sklearn_rust::{array, svm::{Kernel, OneClassSVM}};
let rows = array![[2., 0.], [1., 0.]];
let kernel = Kernel::Sigmoid { gamma: 0.5, coef0: 0. };
let k = kernel.gram(&rows)?;
let bend = k[[0, 0]] + k[[1, 1]] - 2. * k[[0, 1]];
assert!(bend < 0.);
let fit = OneClassSVM::new(0.5).with_kernel(kernel).fit(&rows)?;
assert_eq!(fit.model.status.n_iter, 1);
assert_eq!(fit.model.support, [1]); // Only B has a nonzero coefficient.
assert_eq!(fit.model.dual_coef, array![1.]);
# Ok::<(), sklearn_rust::Error>(())
```

Here the cost starts downhill and bends down further. Skipping this pair
would leave the scores unchanged and could select the same pair forever.
Take the whole feasible step. With B = (1, 2) the curve instead bends up
and reaches its minimum after moving about 47.4% of the weight.
[`Kernels.smo_downhill_endpoint`](../proofs/Kernels.lean) proves the strict
decrease for nonpositive curvature and a positive gap in exact integer
arithmetic. It does not cover floating-point rounding or global optimality.

The [sigmoid solver](../src/svm/smo/sigmoid.rs) ranks candidates by predicted
decrease. Training rows use `f32` values, while the diagonal for choosing a
step, the running gradient and predictions use `f64`. Near a joint bound,
even a rounding residue can turn a zero coefficient into a free one and
change the offset. The solver adds the old coefficients **before**
clipping. If that rounded sum exceeds the receiving cap, the other
coefficient keeps the difference, even when it is just one rounding unit.

For this potentially nonconvex kernel, `status.converged` means the largest
first-order violation is below tolerance. An iteration budget of zero
returns the initial feasible coefficients and their scores. The optional
`full` Python binding uses this solver for `OneClassSVM(kernel="sigmoid")`.
`max_iter=-1` selects Rust's 100,000-update ceiling. Reaching an explicit
budget, including zero, sets `fit_status_ = 1` and emits a `RuntimeWarning`;
`n_iter_` counts updates. The native solver scans the full working set
regardless of the Python `shrinking` option. The other Python one-class
kernels use the backend solver.

The [reference tests](../benchmarks/tests/svm_reference.rs) check the six
datasets from [@wevonosky’s report](https://github.com/dmoliveira/scikit-learn-in-rust/issues/168),
including support indices, coefficients, offsets, scores, labels and update
counts. A separate fit uses 1,024 generated training rows and 512 independent
queries. [Binding tests](../tests/test_full_parity.py) also stop midway through
the circles fit to compare the path, not just the final labels.

```sh
cargo test --locked --test svm_linear --test svm_kernel --test svm_one_class --test svm_nu
cargo xtask reference svm_reference
```

## How much should we cache?

At 8,192 rows a square `f64` kernel would take 512 MiB. The solver
needs only a few rows at a time. Two observations make that practical:

1. The initial nonzero coefficients occupy a prefix. If those rows
   cannot all fit in cache, visit each pair in the prefix once. Use the
   same value for both scores, accumulating each score in row order.
   [`Kernels.smo_triangle_score`](../proofs/Kernels.lean) shows why this
   works for a symmetric kernel without assuming addition is associative.
2. Many pair steps move both coefficients to a bound. In a large fit
   those rows may never be selected again. Stream the first selection,
   cache a row on its second selection, and recycle the least recently
   used row when the budget is full. A row selected exactly twice then
   costs two evaluations. For smaller fits the initial rows warm the cache.

The [first experiment](profiles/sigmoid-triangle.json) compared the bounded
solver (`269e8c7`) with packed dense dot products, `f32` cache entries and
the triangular initialization (`607f4f8`). All 16 matched fits were faster,
but at 32 features the cached fit's peak RSS rose from 13.14 to 13.67 MiB.
Half-sized entries let twice as many rows fit in the same budget.

The [second experiment](profiles/sigmoid-reuse.json) compares the original
bounded solver to the version that waits for reuse (`e5df047`). These are
Rust-to-Rust comparisons. Each cell shows the median of four fresh-worker
medians, before → after. Scoring covers 512 new readings.

| Features | Cache budget | Fit, ms | Score, ms | Fit peak RSS, MiB |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 668.86 → 437.19 | 22.92 → 18.88 | 3.55 → 3.55 |
| 8 | 8 MiB | 698.95 → 416.43 | 25.00 → 18.05 | 11.51 → 4.10 |
| 32 | 0 | 1496.12 → 662.14 | 45.74 → 24.91 | 5.70 → 5.72 |
| 32 | 8 MiB | 1643.48 → 647.59 | 47.10 → 23.39 | 13.13 → 5.69 |

Fit and scoring times fell in all 16 pairs. With caching, fit peak RSS
fell in all eight pairs. With no cache, peak RSS changed by less than
0.03 MiB at either width. The archived runs include a slow 2,444 ms
baseline fit in round two and drift across rounds. Compare paired builds
within each experiment. The worker hashes cover the executables; a separate
digest checks the iteration count, intercept, ordered supports, coefficients
and all 512 scores bit for bit. Both cache settings and all three experiments
agreed at each width. The 8- and 32-column fits took 2,075 and 2,014 steps
and marked 259 and 272 queries outside. The synthetic rows have no ground
truth for anomalies.

**What did waiting for reuse buy on its own?** A [direct comparison](profiles/sigmoid-admission.json)
of `607f4f8` and `e5df047` found a memory saving with a small time cost.
With the 8 MiB cache, peak fit RSS fell in eight of eight pairs: 11.58 →
4.11 MiB at 8 features and 13.67 → 5.73 MiB at 32. Median fit times rose
from 402.26 to 404.94 ms and 581.82 to 588.75 ms respectively. At 32
features all four cached fits were slower. Scoring also varied: 21.39 →
22.03 ms with the cache and 20.68 → 21.80 ms without it, even though
scoring never consults the training cache. The large speedup in the table
comes from the earlier changes.

Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release, one thread. Each
worker profiles RSS separately, then times three calls. The runner reverses
case and build order each round. Training and query values are uniform in
`[0, 1)` with independent seeds 42 and 43; ν = 0.5 and γ = 1 / width.
Run the first command at `269e8c7` (or `607f4f8` to isolate cache admission),
then the second at the desired revision, using the same worker path and a
new report path.

```sh
cargo run --release --locked -p sklearn-bench --example sigmoid -- \
  --save-worker target/sigmoid-control
cargo run --release --locked -p sklearn-bench --example sigmoid -- \
  --baseline target/sigmoid-control --rows 8192 --threads 1 \
  --rounds 4 --repeats 3 --output target/sigmoid-pairs.json
```
