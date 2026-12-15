# Does measuring twice halve uncertainty?

A sensor at position zero reads **+1**. Imagine we expect a signal
near zero, with variance one. The sensor adds independent noise with
variance one. We give the reading and our initial estimate equal weight:
the estimated signal is **0.5**.

What if the next reading is also +1? The precision (inverse variance)
starts at one. Each independent reading adds one. After `n` readings,
the signal at the sensor has mean `n / (n + 1)` and standard deviation
`1 / √(n + 1)`.

| Readings | Mean | Signal standard deviation |
|---:|---:|---:|
| 1 | 0.500 | 0.707 |
| 2 | 0.667 | 0.577 |
| 7 | 0.875 | 0.354 |

Halving the standard deviation takes **four times the precision**.
That means seven readings in total. A future sensor reading adds another
unit of variance, so its standard deviation after seven readings is
`√(1 + 1/8) ≈ 1.061`. Copying a stored reading would count the same
noise twice.

[Play the notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/repeat-sensor.html)
or [run the Rust cells](../notebooks/repeat-sensor.ipynb). Then check the
[3D surface](https://dmoliveira.github.io/scikit-learn-in-rust/#models/repeat-sensor).
With fixed unit amplitude and length scale, the radial basis function
(RBF) gives a location at distance
`d` similarity `k = exp(−d² / 2)`. Its signal variance is
`1 − k² n / (1 + n)`. At distance two, even infinitely many readings
at the center leave the standard deviation above 0.99.

## When does the kernel change?

The example fixes the kernel with `optimize: false` in Rust or
`optimizer=None` in Python. In scikit-learn 1.10 and in Rust, omitting
the regression kernel starts at `ConstantKernel(1) * RBF(1)` with two
free parameters. The default fit learns both from the data. On the
[nine-row example](../benchmarks/tests/gp_reference.rs) with `alpha=0.025`,
the fitted log parameters are approximately `(2.874, 0.746)`. Disabling
optimization leaves them at `(0, 0)` and saves the cost of the search.
An explicitly fixed kernel has no free parameters at all.
The classifier still uses a fixed kernel by default.

## One training factor, several questions

For the general case, let `K` be the training covariance including the
noise on its diagonal. Compute a lower triangular matrix `L` with
`K = L Lᵀ` (the Cholesky factorization). Follow the
[regression code](../src/gaussian_process/posterior.rs) with one target
column `y` and a query covariance vector `k`:

1. Solve `L v = y`, then `Lᵀ a = v`. The query mean is `kᵀ a`.
2. Score the training data. The quadratic penalty `yᵀ a` equals `vᵀ v`.
   The log determinant of `K` is twice the sum of the logs of the
   diagonal of `L`. Each target uses this same determinant.
3. Solve `L w = k`. Subtract `wᵀ w` from the prior variance for that
   query. For joint covariance, subtract the dot products for all pairs.

`alpha` supplies training noise. A white-noise kernel also contributes
to the prior variance of a new observation. With `normalize_y`, the solve
uses standardized targets; the returned covariance uses their original
units squared.

During optimization a trial can fail, including when its matrix is
singular. The [bounded line search](../src/lbfgs.rs) keeps the factor and
weights together with the accepted score. Rejecting the last trial
leaves the previous fit available. Each restart competes on its accepted
likelihood. The winner supplies the prediction factor directly. This
can retain an incumbent and a trial factor during optimization; no list
of factors grows with the number of restarts.

The [Lean proofs](../proofs/Kernels.lean) `gp_factor_energy`,
`gp_repeat_variance` and `gp_variance_square` check the exact identities
given the solves. They do not prove a floating-point factorization or
optimizer convergence. See also Rasmussen & Williams,
[*Gaussian Processes for Machine Learning*, §2.2](https://gaussianprocess.org/gpml/chapters/RW2.pdf).

## Measurements

[Reproduce](../BENCHMARKS.md#gaussian-process-factors) ·
[Raw timings and hashes](profiles/gp-reuse.json) ·
[Worker and input generator](../benchmarks/examples/gp_factors.rs)

Compare Rust `116eba4` with `130c9b7` on Apple M5 Pro, 64 GiB,
macOS arm64, Rust 1.100.1, one thread. Four alternating pairs per case,
three timed trials per phase in each fresh process. Tables show medians
across workers. RSS uses a separate first call sampled every 0.5 ms;
short-lived peaks can be missed. Peak includes memory still resident
from previous phases. Extra is the increase from the start of the phase.

**Fixed RBF** · 2,048 rows, three features, length scale 0.75, one target,
training noise variance 0.01. A single dense training matrix takes 32 MiB.
Reusing its buffer and keeping the triangular factor in the solver's layout
also avoids a fresh 32 MiB copy for each uncertainty query.

| Phase | Median ms, before → after | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|
| Fit | 542.99 → 254.35 | 194.41 → 34.30 | 192.36 → 32.23 |
| 257 queries | 92.44 → 79.51 | 214.80 → 38.56 | 20.35 → 4.22 |
| One query | 11.395 → 0.312 | 214.91 → 38.64 | 0.070 → 0.047 |

**Fitted RBF** · 384 rows, two normalized targets, per-row noise, three
starts including two random restarts, scale in `[0.25, 3]`, at most five
steps per start. This measures a bounded search. Most of the work is
still in gradient evaluations, each at a new candidate kernel.

| Phase | Median ms, before → after | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|
| Fit | 226.05 → 213.01 | 8.97 → 7.84 | 6.98 → 5.84 |
| 257 queries | 3.389 → 3.185 | 10.10 → 8.13 | 0.453 → 0.188 |
| One query | 0.111 → 0.014 | 10.19 → 8.22 | 0.063 → 0.047 |

All 24 paired phase timings and sampled peaks were lower. All 16 workers
matched their case's input, parameter, likelihood, weight and prediction
digest, including fixed-fit covariance. The training and query seeds
were 171 and 172. Held-out RMSE was 0.0590 in the fixed case and
0.0619 and 0.0981 for the two targets in the fitted case.

The [independent checks](../benchmarks/tests/gp_reference.rs) compare with
scikit-learn 1.10.0. The larger fixture uses 512 training rows, two
features, three targets including a constant, unequal noise and 257
queries. It checks all dual weights, likelihood and gradient, means and
standard deviations. Smaller cases cover joint covariance, optimized
scale and binary and multiclass Laplace classification.
