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

## Predicting in Python

The default package runs both models in Rust. This example only needs
NumPy and `sklearn_rust`. The sensor reports two quantities at each site.
Run the same query before and after observing three readings:

```python
from sklearn_rust import GaussianProcessRegressor

model = GaussianProcessRegressor(n_targets=2, optimizer=None, alpha=1.)
query = [[0.], [2.]]
_, prior = model.predict(query, return_std=True)
model.fit([[0.], [0.], [0.]], [[1., -2.]] * 3)
mean, cov = model.predict(query, return_cov=True)
print(prior[0])       # [1. 1.]
print(mean[0])        # [ 0.75 -1.5 ]
print(cov[0, 0])      # [0.25 0.25]
```

`cov[i, j, t]` relates queries `i` and `j` **within** target `t`.
There is no learned covariance between different targets. A single target
drops the last axis. For `q` queries and `t` targets, `return_std=True`
gives `q × t` numbers instead of `q × q × t`. The Rust equivalents are
[`predict_std_targets` and `predict_cov_targets`](../src/gaussian_process/prediction.rs).

Use scalar `alpha` or one variance per training row. `normalize_y=True`
standardizes each target separately; training noise then uses those
standardized units. To inspect the solve, `X_train_`, `y_train_` and
`L_` return copies on request. `alpha_` contains the solved weights.

For a custom kernel, pass scikit-learn `ConstantKernel`, `RBF`,
`WhiteKernel`, sums or products. The [binding](../python/sklearn_rust/gaussian_process.py)
converts the expression once for fitting. Parameters must be positive and
finite. An RBF can have a scale per feature with a shared pair of finite
positive bounds or `"fixed"`. Regression supports bounded optimization,
seeded restarts and evaluation of log marginal likelihood and its gradient.
Fits are sequential and copy training data. Classification uses fixed values:
set `optimizer=None` for a kernel with free parameters. Binary and one-vs-rest
classification return probabilities in `classes_` order. Only binary
classification exposes `latent_mean_and_variance` in Python.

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

## What can a tie teach us?

Suppose all `n` observations come from one location, with half answering
yes and half no. The predicted probability stays at one half. The model
gets more certain that the log odds are near zero. At the mode, each
observation contributes `p(1 − p) = 1/4` to the precision. Starting at
unit precision, the Laplace variance of the log odds is `4 / (n + 4)`.
The [Lean identity](../proofs/Kernels.lean) `laplace_balanced_variance`
checks this formula given the scaled system `(4 I + J) w = 𝟙`, where
`J` is all ones. The variance is `1 − sum(w)`.

This gives us an independent check when two libraries disagree. On the
macOS arm64 host with SciPy 1.18.1, we found nonzero entries **above**
the diagonal of some lower Cholesky factors. The lower triangle alone
reconstructed the expected system `I + J/4` to within `1e-12`. In
scikit-learn 1.10.0 the classifier uses a general solve at prediction
time, which also reads those extra entries.

| Balanced observations | Nonzero entries above diagonal | Raw reference variance | Rust and exact variance |
|---:|---:|---:|---:|
| 24 | 0 | 0.142857 | 0.142857 |
| 72 | 140 | −0.252975 | 0.052632 |
| 256 | 448 | −0.256102 | 0.015385 |

The [pinned check](../benchmarks/tests/gp_reference.rs) compares directly
when the factor is triangular. Otherwise it verifies the reconstruction
and calls SciPy's lower-triangular solve. The [binding tests](../tests/test_gaussian_process.py)
keep the 30-row probability checks unmodified. At 72 rows they remove
any upper entries from the reference factor only after verifying its
lower triangle against the independently assembled system. Regression
uses the lower triangle already. [Raw observations](reliability/runs/gp-targets-2026-12-16.txt)
include the disagreement so it can be checked on other machines.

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
queries. It checks all dual weights, likelihood and gradient, means,
standard deviations and 198,147 joint covariance entries.

A [follow-up control](profiles/gp-targets.json) compared `130c9b7` with
the shared prediction path in `5652969`, using the same two cases and
four alternating pairs. All 16 worker digests matched. Fixed-fit median
time rose from 252.64 to 254.38 ms, and optimized fit from 212.79 to
213.90 ms. The largest change in median sampled peak RSS was 0.03125 MiB.
These timings cover the existing fit and standard-deviation workloads;
the new multi-target covariance output is checked separately for accuracy.
