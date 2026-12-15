# Native multilayer perceptrons

`neural_network::{MLPClassifier, MLPRegressor}` provide dense, native Rust
estimators. They accept finite, nonempty `Matrix` inputs and, respectively,
integer `Labels` or a single finite `Vector` target. The classifier uses
softmax cross-entropy, including for binary problems, with columns ordered by
the sorted class labels. The regressor uses half squared error. Feature scaling
is strongly recommended.

`MlpOptions::default()` uses one 100-unit ReLU hidden layer, L2 `alpha=0.0001`,
constant SGD `learning_rate=0.001`, `batch_size=200`, `max_iter=200`,
`tol=Some(0.0001)`, `n_iter_no_change=10`, `shuffle=true`, and `seed=0`.
Hidden activations can be `Identity`, `Logistic`, `Tanh`, or `Relu`; an empty
hidden-layer vector produces a linear output model. The final layer is linear
for regression and softmax for classification. Glorot uniform initialization
uses MT19937; logistic hidden activation uses the smaller logistic bound.
Biases are initialized uniformly as well and are not regularized.

With `shuffle=true` each epoch shuffles row indices, then processes chunks of at most
`batch_size`; the last chunk may be shorter. Each batch gradient averages its
data loss and adds `alpha / batch_size` times the weights. The recorded epoch
loss is the full-data mean plus `alpha * sum(weights²) / (2 * n_samples)`.
An epoch stalls when its loss exceeds the best loss minus `tol`; any other
epoch resets the count, so a tie with `tol=0` is not a stall. As in
scikit-learn, training stops once more than `n_iter_no_change` consecutive
epochs stall. Set `tol=None` for exactly `max_iter` epochs. `loss_curve()`
records post-update full-data losses. scikit-learn's `loss_curve_` starts
from the initial parameters instead, so its stopping epoch can be one later.

`fit` starts from scratch. Calling `warm_start` on a fitted model runs up to
another `max_iter` epochs with the original options, retaining parameters,
random state, best loss and stopping counter. With stopping disabled, two
continuations reproduce one uninterrupted run. Classifier continuation permits
subsets of the original classes but rejects new classes; feature width must
remain unchanged. Failed continuation does not modify the fit.

Run `cargo run --locked --example mlp_comparison` for a small regression and
classification comparison on the same input. Compare its predictions and
probabilities against a separately configured scikit-learn model if desired.
Numerical parity is not promised: this implementation only provides constant
minibatch SGD, no momentum, Adam, LBFGS, early validation split, sample weights,
multilabel classification or multi-output regression. In particular, its
binary classifier has two softmax outputs rather than one logistic output.

## Can we avoid another copy of all the pixels?

Run `cargo xtask reference rbm_reference` for three small comparisons,
including the persistent Bernoulli RBM. For full images, follow the
[download guide](../BENCHMARKS.md) and run:

```sh
cargo xtask benchmark mnist-mlp --repeats 3
cargo xtask benchmark fashion-mnist-mlp --repeats 3
```

Both engines used seed 42, 32 ReLU units, 128-row batches, constant
learning rate 0.05, L2 0.0001, zero momentum, three ordered epochs and
one thread. The fixed epoch cap can produce a convergence warning. Each
fit saw 60,000 rows of 784 normalized pixels. All 10,000 predicted labels
per dataset agreed with scikit-learn 1.10.0 on this run.

| Data | Accuracy | Macro F1 | Fit ms, Rust / scikit-learn | Prediction ms | Fit peak MiB | Extra fit MiB |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 0.922 | 0.92096 | 806 / 190 | 14.09 / 3.83 | 372.67 / 478.59 | 6.16 / 7.86 |
| Fashion-MNIST | 0.829 | 0.82768 | 685 / 194 | 17.51 / 3.99 | 372.36 / 477.66 | 5.84 / 7.67 |

The first Rust version cloned the full input and computed unused gradients
to record each epoch's loss. The pixel copy alone cost 359 MiB. Borrowing
ordered row slices and evaluating the final weights one batch at a time
reduced measured extra fit RSS from 409 MiB to about 6 MiB. Targets are
still stored as a dense class indicator matrix. These are local M5 Pro
measurements with profiled warm-ups; expect different timings on other
machines or when changing the optimizer or batch order.

Raw trials (JSON): MNIST [before](reliability/runs/mnist-mlp-before.json) /
[after](reliability/runs/mnist-mlp.json), Fashion-MNIST
[before](reliability/runs/fashion-mnist-mlp-before.json) /
[after](reliability/runs/fashion-mnist-mlp.json).
