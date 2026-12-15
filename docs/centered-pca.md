# Can an empty row have a score?

One note contains **sun** four times, another contains **rain** three
times. We track only those two words. The note “wind” has counts `(0, 0)`.
Compressed sparse rows (CSR) store no entries for it. Yet its first
principal component score is **−0.70**.

The training mean is `(2, 1.5)`. The line through the two training
notes has unit direction `(0.8, −0.6)`. From the mean, the blank note
is `−2 × 0.8 − 1.5 × (−0.6) = −0.70` units along that direction.
Starting at the mean and moving back by 0.70 gives `(1.44, 1.92)`.
That point is **2.40** units from the origin. The score and the error
measure perpendicular sides of the same triangle.

[Play the notebook](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/blank-note.html)
or [run the Rust cells](../notebooks/blank-note.ipynb). Add blank training
notes. Which way does the line turn? In the
[3D lab](https://dmoliveira.github.io/scikit-learn-in-rust/#models/blank-note)
the height is **squared** error: at the start, the blank corner has
height `2.40² = 5.76` in data units. Compare it with the opposite corner.

## Center without filling the zeros

Subtract the training mean `μ` from each row of `X` and nearly every blank
entry can become nonzero. The [CSR solver](../src/decomposition/projection/sparse.rs)
uses the *action* of that centered matrix `A` on a vector instead:

```text
A v  = X v  − 1 (μᵀ v)
Aᵀ u = Xᵀ u − μ (sum of u)
```

The first line subtracts the same scalar from every row score. The
second subtracts one multiple of the mean from the feature totals.
Each product visits stored entries in order. For a fully stored column
with a large baseline, first shift by its first reading and use the
correspondingly shifted mean. A column containing an implicit zero
keeps zero as its origin.

The [Krylov solver](../src/krylov.rs) searches for directions of largest
variation on the smaller side. On tall data use `Aᵀ A`. On wide data
use `A Aᵀ`, then decompose the short matrix `Uᵀ A` to recover feature
directions. For small requested rank `k`, the basis has at most
`max(48, 4k + 20)` vectors. If this spans the smaller dimension, solve
the small symmetric problem directly. The fitted axes still occupy
`k × features` numbers. Asking for nearly all components can be expensive.

- **PCA on CSR** keeps `1 ≤ k < min(rows, features)`. The default keeps
  one fewer than the smaller dimension. Choose a small integer on large
  vocabularies. Dense PCA also offers variance-fraction selection.
- **TruncatedSVD** measures from zero. The same blank query scores zero
  on every axis. **SparsePCA** instead encourages zeros in the learned
  loadings. Those are three different modeling choices.
- **t-SNE** can start from centered PCA on CSR. It scales the first
  coordinate to standard deviation `1e-4` and falls back to random
  initialization below `1e-12`. For precomputed distances supply
  coordinates or use a random start.

## When should we subtract first?

Suppose the first feature has a shared baseline of `1e12`. Computing two
large dot products and subtracting them can erase a small score. The
[regression tests](../tests/decompose.rs) use a dense and a compressed
training matrix, then check queries with and without the shifted column.
For means larger in magnitude than the leading score's standard deviation,
Rust subtracts the mean **before** multiplying. If the query skips that
column, its contribution is `−μⱼ` times the loading. The remaining means
share one offset per component.

The fitted projection builds this plan on its first CSR query. Later calls
reuse it, including calls from other threads. A successful incremental
update replaces the projection and its plan. A rejected update keeps both.
The [Lean identities](../proofs/Streaming.lean) `split_projection_center`,
`sparse_centered_energy` and `blank_note_error` verify the algebra in
exact arithmetic. The numerical tests check rounding and convergence.

## How much variation did eight components keep?

On the [Reuters RCV1-v2 split](../BENCHMARKS.md#centered-pca-on-reuters-documents),
eight axes explain **3.937%** of the training variance. They retain **3.981%**
of the held-out squared distance from the training mean. This is a small
fraction of the variation in 47,236 terms. It says nothing by itself
about the accuracy of a topic classifier.

To check that second number, sum the squared scores of every test document.
Divide by the sum of `‖x − μ‖²`, computed as `‖μ‖² + Σ xⱼ(xⱼ − 2μⱼ)`
over stored entries. The maximum entrywise error in the axes' Gram matrix
relative to the identity was `7.0e-15`. Both matched experiments produced
the same model and all **6,250,120** held-out scores bit for bit.

**[Packed loadings and centered products](profiles/pca-packed.json)**
(`61647a1` → `0676e5e`). Skip the extra origin lookup when every term has
gaps, evaluate independent rows in parallel and keep each term's eight
loadings together. Both phases were faster in four of four pairs.

| Phase | Median ms, before → after | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|
| Fit 23,149 rows | 839.07 → 432.54 | 63.88 → 63.82 | 30.08 → 30.05 |
| Transform 781,265 rows | 92.66 → 52.59 | 1,014.77 → 1,014.64 | 48.00 → 47.77 |

Training had 1,757,801 stored values. A dense training copy alone would
take over 8 GiB. The much larger test split has 59,157,312 stored values,
so its CSR arrays account for most of the second peak. The score matrix
alone needs 47.7 MiB.

**[Reuse the projected training mean](profiles/pca-cached.json)**
(`97270a0` → `b076e3c`). Time 256 one-document transforms after the
batch, with the original held-out inputs and scores still resident.
The 2,048 singleton scores also matched the batch exactly.

| Phase | Median ms, before → after | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|
| Fit | 649.18 → 651.56 | 64.97 → 64.19 | 31.22 → 30.41 |
| Transform the full batch | 76.02 → 75.05 | 1,016.52 → 1,016.73 | 47.75 → 47.77 |
| Transform 256 single rows | 108.062 → 0.132 | 1,017.30 → 1,017.44 | 0.070 → 0.063 |

All four singleton pairs improved. The fit medians moved slightly against
the change and the full-batch timings were mixed. Peak RSS for single
queries rose by 0.13 MiB. Compare **within** each table: the runs have
different host load. Each number summarizes four fresh workers per build,
alternating order, four threads, seed 183 and three timed calls per worker.
RSS is sampled every 0.5 ms in a separate pass and can miss short peaks.
Apple M5 Pro, 64 GiB, macOS arm64, Rust 1.100.1.

The [independent PCA checks](../benchmarks/tests/pca_reference.rs)
compare fitted statistics, axes, whitening, dense and sparse queries
and reconstructions with scikit-learn 1.10.0 on digits and a wide
synthetic signal. The [t-SNE checks](../benchmarks/tests/geometry_reference.rs)
compare neighborhood quality on 512 digits. The Reuters timing tables
compare Rust revisions, not independent solvers.
