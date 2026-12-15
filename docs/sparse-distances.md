# Can changing units move the nearest pair?

Try **Keep tiny gaps** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Mark three points on a ruler at 0, 3 and 4. Single linkage first joins
the marks at 3 and 4. Changing the length of every unit scales the gap,
but the nearest pair stays the same.

| Unit | Actual first gap | Gap squared in `f64` | First rows joined in Rust |
|---|---:|---:|---|
| `1e-200` | `1e-200` | `0` | 1 and 2 |
| `1` | `1` | `1` | 1 and 2 |
| `1e200` | `1e200` | `∞` | 1 and 2 |

Squaring can lose the answer before a square root gets to recover it.
The [row scan](../src/metrics/pairwise/distance.rs) tries the usual
sum of squares first. If the sum is zero, subnormal or infinite, it
replays the coordinate differences with `hypot`. This also protects a
tiny difference when two enormous, equal coordinates cancel. A genuinely
unrepresentable **length** still returns an error.

## Which zeros can we skip?

Compare `(3, 0, 0)` with `(0, 0, 4)`. A dot product needs only the
intersection of the two supports: here it is zero. A distance needs
their **union**. Include the 3, skip the shared zero and include the 4.
The result is 5. A [test](../tests/hierarchy.rs) separates the entries
by more than a billion columns without creating a dense row.

Keep the same addition order, too. Start with `1²`, then add eight
copies of `(2⁻²⁷)²`. Each term is too small to change 1. Sum those eight
terms first, though, and they contribute `2⁻⁵¹`. Now even the rounded
square root changes. At a strict cut just above 1, two different orders
can yield different clusters. [Lean](../proofs/Neighbors.lean) checks
that skipping jointly absent columns preserves an ordered fold whenever
two zeros leave the accumulator unchanged. It does not assume that
floating-point addition is associative.

For `LabelPropagation` and `LabelSpreading`, a neighbor tie goes to the
earlier training row. Compare the rounded lengths: `1` and `1 + 2⁻⁵²`
have different values but their square roots both round to 1. The
[scan](../src/semi_supervised.rs) retains at most `2k` candidates per
worker and skips later ties once it knows the distance to the kth row.

## How do we check the answer?

The [reference tests](../benchmarks/tests/sparse_distance_reference.rs)
use scikit-learn 1.10.0 on **dense data in ordinary units**. Rust repeats
the experiment at scales 1, `1e200` and `1e-200`. The reference does
not accept CSR for agglomeration, and squaring the raw extreme inputs
is precisely the problem under study.

- On 256 rows, single, complete, average and Ward linkage matched every
  pair of children and the 11-cluster partition. All 255 heights per
  tree matched to relative tolerance `1e-11` after unit conversion.
- On 512 rows with 128 known labels and three classes, both 11-neighbor
  methods matched iteration counts, training labels and predictions on
  257 new rows. Training and query probabilities agreed within `1e-11`
  across all four dense/CSR combinations. [Test log](reliability/runs/sparse-distances-2026-12-16.txt).

## Does the guard slow down ordinary data?

The [matched experiment](../benchmarks/examples/sparse_distances.rs)
uses 4,096 CSR training rows with eight stored entries per row, a noisy
binary signal and seven random nuisance features. Coordinates are
binary fractions chosen so that all squared sums are exact before the
root. The wide case has 65,536 columns. The narrow case has 128 columns
and supplies its queries as dense arrays. One quarter of the training
labels are known. Each graph predicts probabilities on 2,048 independently
generated queries. Data generation, conversion and scoring are untimed.

| Operation | Median ms, before → after | Faster pairs | Peak RSS MiB | Extra RSS MiB |
|---|---:|---:|---:|---:|
| Single linkage, wide | 314.27 → 312.95 | 3/4 | 3.02 → 3.05 | 0.39 → 0.40 |
| Spreading, wide fit | 177.62 → 141.48 | 4/4 | 4.20 → 4.16 | 1.56 → 1.50 |
| CSR queries, wide | 89.90 → 70.87 | 4/4 | 4.73 → 4.39 | 0.11 → 0.11 |
| Spreading, narrow fit | 184.22 → 153.16 | 4/4 | 4.14 → 4.11 | 1.50 → 1.47 |
| Dense queries, narrow | 346.81 → 197.04 | 4/4 | 6.43 → 6.91 | 0.19 → 0.17 |

Single linkage was effectively flat. The graph now uses the same
bounded selection as dense search. A mixed scan consumes dense values
in runs between stored columns. Peak memory rose for mixed prediction
even though the increase **during** that phase was smaller. All tree,
distribution and probability digests were identical across builds.
Both classified 1,514 wide and 1,487 narrow queries correctly.

[24 workers](profiles/sparse-distances.json) compared `cb23d34` with
`b435bc9` on an Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release.
Each round reversed build and case order. Each fresh process had four
Rayon threads; the single-linkage scan is serial. The table reports
medians of four worker medians, three calls per phase after a separate
RSS pass. Sampling every 0.5 ms can miss short peaks. These are ordinary
inputs; the extreme-scale tests check correctness separately.
[Run the comparisons](../BENCHMARKS.md).

## What if distance uses a different power?

Minkowski distance raises each absolute gap to a power `p`, adds the
results and takes the `p`th root. For two equal gaps `a`, the answer is
`a × 2^(1/p)`. With `p = 1.5` and `a = 2e-240` each power rounds to
zero, even though the distance is about `3.175e-240`.

Rust handles `p = 1` by addition and `p = 2` with the Euclidean scan.
For other finite `p ≥ 1`, a zero, subnormal or overflowing sum triggers
a second calculation. Find the largest **gap** `m`, divide each gap by
`m`, compute the length in those units and multiply by `m` at the end.
Identical rows need no division. Subtract first: the shared column
`f64::MAX` in the [regression test](../tests/hierarchy.rs) contributes
nothing. [Lean](../proofs/Neighbors.lean) checks how a common factor
passes through an exact sum of integer powers.

The [geometry checks](../benchmarks/tests/geometry_reference.rs) compare
average linkage against scikit-learn on precomputed distances in ordinary
units for powers 1, 1.5, 3 and 7. At scales `1e-240`, 1 and `1e240` both
Rust layouts reproduce the 255 merges, their rescaled heights and the
seven-cluster labels.

## Why compare a t-SNE map before drawing it?

Two questions need different checks. Are the **inputs** to the optimizer
identical? And does the **result** preserve neighborhoods?

- With the same Rust settings and starting coordinates, compare the
  neighbor probabilities first. A change as small as `4.34e-19` in two
  entries was enough to change all 80 coordinates in a 40-row Barnes–Hut
  example. Adding random jitter to every entry fills even the zeros.
  The [test](../tests/test_tsne.py) also masks entries **after** adding
  jitter to exercise real gaps. Both exact and Barnes–Hut maps now agree
  across layouts, including loss and iteration count.
- With different implementations, axes can rotate or flip and the search
  can find a different solution. Compare the probabilities within the
  reference's rounding tolerance, then use the same scorer for both
  maps. On 512 handwritten digits, trustworthiness at ten neighbors
  penalizes points that look close in two dimensions but were far apart
  in the original 64 pixels. The threshold is 0.95, with a maximum drop
  of 0.03 from the reference. The [digit checks](../benchmarks/tests/geometry_reference.rs)
  cover both random starts and the default [centered PCA start](centered-pca.md).
  Dense full SVD and the compressed solver can differ by a few bits, so
  use explicit common starting coordinates when testing layout equality.

Try **Compare two maps** in the playbook. Then run the
[million-column control](../BENCHMARKS.md#a-t-sne-map-of-sparse-rows)
without storing a million zeros per observation. Scaling ordinary gaps
is a useful check for clustering. t-SNE's entropy search still uses
squared distance differences, which must be representable.
