# Which features survive?

In **Test many features** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook),
three columns count words. A χ² test asks whether each word occurs in
the two classes in the proportions expected under independence. The
second word has a p-value near 0.0253. Should we keep it at α = 0.05?

| Rule | Decision | Keep the second word? |
|---|---|---|
| `SelectFpr` | Test each word separately: `p < 0.05`. | Yes |
| `SelectFwe` | Bonferroni: `p < 0.05 / 3`. | No |
| `SelectFdr` | Find the last passing rank. Rank two passes `p ≤ (0.05 / 3) × 2`. | Yes |

Bonferroni controls the probability of making **any** false discovery.
The Benjamini–Hochberg step-up rule targets the expected proportion
of false discoveries among the discoveries, counting that proportion
as zero if none are made. The usual guarantee assumes valid p-values
and independent tests or suitable positive dependence. Neither rule
tells you the probability that one particular word is useful. Compare
predictive performance on held-out data and fit the mask inside each fold.

## Can the first rank fail but the first word survive?

Consider four tests with p-values `[0.02, NaN, 0.04, 0.02]`. The undefined
test can never qualify but still counts toward the family size. In
increasing order the first 0.02 exceeds 0.0125. The **second** 0.02 passes
0.025, admitting both. The last finite value, 0.04, misses 0.0375.
Return columns `[0, 3]` in their original order.

Try the [animated Rust notebook](../notebooks/select-fdr.ipynb) with
five sensor tests. At 5%, S1 and S3 both pass with p-values of 0.018.
Compare the two marked points in the
[3D lab](https://dmoliveira.github.io/scikit-learn-in-rust/#models/select-fdr).
At the second point only S3’s p-value rises, to 0.043. Now neither
passes. The height is the fraction of all five tests kept.
For each setting, the five cutoffs split each axis into at most six
intervals. [Rust](../examples/feature_surfaces.rs) needs only 36 pairs
of representatives to describe the whole surface. The `fdr_bin_counts`
proof shows why moving a p-value up to an inclusive interval endpoint
leaves the counts unchanged.

The [Rust rule](../src/feature_selection/univariate.rs) can reach the
same result without sorting:

1. Start at the largest possible rank, four. Count values at most
   `(0.05 / 4) × 4`. Three qualify.
2. At rank three, count again at 0.0375. Two qualify.
3. At rank two, the count is still two. Stop.

If rank `r` passes, at least `r` values meet its cutoff. Every larger
rank has a cutoff at least as high. Counting at a larger rank therefore
cannot drop us below `r`. [Lean](../proofs/Streaming.lean) verifies this
step for nondecreasing cutoffs. A carefully spaced staircase can lose
just one candidate per pass. After eight passes, Rust sorts only those
still eligible, bounding worst-case work by `O(m log m)` for `m` tests.

**Order matters in floating point.** With `[0.01, 0.02, 0.05000000000000001]`,
`(0.05 × 3) / 3` admits the final value. The pinned rule divides first:
`(0.05 / 3) × 3` gives 0.05. Equality passes, but the next representable
value does not. The [pinned comparisons](../benchmarks/tests/univariate_reference.rs)
isolate that decision from the score function. They also check χ² fits
on 4,097 training rows and all 5,003 held-out rows with 37 count features,
three classes, dense and CSR storage.

## What does counting save?

The [wide experiment](../benchmarks/examples/select_fdr.rs) uses two
million tests, α = 0.05 and seed 1701. Every 113th p-value is undefined.
Otherwise draw a uniform value in `[0, 1)` and multiply it by `1e-6`
at the indicated stride. This measures selection, **not** statistical
power or the cost of computing the p-values.

| Small values every | Retained | Selection (ms) | Paired speedup | Extra RSS (MiB) |
|---:|---:|---:|---:|---:|
| 128 columns | 16,294 | 77.856 → 3.559 | 21.52× | 45.86 → 30.72 |
| 2 columns | 1,016,297 | 89.973 → 4.380 | 21.36× | 45.86 → 38.36 |

[Measurements](profiles/select-fdr.json) compare `3b524b7` and `eca9075`
on an Apple M5 Pro, macOS arm64, Rust 1.100.1 release, one thread.
Each case used six alternating pairs of fresh workers. Times are medians
of seven-call worker medians; speedups are medians of within-pair ratios.
The separate RSS pass includes both owned input vectors. Time and peak
RSS fell in all 12 pairs. Every selected index agreed with an independent
full sort. [Run the comparison](../BENCHMARKS.md).

A [second comparison](profiles/fdr-validation.json) checks the shared
p-value validation change in `05df6f8` against `eca9075`. It reduced
selection from 3.208 to 2.565 ms and from 3.978 to 2.936 ms, faster in
12/12 pairs. Extra RSS was unchanged; median process peaks rose by
0.031 MiB. The ordered index digests matched the first experiment.

## Which sensors win a tie?

Suppose five sensors have scores `[4, 4, 1, 4, 0]`. Three are tied
for first. Play **Break a score tie** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook)
to project a new row with each rule.

| Rule | How the pinned implementation fills two places | Zero-based indices |
|---|---|---|
| `SelectKBest(2)` | Take the last two entries of a stable ascending sort. Later ties win. | `[1, 3]` |
| `SelectPercentile(40)` | Take scores above the 60th percentile, then fill at the cutoff from the left. Earlier ties win. | `[0, 1]` |

Both report indices in input order. These are the observed rules of
scikit-learn 1.10.0, not a guarantee across versions. Neither tie policy
identifies the better sensor. The [score-only checks](../benchmarks/tests/rank_reference.rs)
also test equal signed zeros and NaNs, which rank like the smallest
finite `f64` without rewriting the fitted scores.

**Percentages can surprise you.** At 25% of `[1, 2]` the cutoff is 1.75.
One feature lies above it. Replace 2 with the next representable number
after 1. Interpolation now rounds onto that number. There are no scores
above it and `floor(2 × 0.25)` leaves no room for a tie. The result is
empty. Use top-k when the number of columns is a hard constraint.

## What does selecting two million scores cost?

The [experiment](../benchmarks/examples/rank_selection.rs) uses seed
1702. Each score is a uniform draw in `[0, 1)` or the same draw grouped
into 64 bins. Every 113th score is missing. Each worker checks the
ordered output against a stable full sort **after** measuring. The
scores and placeholder p-values are copied outside the timer, inside
the memory pass. These are selector costs, not times to fit a score
function or a downstream estimator.

| Scores | Rule | Selection (ms) | Paired speedup | Extra RSS (MiB) |
|---|---|---:|---:|---:|
| Continuous | Best 10 | 4.453 → 0.944 | 4.69× | 45.88 → 30.61 |
| 64 bins | Best 10 | 4.376 → 0.949 | 4.61× | 45.88 → 30.61 |
| Continuous | Best 200,000 | 6.177 → 3.755 | 1.65× | 45.88 → 38.30 |
| 64 bins | Best 200,000 | 6.263 → 3.871 | 1.57× | 45.88 → 38.30 |
| Continuous | Top 10% | 140.875 → 3.549 | 40.77× | 53.53 → 47.45 |
| 64 bins | Top 10% | 94.730 → 3.722 | 25.26× | 53.53 → 47.45 |

[Final measurements](profiles/rank-mask.json) compare `49ccd23` to
`05df6f8` on the same host and with the same six-pair protocol as above.
Time and peak RSS fell in all 36 pairs. Continuous scores gave the same
200,000 columns for both rules. With 64 bins the counts still matched
but the selected indices differed, just as in the five-sensor exercise.

The [first correction](profiles/rank-partition.json) eliminated the full
percentile sort but slowed top-k in all 24 pairs. A [shortlist](profiles/rank-shortlist.json)
of at most `2k` indices helped when `k` was small. A [blocked partition](profiles/rank-blocks.json)
cut memory for larger selections, but keeping 200,000 columns was still
slower. The final version validates p-values together and compares 32
scores at a time. Two bit masks record scores above and equal to the
boundary, so the same loop can visit ties from either end. Noncontiguous
score vectors may need an extra packed copy. [Run the comparison](../BENCHMARKS.md).

## Which rows should a selector hold out?

Imagine ten dry readings followed by ten wet ones. With five contiguous
folds, four of the five test sets contain only one class. Stratification
takes **two dry and two wet** readings per fold, preserving input order
within each split. Try **Balance the folds** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).

Both `RFECV` and `SequentialFeatureSelector` in Rust accept two kinds of
callbacks. Use `fit` with a real-valued `Vector` for regression, or
`fit_classification` with integer `Labels` to stratify. Even labels too
large to represent exactly as `f64` reach the callback unchanged. At least
one class needs as many examples as there are folds. A rare class may
be absent from a split, so choose a classifier and score that can handle
the resulting labels. Neither method shuffles or protects time order.

In the [ordered-label example](../benchmarks/tests/selectors_reference.rs),
the same logistic classifier gives these mean validation accuracies:

| Five folds | One feature | Two features | Three features |
|---|---:|---:|---:|
| Contiguous blocks | 0.20 | 0.15 | 0.10 |
| Stratified, Rust and scikit-learn 1.10.0 | 0.70 | 0.55 | 0.45 |

The split changed the question. These scores choose a width; use a
separate test set to judge a model trained with the selected features.
Elimination starts over inside each training fold. The winning width
is then used to select columns on all training rows. Equal totals favor
the smaller set. Even averaging can break a tie: move the 0.5 in
`[0.5, 0.25, 0.25, 0.25, 0.25]` to the end. Both sums are exactly 1.5,
but dividing each contribution by five first can change the last bit.

### What does a fold cost?

The [Rust split builder](../src/folds/rows.rs) copies each row directly
to one of two buffers, keeping only validation indices and training
targets. It previously allocated one array view per row and a second
list of indices. Class allocation resumes where the last class stopped.
[Lean](../proofs/Baselines.lean) checks that adding another class leaves
each fold with exactly the capacity predicted by ordinary KFold, even
when the extra rows wrap back around to fold zero.

The [native experiment](../benchmarks/examples/selector_folds.rs) fits
nearest-centroid classifiers on **100,000 ordered rows**, eight features,
five stratified folds. Three features carry signal. Both builds returned
identical scores, ranks, indices and predictions on 50,000 independent
rows. Recursive selection kept exactly the three signal features.

| Selector | Kept | Fit ms | Extra fit RSS MiB | Test accuracy |
|---|---:|---:|---:|---:|
| RFECV | 3 | 88.98 → 81.09 | 31.34 → 28.36 | 0.78628 |
| Forward, two additions | 2 | 240.16 → 131.82 | 20.41 → 12.27 | 0.77312 |
| Backward, two removals | 6 | 283.59 → 208.48 | 27.78 → 18.57 | 0.78634 |

[All 12 pairs](profiles/selector-folds.json) ran faster with lower
sampled peaks. This compares the first stratified implementation
(`3e432ec`) with the direct copy (`618d023`). The earlier contiguous
classifier results would be an invalid speed baseline.

## Can a shortcut skip the best sensors?

Open the [animated notebook](../notebooks/rfecv-step.ipynb) or
[move the decision boundary in 3D](https://dmoliveira.github.io/scikit-learn-in-rust/#models/rfecv-step).
Each of four days contains all eight ±1 settings of A, B and C. The
target is `3A + 2B ± dC`, with C reversing sign every day. Hold out one
day. On the remaining three, C's average effect is one third as large
and points in the wrong direction.

With ridge penalty 1, the 24 training rows shrink each fitted slope by
the same factor, `24/25`. At `d = 1` the scores in increasing width are:

| Sensors | Mean validation R² | Step 1 | Step 2 |
|---|---:|---|---|
| A | 0.642 | Tested | Tested |
| A and B | 0.927 | **Winner** | Skipped |
| A, B and C | 0.874 | Tested | **Winner** |

Compared with A and B, dropping B increases mean squared error by
`(1 − 1/25²) × 2²`. Keeping C increases it by `((1 + 8/25)² − 1) × d²`.
The shortcut pays the smaller penalty. They cross near **d = 2.32**.
Divide that penalty by the target variance `13 + d²` to recover the
lost R². [Lean](../proofs/Baselines.lean) checks the squared-error
identity on the sign combinations with integer-scaled residuals.
[Reference fits](reliability/runs/selector-folds-2026-12-16.txt) check
both step sizes on both sides of the crossing.

### How much work does one path save?

In the Python binding, `cv_results_["n_features"]` gives the widths
actually tested. `split0_support` and `split0_ranking` show how fold
zero reached each width. Each fold now fits one model per visited width,
then the selected path is fitted once on all rows. The returned
`estimator_` handles `predict` and `score` after column selection.

For [32,768 training rows and 16 features](profiles/rfecv-steps.json),
step one visits 15 widths down to two. Repeating the path for each width
took `5 × (1 + … + 15) = 600` validation fits. Reusing the path took
`5 × 15 = 75`. Both then fitted 13 models on all rows to reach four
features. Median fit time fell from **815.33 to 110.09 ms**, faster in
4/4 pairs. Peak RSS fell from 66.05 to 64.64 MiB in 4/4; additional RSS
fell from 27.18 to 25.84 MiB in 3/4. Both wrappers used the same Rust
Ridge extension. The support, ranking and all 50,000 held-out predictions
matched exactly. Step one isolates repeated work from the separate
correction to reachable widths.

Both [experiments](../BENCHMARKS.md#selection-inside-each-fold) used
one thread on an Apple M5 Pro, macOS 26.4.1 arm64, Rust 1.100.1 release.
The binding used CPython 3.12.16 and NumPy 2.3.5. Each row reports the
median of four fresh-worker medians, alternating build order. Each worker
sampled RSS in a separate pass and timed three fits. Sampling every
0.5 ms can miss brief peaks. Test-set scoring was outside the timer.
