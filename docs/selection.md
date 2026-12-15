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
