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
