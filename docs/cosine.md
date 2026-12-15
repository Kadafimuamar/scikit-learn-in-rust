# What can a change of units do to a cosine?

A velocity of `(3, 4)` has length 5. Doubling the speed doubles both the
dot product with a fixed reference and the length of the velocity. The
two factors cancel. Reversing direction flips the sign. A stationary
object has no direction, so the kernel returns zero for a zero row.

Try **Compare directions** in the
[playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Which result should a very large speed give?

| Velocity | Cosine with `(3, 4)` in Rust | scikit-learn 1.10.0 on the raw values |
|---|---:|---:|
| `(3e-170, 4e-170)` | 1 | `5e-170` |
| `(3e160, 4e160)` | 1 | 0 |
| `(-3, -4)` | −1 | −1 |
| `(0, 0)` | 0 | 0 |

Squaring the first velocity underflows. Squaring the second overflows.
Both dense and CSR probes showed the difference above. The
[Rust kernel](../src/metrics/pairwise/cosine.rs) divides extreme rows by
their largest absolute entry before multiplying. A direct division works
even when the reciprocal of that entry is too large to represent. The
[reference test](../benchmarks/tests/cosine_reference.rs) checks the
smallest subnormal and largest finite values against scikit-learn on
the **same directions in safe units**.

For ordinary values, the test compares both libraries on identical
inputs. It trains `KernelRidge` on 65 rows and checks its two coefficient
columns, the cross-kernel and predictions for 389 new rows. The targets
have different penalties, 0.25 and 1.5. Every fifth training row has
weight zero. The four combinations of dense and CSR storage include
empty rows and partial final blocks.

## Where does the time go?

The [experiment](../benchmarks/examples/cosine.rs) uses 768 queries,
1,536 reference rows and 128 features, seeds 42 and 43. All 1,179,648
outputs fit in a 9 MiB dense matrix. The first case uses random integers
from −8 through 8. In a second sample, each coordinate has a 1 in 16
chance of receiving such an integer. That **same** sample is evaluated
in four storage layouts. Both samples also include zero rows.

Each comparison uses six alternating pairs of fresh processes per case
on an Apple M5 Pro, macOS arm64, Rust 1.100.1 release, four threads.
We sample process RSS in a separate warm-up, then time seven calls.
Times below are medians of the six worker medians. The checks recompute
each expected value after timing, using exactly representable integer
products and sums, followed by floating-point square roots and division.

1. [Rescale every row](profiles/cosine-scaled.json) (`dcb2bae` → `28b62ed`).
   The [contributor fix](https://github.com/dmoliveira/scikit-learn-in-rust/pull/141)
   handles extreme directions. For ordinary mixed inputs, median time
   rose from 35.72 to 48.56 ms with CSR on the right and from 34.00 to
   39.71 ms with CSR on the left.
2. [Work in blocks](profiles/cosine-blocks.json) (`28b62ed` → `f460ad8`).
   Only extreme rows need rescaling. Dense matrix multiplication reduced
   the first case from 24.11 to 3.11 ms, but median extra RSS went from
   9.31 to 13.47 MiB. For mixed inputs, a zero on either side contributes
   nothing. Visiting just the stored coordinates cut the two mixed times
   to 2.30 and 2.94 ms in this run.
3. [Limit the workspace](profiles/cosine-tiled.json) (`f460ad8` → `dde673a`).
   Multiplying against 128 reference rows at a time reduced median extra
   RSS from 14.51 to 10.19 MiB on the first case. On the sparse sample
   stored densely it saved 3.55 MiB, but cost 0.10 ms. For CSR on both
   sides, the kernel can index the reference rows by feature. It builds
   that index for at least 16 queries when the arrays fit in 1 MiB,
   including temporary offsets. Otherwise it walks pairs of sorted rows.
   The indexed comparison took 10.75 → 0.47 ms and 0.07 MiB more.
4. [Normalize mixed products immediately](profiles/cosine-normalize.json)
   (`dde673a` → `3b524b7`). The extra pass over the result had slowed
   both mixed cases. Fusing it helped in four of six pairs per order.
   The median paired gains were small, 1.027× and 1.023×.

## How does the final version compare?

This [direct comparison](profiles/cosine-fused.json) runs the original
`dcb2bae` and final `3b524b7` on matched inputs. The first row uses
the ordinary sample. The last four use identical sparse values.

| Query × reference | Original → final (ms) | Median paired speedup | Extra RSS (MiB) |
|---|---:|---:|---:|
| Dense × dense, ordinary | 22.445 → 3.165 | 7.05× | 9.25 → 9.92 |
| Dense × dense, sparse values | 22.609 → 2.428 | 9.25× | 9.24 → 9.94 |
| Dense × CSR | 35.818 → 2.110 | 17.01× | 9.19 → 9.23 |
| CSR × dense | 34.878 → 2.893 | 12.27× | 9.19 → 9.25 |
| CSR × CSR | 11.373 → 0.470 | 24.36× | 9.20 → 9.38 |

The final worker was faster in all 30 pairs. Maximum absolute error
against the small-integer control was zero for both builds. Extra RSS
rose by up to 0.70 MiB. These timings describe the ordinary inputs above;
the extreme-value checks establish numerical behavior separately.

The [Lean identities](../proofs/Kernels.lean) check cancellation of
positive scale factors after clearing denominators and equality of the
dot product on the intersection of the two supports. They use exact
arithmetic. [Native tests](../tests/kernels.rs) cover the floating-point
boundaries and layouts. [Reproduce the comparisons](../BENCHMARKS.md).
