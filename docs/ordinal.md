# Why do two blank fields get different codes?

Imagine two forms with two fields each. In the first field we read `4`
and a blank. In the second we read `7` and `8`. A third form arrives
with **both fields blank**. What should an ordinal encoder report?

| Field | Learned vocabulary | Code for a blank | Why? |
| --- | --- | ---: | --- |
| First | `4, NaN` | −2 | A blank occurred during training. |
| Second | `7, 8` | −1 | A blank is new to this field. |

Here we chose −2 for observed missing values and −1 for unknowns.
Python defaults to preserving a learned NaN and raising an error for
unknowns. In Rust, supply a rule for recognizing a blank. The rule
can also match a string such as `"?"`.

```rust
use sklearn_rust::{array, preprocessing::OrdinalEncoder};

let x = array![[4., 7.], [f64::NAN, 8.]];
let enc = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), -2.)?
    .with_unknown_value(-1.)?;
let z = enc.transform(&array![[f64::NAN, f64::NAN]])?;
assert_eq!(z, array![[-2., -1.]]);
```

Try lesson 102 in the [playbook](https://dmoliveira.github.io/scikit-learn-in-rust/#playbook).
Replace `8` with a blank, refit, and check which code changes. Fitting on
the test forms too would erase the distinction the example is measuring.

## Can we recover the original form?

A column with two ordinary levels uses indices 0 and 1. If it saw a
blank, NaN appears last in `categories_`, at index 2. **It doesn't use
up an ordinary output code.** A learned Python `None`, by contrast, is
an ordinary level. An all-NaN column has no ordinary levels.

The inverse first restores the missing position, then checks for the
unknown token. With codes −2 and −1, this gives `Some(NaN)` and `None`
in Rust. An unknown token cannot tell us *which* unseen value was sent.
Two other choices can discard information even earlier:

* Use −1 for both events and the inverse sees a learned blank in either case.
* Use −2 for a blank and **2** for unknowns. The inverse restores −2 to
  index 2, then treats **both** as unknown.

These are the two exceptions in the [Lean argument](../proofs/Baselines.lean)
`ordinal_roundtrip`. It models exact integer codes and a distinct NaN
token. Use a dtype that represents every chosen code. The
[compiled-package checks](../tests/test_ordinal.py) cover integer and
floating outputs, object columns, strided inputs and failed refits.

## What does conversion cost?

The Python binding previously converted a numeric matrix to nested lists
before passing it to Rust. For an eight-column table with 262,144 training
rows that means 2,097,152 scalar objects. The array path copies the
numeric values into one private Rust matrix. At transform time Rust
replaces values with codes in that same allocation. The caller's input
stays intact, including on errors. Mixed objects and 64-bit integer IDs
use the separate exact category path so adjacent IDs above 2⁵³ stay distinct.

| Training table | Fit, ms | Fit peak RSS, MiB | Transform, ms | Transform peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: |
| Complete | 184.71 → 22.24 | 225.34 → 87.23 | 31.63 → 2.50 | 165.23 → 93.37 |
| Blanks in four columns | 177.55 → 21.12 | 225.34 → 86.27 | 30.23 → 2.68 | 165.25 → 92.14 |

These are [list → array measurements](profiles/ordinal-arrays.json) using
the same compiled extension and two frozen wrappers. Both phases were
faster and peaked lower in all six alternating pairs per table. Each
worker timed five calls after a separate memory pass. Process peaks
include Python and retained allocator pages. The additional transform
RSS fell from about 32.8 to 4.1 MiB in both cases.

The 65,537 independent queries include unseen values. All 524,296 codes
per case matched bit for bit. The second case contained 32,814 learned
blanks and 76,599 unknowns. Each worker also checked each code against
the data generator. See [reproduction commands](../BENCHMARKS.md#ordinal-encoding)
and the separate [scikit-learn comparison](../benchmarks/tests/ordinal_reference.rs).
Measurements used one thread on an Apple M5 Pro, macOS 26.4.1 arm64,
Rust 1.100.1 release, CPython 3.12.16 and NumPy 2.3.5.
