# Visual Rust notebooks

[Play the charts](https://dmoliveira.github.io/scikit-learn-in-rust/#notebooks)
or pick a three-minute notebook. Each has three short sections, two saved
figures and one experiment. Uncheck **Show Rust cells** to read through the
figures first. **Save animation as SVG** gives you a replay for offline use.

| Question | Look for | Rust notebook |
|---|---|---|
| [One rush hour or two?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kde.html) | Two density peaks merging as bandwidth grows | [kde.ipynb](kde.ipynb) |
| [Where should the shuttle stop?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/kmeans.html) | The drop in squared distance after each new stop | [kmeans.ipynb](kmeans.ipynb) |
| [How much is a five-star review worth?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/target-encoding.html) | A single review moving toward the city mean | [target-encoding.ipynb](target-encoding.ipynb) |
| [Can a bad reading hide its own error?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/ridge-cv.html) | Two ridge fits as one reading rises; check the leave-one-out error with an explicit refit | [ridge-cv.ipynb](ridge-cv.ipynb) |
| [Can rank two rescue rank one?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/select-fdr.html) | A pair of sensors passing together as the cutoff changes; compare the fitted mask with a sorted scan | [select-fdr.ipynb](select-fdr.ipynb) |
| [When should a solver go all the way?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/sigmoid-step.html) | A one-class SVM splitting a unit of weight between two readings as the lowest point moves away from the edge | [sigmoid-step.ipynb](sigmoid-step.ipynb) |
| [Can a copy change which sensor survives?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/variance-layout.html) | Two copies of the same readings crossing a variance cutoff differently as the running sum grows | [variance-layout.ipynb](variance-layout.ipynb) |
| [Why does the loss curve say 4.83?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/batch-loss.html) | The predictions seen during training versus rescoring the same rows after the last update | [batch-loss.ipynb](batch-loss.ipynb) |
| [Can a shortcut skip the best sensors?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/rfecv-step.html) | Which sensor combinations RFECV actually tests when a sensor changes direction each day | [rfecv-step.ipynb](rfecv-step.ipynb) |
| [Can an empty row have a score?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/blank-note.html) | A blank note moving closer to the principal line as the training mean changes | [blank-note.ipynb](blank-note.ipynb) |
| [Does measuring twice halve uncertainty?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/repeat-sensor.html) | The uncertainty band of a Gaussian process as a sensor takes more readings | [repeat-sensor.ipynb](repeat-sensor.ipynb) |
| [Can a class win without a vote?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/signed-votes.html) | Two parcels, a zero score and the difference between ignoring a vote and dropping a voter | [signed-votes.ipynb](signed-votes.ipynb) |
| [Can a row with zero weight unlock a split?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/fourth-row.html) | A fourth sensor reading changing the row count without changing the weighted mean | [fourth-row.ipynb](fourth-row.ipynb) |
| [Does a new cutoff rewrite yesterday?](https://dmoliveira.github.io/scikit-learn-in-rust/notebooks/rain-rule.html) | One early hit that survives a change to a rain sensor’s threshold | [rain-rule.ipynb](rain-rule.ipynb) |

## Run in Jupyter

Open the reader and choose **Download .ipynb**. In a Jupyter environment
with stable Rust, install the [Evcxr kernel](https://github.com/evcxr/evcxr/tree/main/evcxr_jupyter)
once. For Rust installed via rustup:

```sh
rustup component add rust-src
cargo install --locked evcxr_jupyter
evcxr_jupyter --install
```

Open the file, select **Rust** and run the cells from the top. The first
cell downloads this repository as a Cargo dependency. The initial build
can take a few minutes. Change the frame index in the last cell to
compare settings, or edit the input rows and rerun from section 01.
To replay the frames inside Jupyter, run `sklearn_notebooks::play(&frames);`
in a new Rust cell. The animation uses a self-contained SVG.

The small [chart crate](src/lib.rs) re-exports `sklearn_rust` and draws
SVGs from its predictions. All examples use synthetic data.
For the math behind two of the charts, see the Lean proofs for
[moving a stop to the mean](../proofs/Streaming.lean#L110-L122) and
[shrinking a rating toward the city average](../proofs/Streaming.lean#L89-L92).

## Run from a checkout

```sh
cargo xtask notebooks
```

This runs the Rust cells locally and checks their saved results. To use
the checkout in Jupyter too, replace the `:dep` line with
`:dep sklearn_notebooks = { path = "/absolute/path/to/notebooks" }`.
