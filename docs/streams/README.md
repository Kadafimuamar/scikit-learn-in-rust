# Can you beat the last reading?

[Interactive lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/) ·
[Introductory Rust exercise](../streaming-lesson.html) ·
[One-row Rust benchmarks](online.md) ·
[Rust code](../../benchmarks/src/streams/) · [Tracker #40](https://github.com/dmoliveira/scikit-learn-in-rust/issues/40)

Three different experiments use the same native `SGDRegressor`. We recorded
predictions while public observations arrived, changed one known relationship
in a synthetic stream, and timed a synthetic workload in separate processes.
The browser shows a fixed archive. No public feed is called by the page, tests,
default benchmarks or offline replay.

The [replay](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#replay)
starts with three files: the capture manifest, feed reports and timeline.
Open a question to fetch its results. The drift and load charts load as
you approach them. If one file is unavailable, use **Retry** there; the
replay stays usable. A shared window log is fetched just once per page.
To work without a connection, use `cargo xtask streams view` below.

With a cold browser at 390 px, the [earlier page](https://github.com/dmoliveira/scikit-learn-in-rust/commit/785cf26)
requested 29 data files (2,990,707 decoded bytes) before the first
playable forecast. On the same completed archive, the new page needed
three (274,840 bytes), **90.8% fewer data bytes**. We checked each size
against its local file. This excludes scripts, styles and compression.
`cargo xtask lessons` checks the requests, retry and shared reads.

**Try a forecast** before looking at the answer. Pick a source and enter
your own estimate, or choose **Use last reading**. The clues are the last
readings known at up to five scored issue times, including the current one.
For each guess, compare your absolute miss to the two baselines. Can you
lower your average miss by predicting small changes instead of repeating
the latest reading?

Practice starts halfway through the scored rows. Each new issue must be
at or after the previous answer's arrival. That skips overlapping weather
questions: otherwise you would know a future temperature when making your
next guess. All three averages cover only your answered questions. This is
an open-book exercise; the whole recording is available in the replay.
Guesses are local to the page. Changing source or starting over clears them.

## Pick a question

**Want the numbers first?** Read the [overnight scorecard](SCORES.md)
or run `cargo xtask streams scorecard` for a
Markdown table you can paste into an issue. It rebuilds the scores offline
from the recorded events. Each comparison names both methods, how many
answers they shared and when scoring began. A negative difference favors
the first method.

**What happened on 14–15 December 2026?** Repeating the latest reading
gave the lowest mean absolute error on all three feeds. But the best
choice depended on the question. In Oslo, online SGD had lower **root
mean squared error** (0.803 vs 0.815 bikes), which gives larger misses
more weight. And when asked only whether the count would change, logistic
SGD gave better probabilities than the running change rate.

The ten-hour schedule ran from 21:10 to 07:09 UTC. Of 1,400 slots,
19 were [skipped during a restart](#what-if-the-recorder-stops), 299
returned duplicate timestamps and 1,082 produced new observations.
These are dependent readings from a single night. The comparisons below
use the available answers; none fills in the missing eight minutes.

| What would you like to do? | Where to start |
|---|---|
| Run a short experiment between edits | [Time a small replay](#iterate-in-seconds) or [profile a single update](online.md) |
| Predict from your own readings | [Start with 36 rows](#try-your-own-csv), then [pause and restart](checkpoints/) |
| Check a result from the recording | [Rebuild the evidence](#reproduce-the-evidence) and [inspect the source clocks](#what-counts-as-a-forecast) |
| Test how a model reacts to a surprise | [Reverse one slope](#one-known-change), [delay the answers](#same-weights-different-forecasts) or [reset on an alarm](#is-it-time-to-start-over) |
| See why a fast update can miss a deadline | [Read one window](#load-and-memory) and [compare two processes](#faster-updates-and-the-scheduler) |
| Record new observations | [Run a short capture](#run-fresh-experiments) and check [credits and units](#source-credits-and-transformations) |

### Which readings count?

The clock starts at **minute 0**. A minute is a scheduled poll time. It
might give us a new observation, a repeat timestamp or no usable value.
The cutoffs below apply to the **issue**, even if the answer arrives
in a later block. Earlier answers can train the model before scoring starts.

| First issue minute | Question | What to compare |
|---:|---|---|
| 54 | [Would your choice of step size hold up?](#iterate-in-seconds) | Absolute error after choosing on minutes 0–53 |
| 180 | [Does a five-minute lookback help traffic?](#a-five-minute-traffic-feature) | Error with and without the extra input on the same targets |
| 240 | [Can we give five minutes of warning?](#forecast-far-enough-ahead-to-act) | Error and number of issues with a measurement 300–390 seconds later |
| 300 | [How wide should a forecast be?](#how-wide-should-a-forecast-be) | Interval score for recent versus fixed error histories |
| 300 | [Will the reading change?](#can-we-predict-a-change-before-seeing-the-answer) | Logistic SGD versus the change frequency so far |
| 420 | [Is a short history enough?](#how-much-history-should-we-keep) | Last 32 answers versus the full history |
| 450 | [Can a repeated clue mislead us?](#can-a-repeated-clue-make-us-too-confident) | GaussianNB versus the full history |
| 540 | [Should we learn how to mix two predictions?](#should-we-split-the-difference) | Learned weight versus an equal split, both on the final hour |

Use the same feed and the same answered questions for each comparison.
For example, a lower score from minute 450 than from minute 420 could
just mean that the questions changed. The [decision exercise](#when-would-you-call-a-change)
and [half-hour omissions](#could-one-half-hour-change-the-result) revisit
known answers without changing any predictions.

## Try your own CSV

Start with [36 traffic observations](../../cli/examples/traffic.csv) from
the small development sample. Source: Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected
accepted readings at Espoo station 20002, sensor 5116, keeping only source
time in Unix seconds and rolling five-minute flow in vehicles/hour.

```sh
cargo ml forecast cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --trace target/answers.csv
```

Open `target/answers.csv`. Each line links a forecast to the reading
that answered it, using row numbers starting at 1 after the header.
The first forecast repeats 192. When 264 arrives, the learner sees a
change of +72. Only **after** this update can it predict from 264.
The frozen column stays empty for forecasts made before the snapshot
existed. The JSON summary includes the latest unanswered forecast.

- Replace the file and `--target` with your own ordered numeric series.
  Pick positive scales in your units **before** looking at later rows.
  The two inputs are level and last change divided by their scales and
  clipped to `[−1, 1]`. The label is the change from the issue reading
  to the answer in the original units. The default `--eta` is 0.05.
- Omit `--time` and `--max-gap` to use file order alone. A time column
  must contain strictly increasing integers. A gap **larger** than the
  limit discards pending forecasts and resets the change input to zero.
  Keep the fitted weights. On a regularly sampled series, use `--interval`
  instead of `--max-gap` to reset on a shorter **or** longer tick.
- Add `--steps 3` to predict the third subsequent reading instead.
  Steps count rows, not minutes. With no gaps or late answers, delay `h` and `--warmup w`,
  the first frozen forecast is issued at row `w + h` and answered at
  `w + 2h`. For 36 rows, `w = 12` and `h = 3`, 14 answered forecasts
  predate the snapshot, 19 are scored and three are pending. See
  [`horizon_warmup`](../../proofs/Streaming.lean).
- With a step count and no scoring cutoff,
  `scored + warmup + discarded + nonpositive_lead + pending` equals `rows`. Only `scored`
  contributes to MAE and RMSE; `scores` is `null` when none qualify.
  The command reads one row at a time, retains at most `--steps` questions
  and creates the optional trace only on success. Use a new name or omit
  `--trace` when repeating the exercise.

Here is what changed on this short sample, in vehicles/hour:

| Readings ahead | Scored | Online MAE | Frozen MAE | Last MAE | Online RMSE | Frozen RMSE | Last RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23 | 18.469 | 18.624 | 18.783 | 23.027 | 22.577 | 22.658 |
| 3 | 19 | 24.908 | 24.868 | 23.368 | 29.665 | 29.418 | 27.940 |

At one step, online SGD had the lowest MAE but the highest RMSE. At
three steps, repeating the last reading won both. The two rows involve
different targets. Treat these 36 observations as practice data.

### Five frozen models on one road

Can more training data help? Give both fits **the same exam**. In this
[Rust example](../../benchmarks/examples/traffic.rs), the first fit knows
the answers to questions 1–12, the second knows 1–24. The answer to
question 12 is reading 13, so the first model can use that value when
it predicts reading 14. Row 36 answers the last question.

```sh
cargo run --locked -p sklearn-bench --example traffic
cargo xtask reference sensor_reference
```

The first command uses the local CSV. The optional second command checks
each fit against pinned scikit-learn. The two fits have 23 and 11 later
questions, respectively. Here are their results **only for issues 25–35**:

| Training answers | Uniform 3-NN correct | Distance 3-NN correct | Tree correct | Forest MAE | Repeat last MAE |
|---:|---:|---:|---:|---:|---:|
| 12 | 3/11 | 1/11 | 6/11 | 54.000 | 19.636 |
| 24 | 8/11 | 8/11 | 6/11 | 14.727 | 19.636 |

The classifiers predict **down, unchanged or up**. The regression errors
are in vehicles/hour. The tree and five-tree forest see only the level.
They stop at depth two. With one feature, all rows and no bootstrap, the
five trees repeat the same calculation. This isolates split decisions
and averaging; it tells us nothing about the quality of random sampling.

The [distance inputs](../../benchmarks/src/online/traffic.rs) are level
and signed last change in units of 12 vehicles/hour, and seconds since
the first measurement divided by 1,024. The first change is zero. At
issue 13 the vector is `(15, −2, 1078/1024)`. Its nearest earlier issues
are 1, 7 and 9. They were followed by a rise, a fall and a repeat.
Uniform voting breaks the three-way tie in favor of class 0 (down).
Inverse-distance voting favors up with probability 0.407. The level
fell from 180 to 132.

The same input belongs to cluster 1 when Lloyd's algorithm starts from
rows 9, 1 and 2 (cluster IDs start at zero). Its Gaussian log density is
−7.999 at bandwidth 1 and −7.103 at bandwidth 2. These describe the
**input**, not the likelihood that traffic will fall. The [reference
checks](../../benchmarks/tests/sensor_reference.rs) compared centers,
assignments, inertia, distances, log densities, leaf IDs, labels,
probabilities and predictions on both splits. [All five passed](../reliability/runs/sensor-2026-12-15.txt).
This is a worked example on known data. Eleven shared answers give little
evidence about a different morning.

### Will the next reading change?

```sh
cargo ml changes cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --trace target/changes.csv
```

Find issue **13** in `target/changes.csv`. The current reading is 180.
We know 12 answers, including 10 changes. The running estimate is
`(10 + 1)/(12 + 2) ≈ 0.786`. Logistic SGD gives 0.574. Both predict
change. Row 14 is 132, so the label is 1. Which prediction paid a
smaller squared error? Only now does this answer enter the model.

There were 22 changes among 23 scored answers. Both methods called a
change on every one. Their accuracy was identical, but the Brier scores
were **0.05535** for the running estimate and **0.13608** for SGD.
Always predicting no change scored **0.95652**. Lower is better. Try
the [same comparison with both clocks](#can-we-predict-a-change-before-seeing-the-answer)
to check whether the next reading was still in the future.

- Each trace row resolves the previous question. `answers` and `changes`
  are counts **at issue**, before the answer. `status` distinguishes
  `answered`, `gap` and `nonpositive_lead`. Skips have a blank label.
  The JSON `latest` holds the one open question. `scores` is `null`
  until there is an eligible answer.
- `--score-from-row` changes which issues count toward the scores;
  the learner still receives every eligible label from the start.
  `later` partitions those issues into scored, warm-up, skipped and
  pending. See [`change_answer_partition`](../../proofs/Streaming.lean).
- To pause, use `--save target/questions.json` instead of `--trace`.
  Repeat the settings with `--resume target/questions.json` and only the
  **new** rows. Keep the header. The [same restart checks](#pause-with-unanswered-forecasts)
  apply to both commands. The classifier keeps one question and three
  five-bin score summaries regardless of the number of input rows.

### What if we only remember 32 answers?

```sh
cargo ml changes cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --recent --trace target/recent.csv
```

Look at issue 34. There were 30 changes in 33 answers. The full-history
estimate is `31/35`. The first change has just left the window, so the
recent estimate is `30/34`. Both include one extra change and one extra
repeat. The observed change costs the recent estimate `(1 − 30/34)²`.
The 23 scored answers give Brier **0.05545** for recent versus **0.05535**
for full history. That's a small difference on a practice sample. See
[the later, separate test](#how-much-history-should-we-keep).

`recent_bits` stores one bit per answer, newest on the right. A skipped
question adds no bit. The four extra trace columns describe the history
**before** the answer. `recent.scores` gives Brier and log loss in nats
for three predictors, the recent minus full Brier difference, and recent
average precision (AP). With no changes to rank, AP is `null`. Repeat
`--recent` when resuming. The model keeps neither a probability log nor
the original rows.

How can we rank earlier predictions without saving them? When scoring
starts after at least 32 answers, all probabilities have denominator 34.
We need just two counts for each of 33 ranks, **528 bytes** of counters
on a 64-bit build. If scoring starts sooner we use `floor(1156 × p)`,
computed as integer arithmetic on the fraction. Distinct fractions with
denominators at most 34 differ by at least `1/(34 × 34)`. This preserves
ties and strict order, including `1/2 = 2/4` (see `fraction_level_lt` and
`fraction_level_tie` in [Lean](../../proofs/Streaming.lean)). Only AP
uses these ranks. The larger counter table takes **18,496 bytes**.

Try `--save` instead of `--trace`. On this file the complete JSON
checkpoint was **10,402 bytes**, or **3,402** with `--score-from-row 33`.
The latter scores only the last three answered questions. The size
difference reflects both the table and the changed score summaries.

### What does a confident mistake cost?

```sh
cargo ml changes cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --gaussian --trace target/gaussian.csv
```

Look for `issue_row` 15. After 12 changes in 14 answers, the running
fraction predicted `13/16 = 0.8125`. Gaussian naive Bayes gave a change
only `4.84 × 10⁻⁹`. The reading fell from 120 to 108. That cost GaussianNB
nearly one unit of Brier loss and `−ln(4.84 × 10⁻⁹) ≈ 19.15` nats of log
loss **on one question**. The model only learns this label afterwards.

| Practice file · 23 scored | Brier | Log loss (nats) | Confident errors |
|---|---:|---:|---:|
| GaussianNB | 0.56522 | 10.27682 | 13 |
| Full history | 0.05535 | 0.24415 | 0 |
| Online logistic SGD | 0.13608 | 0.45667 | 0 |

`gaussian.scores` compares all three probabilities on the same questions.
A confident error means assigning at most 5% to the observed outcome.
The 36 readings are for practice. Try the [later transport comparison](#can-a-repeated-clue-make-us-too-confident)
to see how the same methods behave on different data.

Replace `--trace target/gaussian.csv` with `--save target/gaussian.json`.
This example saved **4,098 bytes**, or **11,551** with `--recent` as
well. The checkpoint includes the model, open question, settings and
score summaries. It never needs to store the earlier observations.
Repeat the same flags on resume and supply only new rows with their header.
Try [restarting the Gaussian forecasts at minute 510](checkpoints/#resume-a-gaussian-change-forecast)
and compare the probability in each saved state with the first resumed answer.

### Learn a weight from earlier answers

On the same practice file, ask how likely a change is. One model counts
recent changes. The other uses Gaussian class likelihoods. Try weighting
them using only their **previous** predictions and answers:

```sh
cargo ml changes cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --recent --gaussian --blend-from-row 13 --score-from-row 25 --trace target/blend.csv
```

Read `issue_row` 25. Twelve earlier answers have trained the weight
since issue 13. The recent model gives `22/26` and GaussianNB gives
nearly 1. The learned weight puts 91.36% on recent history, so `adaptive`
is 0.859452. The even split, `equal`, is 0.923077. Traffic changes from
84 to 72 on the next row. Which prediction was closer to 1?

This time the even split won. Over **all 11 scored answers**, the learned
blend had lower Brier loss: **0.022830 versus 0.204635**. Yet the recent
model alone did better at 0.017392. Every one of those 11 answers was a
change. For a less predictable exercise try the [final hour](#should-we-split-the-difference).

The two row numbers are one-based and refer to the **question**, not
its answer. Both components learn from the start. After warm-up, eligible
issues from `--blend-from-row` train the weight. Issues from
`--score-from-row` also contribute to `blend.scores`. The first cutoff
cannot exceed the second. A gap skips a question but keeps the weight;
a late or unanswered question cannot teach it either.

Replace `--trace target/blend.csv` with `--save target/blend.json` to
keep the open probability and the running sums. The [practice run](https://github.com/dmoliveira/scikit-learn-in-rust/issues/121#issuecomment-7725197139)
saved **11,587 bytes** after 36 readings. `latest.prior_updates` is 23:
12 training-only answers plus 11 scored answers. The question at row 36
is still open. Resume with the same options and only subsequent rows.
Try the [two real pauses at minute 570](checkpoints/#keep-the-learned-blend-across-a-pause)
to see which weight scores the first answer after a restart.

### Does a larger file need a larger checkpoint?

Read the [original measurements](csv-scale.json) and the
[selected-field run](csv-selected.json), or run the same
[scaling exercise](https://github.com/dmoliveira/scikit-learn-in-rust/issues/109)
on a local release build:

```sh
cargo xtask streams csv-scale
cargo xtask streams csv-scale --read docs/streams/csv-selected.json
cargo build --locked --release -p sklearn-cli --bin sklearn-rust
cargo xtask streams csv-scale --cli target/release/sklearn-rust --quick
cargo xtask streams csv-scale --cli target/release/sklearn-rust --output target/local-csv.json
cargo xtask streams csv-scale --read target/local-csv.json
```

The quick check uses 8,192 rows. The full exercise repeats the 36
[practice levels](../../cli/examples/traffic.csv) from Fintraffic /
[digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We replaced
the timestamps with a synthetic clock. Repetition helps check processing
costs, but makes this unsuitable for estimating accuracy on new data.

For zero-based row `i`, measure at `i + 3 × floor(i / 4096)`. Issue at
the same tick, except at `i mod 4096 = 2047`, when the next measurement
has already happened by issue time. Both commands use scales 6,000 and
120, a maximum gap of two ticks, and start scoring at one-based row 33.
In `n` blocks of 4,096 rows, `n` issues have zero lead and `n − 1`
cross a gap. One stays open. That leaves **4,094 updates per block**;
exclude 12 warm-up and 20 training-only answers once per file. See
[`csv_tick` and `csv_eligibility`](../../proofs/Streaming.lean).

For each size, Rust writes the entire CSV and two files split after
`rows / 2 + 1`, using bounded buffers in a temporary directory. It runs
`forecast --bands`, then `changes --recent --gaussian`. Time each new
process from launch through exit, including parsing, scoring, learning,
summary output and saving the checkpoint. Report the median of three
trials. Generation and result checks are outside the clock. A fourth
process measures resident memory with a 5 ms sleep between samples.
The peak includes process overhead; even a real spike can go unsampled.
We leave the peak blank when there are no positive samples.

Each job must reproduce the entire summary and exact final state, even
when restarted from the split with only the second file. A separate
[integer calculation](../../benchmarks/src/streams/csv_scale/workload.rs)
checks the clocks, persistence MAE, coverage of both last-reading bands
and the Brier score of the last-32 predictor. For that score each error
is a multiple of `1/34`, so we can sum squared integer numerators and
divide once at the end.

#### Original reader · 15 December 2026

| Command | Rows | Median ms | Rows/s | Peak MiB | RSS samples | Saved bytes |
|---|---:|---:|---:|---:|---:|---:|
| Forecast | 32,768 | 14.66 | 2,235,738 | 2.94 | 3 | 3,291 |
| Changes | 32,768 | 17.78 | 1,842,771 | 3.20 | 3 | 4,983 |
| Forecast | 262,144 | 69.03 | 3,797,482 | 2.83 | 11 | 3,314 |
| Changes | 262,144 | 92.98 | 2,819,272 | 3.20 | 16 | 5,019 |
| Forecast | 2,097,152 | 508.31 | 4,125,764 | 3.02 | 84 | 3,358 |
| Changes | 2,097,152 | 679.17 | 3,087,793 | 3.22 | 111 | 5,118 |

The largest input was **39,139,908 bytes**. Both commands trained
2,096,128 times and scored 2,096,096 answers. At the split, row
1,048,577 had just arrived after a gap. Its open question was answered
by the first row in the next file. All six restarted runs reproduced
the uninterrupted summaries and final checkpoint bytes. The number
of stored counters stays fixed here, but their decimal representations
can grow.

We used [this CLI](https://github.com/dmoliveira/scikit-learn-in-rust/tree/cf89f5f)
and [runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/1bd108e)
on an Apple M5 Pro with macOS 26.4.1 and Rust 1.100.1, release, one
Rayon thread. The files were freshly written and likely cached. Startup
weighs more on short inputs. Three memory samples on the shortest file
are especially easy to overinterpret. These processes do different work
from the [paced load test](#load-and-memory), including no per-call clocks.

### What if the sensor file contains 29 extra columns?

`forecast` and `changes` use one value and at most two clocks. The old
reader copied the whole row to trim whitespace, even for clean input.
The [new reader](../../cli/src/forecast.rs) trims the headers once, then
trims borrowed strings only when it needs them. It still checks every
row's width and UTF-8, including the ignored fields. On malformed text,
the reported byte offset now includes any leading ASCII whitespace.

We [fixed the decision rule before timing](https://github.com/dmoliveira/scikit-learn-in-rust/issues/111).
For each command we read the 262,144-row input above and a second file
with exactly the same observations. It moved the selected columns,
added Unicode whitespace and included quoted commas. File sizes were
4,423,725 and 42,434,901 bytes. Each of the 128 processes had to produce
exactly the same summary and saved bytes as the first one for its
command. All did.

| [Wall times](timing-fields.txt) · ns/row | Original | Selected | Paired throughput [Q1, Q3] | Same-build control [Q1, Q3] | Faster |
|---|---:|---:|---:|---:|---:|
| Forecast · 3 columns | 259.83 | 138.80 | 1.876× [1.855, 1.915] | 0.998× [0.987, 1.026] | 8/8 |
| Changes · 3 columns | 344.88 | 220.43 | 1.568× [1.562, 1.581] | 1.013× [0.998, 1.028] | 8/8 |
| Forecast · 32 columns | 690.84 | 338.30 | 2.049× [2.008, 2.068] | 1.028× [0.989, 1.030] | 8/8 |
| Changes · 32 columns | 780.18 | 435.63 | 1.807× [1.786, 1.827] | 1.005× [0.992, 1.019] | 8/8 |

We kept this change. Both wide medians exceeded 1.10×, both lower
quartiles exceeded 1×, the narrow medians exceeded 0.97× and the wide
control medians fell within 0.95–1.05×. Try the first **forecast, 3 columns**
control in the [trial viewer](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#timing-panel):
the same build took 632.47 and 138.55 ns/row. A single timing can mislead.
We kept every trial and used [balanced pairs](online.md#reproduce-the-measurements).

To check the numbers offline, use the first command below. To measure,
build `sklearn-rust` in two separate release directories (we used
[A](https://github.com/dmoliveira/scikit-learn-in-rust/tree/cf89f5f)
and [B](https://github.com/dmoliveira/scikit-learn-in-rust/tree/4692902)).
Use the [paired runner](../../benchmarks/src/streams/csv_scale/pairs.rs)
from this checkout, replacing both executable paths:

```sh
cargo xtask streams timings --read docs/streams/timing-fields.txt
RAYON_NUM_THREADS=1 cargo xtask streams csv-pairs --baseline path/to/A/sklearn-rust --candidate path/to/B/sklearn-rust --output target/csv-pairs.txt
```

In a separate [scaling run](csv-selected.json), the selected reader
processed the 2,097,152-row file in **318.37 ms** for forecasting and
**472.06 ms** for changes (6,587,128 and 4,442,525 rows/s). Sampled peaks
were 2.91 and 2.92 MiB. All six restarts reproduced the original scores
and saved bytes. Use the paired trials above to compare speed.

### Replay all three feeds from CSV

What if the next row arrives after a forecast, but the measurement was
already taken? For example, a forecast goes out at 12:03, and a message
arrives at 12:04 reporting a reading taken at 12:02. Counting that as a
one-minute warning would be misleading. `--issued` compares the **original
issue time** with the **answer's measurement time**. If the latter is
earlier or equal, skip scoring and training for that pair and increment
`nonpositive_lead`. The new reading can still inform the next forecast.

The [weather](series/weather.csv), [traffic](series/traffic.csv) and
[bike](series/bikes.csv) files contain accepted rows, with three Unix
millisecond clocks and no model outputs. Keep the [sources file](series/sources.json)
with them for credits, units, collection length, partial status and hashes.
The `minute` column is a zero-based poll slot. `received_ms` is when the
client had the reading. Only the observation values enter the model.

```sh
cargo ml forecast docs/streams/series/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3
cargo ml forecast docs/streams/series/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000
cargo ml forecast docs/streams/series/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000
```

Use integer clocks in the same units. Issue times cannot go backwards
or precede their own measurement. Without `--issued`, the CLI assumes
row order alone determines availability. It never contacts a provider.

```sh
cargo xtask streams series docs/streams/capture --output target/observations
cargo test --locked -p sklearn-cli --test stream_series
```

`series` also accepts an immutable preview. It validates the event log
and replays the forecasts before selecting the rows. `streams verify`
regenerates the four published files byte for byte. The CLI test runs
the three commands with traces and checks every update against the
recorded answer, issued predictions and aggregate errors.

To reconstruct a [checkpoint](checkpoints/README.md) or export a slice,
specify **inclusive, zero-based scheduled minutes**. Some minutes yield
no new reading. An empty slice for a feed contains just its CSV header.

```sh
cargo xtask streams series docs/streams/capture --through-minute 240 --output target/first-four-hours
cargo xtask streams series docs/streams/capture --from-minute 241 --through-minute 318 --output target/next-78-minutes
```

In each `sources.json`, `minutes`, `partial` and `events_sha256` describe
the input archive. With an upper endpoint, `prefix_events_sha256` covers
the **original bytes of every poll** from minute zero through that
endpoint, even for a slice starting later. `prefix_polls` counts failed
and rejected polls too. Each CSV has its own hash and count of earlier
accepted observations. Use that count to recover the global data row.

### Ask for minutes of warning instead of rows

An irregular stream may deliver five rows in less than five minutes.
Use `--lead MIN MAX` with both clocks instead of `--steps` to ask for
the first measurement in a **positive, inclusive** interval after issue.
Use the clocks' units: here 300,000 to 390,000 milliseconds.

```sh
cargo ml forecast docs/streams/series/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 37 --trace target/warning.csv
```

In `target/warning.csv`, look at data row **37** of the input. At issue
time `1797285855833` the latest traffic reading was 120 vehicles/hour.
Row 40 was measured only 216.167 seconds
after issue. Row 41 is the first match: `1797286196000 − 1797285855833 =
340167` ms. The online model predicted 115.635, the frozen model 108.755
and persistence 120. The answer was 60. The next issue, row 38, expired:
the first measurement at least five minutes later had a lead of
397.929 seconds, beyond the 390-second limit.

`--score-from-row` counts **issues** starting at 1 after the header.
The example uses an early development cutoff. To repeat the
[five-minute study](#forecast-far-enough-ahead-to-act), use the first
data row with `minute >= 240` in each transportation file: row **161**
for traffic and **241** for bikes. Keep all
earlier rows in the input. The trace includes every update.

- `updates = warmup + training_only + scored`. Warm-up issues lacked a
  frozen prediction. Other answered issues before the cutoff train only,
  even when their answers arrive after it. One measurement may answer
  several questions; `distinct_answers` counts it once if any were scored.
- `rows = updates + pending + discarded + expired + nonpositive_lead`.
  A gap clears the queue first. In time-window mode, early measurements
  leave an issue pending. A measurement past its window expires it.
  In step mode, an answer already measured at issue has nonpositive lead.
- The [ordered queue](../../proofs/Streaming.lean) stops as soon as the
  measurement is too early for the oldest issue. The CLI refuses to
  exceed 10,000 pending forecasts. The latest `target_row` is `null`
  in time-window mode because the future row number is unknown.

### Resume an online model

Suppose the last two slopes were 1 and 3. Their average is 2. A saved
prediction using 2 can be exactly right, yet starting the next update
at 2 would be wrong. SGD must continue from **3**. With `--features serde`
the Rust `SgdRegressorFit` snapshot includes the most recent iterate, the
prediction average and its count, the sample clock, settings and stopping
metadata. Save `RegressionStats` too if you want to continue a running
score. Both summaries take space independent of the number of rows.

```rust
use sklearn_rust::linear_model::{SGDRegressor, SgdRegressorFit};

let fit = SGDRegressor::default().partial_fit_one(&[1., 0.], 2.)?;
let bytes = serde_json::to_vec(&fit)?;
let mut next: SgdRegressorFit = serde_json::from_slice(&bytes)?;
next.partial_fit_one(&[0., 1.], -1.)?;
assert_eq!(next.samples_seen(), 2);
```

Use `serde_json` with `float_roundtrip` and the same library version.
Keep feature definitions, column order, pending forecasts and delayed
labels with the caller. For a like-for-like restart, keep the same future
batch boundaries, weights and dense or sparse representation. CSR uses
a smaller intercept step. Loading checks the model settings, dimensions,
finite values and clocks. It does not reconstruct the training history.

```sh
cargo test --locked --features serde --test checkpoints
cargo xtask reference solver_reference
```

[`averaging_clock`](../../proofs/Streaming.lean) checks the count when
each observation adds one iterate. Passive-aggressive I can skip rows of
zero norm, so its count is bounded above by that formula.

### Pause with unanswered forecasts

Suppose you receive two CSV files with the same header. The first
contains `t,v` pairs `(0,10)`, `(1,12)` and the second `(2,11)`, `(3,13)`.
Save them as `target/first.csv` and `target/next.csv` with a `t,v`
header and one comma-separated pair per line.

```sh
cargo ml forecast target/first.csv --target v --level-scale 20 --change-scale 2 --time t --steps 2 --save target/first.json
cargo ml forecast target/next.csv --target v --level-scale 20 --change-scale 2 --time t --steps 2 --resume target/first.json --trace target/resumed.csv
```

The first file has **no labels yet**. The checkpoint contains two open
questions. The first answer in `resumed.csv` links issue row 1 to answer
row 3. The JSON summary now covers four rows, two updates and two pending
questions. A trace contains only answers received in the current segment.

Repeat the same settings and provide only new rows. With `--time` the
clock must advance across the split. Without it the reader cannot detect
repeated input. Use `--save` instead of `--trace` to write a new checkpoint
after resuming. The versioned file includes scores, pending inputs and
predictions, model snapshots and counters. The command checks the SHA-256
of the decoded settings and state, their consistency and a 4 MiB size limit.
It reads back the temporary file before publishing to a new path. The
checksum detects accidental changes; it does not establish authorship.

Try [three actual checkpoints](checkpoints/) saved before the first
five-minute answers arrived. The [Lean result](../../proofs/Streaming.lean)
`forecast_restart` assumes a lossless round trip. The CLI tests check
that premise by comparing serialized state and future scores.

## Iterate in seconds

```sh
cargo xtask streams bench --output target/before.json
cargo xtask streams bench --compare target/before.json --eta 0.1
cargo xtask streams compare docs/streams/before.json docs/streams/after.json --require-equivalent
cargo xtask streams pairs docs/streams/paired.json
cargo xtask streams sparse
cargo xtask streams holdout
cargo xtask streams sensitivity
cargo xtask streams traffic
cargo xtask streams horizon
cargo xtask streams intervals
cargo xtask streams changes
cargo xtask streams recent
cargo xtask streams gaussian
cargo xtask streams blend
```

`bench` times fresh calls on the same small development sample; `compare`
reads saved trials. `sparse` compares immediate and batched updates with
16 stored entries in up to 65,536 columns. See [the measured optimizations](../../benchmarks/fixtures/README.md)
for the tradeoff between throughput and tail latency. Use `bench --capture docs/streams/capture`
to benchmark this entire overnight recording instead. The development
sample is a prefix of the recording, not a separate test set.

**Would the rate you choose now still help later?** The [chronological
check](holdout.json) selects between 0.05 and 0.10 per feed using only
answers received in the first 54 scheduled minutes. Lower MAE wins; ties
or no scores keep 0.05. The cutoff is the last receipt or forecast issue
in that prefix. Only forecasts issued strictly after the cutoff count in
the later comparison. Pending forecasts can still train once resolved.
Carry the state from the start, including the frozen model for each rate.
The 0.10 forecasts are offline alternatives using the original issue times.
The [rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/49)
was fixed before inspecting later scores. Reusing those later scores to
pick new settings would turn them into development data too.

| Feed | Early / crossing / later | Early MAE 0.05 / 0.10 | Chosen | Later MAE 0.05 / 0.10 | Last |
|---|---:|---:|---:|---:|---:|
| °C | 0 / 0 / 74 | — / — | 0.05 | 0.192 / 0.204 | 0.177 |
| Vehicles/h | 23 / 1 / 351 | 18.469 / 18.429 | 0.10 | 36.953 / 37.488 | 36.581 |
| Bikes | 41 / 1 / 536 | 0.309 / 0.340 | 0.05 | 0.434 / 0.453 | 0.394 |

The larger step won the early traffic comparison by just 0.041 vehicles/h.
It lost by 0.535 later. Weather had no shared answers in time to make
a choice. One traffic and one bike question crossed the cutoff.

**Where did those later errors come from?** Split the later targets by
whether their value differs from the last observation available at issue.
This grouping is retrospective. We never supply it to a model or use it
to choose the rate. Compare the selected online learner, its frozen
snapshot and persistence. For a group with `k` of `N` targets and a total
absolute miss `S`:

- `S / k` is its own MAE, undefined for an empty group.
- `S / N` is its contribution to later MAE, in the original units. Add the
  contributions for changed and unchanged readings to recover the total MAE.

For example, three unchanged readings with misses 0, 1 and 2 contribute
`3 / 4 = 0.75` to MAE if there are four targets. The fourth reading changed
and its miss was 4. The total MAE is `0.75 + 1 = 1.75`. The two group
averages, 1 and 4, have different denominators.

In Oslo, the selected learner helped on the 161 changes: its MAE was
1.280 bikes versus 1.311 for the last reading. Across **all** 536 later
questions, that saving was 0.009 bikes per question. Predicting small
moves on the 375 repeats cost 0.050 per question. That explains the
net loss of 0.041 bikes.

### Could one half hour change the result?

Imagine that the model beats the last reading by one unit on each of
three targets. In the next half hour it loses by four on a single target.
Overall it loses by `(−1 − 1 − 1 + 4) / 4 = 0.25`. Take just the last
target out of the score and it wins by one. Averaging the two half-hour
means would give `1.5`, which weights that single target like the other
three combined.

Try [moving the half-hour slider](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#sensitivity-panel).
This [retrospective check](https://github.com/dmoliveira/scikit-learn-in-rust/issues/122)
uses every shared target of the original rate-0.05 forecast. Compare the
online and frozen models separately with the last reading. For each
target subtract the last reading's absolute error from the model's.
Group by **issue minute** in blocks 0–29, 30–59, and so on. Keep all
training updates in place. Removing observations before training would
change later predictions too.

- **All** averages the signed differences across targets. Negative
  favors the model.
- **This block** averages only issues in that half hour, even when the
  answers arrived later. A dash means there were no shared targets.
- **Rest** averages everything outside the chosen block. The range and
  reversal count use only blocks with targets both inside and outside.
  A tie on either side is not a reversal.

For example, [through minute 512](https://github.com/dmoliveira/scikit-learn-in-rust/issues/122)
the traffic model lost by 0.046490 vehicles/hour across 325 targets.
Leaving out the 18 issues scored from minutes 360–389 changed that to
**−0.054886**. Leaving out the *next* block instead gave **+0.329436**.
We had already seen much of this sample when we chose this exercise.
Adjacent errors can be related, and the remaining sets largely overlap.
The [range](sensitivity.json) is neither a confidence interval nor a reason
to discard a difficult period.

At the end of the recording, **no single omission reversed the result**
for either learner. Each range is the smallest to largest remaining
MAE difference from the last reading, in the row's units. Three
weather blocks had no shared answers to remove.

| Feed | Nonempty omissions | Online − last | Frozen − last |
|---|---:|---:|---:|
| °C | 17 | +0.009424 to +0.017951 | +0.025116 to +0.041995 |
| Vehicles/h | 20 | +0.113057 to +0.589895 | +0.145311 to +0.182652 |
| Bikes | 20 | +0.038194 to +0.046872 | +0.029683 to +0.030788 |

The [Rust implementation](../../benchmarks/src/streams/replay/sensitivity.rs)
adds each block's preceding and following totals, in linear time. A
[separate check](../../benchmarks/tests/stream_reference/sensitivity.rs)
filters the independent predictions for each omission and asks scikit-learn
for the three MAEs again. See `omission_total` and `omission_reversal`
in [Lean](../../proofs/Streaming.lean).

### How much warning was left?

At 10:00:00 we predict a reading measured at 10:00:40 and received at
10:01:05. A task that needs a full minute of warning has **too little
time**, even though the answer takes 65 seconds to arrive. The 25 seconds
after measurement are publication and collection delay.

The [lead comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/60)
uses the later targets from `cargo xtask streams holdout`. Require at least
30, 45 or 60 seconds for traffic and bikes, or 5, 10 or 15 minutes for
weather. Compare in milliseconds, including exact equality. Count targets
by source time and again by receipt. Only the first count supplies the
denominator for the selected online, matching frozen and last-reading MAEs.
No qualifying targets means no MAE. The subsets overlap; do not add them.

For a minute's warning on the road, just **8 of 351** later forecasts
qualified by measurement, versus all 351 by receipt. For bikes the
counts were **0 of 536** versus 349. None of the 74 weather measurements
was still 15 minutes away, though all 74 arrived at least that late.
This is why the [four-clock audit](checkpoints/CLOCKS.md) distinguishes
when we issued and shared a prediction from when the provider measured
the answer and the recorder received it.

This is a descriptive check after seeing early lead times. Actual lead
is only known retrospectively. It never changes which forecasts are made,
which labels train the model or which rate is selected. A longer lead can
also select different conditions. For traffic, the reported flow covers
five minutes, part of which may have elapsed before the forecast.

### Forecast far enough ahead to act

If the next reading usually arrives too soon, can we learn a **different
target**? `cargo xtask streams horizon` uses accepted traffic and bike
observations and the original forecast issue times. We [fixed the
rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/64)
before scheduled minute 240. This is an offline experiment.

For an issue at 10:00:00, ignore measurements before 10:05:00. Use the
first reading at or after 10:05:00 if measured by 10:06:30, including
either endpoint. A 10:04:58 reading arriving at 10:05:12 is too early.
A 10:05:30 reading qualifies even if we receive it at 10:06:40. For
traffic, the five minutes of flow ending at 10:05:30 are all after the
forecast, unlike a next-reading target.

- Keep the original two features and predict the change from the current
  reading. Use rate 0.05 throughout and freeze a copy after 12 updates.
  Several other forecasts can already be in flight without a frozen
  prediction. They train on resolution but never enter the comparison.
- At each accepted observation resolve eligible forecasts oldest first.
  Score the predictions saved at issue, then update with those saved
  inputs. Only then issue the next prediction. If the first measurement
  after five minutes is beyond 390 seconds, expire the forecast. Gaps
  over 180 seconds clear pending forecasts and reset the change feature
  before any matches. Retain the learned weights. Outstanding issues at
  the end stay pending.
- Use **only issues from minute 240 onward** for MAE and RMSE. Each
  scored forecast counts once. Several can share a measurement, so the
  [export](horizon.json) gives both the number scored and the number of
  distinct answers. Inspect all issues, including expired, gap and pending
  cases. A missing score means there were no comparable answers.

This task has its own delayed labels. Compare the three methods *within*
it. Differences from the next-reading scores combine the change in
forecast horizon, the available targets and the period being scored.

| Feed | Issued | Expired / gap / pending | Scored / distinct answers | Online MAE | Frozen MAE | Last MAE |
|---|---:|---:|---:|---:|---:|---:|
| Vehicles/h | 232 | 97 / 8 / 4 | 123 / 118 | 83.455 | 84.915 | 82.439 |
| Bikes | 352 | 0 / 6 / 6 | 340 / 340 | 1.724 | 1.662 | 1.626 |

Both learners had warmed up before minute 240. In Espoo, 97 questions
expired because no new reading landed in the allowed window. Treating
each expired forecast as a correct prediction of no change would make
the task look much easier.

### A five-minute traffic feature

Fintraffic reports a rolling five-minute flow. Adjacent readings overlap.
Does adding the change over a whole window help predict the next reading?
We [specified this test](https://github.com/dmoliveira/scikit-learn-in-rust/issues/55)
before minute 180. It is a separate offline comparison at rate 0.05, with
the original two inputs and one additional input:

1. At each accepted traffic reading, find the earlier source timestamp
   closest to 300 seconds ago, within 90 seconds. Take the earlier reading
   on a tie. Clear the history on gaps over 180 seconds.
2. Add `(current − past) / 120`, clipped to `[-1, 1]`, or zero if no
   candidate exists. Store these features when issuing the prediction.
3. Learn from the start. Score **only forecasts issued from scheduled
   minute 180 onward**, using the same warm-up, issue clocks and eligible
   answers as the original model, frozen model and persistence. Use MAE
   first and RMSE second, both in vehicles/hour. Do not reselect a model.

[Every forecast](traffic.json) includes the past reading if available.
Blocks cover 30 minutes of issue times. The overall MAE weights each target
equally, so a block with more answers has more influence. The extra feature
was reconstructed from information available at issuance; it did not run
in the collector. These are dependent observations from one station.

The extra feature lowered MAE in seven of the 14 blocks, including the
first two. Across **267 targets**, it raised MAE from 42.479 to 42.986
vehicles/h and RMSE from 62.553 to 62.790. Frozen MAE was 42.362 and
repeating the last reading cost 42.157. Five questions lacked a usable
lookback, including two after the restart. Counting block wins alone
would hide the size of the losses.

### Can we predict a change before seeing the answer?

The earlier error breakdown sorted readings **after** the next value
arrived. This [separate experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/80)
asks for a probability while the answer is still unknown. We set the rule
before minute 300 and replay it offline using the original issue clocks.

1. For traffic and bikes separately, label an answer 1 if the next
   accepted reading differs from the current value and 0 otherwise. It
   must be measured **after** issue. A gap over 180 seconds discards the
   question. Keep fitted state and counts, but reset the change feature.
2. Score the stored probabilities before learning. Then issue using the
   clipped level, magnitude of the clipped last change and a flag for any
   last change. Even when an answer arrived too late to count as a forecast,
   the two contiguous readings are now known. Rejected polls do nothing.
3. Use binary `SGDClassifier` with log loss, intercept and constant rate
   0.05. Declare classes 0 and 1. Use no penalty, weighting, shuffling or
   averaging. Before training, predict 0.5. Compare with the running
   fraction `(changes + 1)/(answers + 2)` and always predicting 0.
4. Train from the beginning. Score only issues from minute 300 with at
   least 12 **earlier** answers. Check that each scored pair of issue
   and answer clocks matches the original one-step regression target.
   Report pending, skipped and warm-up counts. No answers means no score.

For each answer subtract the running fraction’s squared probability
error from the learner’s. The primary result is the mean of those paired
differences for each feed; a negative number favors the learner. The
[Lean identities](../../proofs/Streaming.lean) `binary_brier` and
`smoothed_brier` show that the running fraction minimizes past squared
error after adding one example of each outcome. It may lose on later data.

For decisions use `p > 0.5`. Positive F1 is twice the correct change
calls divided by actual changes plus predicted changes, with a zero
result when both counts vanish. A method calling no changes can have high
accuracy but zero positive F1. Five equal-width bins compare predicted
and observed fractions; internal ties enter the lower bin, and empty
groups have no means. Brier uses the original probabilities.

```sh
cargo xtask streams changes
cargo xtask reference stream_reference
```

Explore the [stored questions and answers](changes.json) in the
[lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/).
The independent check queries scikit-learn on each prefix, looks ahead
one accepted observation, checks the clocks and counts, and reconstructs
the scores and bins. A single night of related readings does not establish
how well a forecast will work elsewhere.

We [posted the first probabilities](https://github.com/dmoliveira/scikit-learn-in-rust/issues/80#issuecomment-7720798777)
using the 703 polls through minute 300. The traffic classifier gave an
82.40% chance of change. Row 202 repeated **36 vehicles/hour**, measured
44.146 seconds after issue. For bikes the probability was 23.08%. Row
302 repeated **1,049 bikes**, measured 42.922 seconds after issue. These
are two individual outcomes. Use the entire later period for comparison.

From minute 300, both logistic SGD and the running frequency predicted
**change on all 188** scored traffic questions. Both got 162 right.
Their probabilities differed: SGD reduced Brier from 0.120301 to
0.108687. For bikes, SGD called just 13 changes, 11 correctly, out of
100 actual changes. It was 68.6% accurate but caught only 11% of the
changes. The running frequency never crossed 50% on those 290 questions.

```sh
cargo ml changes docs/streams/series/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 201
cargo ml changes docs/streams/series/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 301
```

Try the [minute-360 pause](checkpoints/README.md#restart-with-a-change-probability).
Find the first line in the resumed trace. Which answer row is in the new
file, and which issue row came from the saved model? `change_answer_partition`
in [Lean](../../proofs/Streaming.lean) checks the count with one question
still open, including discarded questions and warm-up.

#### What do the calibration bars leave out?

Try [swapping two probabilities](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#brier-panel).
The first answer is 0, the second 1. Predict 45% and 55%, in that order:
both errors have magnitude 0.45, so Brier is **0.2025**. Reverse the
forecasts and it rises to **0.3025**. Both times the 40–60% group has
two answers, an average forecast of 50% and a change rate of 50%.

The bars describe **group means**. Write `g` for the overall fraction of
changes, `f` for the fraction in a forecast's group and `m` for that
group's mean prediction. Average over answers, so a group with ten
observations carries ten times the weight of a singleton. Then:

| Term | Calculation | Meaning |
|---|---|---|
| Uncertainty `U` | `g(1 − g)` | Loss if every prediction were the overall change rate |
| Resolution `R` | `mean((f − g)²)` | How much the change rates differ between groups |
| Reliability error `C` | `mean((m − f)²)` | Squared gaps between the two bars |
| Grouped Brier | `U − R + C` | Score after replacing each probability with its group mean |
| Within-group difference `D` | `mean((p − m)² − 2(p − m)(y − f))` | Effect of keeping the original prediction paired with its answer |

The original score is **`U − R + C + D`**. In the example, grouping
costs 0.25 either way, so `D` is −0.0475 in the first ordering and
+0.0525 in the other. These are retrospective descriptions. The group
means and final change rate were unknown when the questions were asked.

`BinaryCalibration::decomposition()` reads the existing counts, sums and
original score. It computes the grouped loss directly for each class
and subtracts it from the original loss to recover `D`. This takes two
passes over the bins and constant extra space, even after a restart.
The [reference](../../benchmarks/tests/stream_reference/changes.rs)
instead scores the grouped probabilities with scikit-learn and evaluates
the centered expression for `D` row by row. See `brier_group` and
`brier_within` in [Lean](../../proofs/Streaming.lean).

On those same Oslo questions, the five groups give
`0.225922 − 0.020224 + 0.009504 = 0.215202` for SGD. Keeping the
original probabilities subtracts another 0.008094, giving **0.207108**.
The signed difference for traffic was −0.001387.

### How much history should we keep?

If a station gets quieter overnight, a running average can be slow to
notice. Try one alternative: keep the last **32 eligible answers**, with
one extra change and one extra repeat for smoothing. The [plan](https://github.com/dmoliveira/scikit-learn-in-rust/issues/93)
sets aside issues from minute **420 through 599** for comparison. The
forecast, gap and warm-up rules match the preceding exercise. A gap
discards the question but keeps both histories. A rejected poll adds
nothing. A newly answered question can inform the very next forecast.

For example, at minute 158, before this test period, traffic was 60
vehicles/hour. Of 105 eligible answers, 89 were changes; 26 of the last
32 were changes. At issue time `1797292095198` ms, the two smoothed
forecasts were `90/107 ≈ 84.1%` and `27/34 ≈ 79.4%`. The next reading
was measured **42.802 s** later and received **60.949 s** later. It was
still 60. The recent forecast paid `0.63062` in squared error against
`0.70749` for the full history. The oldest change then left, a repeat
entered, and the next recent forecast was `26/34`. Only the later
forecast can use that repeat.

```sh
cargo xtask streams recent
cargo xtask streams recent docs/streams/capture --from-minute 158 --output target/practice.json
```

Use the second command to find the worked example. It changes the
evaluation period. In [the planned replay](recent.json), the primary
comparison is the mean of the **recent minus full-history** Brier
differences on the same answered questions, separately per feed. A
negative result favors the 32-answer forecast. Inspect 30-minute blocks
by **issue** time to see when the difference arose. Each answer gets
equal weight overall, even in a block with fewer observations.

For all three methods, including the original logistic SGD, also inspect
[log loss and average precision](online.md#10-rank-questions-even-if-no-probability-exceeds-50).
Log loss penalizes confident mistakes. AP measures ranking. A constant
score has AP equal to the observed fraction of changes. When no changes
occur we leave AP blank; with no scored answers all scores are blank.
We compute AP once on retained answers for each feed, without averaging
block rankings or treating adjacent readings as independent.

In the lesson, move the slider to inspect the 32 earlier answers. The
newest answer occupies the lowest bit of `recent_bits`. The [independent
check](../../benchmarks/tests/stream_reference/changes/compare.rs) instead
slices the complete history at each issue, then compares every bit,
probability, loss and block, using scikit-learn for the three metrics.
Once all the scored forecasts have 32 earlier answers, the recent
probabilities have exactly [33 possible ranks](online.md#12-when-does-counting-preserve-the-exact-ranking).
We also check AP and ROC AUC using just two counts per rank. This
tests the score implementation without changing the comparison.
See `rolling_at_issue` and `recent_change_update` in the
[Lean checks](../../proofs/Streaming.lean).

Try the [probabilities we posted](https://github.com/dmoliveira/scikit-learn-in-rust/issues/93#issuecomment-7723114572)
before the first two answers arrived. At minute 420 we had 31 changes
in the last 32 traffic readings and four for bikes. The next traffic
measurement rose from **888 to 900** vehicles/hour, so the recent forecast
cost `(1 − 32/34)² ≈ 0.00346`. Available bikes stayed at **1,055**. Here
the cost was `(5/34)² ≈ 0.02163`. These are individual answers, not the
comparison across all three hours.

On 111 traffic answers the last 32 beat the full history by **0.009786**
in Brier score. On 170 bike answers they saved **0.061232**. Look at
the [six half hours](recent.json): Oslo changed 8 times in the first
30 answers and 16 times in the last 20. A recent history responded to
the increase. Yet its average precision was **lower** there, 0.610 vs
0.640. The probabilities were closer to the outcomes on average without
putting the changes in a better order.

```sh
cargo ml changes docs/streams/series/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 280 --recent
cargo ml changes docs/streams/series/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 421 --recent
```

To test a restart with an answer still in flight, try the
[two saved histories at minute 480](checkpoints/#keep-a-32-answer-history-across-a-pause).
The first new row resolves a forecast from the earlier process.

### When would you call a change?

Suppose a false alarm costs one point and missing a change costs three.
If you trust a probability `p`, an alert costs `1 − p` on average.
Silence costs `3p`. At `p = 1/4` those costs are equal. We break ties
by staying silent. The [decision exercise](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#thresholds)
asks how this rule would have worked on the existing last-32 forecasts.

```sh
cargo xtask streams recent --thresholds
```

Read a line as **at least** the probability in the first column. `TN`
counts correctly predicted repeats, `FP` false alarms, `FN` missed changes
and `TP` correctly predicted changes. The last line **above** the slider
cutoff gives your four counts. If no such line exists, you never raise
an alert. Every tie enters together, so eight identical probabilities
cannot give you eight different operating points.

For 32 previous answers and `k` changes, `p = (k + 1) / 34`. You need
at least 17 changes for **above 50%**: 16 would be a tie. For **above
25%**, eight suffice. A quarter cannot occur exactly on this grid.
See `threshold_step`, `alert_cost` and `recent_alert_cuts` in
[Lean](../../proofs/Streaming.lean).

Try the [bike exercise](https://github.com/dmoliveira/scikit-learn-in-rust/issues/124)
on all 170 answers. At 50% there were 15 false alarms and 51 missed
changes. At 25% there were 70 false alarms and eight misses. **Fewer
calls were correct** (92 instead of 104), yet the cost fell from 168
to 94. Every traffic probability exceeded both cutoffs, so both rules
cost eight. The forecasts, Brier score and training path stayed the same.
We chose the example after seeing the data. The costs are illustrative;
the lowest cost on this recording need not carry over to a new one.

### Can a repeated clue make us too confident?

Suppose both outcomes start equally likely. A clue occurs four times as
often before a change as before a repeat. Now the odds of a change are
4 to 1: a probability of `4/5 = 80%`. If we count a **copy** as an
independent clue, the odds become 16 to 1: `16/17 ≈ 94.1%`. No new
information arrived. If the reading repeats, squared error rises from
`0.6400` to `0.8858`. Try the ratio slider in the
[lesson](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#gaussian-panel).
[`duplicate_likelihood`](../../proofs/Streaming.lean) proves the direction
of this change for ratios above one and equal priors.

The [GaussianNB comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/102)
uses related inputs: scaled level, magnitude of the last step, and a flag
that the step was nonzero. We fit a bell curve for each input within
each class and multiply the densities by the observed class frequency.
We normalize the two results into probabilities. The flag is binary,
and the last two clues are related even after separating by outcome.
This is a reason to **check** confidence. A single recording cannot tell
us which assumption caused an error.

```sh
cargo xtask streams gaussian
cargo xtask reference stream_reference
```

Train from the start on the same eligible answers as the logistic model.
Predict 50% before seeing a label and assign all mass to the sole class
if only one has appeared. Count only questions issued during minutes
**450–599** with 12 earlier eligible answers and a strictly later target
measurement. Gaps over three minutes clear the question and the last
step, keeping the model. A rejected poll contributes no training row.

In [the replay](gaussian.json), each paired difference is Gaussian
squared error minus full-history squared error. Average over the same
answered questions for each feed. Report the 30-minute issue blocks,
log loss in nats with `f64::EPSILON` clipping, and the number of times
each model gave the true outcome **at most 5%**. Zero and one still
count as issued for Brier and the confidence check. Use the largest-error
button to inspect one example after scoring. The [independent replay](../../benchmarks/tests/stream_reference/changes/compare.rs)
refits on the available prefix for [full-history smoothing](online.md#14-learn-a-class-distribution-one-answer-at-a-time)
and checks each issue, answer, score and block.

#### Try the first two questions

We [posted both probabilities](https://github.com/dmoliveira/scikit-learn-in-rust/issues/102#issuecomment-7723743118)
at 04:40:31 UTC on 15 December 2026. The answers were measured at
04:41:00 UTC. Export the accepted rows from the first 1,053 polls to
recreate the two open questions. Remove `--through-minute 450` and use a new
output directory to see what happened.

```sh
cargo xtask streams series docs/streams/capture --through-minute 450 --output target/at-450
cargo ml changes target/at-450/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 300 --gaussian
cargo ml changes target/at-450/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 451 --gaussian
```

| First issue | Gaussian P(change) | Full history | Next accepted value | Gaussian / full Brier |
|---|---:|---:|---|---:|
| Traffic · row 300 | 1.000000 | 0.822148 | 984 → 972 | 0 / 0.031631 |
| Bikes · row 451 | 0.142962 | 0.223451 | 1,056 → 1,056 | 0.020438 / 0.049930 |

Traffic illustrates the difference between a poll and an answer. The
next poll repeated a timestamp and did not count. The new measurement
arrived in minute 452. GaussianNB had assigned a change probability of
exactly one in floating point. This time it was right; a repeat would
have cost a full Brier point and about 36 nats of clipped log loss.
Look at the later blocks before judging how useful that confidence was.

At minute **501**, the reading had just risen from 1,380 to 1,488
vehicles/hour. GaussianNB predicted a change with probability 1. At
minute **503**, a fresh timestamp brought **1,488** again. Even with
both change features now zero, the next probability was 0.999999991.
Minute 504 brought another **1,488**. Those two confident errors cost
almost two Brier points in total. A repeated timestamp would have cost
nothing: it would not have answered either question.

Over 91 traffic answers, GaussianNB made seven confident errors. Its
Brier score was close to the full history (0.087345 vs 0.086630), but
its log loss exceeded **one nat** per answer (1.042 vs 0.325). Over 140
bike answers, GaussianNB had four confident errors. It improved Brier
(0.282679 vs 0.314974) while worsening log loss (0.896 vs 0.841).
Neither comparator made a confident error on either feed. The scores
disagree because log loss penalizes an almost impossible actual outcome
much more heavily.

### Should we split the difference?

Suppose two forecasts give a change a 20% and an 80% chance. If the
reading changes, their Brier losses are 0.64 and 0.04. The mean loss is
0.34. **Average the probabilities first** and you get 50%, with loss
0.25. A repeat swaps the individual losses but leaves the saving at
0.09. In general the saving over the mean of the two losses is a quarter
of the squared disagreement. Neither outcome makes 50% the best of
the three forecasts in this example.

Can we learn which model to trust? We [fixed a rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/120)
after seeing earlier observations and before the final hour. Use the
last-32 forecast `r` and the GaussianNB forecast `g`. Their midpoint is
`m = (r + g) / 2` and the gap is `d = r − g`. For each feed separately:

1. Start with two sums at zero. For the next question use
   `w = clip(0.5 + cross / (1 + squares), 0, 1)`. Issue `w r + (1 − w) g`
   alongside `m`. A weight of 1 picks the last 32, and 0 picks GaussianNB.
2. When an eligible answer `y` arrives, add `d (y − m)` to `cross` and
   `d²` to `squares`, using the **original** probabilities. Train this
   weight on issues from minute 450. The two component models have been
   learning since the start.
3. Only score issues from **540–599**, updating as answers arrive. Subtract
   the equal blend's loss from the learned blend's on each shared answer.
   Negative favors learning. Compare both half hours separately and look
   at the weight **before** each answer in [the replay](blend.json).

With the 20% and 80% example and a first answer of 1, the next weight
on 20% would be `0.5 − 0.3 / 1.36 ≈ 0.2794`. The extra 1 in the denominator
pulls the fit toward an even split when evidence is scarce. This is
one-variable Ridge regression on `d` against `y − m` with a unit penalty,
no intercept and a final clip. The [Lean identities](../../proofs/Streaming.lean)
`equal_blend`, `blend_quadratic` and `blend_minimum` concern past answers.
They give no guarantee about future ones.

There is another way to check the weight. Subtract the recent model's
**total** Brier loss from GaussianNB's over the weight-training rows.
Half that difference is `cross`: here `(0.04 − 0.64) / 2 = −0.30`.
The separate score period starts later, so use the individual training
answers rather than the displayed score averages. Across a restart the
two sums continue, and the penalty is added just once. See `blend_loss_gap`
and `blend_resume` in the same proof file.

```sh
cargo xtask streams blend
cargo xtask reference stream_reference
```

The [reference check](../../benchmarks/tests/stream_reference/changes/blend.rs)
refits scikit-learn Ridge on each earlier prefix after checking both
components against the measurements. To add this separate study to the
eight-study replay, run `cargo xtask streams blend target/field-notes/capture --output target/field-notes/blend.json`.

**Try the first question.** Find the first `prior_updates` count under
each feed in `blend.json`. Why is it positive when the score still has
no answers? It counts the earlier questions used to fit the weight. Check
that the forecast lies between the two probabilities, then score it twice:
`p²` if the value repeats, `(1 − p)²` if it changes. Which answer would
favor learning? Now check the `changed` field.

You can stop the input just before either answer arrives:

```sh
cargo xtask streams series --through-minute 540 --output target/open-questions
cargo ml changes target/open-questions/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 300 --score-from-row 359
cargo ml changes target/open-questions/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 451 --score-from-row 541
```

Both models have one open question and `null` scores. Minute 540 was
the **359th** accepted traffic reading and the **541st** bike reading.
Their weights had already been updated 59 and 90 times respectively.
We [posted both probabilities and the digest of the 1,263 polls](https://github.com/dmoliveira/scikit-learn-in-rust/issues/120#issuecomment-7725493773)
at 06:10:34 UTC on 15 December. Use `prefix_events_sha256` in
`target/open-questions/sources.json` to check the input, including polls
that did not produce a CSV row.

| Question | Weight on last 32 | Learned / equal probability of change | Next measurement (UTC) | Learned / equal loss |
|---|---:|---:|---|---:|
| Traffic · 972 vehicles/h | 0.693189 | 0.877672 / 0.911764 | 06:10:58 · 972 | 0.770309 / 0.831314 |
| Bikes · 1,059 available | 0.860702 | 0.500775 / 0.502782 | 06:11:00 · 1,060 | 0.249225 / 0.247226 |

The minute-541 traffic poll repeated the old timestamp. The next poll
reported a **new timestamp with the same value**. Only the latter
answered the question. GaussianNB had put almost all its probability
on a change. The weight moved from 0.693189 to 0.805384 on recent
history **after** scoring that mistake. The bike count did change, so
the slightly more confident equal blend did better there. These are
two worked answers; the comparison uses the entire eligible hour.

| Feed | Changed / scored | Learned | Equal | Recent | Gaussian | Learned − equal, first / last half hour |
|---|---:|---:|---:|---:|---:|---:|
| Traffic | 29 / 32 | 0.087237 | 0.083317 | 0.090939 | 0.090389 | −0.000909 / +0.011968 |
| Bikes | 35 / 50 | 0.229281 | 0.241348 | 0.226453 | 0.287176 | −0.013290 / −0.010234 |

In traffic, the first 20 answers slightly favored learning. The last
12 reversed that result: the full-hour Brier difference was **+0.003920**.
For bikes it was **−0.012067**, but recent frequency alone did better
still. The [weight on recent answers](blend.json) went from 0.693 to
0.610 for traffic and 0.861 to 0.916 for bikes. Each feed lost one
question to the gap and ended with one pending. The two half hours have
different numbers of answers; the overall difference weights each answer
equally.

### How wide should a forecast be?

Predict 60 with a radius of 12. The interval is 48–72. If we observe
70, the interval covers the answer and costs 24, its full width. If
we observe 75, the miss is three units beyond the upper edge. The score
is `24 + 20 × 3 = 84`. Simply increasing the radius to 25 would cover
both answers but cost 50 even when the observation is exactly 60.

We [specified the comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/76)
before minute 300. It replays the **original** weather, traffic and bike
forecasts at rate 0.05 and repeats the exercise with the last reading.
It uses the same shared targets as the live task. The five-minute
warning experiment and learning-rate selection are separate.

1. At issue time, look at the absolute errors of earlier shared forecasts
   for this feed and method. Only an answer **received by then** can enter
   the history. Include a label just processed at the same millisecond.
   Keep the error history across gaps. Ignore warm-up, rejected and
   unanswered forecasts.
2. Round absolute errors to the nearest millionth of the original unit
   (half up). Take the 18th smallest of 19, counting ties. Use the first
   19 for a fixed radius or the latest 19 for a rolling one. If there
   are fewer than 19 answers, report insufficient history. A radius of
   zero is possible. Use `center ± radius` without clipping.
3. Evaluate issues from minute 300 onward. Count an error equal to the
   radius as covered. For radius `r` and absolute error `e`, use the
   90% interval score `2r + 20 max(0, e − r)`. Compare rolling minus
   fixed **on each target** before taking the mean, separately per feed.
   A negative change favors recent errors. The online comparison is
   primary; also inspect width, coverage and persistence. No eligible
   rows means no score.

Why the second-largest error? On 19 calibration examples, increasing
the radius by one costs 38 in total width and can save at most 20 on
the one larger error. Shrinking by one saves 38 but costs at least 40
on the two largest errors. [`band_rank_optimal`](../../proofs/Streaming.lean)
proves the minimum on those 19 answers, including ties. This is **not**
a guarantee of 90% coverage on future data. Time dependence, delayed
feedback and changing weights all complicate that prediction.

```sh
cargo xtask streams intervals
cargo xtask reference stream_reference
```

The [recording](intervals.json) gives each center, radius and rounded
absolute error, the number of answers available, the last receipt used,
the issue clock and the eventual receipt. The independent check sorts
the scikit-learn errors again at each issue and scores in integer
millionths. To see why the receipt cutoff matters, compare weather’s
three outstanding questions with the single-step traffic task.

All shared answers from minute 300 had enough history. Read each pair
as **fixed → rolling**. Scores and widths are in the original units.

| Center | Covered | Mean width | Mean score |
|---|---:|---:|---:|
| Online · °C | 35 → 33 of 38 | 0.986 → 0.845 | 0.996 → 1.183 |
| Last · °C | 35 → 34 of 38 | 0.800 → 0.826 | 0.958 → 1.195 |
| Online · vehicles/h | 108 → 167 of 188 | 94.254 → 221.243 | 518.366 → 325.094 |
| Last · vehicles/h | 118 → 171 of 188 | 96.000 → 223.021 | 517.277 → 328.979 |
| Online · bikes | 237 → 253 of 290 | 2.070 → 3.052 | 5.252 → 4.648 |
| Last · bikes | 261 → 273 of 290 | 2.000 → 2.993 | 5.310 → 4.579 |

In traffic, the online rolling band cost more than twice as much in
width but missed only 21 times instead of 80. Misses below fell from
35 to 12; misses above fell from 45 to nine. For weather, the narrower
rolling band missed two more low readings and cost more overall.

#### Which end missed?

```sh
cargo xtask streams intervals --endpoints
```

The [endpoint check](endpoints.json) separates readings below the band
from those above it. Use the sign of `observed − center` with the original
rounded error. If the radius is zero, an exact match is still covered.
For every nonempty group, below + covered + above equals the number
of answered questions with both bands available.

Think of each end as a forecast with different prices for a mistake.
At the lower end, being one unit too high costs 19, but being one unit
too low costs 1. Reverse the prices at the upper end. For 75 and the
band 48–72, those two costs are `75 − 48 = 27` and `19 × (75 − 72) = 57`.
Together they give **84**, the same as charging for width and misses.
Inside the interval, the distances to the two ends add up to its width.

These costs are 20 times the **pinball losses** at quantiles 0.05 and
0.95. Both means include every scored question. The Rust reader uses
two `RegressionStats` summaries per band and checks that both costs
recover its mean score and the paired rolling-minus-fixed difference.
[`band_endpoint_losses`](../../proofs/Streaming.lean) proves the identity
in exact arithmetic. The [independent check](../../benchmarks/tests/stream_reference/intervals.rs)
rebuilds signed targets and limits from scikit-learn predictions and
calls `mean_pinball_loss` on each end. This explains the earlier result;
it does not choose a different band.

#### Try it on a CSV

```sh
cargo ml forecast cli/examples/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time event_s --max-gap 180 --bands --trace target/short-bands.csv
```

Find `32,33` in the trace. At row 32 we have just received our 19th
comparable answer. Both online **widths** start at 94.253526. For row 33,
the first error leaves the rolling window and that width drops to 80.311280.
The fixed width stays the same. All four scored answers in this exercise
landed inside both bands. The first 19 comparable forecasts helped choose
the widths; none could use its own error. Empty fields mean no band yet.
`latest.bands` shows the widths for the newest unanswered question.

Try the overnight data with the original issue clocks. The one-based
cutoffs below are the first accepted rows from scheduled minute 300.

```sh
cargo ml forecast docs/streams/series/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --bands --score-from-row 51
cargo ml forecast docs/streams/series/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --bands --score-from-row 201 --trace target/road-bands.csv
cargo ml forecast docs/streams/series/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --bands --score-from-row 301
```

In the road trace, row 204 (minute 305) predicted **35.605502**
vehicles/hour. Row 205 measured **72** just 45.854 seconds after issue.
The absolute error was 36.394498. A fixed radius of 47.126763 covered
it, costing 94.253526. The rolling radius of 25.077922 missed:
`50.155844 + 20 × (36.394498 − 25.077922) = 276.487364`. A narrower
band can cost more. See [the original example](https://github.com/dmoliveira/scikit-learn-in-rust/issues/76#issuecomment-7720971158).

`--bands` uses a fixed row horizon (`--steps`, default 1). It learns
and calibrates before `--score-from-row`. Gaps clear pending questions
and keep past errors. Both histories use [bounded rolling ranks](online.md#9-keep-the-last-19-errors).
Checkpointing preserves the issued radii, including across a
[three-question weather restart](checkpoints/README.md#restart-with-three-different-radii).
Repeat `--bands` on resume. Plain version-one forecasts still use their
original format. Rescale extremely large errors: the stored unit is an
unsigned 64-bit count of millionths.

## Reproduce the evidence

For a quick review, run `cargo xtask streams scorecard`. To inspect your
own recording, append the directory containing `events.jsonl` and its
manifest or immutable preview. The [Rust reader](../../benchmarks/src/streams/replay/scorecard.rs)
checks the original forecasts before running the comparisons. It uses the
same histories of transport changes for all four probability studies. The
recent predictor has already learned from the first 450 minutes when its
questions start training the blend.

On a short recording, the scorecard omits experiments whose start time
has not arrived. After the start, **0 answers and a dash** means the
experiment has no score yet. For instance, the minute-540 forecasts
appear in the blend study before either answer is measured. Neither
question can contribute a zero loss just because it is open.

To rerun the observation studies in one step, use stable Rust and a new output
directory. The recording is already in the checkout.

```sh
cargo xtask streams reproduce --output target/field-notes
```

Start with `target/field-notes/series/traffic.csv`. Find its first accepted
reading at or after minute 450. Now look up that `issue_minute` in
`gaussian.json`. Which predictions had the learner made before receiving
the next reading? Check `changes.json` and `recent.json` for the other
methods' answers to the same question.

The command reads the original event bytes once, checks the checksum,
reconstructs the accepted observations and checks the predictions. It
reuses those clocks and histories across the eight studies. The new
directory contains `capture/` (events, metadata and report), `timeline.json`,
the eight comparisons and `series/` (three observation CSVs and source notes).
The load tests and simulated changes have their own inputs and commands.
To add the two follow-up studies, use the same copy of the observations:

```sh
cargo xtask streams blend target/field-notes/capture --output target/field-notes/blend.json
cargo xtask streams sensitivity target/field-notes/capture --output target/field-notes/sensitivity.json
```

To check the published results or try the individual experiments:

```sh
cargo xtask streams verify
cargo xtask streams replay docs/streams/capture
cargo xtask streams view docs/streams/capture --output target/replay.html
cargo xtask streams drift
cargo xtask streams drift --repeat-seeds
cargo xtask streams drift --batches
cargo xtask streams drift --alarms
cargo test --locked -p sklearn-bench --bin sklearn-bench streams::
cargo test --locked -p sklearn-bench --test stream_archive
cargo test --locked -p sklearn-cli --test stream_series
```

`verify` checks the SHA-256 of [events.jsonl](capture/events.jsonl) against the
[manifest](capture/manifest.json), validates poll order and reconstructs
all three models using the recorded issue times. It compares all issued
predictions, [matched targets](timeline.json), [scores](capture/report.json),
[rate choices](holdout.json), [half-hour omissions](sensitivity.json),
[traffic experiment](traffic.json), [five-minute warning](horizon.json),
[forecast bands](intervals.json), [endpoint losses](endpoints.json), [change probabilities](changes.json),
[recent histories](recent.json), [Gaussian change probabilities](gaussian.json), [Ridge weights](blend.json),
[drift windows](drift.json), [repeated draws](drift-seeds.json),
[delivery schedules](drift-batches.json) and [reset decisions](drift-alarms.json)
to the saved results (absolute tolerance
`1e-9` for model outputs). It also reproduces the development scores and
checks the standalone, paired and control trials for the dense optimizations.
It checks the sparse recordings and regression runs against the model fingerprints
and replays single events to confirm the same final states.
Counts and integral clocks must match exactly.
`replay` prints the summary. Add `--timeline target/targets.json` to export
the scored rows separately. Replaying the log **preserves** the original
service times. Checksums detect changed bytes; they don't authenticate a provider.

Open `target/replay.html` directly in a browser. `view` rebuilds scores and
matched targets from the verified event log, embeds the replay, synthetic
shift and credits, and uses system fonts. No web server or network is needed.
The file contains observation and timing data; keep it with your recording.
An unscored feed shows warm-up counts instead of a zero error.

The load verifier checks window log digests, ordered quantiles, deadlines,
elapsed time, throughput, totals, peaks and sample-weighted RMSE. It also
[bounds pooled ranks](#can-the-window-summaries-rule-out-a-reported-percentile)
and reconstructs both [simultaneous comparisons](#do-identical-programs-meet-the-same-deadlines).
The archive check runs in the Rust benchmark tests.

```sh
cargo xtask reference stream_reference
lake build
```

The [four reference results and eight CSV checks](../reliability/runs/streams-2026-12-15.txt)
cover the completed recording, including the restart. The
[Rust reference tests](../../benchmarks/tests/stream_reference.rs) use
`uv` and PyO3 to call pinned scikit-learn 1.10.0. This optional check can
download dependencies. It compares the online and frozen predictions at
each step, with independent feature construction, delayed-label handling and
scoring for the archived feeds. [Lean 4.36](../../proofs/Streaming.lean)
checks that folding the prefix is independent of future labels
(`forecast_prefix`), the squared-error difference from persistence
(`forecast_excess`), and the exact response of an unpenalized SGD update
with intercept at rate 1/20 (`online_sgd_response`). `forecast_partition`
separates early, crossing and later predictions. `prefix_selection` checks
the MAE decision on equal-length prefixes. `forecast_group_cost` shows why
the two groups account for the full absolute error. `warning_counts` shows
that requiring more warning cannot increase coverage and substituting
arrival for measurement time cannot decrease it. `future_flow_window`
checks the time bounds for a five-minute interval ending 300–390 seconds
after issue. `lookback_pruning`
checks that discarding timestamps older than 390 seconds preserves every
later candidate in order. `scheduled_accounting` partitions
offered rows into on-time, late and dropped. `load_window_folding` shows
that passing state from window to window gives the same final state as
processing all completed rows in order. `p99_difference` checks subtraction
of opposite bin endpoints. `paired_middle_bound` proves that these bounds
carry through to the middle two ranks, including ties. `sparse_untouched` shows that an
unpenalized step on stored entries leaves absent coordinates unchanged.
`row_step_at` checks the updated value at any column visited exactly once.
These are mathematical identities.
The Rust tests exercise the implementation and clock ordering.

### How much time does one command save?

On the 1,381 polls above, the ten separate commands took a median
**136.61 ms** and one `reproduce` took **21.10 ms**. Each trial included
starting the release executable, copying inputs, checking observations,
writing the 16 files and exiting. We checked every file against an
untimed reference **after** stopping the clock. The [log](timing-reproduce.txt)
includes the machine, executable hash, output hashes and raw times per
poll, including rejected polls.

```sh
cargo xtask streams timings --read docs/streams/timing-reproduce.txt
cargo xtask streams reproduce-cost docs/streams/capture --output target/replay-cost.txt
```

The first command rechecks the arithmetic. The second measures your own
machine. With one Rayon thread and balanced ordering, the combined command
finished first in **8/8 pairs**. The median within-pair ratio was 6.669×
(middle half 6.194–7.113×), versus 0.967× (0.885–1.012×) comparing the
combined command with itself. One launch and shared histories save work.
These are workflow costs; the learner's speed per update is a
[separate measurement](online.md).

## What counts as a forecast?

1. **Receive** the reading at time `received_ms` after fetching, decoding and
   parsing. Check source identity, units, bounds, flags and timestamp.
   A repeated value is valid when the source timestamp advances. Stale, future,
   duplicate, out-of-order, malformed or unavailable readings never train.
2. **Resolve** an earlier prediction only when its target timestamp
   `1000 × event_s` is strictly later than the stored `issued_ms`.
   A nonpositive lead is counted separately and skipped. On a gap, discard
   pending predictions and reset the last change to zero. Keep the weights.
3. **Score** online SGD, frozen SGD and persistence against the same target
   when all three predictions existed at issuance. Then **learn** the
   observed change from the original features. Snapshot the weights after
   12 eligible updates. A forecast pending at the end has no label.
4. **Issue** the next forecast: current level + predicted change. Before
   the first update, predict zero change. Each feed has its own learner.
   Its inputs are level and last change divided by the fixed scales below,
   each clipped to `[-1, 1]`. The first change is zero. Targets are in
   original units. The solver uses squared loss, a fitted intercept, constant
   rate `0.05`, one row per `partial_fit`, no shuffling and no penalty.

| Source | Poll every | Max age | Target | Level / change scales |
|---|---:|---:|---|---:|
| New York · °C | 3 min | 18 min | Third subsequent six-minute tick | 50 / 1 |
| Espoo · vehicles/h | 1 min | 5 min | Next accepted reading within 180 s | 6,000 / 120 |
| Oslo · bikes | 1 min | 2 min | Next accepted snapshot within 180 s | 10,000 / 10 |

Lead is **target time minus forecast issue time**. Source age is **arrival
minus source time**. The weather forecast spans 18 minutes of *source time*;
publication delay shortens the useful lead. Network outages and missing
observations affect actual intervals. A skipped schedule slot, a failed
request, a rejected observation, a gap reset and a nonpositive lead describe
different events. No interpolation is used. Host and provider clocks can differ.

Here is the [recorder's own timing](capture/report.json). Each cell shows
**p50 / p99**. Lead uses scored targets, source age uses accepted readings
and fetch time includes all attempts. Model calls only count when run.

| Feed | Lead (s) | Age (s) | Fetch (ms) | Predict (µs) | Update (µs) |
|---|---:|---:|---:|---:|---:|
| Weather | 644.5 / 644.9 | 435.5 / 795.9 | 816 / 2,594 | 1.46 / 89.63 | 5.38 / 1,128.13 |
| Traffic | 42.8 / 102.8 | 35.4 / 84.2 | 665 / 1,141 | 1.25 / 9.92 | 5.00 / 33.63 |
| Bikes | 43.6 / 59.1 | 16.4 / 30.9 | 1,288 / 1,994 | 1.21 / 13.21 | 4.63 / 45.08 |

Among only 88 weather updates, p99 is the slowest one. Polling is far
too infrequent to estimate sustained throughput. For that, see the
[separate load experiment](#load-and-memory).

## One known change

`Signal` draws independent uniform `u, v` in `[-1, 1)` and noise in
`[-0.02, 0.02)` with the locked Rust RNG, seed 42. The label is
`0.25 + 2u − 0.5v + noise` through row 1,024. Replace `+2u` with `−2u`
for the following 1,024 rows. Freeze after 512 labels. Predict before each
update and compute RMSE in non-overlapping 64-row blocks.

| Rows | Online | Frozen | Last target |
|---|---:|---:|---:|
| 961–1,024 · before | 0.0116 | 0.0120 | 1.4822 |
| 1,025–1,088 · shock | 1.4947 | 2.1638 | 1.4871 |
| 1,345–1,408 · recovery | 0.0123 | 2.3967 | 1.7957 |
| 1,985–2,048 · end | 0.0109 | 2.1781 | 1.6688 |

Recovery means two consecutive post-change blocks at or below `0.04` online
RMSE. This run needed 384 new labels. Persistence was slightly better than
online SGD in the first block after the change. This threshold is a diagnostic
for a known shift, not a general-purpose detector or a claim about the sensors.

### Does a larger step help on other draws?

`cargo xtask streams drift --repeat-seeds` uses seeds 42–73. Each pair
sees the same inputs and noise at both rates. The table shows medians over
the [32 pairs](drift-seeds.json), using the same 64-row blocks as above.

| Rate | Before RMSE | Shock RMSE | End RMSE | Labels to recovery | Unrecovered |
|---|---:|---:|---:|---:|---:|
| 0.05 | 0.01160 | 1.51832 | 0.01209 | 384 | 0 |
| 0.10 | 0.01188 | 1.16710 | 0.01216 | 256 | 0 |

The larger step reduced the initial shock and recovered sooner in all 32
pairs. It gave a lower final-block error in **none**. The median final errors
were close. A larger update can follow the change faster but also respond
more to noise once the rule is stable. These seeds vary the random draws,
not the type or size of the shift. Recovery medians use recovered runs only;
paired recovery comparisons require both rates to recover. The independent
scikit-learn check covers both rates at seeds 42 and 73.

### Same weights, different forecasts

Suppose the results of eight tests arrive together. When forecasting the
eighth, we still lack the first seven answers. Compared with immediate
feedback, the average number of missing earlier labels is
`(0 + 1 + … + 7) / 8 = 3.5`. For a full group of size `n` it's `(n−1)/2`;
see [`batch_missing_labels`](../../proofs/Streaming.lean).

```sh
cargo xtask streams drift --batches
```

We [fixed five delivery schedules](https://github.com/dmoliveira/scikit-learn-in-rust/issues/70)
for the same 32 seeds and rate 0.05. Warm up with 512 immediate updates.
Then predict each item in a group before releasing its labels. At delivery,
match the stored predictions to the answers, then call `partial_fit` once
for the group. The solver updates **in order**, using the latest weights
for each gradient. It does not take one step on the average gradient.
Across 57,056 group boundaries the coefficients, intercept and sample clock
matched immediate learning exactly. Scikit-learn independently checked all
15,360 post-warm-up predictions for seeds 42 and 73.

| Group | Mean missing | Before RMSE | Shock RMSE | Paired shock Δ [quartiles] | End RMSE | Recovery rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0.01160 | 1.51832 | 0 | 0.01209 | 384 |
| 8 | 3.50 | 0.01167 | 1.61330 | +0.08963 [0.07151, 0.09852] | 0.01203 | 384 |
| 64 | 31.50 | 0.01152 | 2.33047 | +0.79837 [0.70005, 0.88012] | 0.01220 | 384 |
| 64, first 32 | 30.83 | 0.01151 | 1.90018 | +0.37680 [0.33365, 0.42212] | 0.01205 | 448 |
| 256 | 127.50 | 0.01148 | 2.33047 | +0.79837 [0.70005, 0.88012] | 0.01181 | 384 |

These are medians. For Δ, subtract immediate RMSE **within each seed**
before taking the median. Every delayed schedule raised shock error in
32 of 32 draws. All schedules recovered in every draw. Inspect
[every 64-row window](drift-batches.json) to see why the first shock
looks identical at 64 and 256: both start at the same weights and see
no new labels in rows 1,025–1,088. With a 32-row first and last group
and 64 in between, the next delivery comes halfway through the shock.

Recovery counts rows **forecast** since the flip. It can take longer
to know the result: with groups of 256, the score at 384 rows cannot
be computed until row 512 after the flip. This experiment measures the
cost of waiting for labels in forecast error, separately from the
[time to process them](../../benchmarks/fixtures/README.md).

### Is it time to start over?

The previous experiments knew where to look for a change. What could
we do with just the errors as they arrive? We [fixed this rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/87)
before measuring it. Use rate 0.05 and start monitoring after 512 answers.
For each disjoint group of 16, take the RMSE of the predictions made
**before** each update. If two consecutive groups both exceed 0.04,
discard the fitted model. Predict zero on the next row and learn from
that row onward. No second reset and no replay of the triggering answers.

```sh
cargo xtask streams drift --alarms
cargo test --locked -p sklearn-bench --test alarm_replay -- --nocapture
cargo xtask reference alarm_replay
```

The four streams share the same random numbers for each seed from 1,000
through 1,031. After row 1,024, either reverse the slope instantly, change
it linearly from +2 to −2 over 256 rows, multiply the noise by ten for
64 rows without changing the slope, or change nothing. We compare all
32 pairs in each case. The first row of the table is the primary test.

| Rows 1,025–1,280 | Continue RMSE | Reset RMSE | Paired Δ [quartiles] | Lower / higher / tied |
|---|---:|---:|---:|---:|
| Abrupt | 0.81059 | 0.78436 | −0.02570 [−0.04569, −0.01633] | 31 / 1 / 0 |
| Gradual | 0.44797 | 0.40292 | −0.04198 [−0.05132, −0.03661] | 32 / 0 / 0 |
| Noise only | 0.05814 | 0.42442 | +0.36657 [+0.36338, +0.36900] | 0 / 32 / 0 |
| Stable | 0.01172 | 0.01172 | 0 [0, 0] | 0 / 0 / 32 |

These are medians. Subtract within each seed before summarizing the
differences. The alarm fired at row **1,056** in every reversal and
in **all 32 noise bursts**. The latter were false alarms: the optimal
slope was still +2. There were no early signals and no alarms in the
stable stream. On the last 256 rows, both policies had median RMSE
0.01177 in each case. The largest absolute difference within a pair
in that final period was below `3e-7`.

Try seed **1,008** in the [interactive experiment](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#drift).
Even with an abrupt reversal, starting over raised RMSE from 0.81012 to
0.82072. Then switch to noise only. The first two high groups look like
a reason to act, but abandoning a useful model imposes a much larger
cost. A signal tells us predictions got worse, not why.

The [recording](drift-alarms.json) gives the alarm, delay when applicable,
paired scores and the first 48 monitoring windows per draw. A separate
scalar calculation found all 128 alarm decisions offline, then refit
only on the suffix after each signal. The worst difference over 524,288
predictions and their targets was `1.34e-15` or less. For seeds 1,000
and 1,031, scikit-learn independently checked the learning clocks and
next predictions at 16-row boundaries. [`alarm_prefix` and `post_alarm_labels`](../../proofs/Streaming.lean)
check that future windows cannot move an existing alarm and the first
replacement prediction has no post-alarm labels. The results concern
this synthetic rule and noise distribution.

## Load and memory

The three runs used single-threaded Rust processing loops with `RAYON_NUM_THREADS=1`.
The [original paced](paced/report.json), [optimized paced](optimized/report.json)
and [unpaced](unpaced/report.json) reports
record build, host, clock bounds and settings. Warm up for 512 rows, then
continue the seeded stream, reversing the coefficient every 1,024 processed
rows. A completed row includes one trained prediction and one update.
Throughput uses actual elapsed time including generation, scoring,
instrumentation and scheduled waits. This is a small **two-feature** model.
The runs are not isolated CPU benchmarks.

- **Paced:** offer 20 rows together every 20 ms. Measure response from group
  due time through each update. A row completing at or beyond 20 ms is late.
  Skip an entire group if already a period behind at its start. No unbounded
  queue or synthetic latency for dropped rows. The generator advances only
  for completed rows. Five-minute windows: [original](paced/windows.jsonl) ·
  [optimized](optimized/windows.jsonl).
- **Unpaced:** run as quickly as possible with no sleep, deadline or response
  clock. [Five-second windows](unpaced/windows.jsonl). A 30-second throughput
  observation cannot establish sustained capacity.
- **Latency:** the load harness uses fixed-size histograms (exact through 63 ns,
  then 32 bins per power of two) merged by sample count. Each p50/p95/p99 is
  the nearest-rank bin ceiling, at most 3.125% above the sample and capped
  at the measured maximum. Clocks include timer overhead. For sparse *live*
  observations we retain the actual per-call durations and use nearest ranks
  directly. The fetch clock also covers HTTPS, gzip and parsing.
- **Memory:** sampled process resident bytes after warm-up, roughly once per
  second and at window boundaries. Peaks may miss short spikes. A flat trace
  in this workload would not prove absence of leaks. Neither network buffers
  nor archived replay data are part of the load process.

### Can the window summaries rule out a reported percentile?

Consider 99 calls at 10 ns in the first window and 101 at 40 ns in the
second. The pooled median (rank 100) is 40 ns. Change just one call in
the second window to 11 ns. The median, p95, p99 and maximum **within
each window** stay the same, but the pooled median drops to 11 ns.
We cannot recover it by averaging medians.

We can still rule out 9 ns. From the two medians alone, at most 49
calls in the first window and 50 in the second can be that fast. That
is only 99 calls, one short of rank 100. The [Rust check](../../benchmarks/src/streams/soak/ranks.rs)
uses all four ranks per nonempty window. For a reported pooled bin
`[low, high]` at one-based rank `k`, add the minimum counts strictly
below `low` and the maximum counts through `high` across windows.
The first sum must be below `k` and the second at least `k`. See
[`pooled_rank_bounds`](../../proofs/Streaming.lean).

The same counting rule checks the number of responses strictly below
20 ms. If the deadline cuts through a bin, calls in that bin can fall
on either side. Only completed rows contribute latency samples. Passing
these checks rules out some inconsistencies; it cannot replace the
original histograms or reconstruct the exact call durations.

### Reconstruct hours of model errors

```sh
cargo xtask streams check-load docs/streams/unpaced
cargo xtask streams check-load docs/streams/paced
cargo xtask streams check-load docs/streams/optimized
```

`check-load` verifies the report and window log, then [replays the seed](../../benchmarks/src/streams/soak/audit.rs)
without delays or calls to the estimator. Starting from zero, for inputs
`x, y` and label `t`, compute the residual `e = t − (a·x + b·y + c)`
before updating `(a, b, c)` by `0.05 · e · (x, y, 1)`. Discard the first
512 errors but keep those updates. For each window process its completed
count, including late rows. A window with no completions has no score and
does not advance the input stream. Compare each RMSE and the whole-run
RMSE to absolute tolerance `1e-9`.

This check shares the input generator and assumes the recorded counts.
It tests the update independently of the solver and catches mistakes
such as swapping two equal-size windows' scores. It cannot reconstruct
latencies, the timing of drops within a window or individual predictions
from the scores. Its work scales with processed rows, so it is opt-in.
For at least four windows it also compares median window-end RSS for
the first and last `floor(window count / 4)` windows.

#### Completed runs · 14–15 December 2026 UTC

| Run | Windows | Completed | Dropped | Late | On time | Completed/s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unpaced · 30 s | 6 | 19,019,478 | — | — | — | 633,982.45 | 7.594 |
| Original · 9 h | 108 | 32,358,940 | 41,060 | 6,562 | 99.8530% | 998.73 | 7.406 |
| Ordered update · 6 h | 72 | 21,563,740 | 36,260 | 3,218 | 99.8172% | 998.32 | 7.609 |

| Run · clock | p50 | p95 | p99 | Maximum | Worst window p99 |
|---|---:|---:|---:|---:|---:|
| Unpaced · predict (ns) | 41 | 42 | 42 | 14,496,167 | 42 |
| Unpaced · update (ns) | 1,311 | 1,503 | 1,759 | 59,681,875 | 2,623 |
| Original · predict (ns) | 42 | 503 | 1,887 | 69,176,458 | 3,007 |
| Original · update (ns) | 1,855 | 4,991 | 11,007 | 145,154,709 | 41,983 |
| Original · scheduled response (ms) | 3.604 | 4.981 | 7.995 | 203.184 | 18.874 |
| Ordered · predict (ns) | 42 | 463 | 2,431 | 96,393,250 | 3,583 |
| Ordered · update (ns) | 85 | 1,343 | 4,607 | 131,627,917 | 7,295 |
| Ordered · scheduled response (ms) | 3.670 | 4.981 | 8.651 | 154.630 | 19.399 |

The scalar replay matched all **186 window RMSEs** and all three pooled
RMSEs exactly on the recording host. The paced processes ran for
32,400.001 and 21,600.003 elapsed seconds. Median window-end RSS was
slightly lower in the last quarter of each run:

| Run | Windows per quarter | First → last median MiB | RSS samples | Windows with misses | Missed / offered |
|---|---:|---:|---:|---:|---:|
| Original | 27 | 5.172 → 5.094 | 32,184 | 55 / 108 | 47,622 / 32,400,000 |
| Ordered | 18 | 6.203 → 6.156 | 21,456 | 34 / 72 | 39,478 / 21,600,000 |

Look at [original window 70](paced/windows.jsonl#L70). Response p99
was 18.874 ms, inside the 20 ms deadline. Yet 11,460 rows were dropped
and 1,607 completed late. More than 4% of the 300,000 offers missed the
deadline. The histogram cannot tell you that: it includes only completed
rows. This is why the on-time fraction uses **every offer**.

### Faster updates and the scheduler

```sh
cargo xtask streams compare-load docs/streams/paced docs/streams/optimized
```

The [comparison](load-comparison.json) keeps each run’s pooled p99 separate
from the **median of window p99s** during the overlap. The original process
started earlier. To limit time-of-day differences, use full windows wholly
inside the shared schedule, then pair the closest starts within half a window,
without reuse. Times are nominal, anchored at each process’s UTC start.
If the end clock differs from the schedule by more than a second, skip
matching. Never split counts or reconstruct a percentile from averages.

On-time fraction is `(completed − late) / (completed + dropped)`. Windows
with no completions count toward misses but have no latency samples. The
two processes ran concurrently alongside collection, builds and other
work. Window boundaries differ and drops can put the generators at different
rows. A difference in response time cannot be attributed to the solver alone.

In the [pair inspector](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#match-panel),
move the slider to read **one pair**. Use the window numbers to look up
the two lines in [the original](paced/windows.jsonl) and
[optimized](optimized/windows.jsonl) logs. Each side keeps its own clock.
If one window begins 45 seconds later, two five-minute windows share
255 seconds. At exactly half a window of separation, take the earlier
available match. No windows are reused.

Subtract **optimized minus original** in each pair, then take the median.
For example, p99s of `10, 20, 30` ns and `20, 30, 10` ns have identical
medians, yet the paired changes `+10, +10, −20` have median **+10 ns**.
For latency, subtract opposite bin endpoints to get each possible range
and take the median of each endpoint column independently. Sign counts
use the reported p99s. For misses, subtract the sums `late + dropped`.
The `*_x2` fields store twice each median so that even half a nanosecond
survives. See the [independent log check](../../benchmarks/tests/stream_archive/matched.rs)
and `common_window_span` and `paired_deadline_delta` in
[Lean](../../proofs/Streaming.lean). These are descriptive comparisons:
adjacent windows can be affected by the same pause.

#### What happened during the shared hours?

**Updates finished faster in all 71 pairs, while the median change in
scheduled response p99 was zero.** The two UTC end clocks differed from
their schedules by 357 and 236 ms. The ordered windows began 108.385 s
later than their partners, sharing 191.615 of every 300 s. Each side
offered 21,300,000 rows in the matched windows.

| Build · windows | Dropped | Late | Missed | On time | Completed/s | Median window p99 · predict / update / response (ns) |
|---|---:|---:|---:|---:|---:|---:|
| Original · 17–87 | 34,720 | 5,817 | 40,537 | 99.809685% | 998.370 | 1,855 / 9,983 / 4,980,735 |
| Ordered · 2–72 | 34,400 | 3,011 | 37,411 | 99.824362% | 998.385 | 2,175 / 4,223 / 4,980,735 |

| Ordered minus original | Median paired change | Range from bin rounding | Lower / tied / higher |
|---|---:|---:|---:|
| Missed offers | 0 | Exact count | 21 / 34 / 16 |
| Prediction p99 (ns) | +416 | +353 to +447 | 3 / 1 / 67 |
| Update p99 (ns) | −5,632 | −5,695 to −5,377 | 71 / 0 / 0 |
| Scheduled response p99 (ns) | 0 | −131,071 to +131,071 | 21 / 37 / 13 |

The **total** fell by 3,126 misses: 320 fewer drops and 2,806 fewer
late completions. A zero median can hide large changes in both directions.
Try **Biggest gap in misses** in the inspector. Pair 55 compares
[7,811 misses](paced/windows.jsonl#L71) with [5,993](optimized/windows.jsonl#L56),
a decrease of 1,818. Step back to pair 54. The same comparison goes
from [13,067](paced/windows.jsonl#L70) to [14,514](optimized/windows.jsonl#L55),
an increase of 1,447. Both pairs had faster updates. The full runs cover
different hours, which is why comparing their overall percentages gives
a different impression. The next experiment measures variation even
between copies of a single build.

### Do identical programs meet the same deadlines?

If one copy wakes just a few milliseconds later, it can miss a deadline
even when both models make the same prediction. Try this offline:

```sh
cargo xtask streams together --read docs/streams/together --expect-pair docs/streams/borrowed-paired.json
# Optional two-minute exercise: run your own build three times side by side.
cargo xtask streams together --record target/three-clocks --output target/three-clocks.json
```

The [two-hour study](https://github.com/dmoliveira/scikit-learn-in-rust/issues/106)
uses the [two binaries from the short benchmark](../../benchmarks/fixtures/README.md#fifth-iteration-borrow-the-input-row-too).
Worker [A](together/a/windows.jsonl) prepares a matrix and vector.
[B](together/b/windows.jsonl) borrows a row and uses a scalar label.
[C](together/c/windows.jsonl) is a second process running B's executable.
We assigned the roles before launch. For a fresh comparison pass
`--baseline PATH_A --candidate PATH_B --window-seconds 300` when recording.
Use local release executables of `sklearn-bench` that support `streams soak`.
On the original host we also used `--expect-pair` to require the exact
binary hashes from the earlier benchmark. A rebuild may have different bytes.

Each worker offers 1,000 rows/s, in groups of 20. All 24 windows per
process are saved. The [comparison](together/comparison.json) uses
**windows 2–23** for all three, giving each worker 6,600,000 offers.
The first and last windows are always excluded from matching. The start
times must be within two seconds and the end times within one second of
each process's schedule. All three windows must overlap.

Count every late completion and dropped offer. Compare the **total**
misses B minus A. Put C minus B alongside it. If only B has an extra
group of 20 drops, B minus A increases by 20 and C minus B decreases by
20. The two changes share B, so they cannot serve as independent trials.
See `three_way_overlap` and `shared_candidate_totals` in
[Lean](../../proofs/Streaming.lean). The [interactive chart](https://dmoliveira.github.io/scikit-learn-in-rust/streams/#together-panel)
also shows the paired p99 changes and their bin bounds.

Collection, longer load runs and builds shared this machine. A late row
updates the model; a dropped row does not advance the synthetic stream.
After different drop counts, two workers can be at different examples
even in the same second. `--read` checks every window against its own
completed prefix. Memory figures use all windows, including the two
excluded from matching. A flat median alone cannot rule out a leak.

#### Two hours side by side · 15 December 2026 UTC

**A faster update did not translate into fewer missed deadlines.** B's
update p99 was lower than A's in all 22 comparisons. Yet B missed **55
more offers**: it dropped 60 more and finished five fewer late. C, running
the same code as B, missed **34 fewer** than B. The median paired change
in response p99 was zero for both comparisons.

| Windows 2–23 | Dropped | Late | Missed | On time | Completed/s |
|---|---:|---:|---:|---:|---:|
| A · owned | 360 | 19 | 379 | 99.994258% | 999.9457 |
| B · borrowed | 420 | 14 | 434 | 99.993424% | 999.9364 |
| C · same as B | 380 | 20 | 400 | 99.993939% | 999.9426 |

| Paired difference in window p99 | Median in ns [bin bounds] | Lower / tied / higher |
|---|---:|---:|
| B − A · predict | −40 [−47, −29] | 14 / 7 / 1 |
| B − A · update | −424 [−439, −393] | 22 / 0 / 0 |
| B − A · scheduled response | 0 [−131,071, +131,071] | 1 / 20 / 1 |
| C − B · predict | 0 [−7, +7] | 5 / 17 / 0 |
| C − B · update | +48 [+33, +63] | 0 / 2 / 20 |
| C − B · scheduled response | 0 [−131,071, +131,071] | 1 / 20 / 1 |

Try **Biggest B/C miss gap**. In window 20, A, B and C dropped 80,
120 and 80 offers respectively. None finished late. B's reported
response p99 was **262,144 ns lower** than A's, even though B missed
40 more deadlines. We can measure how quickly completed rows finished
without learning anything about the latency of a row we dropped.

| All 24 windows · 7,200,000 offers each | Completed | Dropped / late | Completed/s | Median end RSS · first → last 6 (MiB) | Peak MiB | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| [A](together/a/report.json) | 7,199,600 | 400 / 19 | 999.9439 | 6.336 → 6.344 | 7.766 | 0.405342215 |
| [B](together/b/report.json) | 7,199,540 | 460 / 14 | 999.9356 | 6.141 → 6.219 | 7.719 | 0.405343903 |
| [C](together/c/report.json) | 7,199,560 | 440 / 20 | 999.9385 | 6.203 → 6.219 | 7.750 | 0.405343340 |

All three starts read **03:53:55.287 UTC**. Each matched window shared
300 seconds on these clocks. End clocks were 14, 14 and 12 ms past
schedule. The [recorded hashes](together/recording.json) matched the
[prespecified executables](https://github.com/dmoliveira/scikit-learn-in-rust/issues/106#issuecomment-7722826770).
The seeded scalar calculation agreed exactly with every window and each
whole-run RMSE. The [independent reconstruction](../../benchmarks/tests/stream_archive/matched.rs)
also checks the drop and late counts, clock overlap and rounding bounds.
One concurrent run cannot isolate a code effect from scheduling.

### Is waiting the bottleneck?

The [short scheduling experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/58)
changes only the wait before a group is due. The scheduled time is fixed
even if the process wakes up late.

- **A:** ask the OS to sleep for the remaining time.
- **B:** first request a wake-up 2 ms early. If time remains when the
  process wakes, sleep again for that remainder. Neither method spins.

```sh
cargo xtask streams waits --read docs/streams/waits.json
cargo xtask streams waits --read docs/streams/waits-long.json
cargo xtask streams waits --read docs/streams/waits-burst.json
# Optional: repeat all 32 trials, about eight minutes
cargo xtask streams waits --output target/my-waits.json
# Optional: same design with five-minute trials, about 160 minutes
cargo xtask streams waits --long --output target/my-long-waits.json
# Optional: offer 2,000 rows every 20 ms for 32 one-minute trials
cargo xtask streams waits --burst --output target/my-burst-waits.json
```

The [release build](https://github.com/dmoliveira/scikit-learn-in-rust/commit/3ca3ec5)
used one process, eight A/B pairs and eight A/A controls in [one recording](waits.json).
Each round interleaves a comparison and a control, balancing which pair
runs first and which member runs first. Each trial restarts the generator
and model, warms up for 512 rows and offers 15,000 rows over 15 seconds.
If a group is dropped, the processed input prefixes can differ in length.
The scalar check reproduces the error on each actual prefix.

The split wait reduced scheduled response p99 in **8 of 8 pairs** on this
Mac. The median within-pair change, **B minus A**, was −2.425 ms
[−2.559, −2.425]. With one sleep on both sides, it was 0.000 ms
[−0.197, 0.000], lower in 3 of 8 pairs. Brackets give the medians of the
lower and upper halves. Subtract within each pair before taking the median.

| Eight trials per side | Predict p99 ns | Update p99 ns | Response p99 ms | Sleep requests |
|---|---:|---:|---:|---:|
| Control · A | 503 | 5,375 | 5.046 | 6,000 |
| Control · B (same wait) | 503 | 5,439 | 4.981 | 6,000 |
| A · single | 483 | 5,503 | 4.981 | 6,000 |
| B · split | 503 | 5,439 | 2.556 | 7,886 |

Latencies here are medians of per-trial p99s. All 480,000 offered rows
finished on time, with zero drops, so this run cannot distinguish the
policies by deadline misses. The split wait made **31.4% more sleep
requests**, counting the final wait in each trial. This count measures
neither CPU time nor energy. The short trials ran alongside both long
experiments on a shared machine. The long runs used the original wait.
OS timer behavior can differ on another host.

### What changed after 160 minutes?

The [longer comparison](https://github.com/dmoliveira/scikit-learn-in-rust/issues/59)
used [this build](https://github.com/dmoliveira/scikit-learn-in-rust/commit/b2c0582)
and restarted the model every five minutes. We offered 300,000 rows per
trial, with the same seed, warm-up, deadline, order and two wait policies.
The [32 trials](waits-long.json) include every stall. Monotonic clocks
measure durations; UTC timestamps establish order but can shift as the
wall clock is corrected.

Split sleep again lowered response p99 in **8 of 8 pairs**. The paired
median was **−2.425 ms [−2.425, −2.327]**, compared with 0.000 ms
[−0.131, 0.000] in the same-wait control (three lower). The short and
long trials have the same median change, to the histogram's resolution.
But this time the single-sleep side missed 20 deadlines and the split
side missed 120. Each side was offered 2.4 million rows. The table gives
medians of trial p99s and totals over eight trials.

| Wait | Predict ns | Update ns | Response ms | Late | Dropped | On time | Sleeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single | 543 | 4,159 | 4.981 | 0 | 20 | 99.999% | 119,999 |
| Split | 543 | 4,223 | 2.556 | 20 | 100 | 99.995% | 154,545 |
| Control · A | 567 | 4,863 | 5.112 | 144 | 4,420 | 99.810% | 119,769 |
| Control · A again | 591 | 5,055 | 4.981 | 108 | 3,400 | 99.854% | 119,820 |

The split policy requested **28.8% more sleeps**. It dropped one group
in each of pairs 1, 3, 4, 6 and 7. Its 20 late rows all came in pair 7.
The single-sleep side dropped one group in pair 5. The controls had
larger disturbances: in pair 6, one side dropped 3,980 rows, the other
1,820. The largest completed response there took 46.11 ms. Adjacent
periods on a shared host can see very different interruptions. These
counts do not establish that splitting the sleep caused more misses.
We kept the single-sleep default.

The independent scalar recurrence reproduced all 32 trial RMSEs exactly,
covering six distinct completed lengths from 296,020 to 300,000. Dropped
rows count against the deadline but never enter either the latency
histogram or the learning sequence.

### Does the same wait help with larger bursts?

The [burst scheduling study](https://github.com/dmoliveira/scikit-learn-in-rust/issues/72)
keeps the 20 ms period and changes the group from 20 to 2,000 rows.
Each trial offers 6 million rows over one minute, after the same 512-row
warm-up. The two wait policies and the interleaved A/A control run in
[one process](https://github.com/dmoliveira/scikit-learn-in-rust/commit/10c4bf6)
using borrowed inputs. Use the [trial summaries](waits-burst.json) to
compare the waits within each pair. The next experiment tested two
different builds on the same offer at an earlier time.

**The typical response improved, but more rows missed their deadline.**
Across eight pairs, split minus single response p99 was −2.359 ms
[−2.392, −1.769], lower in seven. The same-wait control gave 0.000 ms
[−0.131, +0.066], lower in three. Each side received 48 million offered
rows. Times are medians of trial p99s; counts sum over eight trials.

| Wait | Predict ns | Update ns | Response ms | Late | Dropped | On time | Sleeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single | 42 | 83 | 5.112 | 0 | 4,000 | 99.992% | 23,998 |
| Split | 42 | 85 | 2.753 | 26,847 | 44,000 | 99.852% | 30,956 |
| Control · A | 42 | 84 | 5.112 | 44,915 | 70,000 | 99.761% | 23,929 |
| Control · A again | 42 | 85 | 5.112 | 22,723 | 32,000 | 99.886% | 23,962 |

All **70,847** misses for the split policy occurred in comparison
pair eight. Its response p99 rose to 17.826 ms against 5.112 ms.
The single-wait side dropped two groups in pair five. The controls also
saw interruptions: their last two paired changes were +8.651 ms and
−4.981 ms. Builds, other trials and long runs shared this host. We
cannot isolate the cause of the stalls. We kept all trials and the
single-sleep default.

Allowing for histogram rounding alone, the median change was between
−2,424,831 and −2,228,225 ns. Seven pairs were lower and one higher.
The control range was −131,071 to +131,071 ns, with three lower, two
higher and three unresolved. The independent scalar replay checks all
32 scores, including the five distinct completed lengths from 5,930,000
to 6,000,000 rows.

### Does a quicker update help in a burst?

An active-loop benchmark leaves out the time waiting for the next group.
The [burst experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/65)
uses the two executables from the [dense update comparison](../../benchmarks/fixtures/README.md#fourth-iteration-reuse-the-fitted-dense-coefficients).
Both run the original single-sleep schedule. Offer **2,000 rows at once**
every 20 ms. Each row gets its own prediction and update. This is not one
2,000-row model update. A row near the end also waits for earlier rows in
the burst.

```sh
# Review all 32 recorded trials without running the binaries.
cargo xtask streams bursts --read docs/streams/bursts.json

# Optional: repeat with two local release executables, about 32 minutes.
cargo xtask streams bursts --baseline target/a/release/sklearn-bench --candidate target/b/release/sklearn-bench --output target/my-bursts.json
```

Use `cargo build --locked --release -p sklearn-bench --bin sklearn-bench
--target-dir target/a` at [a9a79d2](https://github.com/dmoliveira/scikit-learn-in-rust/commit/a9a79d2)
and `--target-dir target/b` at [d8e1e78](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d8e1e78).
Use a checkout containing the [runner](https://github.com/dmoliveira/scikit-learn-in-rust/commit/58b55d2)
for the comparison. Each worker restarts from the seed, warms up with 512
examples and receives six million offered rows over one minute. The
workers run one at a time. Eight pairs compare the original and optimized
updates; eight interleaved controls use the optimized build on both sides.
The side that runs first alternates.

Compare **scheduled response p99 within each pair**. Look at dropped and
late rows separately. The [recording](bursts.json) keeps the binary hashes,
order, host and each full one-window report. Verification reconstructs the
one-line window log and checks its digest, then sorts trials by completed
count. One scalar replay suffices to check all 32 RMSEs because each
trial sees a prefix of the same sequence. The archive verifier also matches
the binary hashes to the active-loop study. A same-build control shows
variability during this run; it cannot remove the effects of background
work. Different group sizes, programs and run times make this a separate
experiment from the sleep comparison.

**Results on this Mac.** The median paired change in scheduled-response
p99 was −0.131 ms [−0.131, 0.000]. Five pairs were lower,
three tied. The same-build change was 0.000 ms [0.000, +0.131], lower
in one pair, higher in three and tied in four. Each side received 48
million offered rows. Latencies below are medians of trial p99s; counts
include all eight trials on each side.

| Side | Predict ns | Update ns | Response ms | Late | Dropped | On time |
|---|---:|---:|---:|---:|---:|---:|
| A · copy weights | 42 | 211 | 5.243 | 0 | 0 | 100.000% |
| B · reuse weights | 42 | 84 | 5.112 | 0 | 2,000 | 99.996% |
| Control · B first column | 83 | 85 | 5.112 | 1,762 | 2,000 | 99.992% |
| Control · B second column | 83 | 85 | 5.243 | 3,266 | 2,000 | 99.989% |

The optimized worker dropped a whole group in pair seven, even though
that pair had the largest p99 improvement (0.393 ms). Dropped work has
no response sample. The controls also missed deadlines, including one
41.366 ms maximum response. These are reasons to inspect both measures
before calling a build better at meeting deadlines. The capture, paced
loads, scheduler trials and development work shared the host.
Both executable hashes matched the dense study. Scalar RMSE matched
exactly for all 32 trials, including the 5,998,000-row prefixes.

### Could bin rounding change the answer?

Imagine 100 calls. In trial A, 99 take 128 ns and one takes 150 ns.
In B, all take 129 ns. The exact 99th time is 128 ns in A and 129 ns
in B. But the bin for 128–131 ns reports 131 ns in A and caps at B’s
maximum of 129 ns in B. **A reported improvement of 2 ns hides a
slowdown of 1 ns.**

The [secondary check](https://github.com/dmoliveira/scikit-learn-in-rust/issues/66)
uses the bin’s lower edge and the reported value as bounds. If p99 is the
last sample (fewer than 100 completions), use the exact maximum. Both
`waits --read` and `bursts --read` subtract opposite endpoints for each
pair: `[B low − A high, B high − A low]`. In the example that gives
`[−3, +1] ns`, so the direction is unresolved. The Rust check keeps
integer nanoseconds and sums the middle two values before dividing by two.

Take the **median of the lower bounds** and the **median of the upper
bounds** separately. They bound the median of the exact paired differences
even when sorting changes the order. In the 15-second trials the range was
−2,490,367 to −2,293,761 ns for split versus single sleep: all eight pairs
still favored split. The control spanned −131,071 to +131,071 ns, with
three lower and five unresolved. These ranges reflect only the histogram
resolution. The quartiles above describe variation among the observed
pairs. Neither calculation gives a confidence interval.

The five-minute trials gave the same split range **[−2,490,367,
−2,293,761] ns** and eight strictly lower pairs. The control interval
was again [−131,071, +131,071] ns, with three lower, one higher and
four unresolved.

In the burst test the median bound was **[−262,143, −1] ns**. Five
pairs were strictly lower and three unresolved. Even though this bound
excludes zero, it allows an improvement of just one nanosecond. For the
same-build control the interval was **[−131,071, +131,071] ns** with
one lower, three higher and four unresolved.

## Run fresh experiments

Each command requires a new output path. Only `capture` contacts public APIs.
It accepts 1–1,440 minutes and polls at minute zero through `minutes − 1`.
For a quick feed check choose `--minutes 1`; that records no scored forecast.
HTTPS requests have a 12-second timeout, no redirects, and 512 KiB limits
before and after gzip decoding. Late schedule slots are skipped. Avoid
running multiple collectors against the same endpoints.

```sh
cargo xtask streams capture --minutes 600 --output target/streams/new
cargo xtask streams replay target/streams/new --timeline target/streams/targets.json
cargo xtask streams soak --seconds 32400 --rate 1000 --window-seconds 300 --output target/streams/paced
cargo xtask streams soak --seconds 21600 --rate 1000 --window-seconds 300 --output target/streams/optimized
cargo xtask streams soak --seconds 30 --rate 0 --window-seconds 5 --output target/streams/unpaced
```

The recorder used [baa128d](https://github.com/dmoliveira/scikit-learn-in-rust/commit/baa128dc540b16f4f37dada699cbdd3fbe91e47f)
through minute 583 and [c42e86f](https://github.com/dmoliveira/scikit-learn-in-rust/commit/c42e86f)
after the [interruption](#what-if-the-recorder-stops). The final polls
used an optimized build, so individual service times and RSS samples
span two processes. The original load and shift experiments used [5311456](https://github.com/dmoliveira/scikit-learn-in-rust/commit/5311456b9d18103e070cedcb23cfdacd20f1b5a6).
The second paced run used [dddb25a](https://github.com/dmoliveira/scikit-learn-in-rust/commit/dddb25a279bdacafb395dd0060cb04df2d5ad9ca)
with the ordered SGD optimization. Launch paced runs in separate terminals
for an overlap, or use the same commands with shorter durations (e.g.
`--seconds 15 --window-seconds 5`) to check the harness.
Use the current checkout for timeline export and offline verification.

### Check a partial run

Once both processes have written a complete interval, use a new output
directory to check the available data without interrupting collection:

```sh
cargo xtask streams preview --capture target/streams/new --paced target/streams/paced --rate 1000 --output target/streams/preview
cargo xtask streams view target/streams/preview --output target/preview.html
```

Once the preview includes minute 450 and the earlier comparisons have
eligible targets, the same workflow works on the partial observations:

```sh
cargo xtask streams reproduce target/streams/preview --output target/partial
SKLEARN_STREAM_PREVIEW=target/partial cargo xtask reference stream_reference
```

`target/partial/capture/preview.json` identifies a partial recording and
keeps the event digest. The CSV source notes also mark it as partial.
The original preview retains the separate load data. For shorter runs,
pick individual studies as they become available:

```sh
cargo xtask streams holdout target/streams/preview --output target/streams/preview/holdout.json
cargo xtask streams sensitivity target/streams/preview --output target/streams/preview/sensitivity.json
cargo xtask streams traffic target/streams/preview --output target/streams/preview/traffic.json
cargo xtask streams horizon target/streams/preview --output target/streams/preview/horizon.json
cargo xtask streams intervals target/streams/preview --output target/streams/preview/intervals.json
cargo xtask streams intervals target/streams/preview --endpoints --output target/streams/preview/endpoints.json
cargo xtask streams changes target/streams/preview --output target/streams/preview/changes.json
cargo xtask streams recent target/streams/preview --output target/streams/preview/recent.json
cargo xtask streams gaussian target/streams/preview --output target/streams/preview/gaussian.json
cargo xtask streams blend target/streams/preview --output target/streams/preview/blend.json
SKLEARN_STREAM_PREVIEW=target/streams/preview cargo xtask reference stream_reference
```

The preview reads through the last completed capture minute and the last
flushed load window independently. `report.json` includes counts during
warm-up, with no error estimate until all three methods share a target.
`timeline.json` contains the matched targets. `preview.json` records hashes
of these prefixes, measured throughput, misses and the **worst individual
window p99**. The counts can change with more
observations. The optional `holdout` and `traffic` commands need targets
issued from minutes 54 and 180 respectively. `horizon` starts at minute
240 and can report pending forecasts before any are resolved. `intervals`
and `changes` start at minute 300. The former needs 19 answers per feed
for calibration; the latter needs 12 earlier labels. `recent` needs
minute 420, `gaussian` needs minute 450 and `blend` needs minute 540
and the two component reports for the independent reference. Leave out studies whose
first issue minute the preview has not yet reached. Earlier
`--from-minute` cutoffs are for development only. The reference check tests
each file when present. Only a completed run supplies final manifests and pooled
percentiles.

### What if the recorder stops?

The overnight run [stopped after minute 583](https://github.com/dmoliveira/scikit-learn-in-rust/issues/128)
during a local disk-space incident. We checked all 1,363 complete polls
and kept their original bytes, including duplicate readings. A second
process replayed those polls to restore the three learners and their
pending questions. It resumed at minute **592**. The eight missing minutes
cost eight traffic polls, eight bike polls and three weather polls.
They count as skipped slots, not as predictions of no change.

The original process never wrote a final manifest. To recover the schedule
we subtracted the first fetch duration, truncated to milliseconds, from
the first receipt: `1797282615166 − 721 = 1797282614445`. This **estimate**
sets the remaining poll times only. All recorded issue, measurement and
receipt times come from the actual observations. The first new traffic
and bike readings exceeded the three-minute gap limit. They started new
questions without training on the jump.

If your own recorder stops, choose a fresh directory and the **original
total** duration while there is still time left. The preview needs a
complete first minute. A separate load log is optional.

```sh
cargo xtask streams preview --capture target/streams/new --output target/streams/stopped
cargo xtask streams capture --minutes 600 --resume target/streams/stopped --output target/streams/continued
```

The [restart check](../../benchmarks/src/streams/recovery.rs) verifies the
preview and forecast history before polling. The new manifest records
the last complete minute, poll count, SHA-256 of those exact bytes, the
restart clock and how the origin was recovered. The
[archive test](../../benchmarks/tests/stream_archive.rs) checks both sides
of the gap against the publicly posted prefix hash.

## Source credits and transformations

These data retain their own terms. The project supplies the selection,
aggregation, timestamps, forecasts and evaluation. No provider endorsement is implied.

- **NOAA / National Ocean Service / CO-OPS**:
  [The Battery, NY, station 8518750](https://tidesandcurrents.noaa.gov/stationhome.html?id=8518750).
  Selected preliminary air temperature with clean flags, metric units and GMT.
  US Government public-domain material, supplied as is; these are not official
  forecasts or quality-assured observations. [NOAA disclaimer](https://tidesandcurrents.noaa.gov/disclaimers.html).
- **Source: Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/)**,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Sampled [station 20002, Espoo Hirvisuo](https://tie.digitraffic.fi/api/tms/v1/stations/20002/data),
  selecting sensor 5116 (direction 1 towards Turku), converting its measurement
  timestamp to UTC and retaining rolling five-minute flow in vehicles/hour.
  Overlapping measurement windows share vehicles. This is not the number of
  vehicles that passed during the next hour.
- Contains data under the [Norwegian Licence for Open Government Data 2.0](https://data.norge.no/nlod/no/2.0)
  distributed by [Oslo City Bike](https://oslobysykkel.no/en/open-data/realtime).
  Summed `num_bikes_available` over installed stations in each GBFS
  `station_status` snapshot. `last_updated` is the feed clock. A fresh
  snapshot can contain unchanged station counts. Changes can reflect station
  availability or fleet movements as well as trips.
