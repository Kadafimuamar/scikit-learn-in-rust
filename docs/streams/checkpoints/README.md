# Stop with a forecast in flight

Can the answer be in the past while the question is still open?
[Follow the four clocks](CLOCKS.md) for 21 forecasts, from the model
issue time to the moment the measurement reached the recorder.

## Did the saved models make it to the end?

Yes. We resumed each published file using only later readings, including
the [gap in collection](../README.md#what-if-the-recorder-stops). Each run
matched uninterrupted processing on the same host through minute 599.
The numbers below count **all scored answers**, including those before
the pause. Bytes describe the final states, not the files at the pause.

| Forecast | Pause through minute | Traffic: scores / bytes | Bikes: scores / bytes |
|---|---:|---:|---:|
| 300–390 s ahead | 240 | 123 / 2,867 | 340 / 3,202 |
| Change probability | 360 | 188 / 3,012 | 290 / 3,050 |
| With last 32 answers | 480 | 111 / 3,688 | 170 / 3,765 |
| With GaussianNB | 510 | 91 / 4,178 | 140 / 4,303 |
| With both and a learned weight | 570 | 32 / 5,096 | 50 / 5,120 |

Weather resumed from minute 240 with three open questions and finished
with 74 scores, two pending forecasts and a 2,574-byte state. Its
separate minute-318 restart reproduced all 38 band scores. Run
`cargo test --locked -p sklearn-cli --test stream_series -- --nocapture`
to check the [traces and summaries](../../reliability/runs/streams-2026-12-15.txt).
Floating-point probabilities can round differently across platforms.

## Restart after four hours

The first three files were saved on 15 December 2026 **through scheduled
minute 240**, while measurements for the first two five-minute forecasts
were still in the future. We [posted the predictions](https://github.com/dmoliveira/scikit-learn-in-rust/issues/64#issuecomment-7719618252)
and [checkpoint file hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/75#issuecomment-7719637245)
before those answers could qualify. The 563 complete polls through that
minute have SHA-256 `b8742fcbf862e4e4c222c759cee4a381d34407729104597c37103c8f7c032f7d`.

| State | Accepted rows | Pending | File bytes | Forecast |
|---|---:|---:|---:|---|
| [Weather](weather.json) | 40 | 3 | 2,764 | Three six-minute ticks ahead |
| [Traffic](traffic.json) | 161 | 4 | 2,043 | 300–390 seconds, score from row 161 |
| [Bikes](bikes.json) | 241 | 6 | 2,382 | 300–390 seconds, score from row 241 |

These are **trained states**, not the [observation-only CSVs](../series/).
The files contain derived forecasts, scales, aggregates and the last
observations still waiting for answers. The two transportation files
use the separate offline warning experiment. Weather uses the original
three-tick rule.

To reproduce the original states, export the same prefix. The final
minute is inclusive. `target/first/sources.json` will show the hash
above under `prefix_events_sha256` even when using the full archive.

```sh
cargo xtask streams series docs/streams/capture --through-minute 240 --output target/first
cargo ml forecast target/first/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 161 --save target/first/traffic.json
cargo ml forecast target/first/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 241 --save target/first/bikes.json
cargo ml forecast target/first/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --save target/first/weather.json
```

Sources for all checkpoints on this page:

- NOAA / NOS / CO-OPS, The Battery station 8518750. [Preliminary air temperature data](https://tidesandcurrents.noaa.gov/disclaimers.html), US public domain, supplied as is.
- Source: Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Five-minute flow at Espoo station 20002, sensor 5116.
- Oslo City Bike, [Norwegian Licence for Open Government Data 2.0](https://data.norge.no/nlod/no/2.0). Available bikes summed across installed stations.

To resume, export **only** the observations from minute 241 onward.
Check `earlier_observations` in `target/next/sources.json` against the
accepted row counts above. Repeat the saved policy:

```sh
cargo xtask streams series docs/streams/capture --from-minute 241 --output target/next
cargo ml forecast target/next/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 161 --resume docs/streams/checkpoints/traffic.json --trace target/later-answers.csv
cargo ml forecast target/next/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --lead 300000 390000 --score-from-row 241 --resume docs/streams/checkpoints/bikes.json
cargo ml forecast target/next/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --resume docs/streams/checkpoints/weather.json
```

Read `issue_row` and `answer_row` in the full CSV, starting at 1 after
the header. An issue row can precede the restart. To keep learning,
replace `--trace target/later-answers.csv` with `--save target/next.json`.
Use a new output path each time.

Look up `161,165` in the traffic trace. The original issue time was
`1797297016070` ms. Row 164 was measured 214.930 seconds later, too
soon. Row 165 was measured 339.930 seconds later. The answer was **84**
vehicles/hour, above all three forecasts: online 31.541, frozen 24.733
and last reading 36. The next bike reading that qualified for issue
241 was row 247, measured 357.653 seconds later. It showed 1,048 bikes.
These are two worked examples, not a comparison of overall performance.

`cargo test --locked -p sklearn-cli --test stream_series -- --nocapture`
checks the posted hashes, recreates the saved states from the first
four hours and compares a resumed process with one reading the full CSV.
It compares both the reports and the serialized states, including
questions *still* waiting at the end.

## Restart with three different radii

The [weather band checkpoint](weather-bands.json) has 53 NOAA readings
through scheduled minute 318. It contains two histories of the latest 19
errors and three pending predictions. We [posted the radii](https://github.com/dmoliveira/scikit-learn-in-rust/issues/90#issuecomment-7721189070)
before receiving the first answer. These forecasts were reconstructed
offline at the original issue clocks. The 745 polls in this prefix have
SHA-256 `b1cc9cc57879172ceeab7c2fc618676037e2114520013214da985511ba82a91e`.
The 2,735-byte file has SHA-256 `871c23c84cc001a3881e4d2f13a1d230afa43cf3fd81c36be16871dc153456fc`.

| Issue → answer | Earlier errors | Online °C | Fixed radius | Rolling radius |
|---|---:|---:|---:|---:|
| 51 → 54 | 34 | 15.192695 | 0.492827 | 0.482001 |
| 52 → 55 | 35 | 15.411033 | 0.492827 | 0.417231 |
| 53 → 56 | 36 | 15.194321 | 0.492827 | 0.346144 |

```sh
cargo xtask streams series docs/streams/capture --through-minute 318 --output target/before-bands
cargo ml forecast target/before-bands/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --bands --score-from-row 51 --save target/before-bands/weather-bands.json
cargo xtask streams series docs/streams/capture --from-minute 319 --output target/after-bands
cargo ml forecast target/after-bands/weather.csv --target air_temperature_c --level-scale 50 --change-scale 1 --time measured_ms --issued issued_ms --interval 360000 --steps 3 --bands --score-from-row 51 --resume docs/streams/checkpoints/weather-bands.json --trace target/weather-bands.csv
```

The first resumed row is 54. It brought **15.4 °C**, measured 284.731 s
after issue 51 but received 1,079.864 s after issue. The absolute error
was 0.207305. The trace shows full widths of 0.985654 and **0.964002**:
both bands covered the reading. Using the newest rolling radius at restart
would have produced a width of 0.692288. That would give question 51 the
benefit of two more answers than were available when it was asked.

## Restart with a change probability

We [chose the pause](https://github.com/dmoliveira/scikit-learn-in-rust/issues/86#issuecomment-7720625986)
before the scoring period began. Train from the first reading and start
scoring **issues** from minute 300. Stop after minute 360, inclusive.
The two classifiers each have a pending probability, counts of earlier
answers and changes, and cumulative scores including calibration bins.

We [posted both probabilities and file hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/86#issuecomment-7721981504)
before receiving the next readings. The prefix of 843 polls, including
rejections, has SHA-256 `950ff041087a2880c4c44e9e711c7c6a48b730c52aca1479d17fae70b0ce6327`.

| State | Issue row | Earlier scores | Current | P(change) SGD | Full history | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Traffic](traffic-changes.json) | 241 | 40 | 180 vehicles/hour | 0.772222 | 191/241 | 2,990 |
| [Bikes](bikes-changes.json) | 361 | 60 | 1,052 bikes | 0.201522 | 82/362 | 2,949 |

Traffic had 239 eligible answers, 190 of them changes. One earlier
question had no positive lead. Adding one change and one repeat for
smoothing gives `(190 + 1) / (239 + 2)`. The denominator equals the
row number here by coincidence.

```sh
cargo xtask streams series docs/streams/capture --through-minute 360 --output target/before-pause
cargo ml changes target/before-pause/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 201 --save target/before-pause/traffic-changes.json
cargo ml changes target/before-pause/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 301 --save target/before-pause/bikes-changes.json
```

Resume using the published states and only observations from minute 361.
The policy still specifies rows 201 and 301 in the **original** files.

```sh
cargo xtask streams series docs/streams/capture --from-minute 361 --output target/after-pause
cargo ml changes target/after-pause/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 201 --resume docs/streams/checkpoints/traffic-changes.json --trace target/traffic-changes.csv
cargo ml changes target/after-pause/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 301 --resume docs/streams/checkpoints/bikes-changes.json --trace target/bike-changes.csv
```

The minute-361 traffic poll repeated the same **timestamp**, so it could
not answer row 241. The next poll delivered row 242: **168** vehicles/hour,
measured 38.662 seconds after issue but received 118.821 seconds after
issue. This was a change. The squared error was `(1 − 0.772222)² ≈ 0.051883`.

The bikes poll at minute 361 had a **new timestamp** but repeated the
value **1,052**. This counts as an answer: row 362, measured 42.398 seconds
after issue. The squared error was `0.201522² ≈ 0.040611`.

The first replay through minute 362 matched the uninterrupted trace
after the split, all scores and both final checkpoints byte for byte.
The [CLI check](../../../cli/tests/stream_series/changes.rs) verifies
the published hashes, repeats the split and checks the full suffix.
Different platforms can round a sigmoid slightly differently. Compare
the published and rebuilt states numerically across platforms; require
identical bytes for the two paths on the same platform.

## Keep a 32-answer history across a pause

At **05:10:32 UTC** we [posted two open forecasts and their file hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/100#issuecomment-7724303448).
The 1,123 polls through minute 480, including rejected polls, have SHA-256
`ded8f1ca80b98c21c3501cdf911c17a64b7a13b2b8ac034c3d2280fe5866b24a`.
Training started with the first observation. Scoring started at the first
accepted issue from minute 420.

| Saved state | Score from row | Pending row | Scored | Earlier changes · last 32 / all | Recent P(change) | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Traffic](traffic-recent.json) | 280 | 320 | 40 | 32 / 264 of 316 | 33/34 | 3,547 |
| [Bikes](bikes-recent.json) | 421 | 481 | 60 | 10 / 110 of 480 | 11/34 | 3,670 |

Each forecast adds one change and one repeat for smoothing. Traffic had
32 changes in 32 answers, so every bit was set, but its probability was
**33/34**, not 1. Each saved ranking needs just 33 levels because the
history had filled before scoring began.

```sh
cargo xtask streams series docs/streams/capture --from-minute 481 --output target/after-480
cargo ml changes target/after-480/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 280 --recent --resume docs/streams/checkpoints/traffic-recent.json --trace target/traffic-recent.csv
cargo ml changes target/after-480/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 421 --recent --resume docs/streams/checkpoints/bikes-recent.json --trace target/bikes-recent.csv
```

Both answers were measured at **05:11:00 UTC**. Traffic changed from
984 to 960 vehicles/hour, but the first poll after the pause repeated
the earlier timestamp. The answer arrived at minute 482. All 32 history
bits stayed set. Its squared error was `(1 − 33/34)² ≈ 0.000865`.

Bikes rose from 1,059 to 1,060. Score **11/34** first: the loss was
`(1 − 11/34)² ≈ 0.457612`. A repeat then left the window and a change
entered, so the **next** forecast used 12/34. The replay through minute
482 matched the uninterrupted traces, all 41 traffic and 62 bike scores,
and the full final states of 3,542 and 3,671 bytes.

## Resume a Gaussian change forecast

GaussianNB needs the earlier counts, means and variances to keep
learning. What about the next score? It needs the **probability issued
before the pause**. Recalculating that probability after fitting the
new observation would let the model see its answer.

The [restart plan](https://github.com/dmoliveira/scikit-learn-in-rust/issues/104)
uses the two feeds from the [Gaussian comparison](../README.md#can-a-repeated-clue-make-us-too-confident).
Start at the beginning, count issues from minute 450, and pause through
minute 510 inclusive. Row numbers count accepted readings, not polls.

We [posted the probabilities and checkpoint hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/104#issuecomment-7724888982)
at **05:40:33 UTC** on 15 December 2026. The 1,193 polls, including
rejections, have SHA-256 `7f3076998d29d5fca47bd3122f6102ac9c3b767c334fe036e800d85b53ccff15`.

| Saved state | Score from row | Open row | Earlier scores | Gaussian P(change) | Full history | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Traffic](traffic-gaussian.json) | 300 | 340 | 40 | 0.999571824 | 0.837278107 | 4,184 |
| [Bikes](bikes-gaussian.json) | 451 | 511 | 60 | 0.934710379 | 0.242187500 | 4,202 |

```sh
cargo xtask streams series docs/streams/capture --through-minute 510 --output target/before-510
cargo ml changes target/before-510/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 300 --gaussian --save target/before-510/traffic.json
cargo ml changes target/before-510/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 451 --gaussian --save target/before-510/bikes.json
```

Check `latest.gaussian` in each printed summary. Resume the published
states with just the later rows. Compare that probability with `gaussian`
on the first line of each new trace.

```sh
cargo xtask streams series docs/streams/capture --from-minute 511 --output target/after-510
cargo ml changes target/after-510/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 300 --gaussian --resume docs/streams/checkpoints/traffic-gaussian.json --trace target/after-510/traffic-answers.csv
cargo ml changes target/after-510/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --score-from-row 451 --gaussian --resume docs/streams/checkpoints/bikes-gaussian.json --trace target/after-510/bike-answers.csv
```

Traffic's first poll after the pause repeated a timestamp. The next
poll brought a measurement taken at **05:41:01 UTC**, 45.069 seconds
after issue. It was still **1,320 vehicles/hour**. Row 340's probability
of change cost `0.999571824² ≈ 0.999144`. This was the classifier's
third confident error in 41 scored traffic questions.

The bike measurement at **05:41:00 UTC** fell from **1,062 to 1,061**.
Row 511's squared error was `(1 − 0.934710379)² ≈ 0.004263`. The
next probability dropped to 0.543304. The first replay through minute
512 matched every resumed trace field, all 41 traffic and 62 bike
scores, and both final files byte for byte (4,143 and 4,210 bytes).

## Keep the learned blend across a pause

At the next pause there are **three histories** to preserve: the last
32 answers, the Gaussian class statistics and the evidence for the
[mixing weight](../README.md#should-we-split-the-difference). The two
component models learn from the start. The weight learns on questions
from minute 450. Scoring begins at minute 540. We stop after minute
570, including any readings from that minute.

We [published the open probabilities and checkpoint hashes](https://github.com/dmoliveira/scikit-learn-in-rust/issues/121#issuecomment-7726188287)
at **06:40:34 UTC** on 15 December. The 1,333 polls including rejections
have SHA-256 `bf92dc727495b1c58d7e88192c8b8152326b37d03298146ef2328d7dca182820`.

| State | Open row | Weight updates | Earlier scores | Weight on last 32 | Learned / equal P(change) | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| [Traffic](traffic-blend.json) | 379 | 79 | 20 | 0.750334829 | 0.889600395 / 0.926357941 | 5,075 |
| [Bikes](bikes-blend.json) | 571 | 120 | 30 | 0.921903263 | 0.626159267 / 0.513253257 | 5,089 |

Use the following row numbers in both processes. They count only
accepted observations, beginning at 1 after the header.

```sh
cargo xtask streams series --through-minute 570 --output target/before-570
cargo ml changes target/before-570/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 300 --score-from-row 359 --save target/before-570/traffic.json
cargo ml changes target/before-570/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 451 --score-from-row 541 --save target/before-570/bikes.json
```

Look at `latest.recent_weight` and `latest.adaptive` in the two summaries.
Should the first scored line after restart use the weight before or
after seeing the new reading? Compare the columns in these traces:

```sh
cargo xtask streams series --from-minute 571 --output target/after-570
cargo ml changes target/after-570/traffic.csv --target vehicles_per_hour --level-scale 6000 --change-scale 120 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 300 --score-from-row 359 --resume docs/streams/checkpoints/traffic-blend.json --trace target/after-570/traffic-answers.csv
cargo ml changes target/after-570/bikes.csv --target available_bikes --level-scale 10000 --change-scale 10 --time measured_ms --issued issued_ms --max-gap 180000 --recent --gaussian --blend-from-row 451 --score-from-row 541 --resume docs/streams/checkpoints/bikes-blend.json --trace target/after-570/bikes-answers.csv
```

The traffic poll at minute 571 repeated a timestamp. Minute 572 brought
the answer to row 379: **1,224 → 1,140 vehicles/hour**, measured at
06:40:58. Score with the earlier weight **0.750335**. The learned
probability was further from 1 than the equal blend, so it paid more
loss. The next weight moved down to 0.741544.

The bikes poll at minute 571 had a new timestamp at 06:41:00 but still
showed **1,046** available. Here the higher probability of a change
cost more. Its weight of **0.921903** fell to 0.892830 for the next
question. The first restart through minute 572 reproduced every field
of the later traces, all 21 traffic and 32 bike scores, and both final
files byte for byte (5,076 and 5,092 bytes).
