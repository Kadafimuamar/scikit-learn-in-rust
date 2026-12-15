# Forecast scorecard

Completed capture · minutes 0–599 · 1381 polls including rejections

Event SHA-256: `890debd35dc68b2148942398a938c01036698e261dc8604df4d1f7d7cbf22d7f`

Recorder restarted after minute 583. The schedule origin is estimated from the first fetch. 19 scheduled polls skipped; no backfill.

## Original forecasts

Mean absolute error (MAE) on the same answers after 12 training labels. Weather looks three six-minute ticks ahead. Traffic and bikes look one reading ahead. The frozen model stops learning after warm-up. Last repeats the current reading.

| Feed | Unit | Accepted | Scored | Online | Frozen | Last | Online − last |
|---|---|---:|---:|---:|---:|---:|---:|
| Weather | °C | 98 | 74 | 0.191718 | 0.210298 | 0.177027 | +0.014691 |
| Traffic | vehicles/h | 392 | 375 | 35.755479 | 35.590284 | 35.424000 | +0.331479 |
| Bikes | bikes | 592 | 578 | 0.424772 | 0.414171 | 0.384083 | +0.040689 |

Lower loss is better. A dash means there are no eligible answers.

## Follow-up replays

From is the first eligible issue minute. Each row compares A with B on exactly N answers. A negative difference favors A. Compare **within a row**: cutoffs, targets and units differ. Differences use unrounded scores.

| From | Feed | Loss | A vs B | N | A | B | A − B |
|---:|---|---|---|---:|---:|---:|---:|
| 54 | Weather | MAE | Online η=0.05 vs last | 74 | 0.191718 | 0.177027 | +0.014691 |
| 54 | Traffic | MAE | Online η=0.10 vs last | 351 | 37.487992 | 36.581197 | +0.906796 |
| 54 | Bikes | MAE | Online η=0.05 vs last | 536 | 0.434259 | 0.393657 | +0.040602 |
| 180 | Traffic | MAE | Lookback vs original online | 267 | 42.985631 | 42.478698 | +0.506934 |
| 240 | Traffic | MAE | 5 min warning: online vs last | 123 | 83.455418 | 82.439024 | +1.016394 |
| 240 | Bikes | MAE | 5 min warning: online vs last | 340 | 1.723898 | 1.626471 | +0.097427 |
| 300 | Weather | Interval | Online: rolling vs fixed | 38 | 1.183069 | 0.995816 | +0.187253 |
| 300 | Traffic | Interval | Online: rolling vs fixed | 188 | 325.093989 | 518.365904 | -193.271915 |
| 300 | Bikes | Interval | Online: rolling vs fixed | 290 | 4.648288 | 5.252091 | -0.603803 |
| 300 | Traffic | Brier | Logistic SGD vs full | 188 | 0.108687 | 0.120301 | -0.011614 |
| 300 | Bikes | Brier | Logistic SGD vs full | 290 | 0.207108 | 0.231843 | -0.024735 |
| 420 | Traffic | Brier | Last 32 vs full | 111 | 0.067365 | 0.077151 | -0.009786 |
| 420 | Bikes | Brier | Last 32 vs full | 170 | 0.233101 | 0.294333 | -0.061232 |
| 450 | Traffic | Brier | GaussianNB vs full | 91 | 0.087345 | 0.086630 | +0.000716 |
| 450 | Bikes | Brier | GaussianNB vs full | 140 | 0.282679 | 0.314974 | -0.032295 |
| 540 | Traffic | Brier | Blend: learned vs equal | 32 | 0.087237 | 0.083317 | +0.003920 |
| 540 | Bikes | Brier | Blend: learned vs equal | 50 | 0.229281 | 0.241348 | -0.012067 |

The learning rate η was chosen on the first 54 minutes alone. The lookback adds a five-minute traffic change; the warning task changes the target to a measurement 300–390 seconds after issue. Interval score charges for width and misses, in the feed’s units. Brier is squared error for the probability of a change. Full uses all earlier eligible answers. The blend mixes recent frequency with GaussianNB.

One recording with dependent observations cannot establish a general winner.
