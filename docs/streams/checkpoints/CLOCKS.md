# Was the answer still in the future?

**Waiting for an answer** means the recorder has not received it yet.
The instrument may already have measured it. Look at the first three
weather bands. We shared them together at **02:29:59**. One temperature
was measured at 02:18, another at 02:24 and the last at 02:30. The first
of those answers reached the recorder only at **02:31:15.133**.

Read across a row. All clocks are UTC on **15 December 2026**:

1. **Through** is the last scheduled minute in the snapshot. **Minute**
   is the original forecast's scheduled minute. The weather learner
   can have three questions open at once.
2. **Issue** is the recorded forecast clock that the offline study
   reuses. Its inputs must already be known then.
3. **Post** is GitHub's `createdAt` for the linked comment. Treat it
   as a whole second, from its start up to but excluding the next second.
4. **Measured** is the answer's timestamp at the source. **Received**
   is when the recorder finished fetching it. Compare the post with
   each time separately. A timestamp inside the post second leaves
   the order unresolved.

The first two values are the online forecasts (vehicles/hour and bikes)
for the five-minute warning task. The next two are logistic SGD change
probabilities. Weather values are **rolling radii in °C**, not temperatures.

| Post link | Through | Feed | Minute | Value | Issue | Post | Measured | Received |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [#64](https://github.com/dmoliveira/scikit-learn-in-rust/issues/64#issuecomment-7719618252) | 240 | traffic | 240 | 31.540676 | 01:10:16.070 | 01:11:37 | 01:15:56 | 01:16:15.859 |
| [#64](https://github.com/dmoliveira/scikit-learn-in-rust/issues/64#issuecomment-7719618252) | 240 | bikes | 240 | 1049.743144 | 01:10:17.347 | 01:11:37 | 01:16:15 | 01:16:17.087 |
| [#80](https://github.com/dmoliveira/scikit-learn-in-rust/issues/80#issuecomment-7720798777) | 300 | traffic | 300 | 0.824022 | 02:10:15.854 | 02:10:56 | 02:11:00 | 02:12:15.174 |
| [#80](https://github.com/dmoliveira/scikit-learn-in-rust/issues/80#issuecomment-7720798777) | 300 | bikes | 300 | 0.230843 | 02:10:17.078 | 02:10:56 | 02:11:00 | 02:11:15.827 |
| [#90](https://github.com/dmoliveira/scikit-learn-in-rust/issues/90#issuecomment-7721189070) | 318 | weather | 303 | 0.482001 | 02:13:15.269 | 02:29:59 | 02:18:00 | 02:31:15.133 |
| [#90](https://github.com/dmoliveira/scikit-learn-in-rust/issues/90#issuecomment-7721189070) | 318 | weather | 309 | 0.417231 | 02:19:15.601 | 02:29:59 | 02:24:00 | 02:37:15.132 |
| [#90](https://github.com/dmoliveira/scikit-learn-in-rust/issues/90#issuecomment-7721189070) | 318 | weather | 315 | 0.346144 | 02:25:15.635 | 02:29:59 | 02:30:00 | 02:43:15.548 |

The remaining values are change probabilities. Each model has an
example at its first scored issue and another at a later restart.

| Post link | Through | Feed | Minute | Value | Issue | Post | Measured | Received |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [#86](https://github.com/dmoliveira/scikit-learn-in-rust/issues/86#issuecomment-7721981504) | 360 | traffic | 360 | 0.772222095 | 03:10:16.338 | 03:10:31 | 03:10:55 | 03:12:15.159 |
| [#86](https://github.com/dmoliveira/scikit-learn-in-rust/issues/86#issuecomment-7721981504) | 360 | bikes | 360 | 0.201521526 | 03:10:17.602 | 03:10:31 | 03:11:00 | 03:11:16.109 |
| [#93](https://github.com/dmoliveira/scikit-learn-in-rust/issues/93#issuecomment-7723114572) | 420 | traffic | 420 | 0.941176471 | 04:10:15.806 | 04:10:52 | 04:11:02 | 04:12:15.111 |
| [#93](https://github.com/dmoliveira/scikit-learn-in-rust/issues/93#issuecomment-7723114572) | 420 | bikes | 420 | 0.147058824 | 04:10:17.053 | 04:10:52 | 04:11:00 | 04:11:15.925 |
| [#102](https://github.com/dmoliveira/scikit-learn-in-rust/issues/102#issuecomment-7723743118) | 450 | traffic | 450 | 1.000000000 | 04:40:16.558 | 04:40:31 | 04:41:00 | 04:42:15.377 |
| [#102](https://github.com/dmoliveira/scikit-learn-in-rust/issues/102#issuecomment-7723743118) | 450 | bikes | 450 | 0.142961872 | 04:40:17.882 | 04:40:31 | 04:41:00 | 04:41:16.165 |
| [#100](https://github.com/dmoliveira/scikit-learn-in-rust/issues/100#issuecomment-7724303448) | 480 | traffic | 480 | 0.970588235 | 05:10:15.809 | 05:10:32 | 05:11:00 | 05:12:15.171 |
| [#100](https://github.com/dmoliveira/scikit-learn-in-rust/issues/100#issuecomment-7724303448) | 480 | bikes | 480 | 0.323529412 | 05:10:17.040 | 05:10:32 | 05:11:00 | 05:11:15.872 |
| [#104](https://github.com/dmoliveira/scikit-learn-in-rust/issues/104#issuecomment-7724888982) | 510 | traffic | 510 | 0.999571824 | 05:40:15.931 | 05:40:33 | 05:41:01 | 05:42:15.184 |
| [#104](https://github.com/dmoliveira/scikit-learn-in-rust/issues/104#issuecomment-7724888982) | 510 | bikes | 510 | 0.934710379 | 05:40:17.162 | 05:40:33 | 05:41:00 | 05:41:15.855 |
| [#120](https://github.com/dmoliveira/scikit-learn-in-rust/issues/120#issuecomment-7725493773) | 540 | traffic | 540 | 0.877672290 | 06:10:18.216 | 06:10:34 | 06:10:58 | 06:12:15.099 |
| [#120](https://github.com/dmoliveira/scikit-learn-in-rust/issues/120#issuecomment-7725493773) | 540 | bikes | 540 | 0.500775123 | 06:10:19.658 | 06:10:34 | 06:11:00 | 06:11:18.333 |
| [#121](https://github.com/dmoliveira/scikit-learn-in-rust/issues/121#issuecomment-7726188287) | 570 | traffic | 570 | 0.889600395 | 06:40:15.825 | 06:40:34 | 06:40:58 | 06:42:15.174 |
| [#121](https://github.com/dmoliveira/scikit-learn-in-rust/issues/121#issuecomment-7726188287) | 570 | bikes | 570 | 0.626159267 | 06:40:17.070 | 06:40:34 | 06:41:00 | 06:41:15.848 |

- Minutes **300 and 360**: [logistic SGD](../changes.json).
- **420 and 480**: [frequency in the last 32 answers](../recent.json).
- **450 and 510**: [GaussianNB](../gaussian.json). The traffic value at
  minute 450 rounds to 1 at the posted precision.
- **540 and 570**: [learned blend](../blend.json).

All **21** issue times preceded measurement. Of the posted examples,
**19** preceded measurement, **two** followed it, and all **21** preceded
receipt. None of the post seconds contained the measurement or receipt.
The last weather example is close: its post second ends exactly at
02:30:00. The [Lean check `posted_second`](../../../proofs/Streaming.lean)
shows why these two ordering rules hold for every millisecond in a post
second. We use the recorded times; the clocks need not be synchronized.
This check cannot establish that the observations were unavailable
elsewhere or authenticate a sensor.

## Check the numbers

```sh
cargo test --locked -p sklearn-bench --test stream_archive -- posted_ reexport_ --nocapture
```

The [offline checks](../../../benchmarks/tests/stream_archive/posts.rs)
match this table to the [event log](../capture/events.jsonl), the
[five-minute forecasts](../horizon.json), [weather bands](../intervals.json)
and probability studies. They recheck the SHA-256 of each original prefix,
including rejected polls. The post time and displayed value are
transcriptions from each linked GitHub comment. We checked all ten
comments and their prefix hashes on 15 December 2026; GitHub reported
no edits. The offline test uses the saved transcriptions. Follow a link
to check a source independently.

[Checkpoint guide and data credits](README.md) ·
[Question and scope](https://github.com/dmoliveira/scikit-learn-in-rust/issues/126)
