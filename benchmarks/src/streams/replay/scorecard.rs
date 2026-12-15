//! A short, copyable report on one checked snapshot. Read the primary
//! scores from the studies themselves, never from optional local exports.
use super::{Feed, Snapshot, WARMUP, changes, holdout, horizon, intervals, traffic};
use anyhow::{Result, ensure};
use std::fmt::Write;

/// A single denominator for both methods. Some studies accumulate the
/// paired differences directly, before rounding either mean for display.
pub(super) struct Pair {
    pub count: usize,
    pub losses: Option<(f64, f64, f64)>,
}

impl Pair {
    pub fn means(count: usize, losses: Option<(f64, f64)>) -> Self {
        Self {
            count,
            losses: losses.map(|(a, b)| (a, b, a - b)),
        }
    }
}

pub(super) struct Card(String);

impl Card {
    pub fn brier(
        &mut self,
        from: u32,
        feed: Feed,
        methods: &str,
        count: usize,
        losses: Option<(f64, f64, f64)>,
    ) -> Result<()> {
        self.row(from, feed, "Brier", methods, Pair { count, losses })
    }

    pub fn row(
        &mut self,
        from: u32,
        feed: Feed,
        metric: &str,
        methods: &str,
        pair: Pair,
    ) -> Result<()> {
        ensure!(
            pair.losses.is_some() == (pair.count != 0),
            "inconsistent denominator: {feed:?} · {methods}"
        );
        write!(
            self.0,
            "| {from} | {feed:?} | {metric} | {methods} | {} |",
            pair.count
        )?;
        match pair.losses {
            Some((a, b, delta)) => writeln!(self.0, " {a:.6} | {b:.6} | {delta:+.6} |")?,
            None => writeln!(self.0, " — | — | — |")?,
        }
        Ok(())
    }
}

pub(in crate::streams) fn render(input: &Snapshot) -> Result<String> {
    let kind = if input.manifest.is_some() {
        "Completed capture"
    } else {
        "Partial preview"
    };
    let skipped: u32 = input.reports.iter().map(|r| r.skipped).sum();
    let mut notes = vec![];
    if let Some(r) = &input.resumed {
        notes.push(format!("Recorder restarted after minute {}. The schedule origin is estimated from the first fetch.", r.through_minute));
    }
    if skipped != 0 {
        notes.push(format!("{skipped} scheduled polls skipped; no backfill."));
    }
    let mut note = notes.join(" ");
    if !note.is_empty() {
        note.push_str("\n\n");
    }
    let mut text = format!(
        "# Forecast scorecard\n\n{kind} · minutes 0–{} · {} polls including rejections\n\n\
         Event SHA-256: `{}`\n\n\
         {note}## Original forecasts\n\n\
         Mean absolute error (MAE) on the same answers after {WARMUP} training labels. \
         Weather looks three six-minute ticks ahead. Traffic and bikes look one reading ahead. \
         The frozen model stops learning after warm-up. Last repeats the current reading.\n\n\
         | Feed | Unit | Accepted | Scored | Online | Frozen | Last | Online − last |\n\
         |---|---|---:|---:|---:|---:|---:|---:|\n",
        input.minutes - 1,
        input.polls.len(),
        input.hash,
    );
    for r in &input.reports {
        write!(
            text,
            "| {:?} | {} | {} | {} |",
            r.feed, r.unit, r.accepted, r.scored
        )?;
        if r.scored == 0 {
            writeln!(text, " — | — | — | — |")?;
        } else {
            let online = r.errors["online"].mae;
            let frozen = r.errors["frozen"].mae;
            let last = r.errors["persistence"].mae;
            writeln!(
                text,
                " {online:.6} | {frozen:.6} | {last:.6} | {:+.6} |",
                online - last
            )?;
        }
    }
    writeln!(
        text,
        "\nLower loss is better. A dash means there are no eligible answers."
    )?;
    if input.minutes <= holdout::PREFIX {
        writeln!(
            text,
            "The first follow-up starts at issue minute {}.",
            holdout::PREFIX
        )?;
        return Ok(text);
    }
    text.push_str(
        "\n## Follow-up replays\n\n\
         From is the first eligible issue minute. Each row compares A with B on exactly N \
         answers. A negative difference favors A. Compare **within a row**: cutoffs, targets \
         and units differ. Differences use unrounded scores.\n\n\
         | From | Feed | Loss | A vs B | N | A | B | A − B |\n\
         |---:|---|---|---|---:|---:|---:|---:|\n",
    );
    let mut card = Card(text);
    holdout::scorecard(input, &mut card)?;
    if input.minutes > traffic::FROM {
        traffic::scorecard(input, &mut card)?;
    }
    if input.minutes > horizon::FROM {
        horizon::evaluate(input, horizon::FROM)?.scorecard(&mut card)?;
    }
    if input.minutes > intervals::FROM {
        intervals::evaluate(input, intervals::FROM)?.scorecard(&mut card)?;
    }
    if input.minutes > changes::FROM {
        changes::scorecard(input, &mut card)?;
    }
    card.0.push_str(
        "\nThe learning rate η was chosen on the first 54 minutes alone. \
         The lookback adds a five-minute traffic change; the warning task changes the target to \
         a measurement 300–390 seconds after issue. Interval score charges for width and \
         misses, in the feed’s units. Brier is squared error for the probability of a \
         change. Full uses all earlier eligible answers. The blend mixes recent frequency \
         with GaussianNB.\n\nOne recording with dependent observations cannot establish a general winner.\n",
    );
    Ok(card.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::{replay::digest, write_new};
    use std::fs;

    #[test]
    fn partial_scorecard_distinguishes_unstarted_studies_from_missing_answers() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path();
        let events = dir.join("events.jsonl");
        let preview = dir.join("preview.json");
        let fixture = include_str!("../../../fixtures/streams.jsonl");
        let save = |log: &str| -> Result<String> {
            fs::write(&events, log)?;
            write_new(
                &preview,
                &serde_json::json!({
                    "partial": true, "polls": log.lines().count(), "events_sha256": digest(log.as_bytes()),
                }),
            )?;
            render(&Snapshot::open(dir)?)
        };
        let short = save(fixture)?;
        assert!(short.contains("Partial preview · minutes 0–53 · 126 polls"));
        assert!(short.contains("| Weather | °C | 10 | 0 | — | — | — | — |"));
        assert!(short.contains("| Traffic | vehicles/h | 36 | 23 |"));
        assert!(short.contains("| Bikes | bikes | 54 | 41 |"));
        assert!(!short.contains("Follow-up replays"));

        // Advancing the schedule alone cannot make new answers appear.
        let outage = serde_json::json!({
            "minute": 540, "feed": "bikes", "received_ms": 1_797_315_000_000_i64,
            "fetch_us": 10, "reading": {"Err":"network"}, "forecast": null, "rss_bytes": 4096
        });
        fs::remove_file(&preview)?;
        let longer = save(&format!("{fixture}{outage}\n"))?;
        assert_eq!(longer.matches(" | 0 | — | — | — |\n").count(), 17);
        assert!(longer.contains("| 540 | Bikes | Brier | Blend: learned vs equal | 0 |"));
        let input = Snapshot::open(dir)?;
        assert!(holdout::evaluate(&input, holdout::PREFIX).is_err());

        // If the recorder missed the entire selection period, the card
        // still identifies the fallback. The standalone study needs data.
        fs::remove_file(&preview)?;
        let empty = save(&format!("{outage}\n"))?;
        assert_eq!(empty.matches("Online η=0.05 vs last | 0 |").count(), 3);
        assert!(holdout::evaluate(&Snapshot::open(dir)?, holdout::PREFIX).is_err());
        fs::write(&events, fixture)?;
        assert!(Snapshot::open(dir).is_err());
        Ok(())
    }
}
