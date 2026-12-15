//! Explain the existing band score with two asymmetric regression losses.
//! No forecasts are learned, selected or recalibrated here.
use super::{Change, Estimate, Feed, Forecast, Metrics, Report, write_new};
use anyhow::{Error, Result, ensure};
use serde::Serialize;
use sklearn_rust::metrics::native::{RegressionMetric, RegressionStats};
use std::{collections::BTreeMap, path::Path};

#[derive(Default)]
struct Endpoints {
    below: usize,
    above: usize,
    lower: RegressionStats,
    upper: RegressionStats,
}

#[derive(Serialize)]
struct Losses {
    below: usize,
    above: usize,
    lower_pinball: f64,
    upper_pinball: f64,
}

impl Losses {
    fn score(&self) -> f64 {
        20. * (self.lower_pinball + self.upper_pinball)
    }
}

impl Endpoints {
    fn add(&mut self, signed_error: f64, radius: f64) -> Result<()> {
        self.lower
            .partial_fit_one(signed_error, -radius)
            .map_err(Error::msg)?;
        self.upper
            .partial_fit_one(signed_error, radius)
            .map_err(Error::msg)?;
        self.below += usize::from(signed_error < -radius);
        self.above += usize::from(signed_error > radius);
        Ok(())
    }

    fn finish(self, expected: &Metrics) -> Result<Losses> {
        ensure!(
            self.lower.count() == self.upper.count()
                && self.below + expected.covered + self.above == self.lower.count(),
            "directional misses disagree with coverage"
        );
        let losses = Losses {
            below: self.below,
            above: self.above,
            lower_pinball: self
                .lower
                .score(RegressionMetric::Pinball(0.05))
                .map_err(Error::msg)?,
            upper_pinball: self
                .upper
                .score(RegressionMetric::Pinball(0.95))
                .map_err(Error::msg)?,
        };
        ensure!(
            (losses.score() - expected.mean_score).abs() <= 1e-9,
            "endpoint losses disagree with band score"
        );
        Ok(losses)
    }
}

#[derive(Serialize)]
struct Pair {
    fixed: Losses,
    rolling: Losses,
}

fn explain(
    rows: &[Forecast],
    get: fn(&Forecast) -> Estimate,
    expected: &Option<Change>,
) -> Result<Option<Pair>> {
    let Some(expected) = expected else {
        ensure!(rows.is_empty(), "missing band scores");
        return Ok(None);
    };
    let mut fixed = Endpoints::default();
    let mut rolling = Endpoints::default();
    for row in rows {
        let p = get(row);
        // Use exactly the original rounded absolute error. Rounding the
        // endpoints or observations instead could change boundary ties.
        let signed = p.error.copysign(row.observed - p.center);
        fixed.add(signed, p.fixed)?;
        rolling.add(signed, p.rolling)?;
    }
    let fixed = fixed.finish(&expected.fixed)?;
    let rolling = rolling.finish(&expected.rolling)?;
    ensure!(
        (rolling.score() - fixed.score() - expected.mean_score_delta).abs() <= 1e-9,
        "endpoint losses disagree with paired score difference"
    );
    Ok(Some(Pair { fixed, rolling }))
}

#[derive(Serialize)]
struct Breakdown {
    questions: usize,
    online: Option<Pair>,
    persistence: Option<Pair>,
}

#[derive(Serialize)]
pub(in crate::streams) struct Study<'a> {
    events_sha256: &'a str,
    from_minute: u32,
    minutes: u32,
    feeds: BTreeMap<Feed, Breakdown>,
}

pub(in crate::streams) fn study(report: &Report) -> Result<Study<'_>> {
    let mut feeds = BTreeMap::new();
    for (&feed, q) in &report.feeds {
        feeds.insert(
            feed,
            Breakdown {
                questions: q.forecasts.len(),
                online: explain(&q.forecasts, |p| p.online, &q.online)?,
                persistence: explain(&q.forecasts, |p| p.persistence, &q.persistence)?,
            },
        );
    }
    Ok(Study {
        events_sha256: &report.events_sha256,
        from_minute: report.from_minute,
        minutes: report.minutes,
        feeds,
    })
}

pub(super) fn run(report: &Report, output: Option<&Path>) -> Result<()> {
    let result = study(report)?;
    println!(
        "90% bands from minute {} · score = 20 × (lower + upper pinball loss)",
        report.from_minute
    );
    for (feed, group) in &result.feeds {
        println!(
            "\n{feed:?} · {} questions · {}",
            group.questions, report.feeds[feed].unit
        );
        for (name, pair) in [("Online", &group.online), ("Last", &group.persistence)] {
            let Some(pair) = pair else {
                println!("{name}: no eligible answers");
                continue;
            };
            for (mode, p) in [("fixed", &pair.fixed), ("rolling", &pair.rolling)] {
                println!(
                    "{name:<7} {mode:<7} · {} below · {} above · 20 × ({:.6} + {:.6}) ≈ {:.6}",
                    p.below,
                    p.above,
                    p.lower_pinball,
                    p.upper_pinball,
                    p.score()
                );
            }
        }
    }
    if let Some(path) = output {
        write_new(path, &result)?;
    }
    Ok(())
}

#[test]
fn asymmetric_misses_and_exact_edges_including_zero_width() -> Result<()> {
    let mut state = Endpoints::default();
    // One miss below by two, one miss above by five. Three exact ties.
    for (error, radius) in [(-3., 1.), (7., 2.), (-1., 1.), (1., 1.), (-0., 0.)] {
        state.add(error, radius)?;
    }
    let expected = Metrics {
        covered: 3,
        mean_width: 2.,
        mean_score: 30.,
    };
    let p = state.finish(&expected)?;
    assert_eq!((p.below, p.above), (1, 1));
    assert!((p.lower_pinball - (2. * 0.95 + 11. * 0.05) / 5.).abs() < 1e-12);
    assert!((p.upper_pinball - (5. * 0.95 + 6. * 0.05) / 5.).abs() < 1e-12);
    assert!(explain(&[], |p| p.online, &None)?.is_none());
    Ok(())
}
