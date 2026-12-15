use super::feeds::{Failure, Feed, Reading};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sklearn_bench::online::Learner;
use std::{collections::VecDeque, time::Instant};

pub(super) const WARMUP: usize = 12;

impl Feed {
    // The Battery publishes with a delay. Predict three six-minute ticks ahead
    // and also check that each label's source time strictly follows issuance.
    pub fn horizon(self) -> usize {
        if self == Self::Weather { 3 } else { 1 }
    }

    pub(super) fn contiguous(self, gap_s: i64) -> bool {
        if self == Self::Weather {
            gap_s == 360
        } else {
            gap_s <= 180
        }
    }

    // Fixed units, chosen before collection; no fitting on future rows.
    pub(super) fn features(self, value: f64, change: f64) -> [f64; 2] {
        let (level, delta) = match self {
            Self::Weather => (50., 1.),
            Self::Traffic => (6000., 120.),
            Self::Bikes => (10000., 10.),
        };
        [
            (value / level).clamp(-1., 1.),
            (change / delta).clamp(-1., 1.),
        ]
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub(super) struct Forecast {
    pub issued_ms: i64,
    pub online: f64,
    pub frozen: Option<f64>,
    pub predict_ns: Option<u64>,
    pub update_ns: Option<u64>,
}

struct Pending<const N: usize> {
    x: [f64; N],
    base: Reading,
    forecast: Forecast,
}

#[derive(Debug, Copy, Clone, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Status {
    Accepted,
    Network,
    Invalid,
    Stale,
    Future,
    Duplicate,
    OutOfOrder,
}

pub(super) struct Step {
    pub status: Status,
    pub reset: bool,
    pub late: bool,
    pub forecast: Option<Forecast>,
    pub scored: Option<Score>,
}

pub(super) struct Score {
    pub issued_ms: i64,
    pub predictions: [f64; 3],
    pub lead_ms: u64,
    pub errors: [f64; 3],
}

#[derive(Default)]
pub(super) struct Track<const N: usize = 2> {
    previous: Option<Reading>,
    pending: VecDeque<Pending<N>>,
    learner: Learner,
}

impl Track {
    pub fn with_rate(rate: f64) -> Self {
        Self {
            learner: Learner::with_rate(rate),
            ..Self::default()
        }
    }

    pub fn observe(
        &mut self,
        feed: Feed,
        reading: Result<Reading, Failure>,
        received_ms: i64,
        issue_time: impl FnOnce() -> Result<i64>,
    ) -> Result<Step> {
        self.observe_with_features(feed, reading, received_ms, issue_time, |r, change, _| {
            feed.features(r.value, change)
        })
    }
}

impl<const N: usize> Track<N> {
    fn status(&self, feed: Feed, reading: Result<Reading, Failure>, now: i64) -> Status {
        let r = match reading {
            Ok(r) if feed.valid(r) => r,
            Err(Failure::Network) => return Status::Network,
            _ => return Status::Invalid,
        };
        let age = now - r.event_s * 1000;
        if age < 0 {
            return Status::Future;
        }
        if age > feed.max_age_s() * 1000 {
            return Status::Stale;
        }
        if let Some(prev) = self.previous {
            if r.event_s == prev.event_s {
                return Status::Duplicate;
            }
            if r.event_s < prev.event_s {
                return Status::OutOfOrder;
            }
        }
        Status::Accepted
    }

    // A feature experiment can see the current accepted reading, the last
    // change and the gap flag. Eligibility and delayed updates stay shared.
    pub fn observe_with_features(
        &mut self,
        feed: Feed,
        reading: Result<Reading, Failure>,
        received_ms: i64,
        issue_time: impl FnOnce() -> Result<i64>,
        features: impl FnOnce(Reading, f64, bool) -> [f64; N],
    ) -> Result<Step> {
        let mut step = Step {
            status: self.status(feed, reading, received_ms),
            reset: false,
            late: false,
            forecast: None,
            scored: None,
        };
        if step.status != Status::Accepted {
            return Ok(step);
        }
        let r = reading.unwrap();
        let mut change = 0.;
        if let Some(prev) = self.previous {
            if feed.contiguous(r.event_s - prev.event_s) {
                change = r.value - prev.value;
            } else {
                // Keep the trained weights but never learn across missing observations.
                self.pending.clear();
                step.reset = true;
            }
        }
        let mut update_ns = None;
        if self.pending.len() == feed.horizon() {
            let old = self.pending.pop_front().unwrap();
            let pred = old.forecast;
            let lead_ms = r.event_s * 1000 - pred.issued_ms;
            if lead_ms > 0 {
                // Test the stored predictions first. Even the frozen model must have
                // existed when this forecast was issued to enter the comparison.
                if let Some(frozen) = pred.frozen {
                    let predictions = [pred.online, frozen, old.base.value];
                    step.scored = Some(Score {
                        issued_ms: pred.issued_ms,
                        predictions,
                        lead_ms: lead_ms as u64,
                        errors: predictions.map(|v| v - r.value),
                    });
                }
                let y = r.value - old.base.value;
                let start = Instant::now();
                self.learner.learn(&old.x, y, WARMUP)?;
                update_ns = Some(start.elapsed().as_nanos() as u64);
            } else {
                step.late = true;
            }
        }
        let x = features(r, change, step.reset);
        let trained = self.learner.updates() > 0;
        let start = Instant::now();
        let delta = self.learner.predict(&x)?;
        let predict_ns = trained.then(|| start.elapsed().as_nanos() as u64);
        let online = r.value + delta;
        let frozen = self.learner.frozen(&x)?.map(|v| r.value + v);
        let issued_ms = issue_time()?;
        ensure!(
            issued_ms >= received_ms,
            "clock went backwards during prediction"
        );
        let forecast = Forecast {
            issued_ms,
            online,
            frozen,
            predict_ns,
            update_ns,
        };
        self.pending.push_back(Pending {
            x,
            base: r,
            forecast,
        });
        self.previous = Some(r);
        step.forecast = Some(forecast);
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: i64 = 1_800_000_000;

    fn push(track: &mut Track, feed: Feed, at: i64, age: i64, value: f64) -> Step {
        let r = Reading {
            event_s: BASE + at,
            value,
        };
        let received = (r.event_s + age) * 1000;
        track
            .observe(feed, Ok(r), received, || Ok(received))
            .unwrap()
    }

    #[test]
    fn rejected_readings_cannot_change_the_next_forecast() {
        let mut clean = Track::default();
        let mut noisy = Track::default();
        for track in [&mut clean, &mut noisy] {
            push(track, Feed::Traffic, 0, 5, 120.);
        }
        for (at, age, value, expected) in [
            (0, 20, 10., Status::Duplicate),
            (-30, 60, 0., Status::OutOfOrder),
            (-300, 331, 0., Status::Stale),
            (60, -20, 10., Status::Future),
            (45, 1, f64::INFINITY, Status::Invalid),
        ] {
            let step = push(&mut noisy, Feed::Traffic, at, age, value);
            assert_eq!(step.status, expected);
            assert!(step.forecast.is_none());
        }
        let a = push(&mut clean, Feed::Traffic, 60, 5, 180.);
        let b = push(&mut noisy, Feed::Traffic, 60, 5, 180.);
        assert_eq!(a.forecast.unwrap().online, b.forecast.unwrap().online);
        assert_eq!(noisy.learner.updates(), 1);
    }

    #[test]
    fn delayed_sources_never_train_on_an_already_measured_target_or_across_gaps() {
        let mut track = Track::default();
        for n in 0..3 {
            push(&mut track, Feed::Weather, n * 360, 1080, 0.);
        }
        assert_eq!(track.learner.updates(), 0);
        let late = push(&mut track, Feed::Weather, 1080, 900, 1.);
        assert!(late.late && late.forecast.unwrap().update_ns.is_none());
        assert!(push(&mut track, Feed::Weather, 1800, 400, 5.).reset);
        for n in 1..=3 {
            push(&mut track, Feed::Weather, 1800 + n * 360, 400, 4.);
        }
        assert_eq!(track.learner.updates(), 1);
        assert_eq!(track.pending.len(), 3);
    }

    #[test]
    fn surprise_is_scored_against_the_issued_forecast_before_learning() {
        let mut track = Track::default();
        for n in 0..=WARMUP {
            let step = push(&mut track, Feed::Bikes, n as i64 * 60, 5, 1000.);
            assert!(step.scored.is_none());
        }
        let surprise = push(&mut track, Feed::Bikes, 780, 5, 1100.);
        assert_eq!(surprise.scored.unwrap().errors, [-100.; 3]);
        let next = surprise.forecast.unwrap();
        assert_eq!(next.frozen, Some(1100.));
        assert!(next.online > 1100.);
        assert_eq!(track.learner.updates(), WARMUP + 1);
    }
}
