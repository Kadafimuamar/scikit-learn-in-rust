//! A single decision based on past prediction errors. The monitor never
//! receives the generator's regime or the time of a possible change.
use super::{Learner, SHIFT, WARMUP, inputs};
use anyhow::Result;
use rand::{SeedableRng, rngs::StdRng};
use serde::Serialize;

pub const WINDOW: usize = 16;
pub const LIMIT: f64 = 0.04;
pub const PERIOD: usize = 256;

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    Abrupt,
    Gradual,
    Noise,
    Stable,
}

pub const CASES: [Regime; 4] = [
    Regime::Abrupt,
    Regime::Gradual,
    Regime::Noise,
    Regime::Stable,
];

fn generate(seed: u64, regime: Regime) -> impl Iterator<Item = ([f64; 2], f64)> {
    let mut rng = StdRng::seed_from_u64(seed);
    (1..=2 * SHIFT).map(move |row| {
        let ([u, v], mut noise) = inputs(&mut rng);
        let after = row.saturating_sub(SHIFT);
        let slope = match regime {
            Regime::Abrupt if after > 0 => -2.,
            Regime::Gradual => 2. - 4. * after.min(PERIOD) as f64 / PERIOD as f64,
            Regime::Noise if (1..=64).contains(&after) => {
                noise *= 10.;
                2.
            }
            _ => 2.,
        };
        ([u, v], 0.25 + slope * u - 0.5 * v + noise)
    })
}

#[derive(Default)]
struct Monitor {
    answers: usize,
    sum: f64,
    high: bool,
}

impl Monitor {
    fn observe(&mut self, error: f64) -> bool {
        self.answers += 1;
        self.sum += error * error;
        if !self.answers.is_multiple_of(WINDOW) {
            return false;
        }
        let high = (self.sum / WINDOW as f64).sqrt() > LIMIT;
        self.sum = 0.;
        let signal = self.high && high;
        self.high = high;
        signal
    }
}

pub struct Trial {
    /// One-based index of the last answer needed to trigger the first alarm.
    pub alarm: Option<usize>,
    /// [uninterrupted prediction, reset policy prediction, observation].
    pub rows: Vec<[f64; 3]>,
}

pub fn simulate(seed: u64, regime: Regime) -> Result<Trial> {
    replay(generate(seed, regime))
}

fn replay(input: impl Iterator<Item = ([f64; 2], f64)>) -> Result<Trial> {
    let mut monitor = Monitor::default();
    let mut control = Learner::default();
    // The policies share their entire history until the alarm. Then we
    // start learning from scratch on the *next* observation only.
    let mut fresh: Option<Learner> = None;
    let mut alarm = None;
    let mut rows = Vec::new();
    for (i, (x, y)) in input.enumerate() {
        let predict = control.predict(&x)?;
        let reset = fresh.as_ref().map_or(Ok(predict), |m| m.predict(&x))?;
        rows.push([predict, reset, y]);
        control.learn(&x, y, WARMUP)?;
        if let Some(model) = &mut fresh {
            model.learn(&x, y, WARMUP)?;
        } else if i >= WARMUP && monitor.observe(predict - y) {
            alarm = Some(i + 1);
            fresh = Some(Learner::default());
        }
    }
    Ok(Trial { alarm, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tie_breaks_the_run_and_partial_windows_never_signal() {
        let mut m = Monitor::default();
        for (window, spike) in [0.2, 0.16, 0.2, 0.2].into_iter().enumerate() {
            // One spike of 0.16 among 16 errors has RMSE exactly 0.04.
            for i in 0..16 {
                assert_eq!(
                    m.observe(if i == 0 { spike } else { 0. }),
                    window == 3 && i == 15
                );
            }
        }
    }

    #[test]
    fn only_answers_after_the_alarm_can_train_the_new_model() -> Result<()> {
        let input = |next| {
            (1..=546).map(move |row| {
                let y = match row {
                    1..=512 => 0.,
                    513..=544 => 5.,
                    _ => next,
                };
                ([0., 0.], y)
            })
        };
        let open = replay(input(1.).take(543))?;
        let a = replay(input(1.))?;
        let b = replay(input(-2.))?;
        assert!(open.alarm.is_none());
        assert_eq!(a.alarm, Some(544));
        assert_eq!(a.alarm, b.alarm);
        assert_eq!(open.rows, a.rows[..543]);
        assert!(a.rows[..544].iter().all(|r| r[0] == r[1]));
        assert_eq!(a.rows[544][1], 0.);
        assert_eq!(b.rows[544][1], 0.);
        assert_eq!(a.rows[545][1], 0.05);
        assert_eq!(b.rows[545][1], -0.1);
        Ok(())
    }
}
