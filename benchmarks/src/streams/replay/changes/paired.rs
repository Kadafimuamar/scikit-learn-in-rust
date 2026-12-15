//! Apply the same eligibility rules and issue-time blocks to each
//! alternative forecast. Compare two probabilities for the same issue.
use super::{Counts, Issue, Outcome, WARMUP};
use serde::Serialize;

const BLOCK: u32 = 30;

#[derive(Serialize)]
pub(super) struct Block {
    pub from_minute: u32,
    pub until_minute: u32,
    pub scored: usize,
    pub changes: usize,
    pub mean_brier_delta: Option<f64>,
}

#[derive(Default)]
struct Sum {
    n: usize,
    changes: usize,
    difference: f64,
}

impl Sum {
    fn record(&mut self, changed: bool, difference: f64) {
        self.n += 1;
        self.changes += usize::from(changed);
        self.difference += difference;
    }

    fn block(self, from_minute: u32, until_minute: u32) -> Block {
        Block {
            from_minute,
            until_minute,
            scored: self.n,
            changes: self.changes,
            mean_brier_delta: (self.n > 0).then(|| self.difference / self.n as f64),
        }
    }
}

pub(super) struct Paired {
    from: u32,
    minutes: u32,
    later: Counts,
    total: Sum,
    blocks: Vec<Sum>,
}

impl Paired {
    pub fn new(from: u32, minutes: u32) -> Self {
        Self {
            from,
            minutes,
            later: Counts::default(),
            total: Sum::default(),
            blocks: (from..minutes)
                .step_by(BLOCK as usize)
                .map(|_| Sum::default())
                .collect(),
        }
    }

    /// Record a forecast issued during the evaluation period. Keep the
    /// per-answer loss even when the learner has not finished warming up.
    pub fn record(&mut self, q: &Issue, p: f64, baseline: f64) -> (Option<f64>, bool) {
        let c = &mut self.later;
        c.issued += 1;
        match q.outcome {
            Outcome::Pending => c.pending += 1,
            Outcome::Gap => c.gap += 1,
            Outcome::NonpositiveLead => c.nonpositive_lead += 1,
            Outcome::Answered { changed, .. } => {
                let loss = (p - f64::from(changed)).powi(2);
                if q.answers < WARMUP {
                    c.warmup += 1;
                    return (Some(loss), false);
                }
                c.scored += 1;
                let index = ((q.issue_minute - self.from) / BLOCK) as usize;
                let delta = loss - (baseline - f64::from(changed)).powi(2);
                self.blocks[index].record(changed, delta);
                self.total.record(changed, delta);
                return (Some(loss), true);
            }
        }
        (None, false)
    }

    pub fn finish(self) -> (Counts, Block, Vec<Block>) {
        let blocks = self
            .blocks
            .into_iter()
            .enumerate()
            .map(|(i, sum)| {
                let start = self.from + i as u32 * BLOCK;
                sum.block(start, (start + BLOCK).min(self.minutes))
            })
            .collect();
        (
            self.later,
            self.total.block(self.from, self.minutes),
            blocks,
        )
    }
}
