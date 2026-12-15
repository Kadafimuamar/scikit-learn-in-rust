//! `cargo run --offline --locked --release --example online_rank`
//! Each timed row evicts one error, inserts one and queries the selected rank.
//! Both paths start full, with all buffers prepared before timing.
//! To compare two releases on larger windows, build both with `--features serde`
//! and pass the earlier example's path to the newer one using `--baseline PATH`.
#[cfg(feature = "serde")]
#[path = "online_rank/compare.rs"]
mod compare;
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Result, metrics::native::RollingErrorRank};
use std::{hint::black_box, time::Instant};

#[derive(Clone)]
struct Selection {
    ring: Vec<f64>,
    next: usize,
    scratch: Vec<f64>,
    rank: usize,
}

impl Selection {
    fn update(&mut self, error: f64) -> f64 {
        self.ring[self.next] = error;
        self.next += 1;
        if self.next == self.ring.len() {
            self.next = 0;
        }
        // Selection is order-independent, so copy in physical ring order.
        self.scratch.copy_from_slice(&self.ring);
        let (_, selected, _) = self
            .scratch
            .select_nth_unstable_by(self.rank - 1, f64::total_cmp);
        *selected
    }
}

fn update(state: &mut RollingErrorRank, error: f64) -> Result<f64> {
    state.partial_fit_one(error)?;
    state.value().ok_or("expected a full window")
}

fn measure(rows: &[f64], mut step: impl FnMut(f64) -> Result<f64>) -> Result<f64> {
    let start = Instant::now();
    for &error in black_box(rows) {
        black_box(step(error)?);
    }
    Ok(start.elapsed().as_secs_f64() * 1e9 / rows.len() as f64)
}

fn compare(name: &str, input: &[f64], window: usize) -> Result<()> {
    let rank = (9 * window).div_ceil(10);
    let (initial, rows) = input.split_at(window);
    let selection = Selection {
        ring: initial.to_vec(),
        next: 0,
        scratch: vec![0.; window],
        rank,
    };
    let mut rolling = RollingErrorRank::new(window, rank)?;
    for &error in initial {
        rolling.partial_fit_one(error)?;
    }

    let mut baseline = selection.clone();
    let mut candidate = rolling.clone();
    for (i, &error) in rows.iter().enumerate() {
        assert_eq!(
            update(&mut candidate, error)?,
            baseline.update(error),
            "row {i}"
        );
    }
    println!("{name}, window {window}, rank {rank}, {} rows", rows.len());
    online_profile::paired("ring + copy + select", "RollingErrorRank", |native| {
        if native {
            let mut state = rolling.clone();
            measure(rows, |error| update(&mut state, error))
        } else {
            let mut state = selection.clone();
            measure(rows, |error| Ok(state.update(error)))
        }
    })
}

fn main() -> Result<()> {
    #[cfg(feature = "serde")]
    if std::env::args_os().len() > 1 {
        return compare::run();
    }
    println!("seed 89, one checked warm-up per path, one update and query per row");
    let mut rng = StdRng::seed_from_u64(89);
    for (window, rows) in [(19, 65_536), (255, 32_768), (4095, 8192)] {
        let input: Vec<f64> = (0..window + rows).map(|_| rng.random()).collect();
        compare("continuous", &input, window)?;
        let repeated: Vec<_> = input.iter().map(|x| (x * 8.).floor()).collect();
        compare("eight discrete errors", &repeated, window)?;
    }
    Ok(())
}
