//! Keep the diagnostic windows fixed even when label deliveries move.
use super::{
    BLOCK, RATE, SEED, SHIFT, THRESHOLD, WARMUP, recovery,
    replicates::{SEEDS, median},
};
use crate::streams::{bench::paired::quartiles, write_new};
use anyhow::{Result, ensure};
use serde::Serialize;
use sklearn_bench::online::delivery::{SCHEDULES, simulate};
use std::path::Path;

const SHOCK: usize = (SHIFT - WARMUP) / BLOCK;

#[derive(Serialize)]
struct Draw {
    seed: u64,
    rmse: Vec<f64>,
    recovered_after: Option<usize>,
}

#[derive(Serialize)]
struct Schedule {
    batch: usize,
    first: usize,
    deliveries: usize,
    mean_missing_labels: f64,
    median_rmse: Vec<f64>,
    median_recovery: Option<f64>,
    unrecovered: usize,
    shock_change: [f64; 3],
    lower: usize,
    higher: usize,
    draws: Vec<Draw>,
}

#[derive(Serialize)]
pub(in crate::streams) struct Study {
    rate: f64,
    warmup: usize,
    shift_after: usize,
    window: usize,
    threshold: f64,
    schedules: Vec<Schedule>,
}

pub(in crate::streams) fn study() -> Result<Study> {
    let mut schedules = Vec::new();
    let mut immediate = Vec::new();
    for (batch, first) in SCHEDULES {
        let mut draws = Vec::new();
        let mut counts = None;
        let mut changes = Vec::new();
        for (i, seed) in (SEED..SEED + SEEDS).enumerate() {
            let trial = simulate(seed, batch, first)?;
            let sizes = (trial.deliveries, trial.missing_labels);
            ensure!(
                *counts.get_or_insert(sizes) == sizes,
                "different batch schedules"
            );
            ensure!(
                trial.forecasts.len() == 2 * SHIFT - WARMUP,
                "incomplete drift trial"
            );
            let rmse: Vec<_> = trial
                .forecasts
                .as_chunks::<BLOCK>()
                .0
                .iter()
                .map(|window| {
                    let sum = window
                        .iter()
                        .map(|(pred, y)| (pred - y).powi(2))
                        .sum::<f64>();
                    (sum / BLOCK as f64).sqrt()
                })
                .collect();
            if batch == 1 {
                immediate.push(rmse[SHOCK]);
            }
            changes.push(rmse[SHOCK] - immediate[i]);
            draws.push(Draw {
                seed,
                recovered_after: recovery(rmse.iter().copied()),
                rmse,
            });
        }
        let (deliveries, missing) = counts.unwrap();
        let recovered = draws
            .iter()
            .filter_map(|d| d.recovered_after.map(|n| n as f64))
            .collect::<Vec<_>>();
        schedules.push(Schedule {
            batch,
            first,
            deliveries,
            mean_missing_labels: missing as f64 / (2 * SHIFT - WARMUP) as f64,
            median_rmse: (0..draws[0].rmse.len())
                .map(|i| median(draws.iter().map(|d| d.rmse[i]).collect()).unwrap())
                .collect(),
            unrecovered: draws.len() - recovered.len(),
            median_recovery: median(recovered),
            lower: changes.iter().filter(|d| **d < 0.).count(),
            higher: changes.iter().filter(|d| **d > 0.).count(),
            shock_change: quartiles(changes),
            draws,
        });
    }
    Ok(Study {
        rate: RATE,
        warmup: WARMUP,
        shift_after: SHIFT,
        window: BLOCK,
        threshold: THRESHOLD,
        schedules,
    })
}

pub(in crate::streams) fn run(output: Option<&Path>) -> Result<()> {
    let report = study()?;
    println!("{SEEDS} seeds · medians over identical rows · paired shock Δ vs immediate labels");
    println!("Group (first)  mean missing   before    shock      end    recovery    not recovered");
    for s in &report.schedules {
        let err = &s.median_rmse;
        let recover = s
            .median_recovery
            .map_or_else(|| "—".to_owned(), |v| v.to_string());
        println!(
            "{:>5} ({:>3}) {:>13.3} {:>9.5} {:>8.5} {:>8.5} {recover:>8} rows {:>8}",
            s.batch,
            s.first,
            s.mean_missing_labels,
            err[SHOCK - 1],
            err[SHOCK],
            err.last().unwrap(),
            s.unrecovered
        );
        let [q1, mid, q3] = s.shock_change;
        println!(
            "  Δ {mid:+.5} [{q1:+.5}, {q3:+.5}] · {} lower · {} higher · {} tied · {} state checks per seed",
            s.lower,
            s.higher,
            s.draws.len() - s.lower - s.higher,
            s.deliveries
        );
    }
    if let Some(path) = output {
        write_new(path, &report)?;
    }
    Ok(())
}

#[test]
fn same_state_at_delivery_does_not_rewrite_preceding_predictions() -> Result<()> {
    let now = simulate(SEED, 1, 1)?;
    let regular = simulate(SEED, 64, 64)?;
    let shifted = simulate(SEED, 64, 32)?;
    assert_eq!(regular.deliveries, 24);
    assert_eq!(shifted.deliveries, 25);
    assert_eq!(shifted.missing_labels, 23 * 64 * 63 / 2 + 32 * 31);
    assert_eq!(&regular.forecasts[..32], &shifted.forecasts[..32]);
    assert_eq!(shifted.forecasts[32], now.forecasts[32]);
    assert_ne!(regular.forecasts[32].0, now.forecasts[32].0);
    for (i, row) in now.forecasts.iter().enumerate() {
        assert_eq!(row.1, regular.forecasts[i].1);
        if i % BLOCK == 0 {
            assert_eq!(*row, regular.forecasts[i]);
        }
    }
    let reference = super::run()?;
    for (rows, w) in now
        .forecasts
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(reference.windows)
    {
        let sse = rows.iter().map(|(p, y)| (p - y).powi(2)).sum::<f64>();
        assert_eq!(w.online_rmse, (sse / BLOCK as f64).sqrt());
    }
    Ok(())
}
