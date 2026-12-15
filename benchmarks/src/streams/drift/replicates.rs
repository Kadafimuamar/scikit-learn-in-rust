//! A paired check on new draws from the same data-generating mechanism.
use super::{BLOCK, RATE, Report, SEED, SHIFT, THRESHOLD, WARMUP, Window, scenario};
use crate::streams::write_new;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

pub(super) const SEEDS: u64 = 32;
const RATES: [f64; 2] = [RATE, 0.10];

#[derive(Serialize)]
struct Draw {
    seed: u64,
    before: Window,
    shock: Window,
    end: Window,
    recovered_after: Option<usize>,
}

impl From<Report> for Draw {
    fn from(report: Report) -> Self {
        let mut windows = report.windows.into_iter();
        let before = windows.nth((SHIFT - WARMUP) / BLOCK - 1).unwrap();
        Self {
            seed: report.seed,
            before,
            shock: windows.next().unwrap(),
            end: windows.next_back().unwrap(),
            recovered_after: report.recovered_after,
        }
    }
}

#[derive(Serialize)]
struct Summary {
    rate: f64,
    before_rmse: f64,
    shock_rmse: f64,
    end_rmse: f64,
    recovered_after: Option<f64>,
    unrecovered: usize,
}

#[derive(Serialize)]
pub(in crate::streams) struct Study {
    warmup: usize,
    shift_after: usize,
    window: usize,
    threshold: f64,
    medians: [Summary; 2],
    faster_recovery: usize,
    both_recovered: usize,
    lower_shock: usize,
    lower_end: usize,
    draws: Vec<[Draw; 2]>,
}

pub(super) fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    (n > 0).then(|| (v[(n - 1) / 2] + v[n / 2]) / 2.)
}

pub(in crate::streams) fn study() -> Result<Study> {
    let mut draws = Vec::new();
    for seed in SEED..SEED + SEEDS {
        let [a, b] = RATES.map(|rate| scenario(rate, seed));
        let (a, b) = (a?, b?);
        ensure!(
            a.same_scenario(&b)
                && a.windows
                    .iter()
                    .zip(&b.windows)
                    .all(|(x, y)| x.persistence_rmse == y.persistence_rmse),
            "unmatched shift inputs"
        );
        draws.push([Draw::from(a), Draw::from(b)]);
    }
    let medians = [0, 1].map(|i| {
        let error = |select: fn(&Draw) -> &Window| {
            median(
                draws
                    .iter()
                    .map(|pair| select(&pair[i]).online_rmse)
                    .collect(),
            )
            .unwrap()
        };
        let recovery: Vec<_> = draws
            .iter()
            .filter_map(|pair| pair[i].recovered_after.map(|v| v as f64))
            .collect();
        Summary {
            rate: RATES[i],
            before_rmse: error(|d| &d.before),
            shock_rmse: error(|d| &d.shock),
            end_rmse: error(|d| &d.end),
            unrecovered: draws.len() - recovery.len(),
            recovered_after: median(recovery),
        }
    });
    let recovered = draws
        .iter()
        .filter_map(|[a, b]| a.recovered_after.zip(b.recovered_after));
    Ok(Study {
        warmup: WARMUP,
        shift_after: SHIFT,
        window: BLOCK,
        threshold: THRESHOLD,
        medians,
        faster_recovery: recovered.clone().filter(|(a, b)| b < a).count(),
        both_recovered: recovered.count(),
        lower_shock: draws
            .iter()
            .filter(|[a, b]| b.shock.online_rmse < a.shock.online_rmse)
            .count(),
        lower_end: draws
            .iter()
            .filter(|[a, b]| b.end.online_rmse < a.end.online_rmse)
            .count(),
        draws,
    })
}

pub(in crate::streams) fn run(output: Option<&Path>) -> Result<()> {
    let result = study()?;
    println!("{SEEDS} paired seeds · median online RMSE · recovery median over recovered draws");
    println!("    η     before     shock       end    labels   unrecovered");
    for s in &result.medians {
        let labels = s
            .recovered_after
            .map_or_else(|| "—".into(), |x| x.to_string());
        println!(
            "  {:.2}    {:.4}    {:.4}    {:.4}  {labels:>8}   {}",
            s.rate, s.before_rmse, s.shock_rmse, s.end_rmse, s.unrecovered
        );
    }
    println!(
        "η=0.10 had lower shock RMSE on {}/{SEEDS}, lower final RMSE on {}/{SEEDS}, and faster recovery on {}/{} jointly recovered draws.",
        result.lower_shock, result.lower_end, result.faster_recovery, result.both_recovered
    );
    if let Some(path) = output {
        write_new(path, &result)?;
    }
    Ok(())
}
