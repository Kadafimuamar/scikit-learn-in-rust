//! Report the cost of responding to a signal, including false and missing
//! alarms. Only the scorer knows the type and location of the intervention.
use super::{
    RATE, SHIFT, WARMUP,
    replicates::{SEEDS, median},
};
use crate::streams::{bench::paired::quartiles, write_new};
use anyhow::{Result, ensure};
use serde::Serialize;
use sklearn_bench::online::alarms::{CASES, LIMIT, PERIOD, Regime, WINDOW, simulate};
use std::path::Path;

const FIRST: u64 = 1000;

#[derive(Serialize)]
struct Draw {
    seed: u64,
    alarm: Option<usize>,
    delay: Option<usize>,
    false_alarm: bool,
    // All pairs are [continue, reset].
    after: [f64; 2],
    end: [f64; 2],
    // Uninterrupted RMSE behind each decision, then both policies
    // through row 1,280. Chart only; never average the window RMSEs.
    windows: Vec<[f64; 2]>,
}

#[derive(Serialize)]
struct Comparison {
    continuous: [f64; 3],
    reset: [f64; 3],
    delta: [f64; 3],
    lower: usize,
    higher: usize,
    tied: usize,
}

#[derive(Serialize)]
struct Scenario {
    regime: Regime,
    after: Comparison,
    end: Comparison,
    missing: usize,
    false_alarms: usize,
    median_delay: Option<f64>,
    draws: Vec<Draw>,
}

#[derive(Serialize)]
pub(in crate::streams) struct Study {
    rate: f64,
    warmup: usize,
    shift_after: usize,
    window: usize,
    threshold: f64,
    period: usize,
    scenarios: Vec<Scenario>,
}

fn compare(draws: &[Draw], scores: fn(&Draw) -> [f64; 2]) -> Comparison {
    let pairs = draws.iter().map(scores);
    let diffs: Vec<_> = pairs.clone().map(|[a, b]| b - a).collect();
    Comparison {
        continuous: quartiles(pairs.clone().map(|p| p[0]).collect()),
        reset: quartiles(pairs.map(|p| p[1]).collect()),
        lower: diffs.iter().filter(|d| **d < 0.).count(),
        higher: diffs.iter().filter(|d| **d > 0.).count(),
        tied: diffs.iter().filter(|d| **d == 0.).count(),
        delta: quartiles(diffs),
    }
}

fn rmse(rows: &[[f64; 3]]) -> [f64; 2] {
    [0, 1].map(|i| {
        let sse: f64 = rows.iter().map(|r| (r[i] - r[2]).powi(2)).sum();
        (sse / rows.len() as f64).sqrt()
    })
}

pub(in crate::streams) fn study() -> Result<Study> {
    let mut scenarios = vec![];
    for regime in CASES {
        let changed = matches!(regime, Regime::Abrupt | Regime::Gradual);
        let mut draws = vec![];
        for seed in FIRST..FIRST + SEEDS {
            let trial = simulate(seed, regime)?;
            let rows = &trial.rows;
            ensure!(rows.len() == 2 * SHIFT, "incomplete alarm trial");
            let alarm = trial.alarm;
            let delay = alarm.filter(|&t| changed && t > SHIFT).map(|t| t - SHIFT);
            draws.push(Draw {
                seed,
                alarm,
                delay,
                false_alarm: alarm.is_some() && delay.is_none(),
                after: rmse(&rows[SHIFT..SHIFT + PERIOD]),
                end: rmse(&rows[rows.len() - PERIOD..]),
                windows: rows[WARMUP..SHIFT + PERIOD]
                    .as_chunks::<WINDOW>()
                    .0
                    .iter()
                    .map(|block| rmse(block))
                    .collect(),
            });
        }
        scenarios.push(Scenario {
            regime,
            after: compare(&draws, |d| d.after),
            end: compare(&draws, |d| d.end),
            missing: draws.iter().filter(|d| d.alarm.is_none()).count(),
            false_alarms: draws.iter().filter(|d| d.false_alarm).count(),
            median_delay: median(
                draws
                    .iter()
                    .filter_map(|d| d.delay.map(|v| v as f64))
                    .collect(),
            ),
            draws,
        });
    }
    Ok(Study {
        rate: RATE,
        warmup: WARMUP,
        shift_after: SHIFT,
        window: WINDOW,
        threshold: LIMIT,
        period: PERIOD,
        scenarios,
    })
}

pub(in crate::streams) fn run(output: Option<&Path>) -> Result<()> {
    let study = study()?;
    println!(
        "{SEEDS} paired seeds · two consecutive {WINDOW}-answer windows above {LIMIT} RMSE · one reset at most"
    );
    println!("Primary: abrupt, rows 1025–1280. RMSE medians · paired Δ reset − continue [Q1, Q3].");
    for s in &study.scenarios {
        let delay = s.median_delay.map_or_else(|| "—".into(), |x| x.to_string());
        println!(
            "{:?}: {} false · {} absent · median delay after a slope change {delay}",
            s.regime, s.false_alarms, s.missing
        );
        for (period, scores) in [("1025–1280", &s.after), ("1793–2048", &s.end)] {
            let [q1, mid, q3] = scores.delta;
            println!(
                "  {period}  {:.6} → {:.6}  Δ {mid:+.6} [{q1:+.6}, {q3:+.6}] · {} lower · {} higher · {} tied",
                scores.continuous[1], scores.reset[1], scores.lower, scores.higher, scores.tied
            );
        }
    }
    if let Some(file) = output {
        write_new(file, &study)?;
    }
    Ok(())
}
