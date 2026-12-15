//! Compare two builds on the same per-answer regression metric update.
//! Run from a checkout with `cargo run --release --example online_summary`
//! (same-build control), or add `-- --baseline PATH_TO_OLDER_EXAMPLE`.
mod online_profile;

use sklearn_rust::{
    Result,
    metrics::native::{RegressionMetric::*, RegressionStats},
};
use std::{env, hint::black_box, path::Path, process::Command, time::Instant};

const REPEATS: usize = 16_384;

fn trial() -> Result<()> {
    // Reuse the 35 within-sample persistence errors. Never create a
    // prediction from the last row of one pass to the first of the next.
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("cli/examples/traffic.csv");
    let csv = std::fs::read_to_string(source).map_err(|_| "need the traffic example CSV")?;
    let levels = csv
        .lines()
        .skip(1)
        .map(|line| {
            line.split_once(',')
                .ok_or("expected timestamp and level")?
                .1
                .parse::<f64>()
                .map_err(|_| "invalid traffic level")
        })
        .collect::<Result<Vec<_>>>()?;
    let pairs: Vec<_> = levels.windows(2).map(|w| (w[1], w[0])).collect();
    assert_eq!(pairs.len(), 35);
    let accumulate = |n| -> Result<RegressionStats> {
        let mut state = RegressionStats::default();
        for _ in 0..n {
            for &(y, previous) in black_box(&pairs) {
                state.partial_fit_one(y, previous)?;
            }
        }
        Ok(state)
    };
    let warm = accumulate(512)?;
    let start = Instant::now();
    let state = accumulate(REPEATS)?;
    let ns = start.elapsed().as_nanos();
    assert_eq!(state.count(), pairs.len() * REPEATS);
    for metric in [Mae, Rmse] {
        assert_eq!(state.score(metric)?, warm.score(metric)?);
    }
    // Keep the checks and reporting out of the timed section.
    let scores = [Mae, Mse, Rmse, Mape, R2, ExplainedVariance, Pinball(0.9)]
        .map(|m| state.score(m))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    println!("{}", serde_json::json!([ns, state.count(), scores]));
    Ok(())
}

fn main() -> Result<()> {
    let exe = env::current_exe().map_err(|_| "cannot locate current executable")?;
    let args: Vec<_> = env::args_os().skip(1).collect();
    let baseline = match args.as_slice() {
        [arg] if arg == "--trial" => return trial(),
        [flag, path] if flag == "--baseline" => Path::new(path),
        [] => &exe,
        _ => return Err("expected --baseline PATH or no arguments"),
    };
    let run = |path: &Path| -> Result<(f64, Vec<f64>)> {
        let out = Command::new(path)
            .arg("--trial")
            .output()
            .map_err(|_| "cannot run trial")?;
        if !out.status.success() {
            eprintln!("{}", String::from_utf8_lossy(&out.stderr));
            return Err("trial failed");
        }
        let (ns, rows, scores): (u64, usize, Vec<f64>) =
            serde_json::from_slice(&out.stdout).map_err(|_| "unexpected trial report")?;
        if rows != 35 * REPEATS || scores.len() != 7 || !scores.iter().all(|x| x.is_finite()) {
            return Err("invalid rows or scores");
        }
        Ok((ns as f64 / rows as f64, scores))
    };
    let (_, expected) = run(baseline)?;
    assert_eq!(run(&exe)?.1, expected);
    println!("35 persistence pairs × {REPEATS} passes; 512 warm-up passes per process");
    println!("MAE, MSE, RMSE, MAPE, R², explained variance, pinball(0.9): {expected:?}");
    online_profile::paired("baseline", "current", |current| {
        let (ns, scores) = run(if current { &exe } else { baseline })?;
        assert_eq!(scores, expected);
        Ok(ns)
    })
}
