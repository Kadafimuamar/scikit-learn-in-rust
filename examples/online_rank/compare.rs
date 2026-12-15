//! Use the identical client with the old and new index. Each process
//! restores a full window, warms a scratch copy, then times replacements.
use super::{Result, RollingErrorRank, online_profile, update};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{env, hint::black_box, io::Write, path::Path, process::Command, time::Instant};

const CASES: [(usize, usize); 4] = [
    (19, 65_536),
    (4095, 65_536),
    (16_384, 32_768),
    (65_536, 8192),
];

fn child(case: usize, check: bool) -> Result<()> {
    let &(window, steps) = CASES.get(case / 2).ok_or("unknown width")?;
    let rank = (9 * window).div_ceil(10);
    let mut rng = StdRng::seed_from_u64(116);
    let draws: Vec<_> = (0..window + steps)
        .map(|_| {
            let x: f64 = rng.random();
            if case.is_multiple_of(2) {
                x
            } else {
                (8. * x).floor()
            }
        })
        .collect();
    let (initial, rows) = draws.split_at(window);
    let mut state: RollingErrorRank = serde_json::from_value(serde_json::json!({
        "window":window, "rank":rank, "count":window, "errors":initial,
    }))
    .map_err(|_| "cannot start from a full window")?;
    let mut warm = state.clone();
    for &error in &rows[..2048] {
        black_box(update(&mut warm, error)?);
    }
    let mut bytes = Vec::new();
    if check {
        for &error in rows {
            bytes.extend(update(&mut state, error)?.to_le_bytes());
        }
    } else {
        let start = Instant::now();
        for &error in black_box(rows) {
            black_box(update(&mut state, error)?);
        }
        bytes.extend(start.elapsed().as_nanos().to_le_bytes());
    }
    assert_eq!(state.count(), window + steps);
    assert!(state.errors().eq(draws[steps..].iter().copied()));
    serde_json::to_writer(&mut bytes, &state).map_err(|_| "cannot encode rank state")?;
    std::io::stdout()
        .write_all(&bytes)
        .map_err(|_| "cannot export measurement")
}

pub(super) fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [flag, arg] = args.as_slice() else {
        return Err("expected --baseline PATH");
    };
    if flag == "--check" || flag == "--trial" {
        let case = arg.to_string_lossy().parse().map_err(|_| "invalid case")?;
        return child(case, flag == "--check");
    }
    if flag != "--baseline" {
        return Err("expected --baseline PATH");
    }
    let baseline = Path::new(arg);
    let current = env::current_exe().map_err(|_| "cannot find current example")?;
    println!("Seed 116 · full window · 2,048 warm-up replacements on a clone");
    for (i, (window, steps)) in CASES.into_iter().enumerate() {
        for (j, label) in ["continuous", "eight levels"].into_iter().enumerate() {
            let launch = |path: &Path, mode: &str| {
                let out = Command::new(path)
                    .args([mode, &(2 * i + j).to_string()])
                    .output()
                    .map_err(|_| "could not start rank example")?;
                if !out.status.success() {
                    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
                    return Err("rank trial failed");
                }
                Ok(out.stdout)
            };
            let expected = launch(baseline, "--check")?;
            if launch(&current, "--check")? != expected {
                return Err("rank stream or final checkpoint differs");
            }
            let checkpoint = expected.get(steps * 8..).ok_or("truncated output")?;
            let state: RollingErrorRank =
                serde_json::from_slice(checkpoint).map_err(|_| "invalid final checkpoint")?;
            assert_eq!(state.window(), window);
            assert_eq!(state.rank(), (9 * window).div_ceil(10));
            assert_eq!(state.count(), window + steps);
            println!(
                "{label}, W={window} · rank {} · {steps} replacements · {} checkpoint bytes",
                state.rank(),
                checkpoint.len()
            );
            online_profile::paired("sorted", "current", |candidate| {
                let output = launch(if candidate { &current } else { baseline }, "--trial")?;
                if output.get(16..) != Some(checkpoint) {
                    return Err("timed checkpoint differs");
                }
                let ns = u128::from_le_bytes(output[..16].try_into().unwrap());
                Ok(ns as f64 / steps as f64)
            })?;
        }
    }
    Ok(())
}
