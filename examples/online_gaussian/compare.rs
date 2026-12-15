//! Use the same example source in two checkouts. Run the newer one with
//! `--features serde --example online_gaussian -- --baseline PATH`.
use super::{Result, Stream, borrowed, online_profile, prepare, seeded, traffic};
use std::{env, hint::black_box, io::Write, path::Path, process::Command, time::Instant};

fn inputs(classes: usize) -> Result<Stream> {
    match classes {
        2 => {
            let (x, y) = traffic();
            prepare(&x, &y, 10, 2560)
        }
        7 | 9 => {
            let (x, y) = seeded(classes);
            prepare(&x, &y, 32 * classes, 1)
        }
        _ => Err("unknown GaussianNB workload"),
    }
}

fn child(classes: usize, check: bool) -> Result<()> {
    let stream = inputs(classes)?;
    let mut out = vec![0.; classes];
    let mut warm = stream.initial.clone();
    for (x, y) in stream.iter().take(2048) {
        borrowed(&mut warm, x, y, &mut out)?;
    }
    let mut model = stream.initial.clone();
    let mut bytes = vec![];
    if check {
        // Compare the actual bit patterns, not just the predicted classes.
        for (x, y) in stream.iter() {
            borrowed(&mut model, x, y, &mut out)?;
            for p in &out {
                bytes.extend(p.to_le_bytes());
            }
        }
    } else {
        let start = Instant::now();
        for (x, y) in stream.iter() {
            borrowed(&mut model, x, y, &mut out)?;
            black_box(out.as_slice());
        }
        black_box(&model);
        bytes.extend(start.elapsed().as_nanos().to_le_bytes());
    }
    assert_eq!(model.count(), stream.initial.count() + stream.steps);
    serde_json::to_writer(&mut bytes, &model).map_err(|_| "cannot encode final model")?;
    std::io::stdout()
        .write_all(&bytes)
        .map_err(|_| "cannot report trial")
}

pub(super) fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [flag, value] = args.as_slice() else {
        return Err("expected --baseline PATH");
    };
    if flag == "--trial" || flag == "--check" {
        return child(
            value
                .to_string_lossy()
                .parse()
                .map_err(|_| "expected label count")?,
            flag == "--check",
        );
    }
    if flag != "--baseline" {
        return Err("expected --baseline PATH");
    }
    let current = env::current_exe().map_err(|_| "cannot locate current executable")?;
    for (classes, label) in [(2, "Traffic"), (7, "Seed 73, seven"), (9, "Seed 73, nine")] {
        let stream = inputs(classes)?;
        let launch = |path: &Path, flag: &str| {
            let output = Command::new(path)
                .arg(flag)
                .arg(classes.to_string())
                .output()
                .map_err(|_| "cannot launch example")?;
            if !output.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&output.stderr));
                return Err("GaussianNB trial failed");
            }
            Ok(output.stdout)
        };
        let before = Path::new(value);
        let expected = launch(before, "--check")?;
        if launch(&current, "--check")? != expected {
            return Err("probability stream or checkpoint differs");
        }
        let state = expected
            .get(stream.steps * classes * 8..)
            .ok_or("truncated predictions")?;
        let _: super::GaussianNB = serde_json::from_slice(state).map_err(|_| "bad final model")?;
        println!(
            "{label} · {} inputs · {classes} labels · {} updates · {} checkpoint bytes",
            stream.initial.n_features(),
            stream.steps,
            state.len()
        );
        online_profile::paired("baseline", "current", |candidate| {
            let bytes = launch(if candidate { &current } else { before }, "--trial")?;
            if bytes.get(16..) != Some(state) {
                return Err("unexpected final model");
            }
            let ns = u128::from_le_bytes(bytes[..16].try_into().unwrap());
            Ok(ns as f64 / stream.steps as f64)
        })?;
    }
    Ok(())
}
