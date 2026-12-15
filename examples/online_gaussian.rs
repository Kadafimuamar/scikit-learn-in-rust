//! `SKLEARN_PROFILE_PAIRS=1 RAYON_NUM_THREADS=1 cargo run --locked --release --example online_gaussian`
//!
//! Predict, then learn the answer. Both paths read the same prepared singletons.
//! Warm-up, cloning the initial model, allocating the reusable output and
//! checking every probability and the final models are outside the timer.
#[cfg(feature = "serde")]
#[path = "online_gaussian/compare.rs"]
mod compare;
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Axis, Labels, Matrix, Result, array, naive_bayes::GaussianNB};
use std::{hint::black_box, time::Instant};

fn singleton(fit: &mut GaussianNB, x: &Matrix, y: &Labels) -> Result<Matrix> {
    let p = fit.predict_proba(x)?;
    fit.partial_fit(x, y)?;
    Ok(p)
}

fn borrowed(fit: &mut GaussianNB, x: &Matrix, y: &Labels, out: &mut [f64]) -> Result<()> {
    let row = x.row(0);
    fit.predict_proba_one_into(row, out)?;
    fit.partial_fit_one(row, y[0])
}

fn check(expected: &Matrix, actual: &[f64]) {
    assert_eq!(expected.len(), actual.len());
    for (&a, &b) in expected.iter().zip(actual) {
        assert!((a - b).abs() < 1e-12, "{a:e} vs {b:e}");
    }
}

struct Stream {
    initial: GaussianNB,
    rows: Vec<(Matrix, Labels)>,
    steps: usize,
}

impl Stream {
    fn iter(&self) -> impl Iterator<Item = &(Matrix, Labels)> {
        self.rows.iter().cycle().take(self.steps)
    }
}

fn prepare(x: &Matrix, y: &Labels, warmup: usize, passes: usize) -> Result<Stream> {
    let mut initial = GaussianNB::fit_one(x.row(0), y[0])?;
    for i in 1..warmup {
        initial.partial_fit_one(x.row(i), y[i])?;
    }
    let mut classes = y.to_vec();
    classes.sort_unstable();
    classes.dedup();
    assert_eq!(initial.classes(), classes);

    let rows: Vec<_> = (warmup..x.nrows())
        .map(|i| (x.select(Axis(0), &[i]), array![y[i]]))
        .collect();
    let steps = rows.len() * passes;
    Ok(Stream {
        initial,
        rows,
        steps,
    })
}

fn trial(name: &str, x: &Matrix, y: &Labels, warmup: usize, passes: usize) -> Result<()> {
    let stream = prepare(x, y, warmup, passes)?;
    let initial = &stream.initial;
    let steps = stream.steps;
    let classes = initial.classes();
    let mut out = vec![f64::NAN; classes.len()];
    let mut a = initial.clone();
    let mut b = initial.clone();
    for (row, label) in stream.iter() {
        let p = singleton(&mut a, row, label)?;
        borrowed(&mut b, row, label, &mut out)?;
        check(&p, &out);
    }
    for fit in [&a, &b] {
        assert_eq!(fit.count(), warmup + steps);
        assert_eq!(fit.n_features(), x.ncols());
        assert_eq!(fit.classes(), classes);
    }
    // Probe both final states through the same batch API on every input.
    check(
        &a.predict_proba(x)?,
        b.predict_proba(x)?.as_slice().unwrap(),
    );
    #[cfg(feature = "serde")]
    assert_eq!(
        serde_json::to_value(&a).unwrap(),
        serde_json::to_value(&b).unwrap()
    );

    println!("{name} · {} inputs · {} labels", x.ncols(), classes.len());
    online_profile::paired("singleton", "borrowed", |reuse| {
        let mut fit = initial.clone();
        let start = Instant::now();
        if reuse {
            for (row, label) in stream.iter() {
                borrowed(&mut fit, row, label, &mut out)?;
                black_box(out.as_slice());
            }
        } else {
            for (row, label) in stream.iter() {
                let p = singleton(&mut fit, row, label)?;
                black_box(p.as_slice().unwrap());
            }
        }
        black_box(&fit);
        Ok(start.elapsed().as_secs_f64() * 1e9 / steps as f64)
    })
}

fn traffic() -> (Matrix, Labels) {
    let readings: Vec<(f64, f64)> = include_str!("../cli/examples/traffic.csv")
        .lines()
        .skip(1)
        .map(|line| {
            let (time, flow) = line.split_once(',').unwrap();
            (time.parse().unwrap(), flow.parse().unwrap())
        })
        .collect();
    let mut x = Matrix::zeros((readings.len() - 2, 3));
    let mut y = Labels::zeros(x.nrows());
    for (i, w) in readings.windows(3).enumerate() {
        let (previous_time, previous) = w[0];
        let (time, flow) = w[1];
        let gap = time - previous_time;
        x.row_mut(i)
            .assign(&array![flow, (flow - previous) / gap, gap]);
        y[i] = usize::from(w[2].1 != flow);
    }
    (x, y)
}

fn seeded(classes: usize) -> (Matrix, Labels) {
    let mut rng = StdRng::seed_from_u64(73);
    let centers = Matrix::from_shape_fn((classes, 32), |_| rng.random_range(-0.25..0.25));
    let warmup = 32 * centers.nrows();
    let y = Labels::from_shape_fn(warmup + 8192, |i| i % centers.nrows());
    let x = Matrix::from_shape_fn((y.len(), centers.ncols()), |(i, j)| {
        centers[[y[i], j]] + rng.random_range(-1.0..1.0)
    });
    (x, y)
}

fn main() -> Result<()> {
    if std::env::args_os().len() > 1 {
        #[cfg(feature = "serde")]
        return compare::run();
        #[cfg(not(feature = "serde"))]
        return Err("build with --features serde to compare executables");
    }
    // Continue learning over 24 prepared windows per pass. No synthetic
    // last-to-first change is inferred when replaying the short recording.
    let (x, y) = traffic();
    trial("Traffic", &x, &y, 10, 2560)?;
    let (x, y) = seeded(7);
    trial("Seed 73", &x, &y, 32 * 7, 1)
}
