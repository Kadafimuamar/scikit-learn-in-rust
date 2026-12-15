//! Two fixed training cuts of the small Fintraffic CSV. Each input is
//! available at the current reading; its answer is the next reading.
use sklearn_rust::{Axis, Labels, Matrix, Vector, cluster::CentroidInit};
use std::cmp::Ordering;

pub struct Questions {
    pub features: Matrix,
    pub level: Matrix,
    pub next: Vector,
    pub direction: Labels,
}

/// When the nth label arrives we can fit on issues 1..=n. That same
/// reading supplies the input for question n+1, whose answer is still hidden.
pub fn split(n: usize) -> (Questions, Questions) {
    let input = include_bytes!("../../../cli/examples/traffic.csv");
    let readings: Vec<(u64, f64)> = csv::Reader::from_reader(input.as_slice())
        .deserialize()
        .collect::<Result<_, _>>()
        .expect("two-column traffic fixture");
    assert_eq!(readings.len(), 36);
    assert!(
        readings
            .windows(2)
            .all(|r| (1..=180).contains(&(r[1].0 - r[0].0)))
    );
    assert!((1..readings.len() - 1).contains(&n));
    let questions = |start: usize, end: usize| {
        let level = Matrix::from_shape_fn((end - start, 1), |(i, _)| readings[start + i].1);
        let features = Matrix::from_shape_fn((level.nrows(), 3), |(i, j)| {
            let row = start + i;
            let (time, current) = readings[row];
            let previous = readings[row.saturating_sub(1)].1;
            match j {
                0 => current / 12.,
                1 => (current - previous) / 12.,
                _ => (time - readings[0].0) as f64 / 1024.,
            }
        });
        let next = Vector::from_shape_fn(level.nrows(), |i| readings[start + i + 1].1);
        let direction =
            Labels::from_shape_fn(level.nrows(), |i| match next[i].total_cmp(&level[[i, 0]]) {
                Ordering::Less => 0,
                Ordering::Equal => 1,
                Ordering::Greater => 2,
            });
        Questions {
            features,
            level,
            next,
            direction,
        }
    };
    (questions(0, n), questions(n, readings.len() - 1))
}

/// Start Lloyd's algorithm at readings 9, 1 and 2 in both implementations.
pub fn initial_centers(training: &Questions) -> CentroidInit {
    CentroidInit::Centers(training.features.select(Axis(0), &[8, 0, 1]))
}
