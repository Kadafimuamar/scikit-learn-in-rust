//! Shared by the in-process examples and the end-to-end CSV and replay benchmarks.
//! Measurements are nanoseconds per row. Balance both order and control.
use std::fmt::Write;

fn median(mut values: [f64; 8]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[3] + values[4]) / 2.
}

pub fn collect<E>(
    baseline: &str,
    candidate: &str,
    raw: bool,
    mut measure: impl FnMut(bool) -> Result<f64, E>,
) -> Result<String, E> {
    let mut recorded = [[[0.; 2]; 2]; 8];
    for (round, trials) in recorded.iter_mut().enumerate() {
        let control_first = round % 4 < 2;
        let first = round % 2;
        for control in [control_first, !control_first] {
            let pair = &mut trials[usize::from(control)];
            for side in [first, 1 - first] {
                pair[side] = measure(control || side == 1)?;
            }
        }
    }
    // Print only after all trials, so recording a slow terminal or file
    // cannot insert extra pauses between the two sides of any pair.
    let mut log = String::new();
    if raw {
        log.push_str("round,first_pair,first_side,a_ns,b_ns,control_1_ns,control_2_ns\n");
        for (i, [[a, b], [c, d]]) in recorded.iter().enumerate() {
            let pair = if i % 4 < 2 { "control" } else { "comparison" };
            let side = if i % 2 == 0 { "left" } else { "right" };
            writeln!(log, "{},{pair},{side},{a},{b},{c},{d}", i + 1).unwrap();
        }
    }
    for (index, name) in [baseline, candidate].into_iter().enumerate() {
        let pairs = recorded.map(|round| round[index]);
        let a = median(pairs.map(|pair| pair[0]));
        let b = median(pairs.map(|pair| pair[1]));
        let mut ratios = pairs.map(|[x, y]| x / y);
        ratios.sort_unstable_by(f64::total_cmp);
        let lower = (ratios[1] + ratios[2]) / 2.;
        let upper = (ratios[5] + ratios[6]) / 2.;
        let faster = ratios.iter().filter(|&&r| r > 1.).count();
        writeln!(log,
            "{name} / {candidate}: {a:.2} / {b:.2} ns/row · paired throughput {:.3}× [{lower:.3}, {upper:.3}] · faster {faster}/8",
            median(ratios)
        ).unwrap();
    }
    Ok(log)
}
