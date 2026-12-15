//! Small, opt-in measurements of an already prepared stream.
use sklearn_rust::Result;

mod trials;

pub fn paired(
    baseline: &str,
    candidate: &str,
    mut measure: impl FnMut(bool) -> Result<f64>,
) -> Result<()> {
    let raw = std::env::var("SKLEARN_PROFILE_PAIRS").as_deref() == Ok("1");
    let log = trials::collect(baseline, candidate, raw, |side| {
        let ns = measure(side)?;
        if !ns.is_finite() || ns <= 0. {
            return Err("increase the workload to resolve the timing");
        }
        Ok(ns)
    })?;
    print!("{log}");
    Ok(())
}
