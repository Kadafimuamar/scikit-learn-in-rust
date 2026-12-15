//! `cargo run --offline --locked --features serde --example online_calibration_restart`
//! JSON stores one summary per bin. Longer histories can change the number
//! of digits in counts and sums but never add observations to the snapshot.
#[cfg(feature = "serde")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::metrics::native::BinaryCalibration;

    println!("bins     rows    JSON bytes");
    for bins in [1, 10, 100] {
        let mut state = BinaryCalibration::new(bins)?;
        for rows in [0, 1_000, 100_000] {
            for i in state.count()..rows {
                let percent = i % 101;
                let label = usize::from(i * 37 % 100 < percent);
                state.partial_fit_one(label, percent as f64 / 100.)?;
            }
            let bytes = serde_json::to_vec(&state)?;
            println!("{bins:4} {rows:8} {size:13}", size = bytes.len());
            state = serde_json::from_slice(&bytes)?;
            assert_eq!(serde_json::to_vec(&state)?, bytes);
        }
    }
    Ok(())
}

#[cfg(not(feature = "serde"))]
fn main() {
    eprintln!("Enable the serde feature to run this example.");
}
