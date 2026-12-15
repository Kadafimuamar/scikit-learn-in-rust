//! `cargo run --locked --features serde --example online_classifier_restart`
//! Compare uninterrupted learning with reloading JSON before every prediction
//! and update. Sizes are for this tiny stream and this encoding.
#[cfg(feature = "serde")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::{
        array,
        linear_model::{SGDClassifier, SgdLoss, SgdOptions, SgdRate},
    };

    let x = array![
        [1., 0.],
        [0.7, 0.2],
        [0., 1.],
        [-1., -1.],
        [0., 0.8],
        [-0.5, -1.]
    ];
    let y = [73, 73, 5, 19, 5, 19];
    for average in [None, Some(3)] {
        let cfg = SGDClassifier {
            loss: SgdLoss::LogLoss,
            options: SgdOptions {
                learning_rate: SgdRate::InvScaling {
                    eta0: 0.1,
                    power: 0.5,
                },
                average,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut live = cfg.partial_fit_one(x.row(0), y[0], &[73, 5, 19])?;
        let mut resumed = live.clone();
        let mut sizes = Vec::new();
        let mut max_error = 0_f64;
        for (row, &label) in x.rows().into_iter().zip(&y).skip(1) {
            let snapshot = serde_json::to_vec(&resumed)?;
            sizes.push(snapshot.len());
            resumed = serde_json::from_slice(&snapshot)?;
            let delta = live.predict_proba_one(row)? - resumed.predict_proba_one(row)?;
            max_error = delta.iter().fold(max_error, |m, v| m.max(v.abs()));
            live.partial_fit_one(row, label)?;
            resumed.partial_fit_one(row, label)?;
        }
        assert_eq!(resumed.weights(), live.weights());
        assert_eq!(resumed.intercepts(), live.intercepts());
        assert_eq!(resumed.samples_seen(), y.len());
        println!("average={average:?}, JSON bytes={sizes:?}, max probability error={max_error:e}");
    }
    Ok(())
}

#[cfg(not(feature = "serde"))]
fn main() {
    eprintln!("Enable the serde feature to run this example.");
}
