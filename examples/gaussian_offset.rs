//! What happens when a sensor changes after being constant during training?
//! A common class likelihood cancels from Bayes' rule. A very large common
//! penalty can, however, erase every other difference between log scores.
use sklearn_rust::{Matrix, Result, array, naive_bayes::GaussianNB};

fn main() -> Result<()> {
    let labels = array![0, 1, 1, 1];
    let constant = Matrix::zeros((4, 1));
    let model = GaussianNB::fit(&constant, &labels)?;
    let labels = array![0, 0, 1, 1, 1, 1];
    let signal = array![[-1.], [1.], [0.], [1.], [1.], [2.]];
    let base = GaussianNB::fit(&signal, &labels)?;
    let mut inputs = Matrix::zeros((6, 2));
    inputs.column_mut(0).assign(&signal.column(0));
    let with_constant = GaussianNB::fit(&inputs, &labels)?;
    let mut out = [0.; 2];
    let expected = base.predict_proba(&array![[0.25]])?[[0, 1]];
    println!("P(class 1) · expected prior 0.75 · one varying sensor {expected:.9}");
    for value in [0., 0.1, 1.] {
        model.predict_proba_one_into(&[value], &mut out)?;
        let batch = model.predict_proba(&array![[value]])?;
        println!(
            "Constant sensor at {value}: one row {:.9}, batch {:.9}",
            out[1],
            batch[[0, 1]]
        );
    }
    for value in [0., 1e4, 1e8, 1e12] {
        with_constant.predict_proba_one_into(&[0.25, value], &mut out)?;
        let batch = with_constant.predict_proba(&array![[0.25, value]])?;
        println!(
            "Additional sensor at {value}: one row {:.9}, batch {:.9}",
            out[1],
            batch[[0, 1]]
        );
    }
    Ok(())
}
