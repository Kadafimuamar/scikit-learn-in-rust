//! Five batch estimators on the same 36 readings as `cargo ml forecast`.
//! Source and transformations: cli/examples/README.md.
use sklearn_bench::online::traffic::{initial_centers, split};
use sklearn_rust::{
    Axis, Labels, Matrix, Result,
    cluster::KMeans,
    ensemble::RandomForestRegressor,
    metrics::native::{accuracy_score, mean_absolute_error},
    neighbors::{KNeighborsClassifier, KernelDensity, Weights},
    tree::DecisionTreeClassifier,
};

fn main() -> Result<()> {
    println!("Fintraffic · Espoo · frozen models · direction: down / unchanged / up");
    for n in [12, 24] {
        let (train, test) = split(n);
        let x = &train.features;
        let q = &test.features;
        println!(
            "\n{n} earlier answers · {} later questions · first issue row {}: {} → {} vehicles/h",
            q.nrows(),
            n + 1,
            test.level[[0, 0]],
            test.next[0]
        );
        let partition =
            KMeans::new(3).fit_with_options(x, None, &initial_centers(&train), Some(1), 0.)?;
        println!(
            "KMeans: first cluster {} · training inertia {:.6} · later mean squared distance {:.6}",
            partition.predict(q)?[0],
            partition.inertia,
            -partition.score(q)? / q.nrows() as f64
        );
        for h in [1., 2.] {
            let density = KernelDensity::fit(x, h)?.score_samples(q)?;
            println!(
                "Gaussian KDE h={h}: first log density {:.6} · later mean {:.6}",
                density[0],
                density.mean().unwrap()
            );
        }
        // The shorter training prefix leaves more questions. Set the same
        // exam for both fits by also scoring just the last eleven issues.
        let common: Vec<usize> = (24 - n..q.nrows()).collect();
        let directions = |name: &str, p: &Matrix, labels: &Labels| -> Result<()> {
            println!(
                "{name}: first probabilities {:.6} / {:.6} / {:.6} · later accuracy {:.2}% · rows 25–35 {:.2}%",
                p[[0, 0]],
                p[[0, 1]],
                p[[0, 2]],
                100. * accuracy_score(&test.direction, labels)?,
                100. * accuracy_score(
                    &test.direction.select(Axis(0), &common),
                    &labels.select(Axis(0), &common)
                )?
            );
            Ok(())
        };
        for weights in [Weights::Uniform, Weights::Distance] {
            let model = KNeighborsClassifier::new()
                .with_n_neighbors(3)
                .with_weights(weights)
                .fit(x, &train.direction)?;
            directions(
                &format!("3-NN {weights:?}"),
                &model.predict_proba(q)?,
                &model.predict(q)?,
            )?;
        }
        let tree = DecisionTreeClassifier::new()
            .with_max_depth(Some(2))
            .fit(&train.level, &train.direction)?;
        directions(
            "Tree",
            &tree.predict_proba(&test.level)?,
            &tree.predict(&test.level)?,
        )?;
        // With one feature and bootstrap off, all trees see the same rows
        // and candidate splits. This is a deterministic reference exercise.
        let forest = RandomForestRegressor::new()
            .with_bootstrap(false)
            .with_n_estimators(5)
            .with_max_depth(Some(2))
            .fit(&train.level, &train.next)?;
        let prediction = forest.predict(&test.level)?;
        let last = test.level.column(0).to_owned();
        println!(
            "Forest: first {:.3} · later MAE {:.6} vs last reading {:.6} · forest on rows 25–35 {:.6} vehicles/h",
            prediction[0],
            mean_absolute_error(&test.next, &prediction)?,
            mean_absolute_error(&test.next, &last)?,
            mean_absolute_error(
                &test.next.select(Axis(0), &common),
                &prediction.select(Axis(0), &common)
            )?
        );
    }
    Ok(())
}
