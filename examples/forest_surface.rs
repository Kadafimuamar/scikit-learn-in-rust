//! Export fitted tree splits and independent signed voting probes for the playbook.
use sklearn_rust::{
    Axis, Matrix, Result, array,
    ensemble::{GradientBoostingRegressor, MaxFeatures, RandomForestRegressor, hard_vote_indices},
    tree::{Node, Tree},
};

fn grid(side: usize) -> Matrix {
    Matrix::from_shape_fn((side * side, 2), |(i, j)| {
        let cell = if j == 0 { i % side } else { i / side };
        (cell as f64 + 0.5) / side as f64
    })
}

// A number is a regression leaf. A split's left child immediately follows it.
fn export(name: &str, trees: &[Tree]) {
    println!("export const {name} = [");
    for tree in trees {
        let nodes: Vec<_> = tree
            .nodes()
            .iter()
            .map(|node| match node {
                Node::Leaf(y) => y[0].to_string(),
                Node::Split {
                    feature,
                    threshold,
                    right,
                    ..
                } => format!("[{feature},{threshold},{right}]"),
            })
            .collect();
        println!("[{}],", nodes.join(","));
    }
    println!("];");
}

// One voter per bin, in sorted order. The middle weight is the slider;
// the other two weights are coordinates on the surface.
fn signed_votes() -> Result<()> {
    let probes = [
        [0.25, 0.],
        [0., 0.25],
        [0.5, 0.5],
        [1., 1.],
        [0.875, 0.125],
        [0.125, 0.875],
        [0., 0.],
    ];
    let votes = array![[0, 1, 2]];
    println!("export const voteChecks = {probes:?};");
    println!("export const voteFits = [");
    for step in -8..=8 {
        let middle = step as f64 / 4.;
        let mut winners = Vec::new();
        let mut scores = Vec::new();
        for [x, z] in probes {
            let weights = [4. * x - 2., middle, 4. * z - 2.];
            let best = hard_vote_indices(&votes, 3, &weights)?[0];
            winners.push(best);
            scores.push(weights[best]);
        }
        println!("[{middle}, {winners:?}, {scores:?}],");
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    signed_votes()?;
    let x = grid(8);
    let y = x.map_axis(Axis(1), |p| {
        let (u, v) = (p[0], p[1]);
        0.5 + 0.23 * (6. * u).sin() + 0.19 * (5. * v).sin() + 0.06 * (7. * (u - v)).cos()
    });
    let forest = RandomForestRegressor::new()
        .with_n_estimators(32)
        .with_max_depth(Some(5))
        .with_max_features(MaxFeatures::Count(1))
        .with_random_state(19)
        .fit(&x, &y)?;
    let rate = 0.18;
    let boost = GradientBoostingRegressor::new()
        .with_n_estimators(32)
        .with_max_depth(Some(2))
        .with_learning_rate(rate)
        .with_random_state(19)
        .fit(&x, &y)?;
    export("trees", forest.trees());
    export("corrections", boost.trees());
    println!("export const mean = {}, rate = {rate};", y.mean().unwrap());
    println!("export const mse = {:?};", boost.train_score.to_vec());
    Ok(())
}
