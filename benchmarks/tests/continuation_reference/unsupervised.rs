use super::{close, csr};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix,
    cluster::Birch,
    csr::{CsrMatrix, Features},
    decomposition::{IncrementalPCA, LatentDirichletAllocation, MiniBatchNMF, NmfInit},
};

pub(super) fn birch(py: Python<'_>) -> PyResult<()> {
    let mut rng = StdRng::seed_from_u64(174);
    let mut points = |rows| Matrix::from_shape_fn((rows, 3), |_| rng.random_range(-1.0..1.));
    let q = points(1025);
    let model = py.import("sklearn.cluster")?.getattr("Birch")?.call0()?;
    model.setattr("n_clusters", py.None())?;
    let mut fit = None;
    // The first four points fill a single leaf. Force a root split with
    // new settings, then exercise splits under several existing parents.
    for (rows, threshold, branching_factor) in [(4, 0.01, 4), (124, 0.2, 6), (3968, 0.29, 9)] {
        let cfg = Birch {
            threshold,
            branching_factor,
            n_clusters: None,
            compute_labels: true,
        };
        let x = points(rows);
        model.setattr("threshold", threshold)?;
        model.setattr("branching_factor", branching_factor)?;
        model.call_method1("partial_fit", (x.to_pyarray(py),))?;
        let actual = match &mut fit {
            None => fit.insert(cfg.partial_fit(&x).unwrap()),
            Some(fit) => {
                fit.partial_fit_with_config(&x, cfg).unwrap();
                fit
            }
        };
        // Farthest-pair orientation may permute leaf IDs. Align on the
        // distinct first coordinates, then verify all three coordinates.
        let left = actual.subcluster_centers();
        let centers = model
            .getattr("subcluster_centers_")?
            .extract::<PyReadonlyArray2<f64>>()?;
        let right = centers.as_array();
        assert_eq!(left.dim(), right.dim());
        let mut ids: Vec<_> = (0..left.nrows()).collect();
        let mut expected = ids.clone();
        ids.sort_by(|&i, &j| left[[i, 0]].total_cmp(&left[[j, 0]]));
        expected.sort_by(|&i, &j| right[[i, 0]].total_cmp(&right[[j, 0]]));
        let mut mapping = vec![0; ids.len()];
        for (i, j) in ids.into_iter().zip(expected) {
            mapping[i] = j;
            for (a, b) in left.row(i).iter().zip(right.row(j)) {
                assert!((a - b).abs() < 1e-11);
            }
        }
        let predictions: Vec<usize> = model
            .call_method1("predict", (q.to_pyarray(py),))?
            .extract()?;
        assert_eq!(
            actual.predict(&q).unwrap().mapv(|i| mapping[i]).to_vec(),
            predictions
        );
    }
    Ok(())
}

pub(super) fn whitening(py: Python<'_>) -> PyResult<()> {
    let mut rng = StdRng::seed_from_u64(175);
    let mut rows = |n, shift| {
        Matrix::from_shape_fn((n, 17), |(_, j)| {
            (j + 1) as f64 * rng.random_range(-1.0..1.) + shift
        })
    };
    let (a, q) = (rows(1024, 0.), rows(1025, 0.5));
    let model = py
        .import("sklearn.decomposition")?
        .getattr("IncrementalPCA")?
        .call1((5,))?;
    model.call_method1("partial_fit", (a.to_pyarray(py),))?;
    let mut fit = IncrementalPCA::new(5).fit_matrix(&a).unwrap();
    for (whiten, shift) in [(true, 2.), (false, -1.)] {
        model.setattr("whiten", whiten)?;
        let readout = |fit: &sklearn_rust::decomposition::StreamingPCA| -> PyResult<()> {
            let scores = fit.transform_with_whitening(&q, whiten).unwrap();
            let expected = model.call_method1("transform", (q.to_pyarray(py),))?;
            close(&scores, &expected, 1e-9)?;
            close(
                &fit.inverse_with_whitening(&scores, whiten).unwrap(),
                &model.call_method1("inverse_transform", (expected,))?,
                1e-9,
            )
        };
        readout(&fit)?;
        let batch = rows(1536, shift);
        fit.partial_fit(&batch).unwrap();
        model.call_method1("partial_fit", (batch.to_pyarray(py),))?;
        close(fit.components(), &model.getattr("components_")?, 1e-10)?;
        close(
            fit.explained_variance(),
            &model.getattr("explained_variance_")?,
            1e-9,
        )?;
        readout(&fit)?;
    }
    Ok(())
}

// Four topics with overlapping vocabularies and occasional blank documents.
fn corpus(seed: u64, n: usize) -> CsrMatrix {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = Matrix::from_shape_fn((n, 64), |(i, j)| {
        let p = if i % 4 == j % 4 { 0.55 } else { 0.04 };
        if i % 37 != 0 && rng.random_bool(p) {
            rng.random_range(1..5) as f64
        } else {
            0.
        }
    });
    Features::from(&x).to_csr().unwrap()
}

pub(super) fn nmf(py: Python<'_>) -> PyResult<()> {
    let model = py
        .import("sklearn.decomposition")?
        .getattr("MiniBatchNMF")?
        .call1((4,))?;
    let mut cfg = MiniBatchNMF::new(4);
    cfg.options.init = NmfInit::Random;
    cfg.options.seed = 174;
    cfg.options.max_iter = 11;
    cfg.batch_size = 256;
    cfg.forget_factor = 0.37;
    cfg.fresh_restarts_max_iter = 6;
    model.setattr("init", "random")?;
    model.setattr("random_state", cfg.options.seed)?;
    model.setattr("max_iter", cfg.options.max_iter)?;
    model.setattr("batch_size", cfg.batch_size)?;
    model.setattr("forget_factor", cfg.forget_factor)?;
    model.setattr("fresh_restarts_max_iter", cfg.fresh_restarts_max_iter)?;
    let (a, q) = (corpus(174, 1024), corpus(177, 1025));
    let mut fit = cfg.partial_fit(&a).unwrap();
    model.call_method1("partial_fit", (csr(py, &a)?,))?;
    cfg.options.beta_loss = 1.;
    cfg.forget_factor = 0.9;
    cfg.transform_max_iter = Some(3);
    model.setattr("beta_loss", cfg.options.beta_loss)?;
    model.setattr("forget_factor", cfg.forget_factor)?;
    model.setattr("transform_max_iter", cfg.transform_max_iter)?;
    for (seed, alpha) in [(175, 0.), (176, 0.04)] {
        let x = corpus(seed, 1536);
        cfg.options.alpha_w = alpha;
        cfg.options.alpha_h = Some(0.3 * alpha);
        cfg.options.l1_ratio = 0.6;
        cfg.fresh_restarts_max_iter = 3;
        model.setattr("alpha_W", alpha)?;
        model.setattr("alpha_H", cfg.options.alpha_h)?;
        model.setattr("l1_ratio", cfg.options.l1_ratio)?;
        model.setattr("fresh_restarts_max_iter", cfg.fresh_restarts_max_iter)?;
        model.call_method1("partial_fit", (csr(py, &x)?,))?;
        fit.partial_fit_with_config(&x, cfg).unwrap();
        assert_eq!(
            fit.n_steps(),
            model.getattr("n_steps_")?.extract::<usize>()?
        );
        close(fit.components(), &model.getattr("components_")?, 1e-9)?;
        close(
            &fit.transform(&q).unwrap(),
            &model.call_method1("transform", (csr(py, &q)?,))?,
            1e-9,
        )?;
    }
    Ok(())
}

pub(super) fn topics(py: Python<'_>) -> PyResult<()> {
    let model = py
        .import("sklearn.decomposition")?
        .getattr("LatentDirichletAllocation")?
        .call1((4,))?;
    let mut cfg = LatentDirichletAllocation {
        total_samples: 4096.,
        max_doc_update_iter: 10,
        seed: 174,
        ..LatentDirichletAllocation::new(4)
    };
    model.setattr("total_samples", cfg.total_samples)?;
    model.setattr("max_doc_update_iter", cfg.max_doc_update_iter)?;
    model.setattr("random_state", cfg.seed)?;
    let (a, q) = (corpus(174, 1024), corpus(177, 1025));
    let mut fit = cfg.partial_fit(&a).unwrap();
    model.call_method1("partial_fit", (csr(py, &a)?,))?;
    cfg.seed = 37;
    cfg.doc_topic_prior = Some(0.5);
    cfg.topic_word_prior = Some(0.6);
    model.setattr("random_state", cfg.seed)?;
    model.setattr("doc_topic_prior", cfg.doc_topic_prior)?;
    model.setattr("topic_word_prior", cfg.topic_word_prior)?;
    for (seed, size, decay) in [(175, 128, 0.7), (176, 97, 0.4)] {
        let x = corpus(seed, 1536);
        cfg.batch_size = size;
        cfg.learning_decay = decay;
        cfg.total_samples = 8192.;
        cfg.max_doc_update_iter = 4;
        model.setattr("batch_size", size)?;
        model.setattr("learning_decay", decay)?;
        model.setattr("total_samples", cfg.total_samples)?;
        model.setattr("max_doc_update_iter", cfg.max_doc_update_iter)?;
        model.call_method1("partial_fit", (csr(py, &x)?,))?;
        fit.partial_fit_with_config(&x, cfg).unwrap();
        assert_eq!(
            fit.doc_topic_prior(),
            model.getattr("doc_topic_prior_")?.extract::<f64>()?
        );
        assert_eq!(
            fit.topic_word_prior(),
            model.getattr("topic_word_prior_")?.extract::<f64>()?
        );
        assert_eq!(
            fit.n_batch_iter(),
            model.getattr("n_batch_iter_")?.extract::<usize>()?
        );
        close(fit.components(), &model.getattr("components_")?, 1e-8)?;
        close(
            &fit.transform(&q).unwrap(),
            &model.call_method1("transform", (csr(py, &q)?,))?,
            1e-9,
        )?;
    }
    Ok(())
}
