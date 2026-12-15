#![cfg(feature = "reference")]
//! In the pinned reference environment: `cargo test -p sklearn-bench --features
//! reference --test online_rank_reference -- --ignored --test-threads=1`.

use numpy::ToPyArray;
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::metrics::native::RollingErrorRank;

#[test]
#[ignore = "requires the pinned NumPy environment"]
fn every_full_window_matches_numpy_including_after_restart() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let np = py.import("numpy")?;
        assert_eq!(np.getattr("__version__")?.extract::<String>()?, "2.3.5");
        let windows = py
            .import("numpy.lib.stride_tricks")?
            .getattr("sliding_window_view")?;
        let mut rng = StdRng::seed_from_u64(89);
        let continuous: Vec<f64> = (0..4352).map(|_| rng.random()).collect();
        let discrete: Vec<_> = continuous.iter().map(|x| (x * 8.).floor()).collect();
        for errors in [&continuous, &discrete] {
            let raw = errors.to_pyarray(py);
            for (window, rank) in [(1, 1), (4, 1), (4, 4), (19, 18), (255, 230), (4095, 3686)] {
                // NumPy constructs each window directly from the raw stream.
                let views = windows.call1((&raw, window))?;
                let expected: Vec<f64> = np
                    .call_method1("sort", (views,))?
                    .call_method1("take", (rank - 1, 1))?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(expected.len(), errors.len() - window + 1);
                let mut state = RollingErrorRank::new(window, rank).unwrap();
                for (i, &error) in errors.iter().enumerate() {
                    state.partial_fit_one(error).unwrap();
                    if [window / 2, window + 7, 2 * window + 3].contains(&(i + 1)) {
                        state =
                            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
                    }
                    let reference = (i + 1).checked_sub(window).map(|j| expected[j]);
                    assert_eq!(state.value(), reference, "row {i}, W={window}, rank={rank}");
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned NumPy environment"]
fn large_ranks_match_raw_sorted_slices_across_wrap_and_restart() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let np = py.import("numpy")?;
        assert_eq!(np.getattr("__version__")?.extract::<String>()?, "2.3.5");
        let mut rng = StdRng::seed_from_u64(116);
        let draws: Vec<f64> = (0..2 * 65_536 + 17).map(|_| rng.random()).collect();
        let levels: Vec<_> = draws.iter().map(|x| (x * 8.).floor()).collect();
        for errors in [&draws, &levels] {
            for w in [8193_usize, 16_384, 65_536] {
                let ranks = [1, (9 * w).div_ceil(10), w];
                let mut states = ranks.map(|k| RollingErrorRank::new(w, k).unwrap());
                let mut start = 0;
                // Materialize only one sorted slice at a time, never the
                // quadratic array of every consecutive overlapping window.
                for n in [
                    w,
                    w + 1,
                    w + 17,
                    w + w / 2,
                    2 * w - 1,
                    2 * w,
                    2 * w + 1,
                    2 * w + 17,
                ] {
                    let sorted = np.call_method1("sort", (errors[n - w..n].to_pyarray(py),))?;
                    for state in &mut states {
                        for &x in &errors[start..n] {
                            state.partial_fit_one(x).unwrap();
                        }
                        if n == 2 * w + 1 {
                            *state = serde_json::from_slice(&serde_json::to_vec(state).unwrap())
                                .unwrap();
                        }
                        let k = state.rank();
                        let expected: f64 = sorted.get_item(k - 1)?.extract()?;
                        assert_eq!(state.value(), Some(expected), "row {n}, W={w}, rank={k}");
                        assert!(state.errors().eq(errors[n - w..n].iter().copied()));
                    }
                    start = n;
                }
            }
        }
        Ok(())
    })
}
