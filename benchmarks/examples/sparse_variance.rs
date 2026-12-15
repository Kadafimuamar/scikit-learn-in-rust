//! Paired CSR variance selection. Check every fitted statistic against
//! known symmetric columns and every projected entry against the query.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{csr::CsrMatrix, feature_selection::VarianceThreshold};
use std::collections::BTreeMap;

mod paired;

const TRAIN: u64 = 1703;
const TEST: u64 = 1704;
const HOLDOUT: usize = 100_000;
const BANKS: usize = 8;
const SPREAD: [f64; 8] = [0., 0.25, 0.5, 1., 2., 4., 16., 65_536.];

#[derive(Parser)]
#[command(about = "Fit, select and restore sparse sensor rows without densifying.")]
struct Args {
    /// Even training size from 1,000 to 2,000,000 rows.
    #[arg(long, default_value_t = 100_000)]
    train_rows: usize,
    /// Store NaNs for some pairs without changing sparsity or the holdout seed.
    #[arg(long)]
    missing: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    width: usize,
    threshold: f64,
    repeats: usize,
    #[serde(default)]
    missing: bool,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    inverse: Phase,
    train_stored: usize,
    #[serde(default)]
    train_missing: usize,
    #[serde(default)]
    selected_missing: usize,
    kept: usize,
    selected_stored: usize,
    results_sha256: String,
}

#[derive(Clone, Default)]
struct Counts {
    observed: usize,
    missing: usize,
}

type Constructor<const NAN: bool> =
    fn((usize, usize), Vec<usize>, Vec<usize>, Vec<f64>) -> sklearn_rust::Result<CsrMatrix<NAN>>;

// Draw one column from each bank. Opposite readings in consecutive rows
// guarantee zero training means. Every 31st pair has two empty rows.
fn sensors<const NAN: bool>(
    rows: usize,
    width: usize,
    seed: u64,
    make: Constructor<NAN>,
) -> Result<(CsrMatrix<NAN>, Vec<Counts>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut columns = Vec::with_capacity(rows * BANKS);
    let mut values = Vec::with_capacity(rows * BANKS);
    let mut counts = vec![Counts::default(); width];
    let bank = width / BANKS;
    offsets.push(0);
    for i in 0..rows / 2 {
        let ids = std::array::from_fn::<_, BANKS, _>(|b| b * bank + rng.random_range(0..bank));
        for sign in [1., -1.] {
            if i % 31 != 0 {
                for j in ids {
                    columns.push(j);
                    // Keep every third training column complete to exercise
                    // both defined and undefined ranges at the zero cutoff.
                    let missing = NAN
                        && if seed == TRAIN {
                            j % 3 != 0 && (i + j) % 13 == 0
                        } else {
                            (i + 3 * j) % 11 == 0
                        };
                    if missing {
                        counts[j].missing += 1;
                        values.push(f64::NAN);
                        continue;
                    }
                    counts[j].observed += 1;
                    let value = if seed == TRAIN {
                        SPREAD[j % SPREAD.len()]
                    } else {
                        // Discarded columns can now vary; some kept entries are zero.
                        ((i + j) % 53) as f64
                    };
                    values.push(sign * value);
                }
            }
            offsets.push(values.len());
        }
    }
    let x = make((rows, width), offsets, columns, values).map_err(Error::msg)?;
    Ok((x, counts))
}

fn worker(job: Job) -> Result<Trial> {
    if job.missing {
        run(job, CsrMatrix::with_missing)
    } else {
        run(job, CsrMatrix::new)
    }
}

fn run<const NAN: bool>(job: Job, make: Constructor<NAN>) -> Result<Trial> {
    let (train, counts) = sensors(job.rows, job.width, TRAIN, make)?;
    let train_stored = train.nnz();
    let (fit, mask) = measure(job.rows, job.repeats, || {
        VarianceThreshold(job.threshold)
            .fit_sparse(&train)
            .map_err(Error::msg)
    })?;
    drop(train);
    let mut digest = Sha256::new();
    let mut expected = Vec::new();
    let mut train_missing = 0;
    for (j, count) in counts.iter().enumerate() {
        let spread = SPREAD[j % SPREAD.len()];
        train_missing += count.missing;
        let v = count.observed as f64 * spread.powi(2) / (job.rows - count.missing) as f64;
        let statistic = if job.threshold == 0. && count.missing == 0 {
            v.min(2. * spread)
        } else {
            v
        };
        ensure!(mask.variances()[j] == statistic, "statistic at {j}");
        digest.update(statistic.to_le_bytes());
        if statistic > job.threshold {
            expected.push(j);
        }
    }
    ensure!(mask.indices() == expected, "incorrect support");
    let (query, _) = sensors(HOLDOUT, job.width, TEST, make)?;
    let (transform, selected) = measure(HOLDOUT, job.repeats, || {
        mask.transform_sparse(&query).map_err(Error::msg)
    })?;
    let (inverse, restored) = measure(HOLDOUT, job.repeats, || {
        mask.inverse_transform_sparse(&selected).map_err(Error::msg)
    })?;
    ensure!(selected.shape() == (HOLDOUT, expected.len()));
    ensure!(restored.shape() == query.shape());
    let mut selected_missing = 0;
    for i in 0..HOLDOUT {
        let mut z = selected.row(i);
        let mut x = restored.row(i);
        for (j, v) in query.row(i) {
            if let Ok(k) = expected.binary_search(&j) {
                selected_missing += usize::from(v.is_nan());
                let bits = v.to_bits();
                ensure!(z.next().map(|(c, a)| (c, a.to_bits())) == Some((k, bits)));
                ensure!(x.next().map(|(c, a)| (c, a.to_bits())) == Some((j, bits)));
                for word in [i as u64, j as u64, k as u64, bits] {
                    digest.update(word.to_le_bytes());
                }
            }
        }
        ensure!(z.next().is_none() && x.next().is_none());
    }
    Ok(Trial {
        fit,
        transform,
        inverse,
        train_stored,
        train_missing,
        selected_missing,
        kept: expected.len(),
        selected_stored: selected.nnz(),
        results_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=2_000_000).contains(&args.train_rows) && args.train_rows.is_multiple_of(2),
        "expected an even training size in 1000–2000000"
    );
    let mut jobs = Vec::new();
    for width in [4096, 65_536] {
        for threshold in [0., 9. * BANKS as f64 / width as f64] {
            jobs.push(Job {
                rows: args.train_rows,
                width,
                threshold,
                repeats: args.pairs.repeats.get(),
                missing: args.missing,
            });
        }
    }
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"train_seed": TRAIN, "test_seed": TEST, "holdout": HOLDOUT, "spreads": SPREAD}),
        |build, round, job, result: &Trial| {
            ensure!(job.missing == (result.train_missing > 0) && job.missing == (result.selected_missing > 0),
                "incompatible worker: expected missing={}", job.missing);
            let first = digests.entry((job.width, job.threshold == 0.))
                .or_insert_with(|| result.results_sha256.clone());
            ensure!(*first == result.results_sha256, "statistics or projections changed");
            println!(
                "{build} round {round} retained {}/{}: fit {:.3} ms select {:.3} ms restore {:.3} ms",
                result.kept, job.width, result.fit.median_ms, result.transform.median_ms, result.inverse.median_ms
            );
            Ok(())
        },
    )
}
