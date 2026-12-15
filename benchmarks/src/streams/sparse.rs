//! Measure the cost of partial_fit only. Input assembly, warm-up, state
//! checks and prediction are outside the timed region.
use super::{bench::paired::quartiles, now_ms, read_bounded, soak::Histogram, write_new};
use anyhow::{Error, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::online::{
    RATE, SEED, regressor,
    sparse::{BATCH, Block, ROWS, STORED, WIDTHS, events},
};
use sklearn_rust::linear_model::SgdRegressorFit;
use std::{path::Path, time::Instant};

const PAIRS: usize = 8;

#[derive(Serialize, Deserialize)]
struct Trial {
    elapsed_ns: u64,
    call_p99_ns: u64,
}

#[derive(Serialize, Deserialize)]
struct Pair {
    single_first: bool,
    single: Trial,
    batch: Trial,
}

#[derive(Serialize, Deserialize)]
struct Case {
    width: usize,
    state_sha256: String,
    pairs: Vec<Pair>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    system: String,
    start_ms: i64,
    seed: u64,
    rate: f64,
    warmup: usize,
    rows: usize,
    batch: usize,
    stored_per_row: usize,
    cases: Vec<Case>,
}

fn fingerprint(model: &SgdRegressorFit) -> Result<String> {
    ensure!(model.samples_seen() == ROWS + BATCH, "wrong sample clock");
    let mut hash = Sha256::new();
    hash.update((model.samples_seen() as u64).to_le_bytes());
    hash.update(model.intercept.to_le_bytes());
    for &coef in &model.coef {
        hash.update(coef.to_le_bytes());
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn states(warmup: &Block, blocks: &[Block]) -> Result<(SgdRegressorFit, SgdRegressorFit)> {
    let initial = regressor(RATE)
        .partial_fit(&warmup.0, &warmup.1, None)
        .map_err(Error::msg)?;
    let mut expected = initial.clone();
    for (x, y) in blocks {
        expected.partial_fit(x, y, None).map_err(Error::msg)?;
    }
    Ok((initial, expected))
}

fn measure(width: usize) -> Result<Case> {
    let single = events(width, 1)?;
    let batch = events(width, BATCH)?;
    let (initial, expected) = states(&batch[0], &batch[1..])?;
    let state_sha256 = fingerprint(&expected)?;
    let time = |blocks: &[Block]| -> Result<Trial> {
        let mut model = initial.clone();
        let mut hist = Histogram::default();
        let start = Instant::now();
        for (x, y) in blocks {
            let call = Instant::now();
            model.partial_fit(x, y, None).map_err(Error::msg)?;
            hist.record(call.elapsed());
        }
        let elapsed_ns = start.elapsed().as_nanos().try_into()?;
        ensure!(
            model.coef == expected.coef
                && model.intercept == expected.intercept
                && fingerprint(&model)? == state_sha256,
            "different state at width {width}"
        );
        Ok(Trial {
            elapsed_ns,
            call_p99_ns: hist.summary().unwrap().p99,
        })
    };
    let mut pairs = Vec::new();
    for i in 0..=PAIRS {
        let single_first = i % 2 == 1;
        let (single, batch) = if single_first {
            (time(&single[BATCH..])?, time(&batch[1..])?)
        } else {
            let batched = time(&batch[1..])?;
            (time(&single[BATCH..])?, batched)
        };
        if i > 0 {
            pairs.push(Pair {
                single_first,
                single,
                batch,
            });
        }
    }
    Ok(Case {
        width,
        state_sha256,
        pairs,
    })
}

impl Case {
    fn median(&self, f: impl Fn(&Pair) -> f64) -> f64 {
        quartiles(self.pairs.iter().map(f).collect())[1]
    }

    fn print(&self, old: Option<&Self>) {
        let per_row = |p: &Pair| p.single.elapsed_ns as f64 / ROWS as f64;
        let single = self.median(per_row);
        let batch = self.median(|p| p.batch.elapsed_ns as f64 / ROWS as f64);
        let speed = self
            .pairs
            .iter()
            .map(|p| p.single.elapsed_ns as f64 / p.batch.elapsed_ns as f64)
            .collect();
        let [lo, mid, hi] = quartiles(speed);
        println!(
            "{:>6}   {single:>9.1} {batch:>9.1}   {:>9.0} {:>9.0}   {mid:.2}× [{lo:.2}, {hi:.2}]",
            self.width,
            self.median(|p| p.single.call_p99_ns as f64),
            self.median(|p| p.batch.call_p99_ns as f64)
        );
        if let Some(a) = old {
            println!(
                "         vs saved throughput: single {:.3}× · batch {:.3}×",
                a.median(per_row) / single,
                a.median(|p| p.batch.elapsed_ns as f64 / ROWS as f64) / batch
            );
        }
    }
}

fn load(file: &Path) -> Result<Study> {
    let study: Study = serde_json::from_slice(&read_bounded(file, 64 * 1024)?)?;
    ensure!(
        study.seed == SEED
            && study.rate == RATE
            && study.rows == ROWS
            && study.batch == BATCH
            && study.warmup == BATCH
            && study.stored_per_row == STORED
            && !study.system.is_empty()
            && study.start_ms > 0
            && study.cases.iter().map(|c| c.width).eq(WIDTHS),
        "different sparse study"
    );
    for c in &study.cases {
        ensure!(c.pairs.len() == PAIRS, "missing sparse trials");
        for (i, pair) in c.pairs.iter().enumerate() {
            ensure!(
                pair.single_first == i.is_multiple_of(2),
                "wrong trial order"
            );
            for t in [&pair.single, &pair.batch] {
                ensure!(
                    t.elapsed_ns > 0 && t.call_p99_ns <= t.elapsed_ns,
                    "invalid sparse timing"
                );
            }
        }
        let batch = events(c.width, BATCH)?;
        let (_, model) = states(&batch[0], &batch[1..])?;
        ensure!(
            fingerprint(&model)? == c.state_sha256,
            "different sparse coefficients or clock"
        );
    }
    Ok(study)
}

pub(super) fn archive(root: &Path) -> Result<()> {
    let first = load(&root.join("sparse-before.json"))?;
    // The reader checks the batched state. Replay the immediate path once
    // per width as well, without measuring anything.
    for case in &first.cases {
        let batch = events(case.width, BATCH)?;
        let (_, model) = states(&batch[0], &events(case.width, 1)?[BATCH..])?;
        ensure!(
            fingerprint(&model)? == case.state_sha256,
            "different state on sparse singletons at width {}",
            case.width
        );
    }
    let mut last = first.start_ms;
    for name in [
        "sparse-after",
        "sparse-repeat-after",
        "sparse-repeat-before",
        "dense-sparse-before",
        "dense-sparse-after",
        "dense-sparse-repeat-after",
        "dense-sparse-repeat-before",
    ] {
        let study = load(&root.join(format!("{name}.json")))?;
        ensure!(
            study.system == first.system && study.start_ms > last,
            "different sparse environment or wrong recording order"
        );
        last = study.start_ms;
    }
    Ok(())
}

pub(super) fn run(
    output: Option<&Path>,
    read: Option<&Path>,
    compare: Option<&Path>,
) -> Result<()> {
    let old = compare.map(load).transpose()?;
    let study = if let Some(path) = read {
        load(path)?
    } else {
        ensure!(
            output.is_none_or(|p| !p.exists()),
            "choose a new output file"
        );
        Study {
            system: crate::report::system()?,
            start_ms: now_ms()?,
            seed: SEED,
            rate: RATE,
            warmup: BATCH,
            rows: ROWS,
            batch: BATCH,
            stored_per_row: STORED,
            cases: WIDTHS.into_iter().map(measure).collect::<Result<_>>()?,
        }
    };
    ensure!(
        old.as_ref().is_none_or(|a| a.system == study.system),
        "different sparse benchmark environment"
    );
    println!("{ROWS} events · {STORED} stored per row · {PAIRS} pairs · identical final states");
    println!("          ns/row (1 vs 64)      call p99 ns         batch/single throughput");
    for (i, c) in study.cases.iter().enumerate() {
        c.print(old.as_ref().map(|a| &a.cases[i]));
    }
    if let Some(path) = output {
        write_new(path, &study)?;
    }
    Ok(())
}

#[test]
fn sparse_packings_preserve_each_labeled_event() -> Result<()> {
    for width in WIDTHS {
        let rows = events(width, 1)?;
        let mut singles = rows.iter();
        for (block, labels) in events(width, BATCH)? {
            for (i, &label) in labels.iter().enumerate() {
                let (row, target) = singles.next().unwrap();
                assert_eq!(label, target[0]);
                assert_eq!(row.nnz(), STORED);
                assert!(row.row(0).eq(block.row(i)));
            }
        }
        assert!(singles.next().is_none());
    }
    Ok(())
}
