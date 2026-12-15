//! Prepare one immutable train/test pair for both engines, before either clock.
use crate::cache::{
    ADULT, BIKE, COVERTYPE, CRITEO, Dataset, FASHION, HIGGS, MNIST, MOVIELENS, POKER, RCV1, SUSY,
    TAXI, YEAR,
};
use anyhow::{Error, Result, ensure};
use flate2::read::{GzDecoder, MultiGzDecoder};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use sklearn_bench::{Case, Job};
use sklearn_rust::{
    Axis, Matrix, Vector,
    dummy::{DummyClassifier, DummyRegressor, Statistic},
    preprocessing::StandardScaler,
};
use std::{
    fs::File,
    io::{Read, Write},
};
use tempfile::TempDir;

mod adult;
mod bike;
mod criteo;
mod idx;
pub mod movielens;
mod numeric;
pub mod poker;
pub mod profile_histogram;
pub mod profile_mlp;
pub mod profile_neighbors;
pub mod profile_pca;
pub mod profile_stacking;
pub mod rcv1;
mod taxi;

pub fn source(case: Case) -> Option<&'static Dataset> {
    match case {
        Case::Covertype => Some(&COVERTYPE),
        Case::Adult | Case::AdultHist => Some(&ADULT),
        Case::Bike | Case::BikeHist => Some(&BIKE),
        Case::Poker => Some(&POKER),
        Case::Year => Some(&YEAR),
        Case::Higgs => Some(&HIGGS),
        Case::Susy => Some(&SUSY),
        Case::Rcv1 => Some(&RCV1),
        Case::Criteo | Case::CriteoSmall => Some(&CRITEO),
        Case::Taxi | Case::TaxiFeb => Some(&TAXI),
        Case::Movielens => Some(&MOVIELENS),
        Case::Mnist | Case::MnistKnn | Case::MnistMlp => Some(&MNIST),
        Case::FashionMnist | Case::FashionMnistKnn | Case::FashionMnistMlp => Some(&FASHION),
        _ => None,
    }
}

pub struct Prepared {
    pub dir: TempDir,
    pub targets: Targets,
}

pub enum Targets {
    Dense {
        truth: Vector,
        dummy: Vec<f64>,
    },
    Poker {
        majority: usize,
    },
    Topics(rcv1::Topics),
    Ratings {
        truth: Vector,
        entities: [movielens::EntityScore; 2],
    },
}

fn write_train(dir: &TempDir, x: &Matrix, y: &Vector) -> Result<()> {
    let mut train = File::create(dir.path().join("train"))?;
    train.write_all(bytemuck::cast_slice(x.as_slice().unwrap()))?;
    train.write_all(bytemuck::cast_slice(y.as_slice().unwrap()))?;
    Ok(())
}

struct Split {
    x: Matrix,
    y: Vector,
    test: Matrix,
    truth: Vector,
}

impl Split {
    fn stage(self, job: &Job) -> Result<Prepared> {
        let Self { x, y, test, truth } = self;
        ensure!(
            x.dim() == (job.train, job.features)
                && y.len() == job.train
                && test.dim() == (job.test, x.ncols())
                && truth.len() == job.test,
            "wrong split dimensions"
        );
        let dummy = match job.case {
            Case::Bike | Case::BikeHist => DummyRegressor::fit(&x, &y, Statistic::Mean)
                .and_then(|model| model.predict(&test))
                .map_err(Error::msg)?
                .to_vec(),
            _ => {
                let labels = y.mapv(|v| v as usize);
                let baseline = DummyClassifier::fit(&x, &labels).map_err(Error::msg)?;
                if matches!(job.case, Case::Adult | Case::AdultHist) {
                    baseline
                        .predict_proba(&test)
                        .map_err(Error::msg)?
                        .into_iter()
                        .collect()
                } else {
                    baseline
                        .predict(&test)
                        .map_err(Error::msg)?
                        .mapv(|v| v as f64)
                        .to_vec()
                }
            }
        };
        // Same host, same native-endian f64 layout. The temp directory stays
        // alive through both workers, then disappears even on a worker error.
        let dir = tempfile::tempdir_in("target")?;
        write_train(&dir, &x, &y)?;
        File::create(dir.path().join("test"))?
            .write_all(bytemuck::cast_slice(test.as_slice().unwrap()))?;
        Ok(Prepared {
            dir,
            targets: Targets::Dense { truth, dummy },
        })
    }
}

pub fn prepare(job: &mut Job) -> Result<Option<Prepared>> {
    let split = match job.case {
        Case::Movielens => {
            let mut archive = zip::ZipArchive::new(MOVIELENS.open(0)?)?;
            let input = archive.by_name("ml-25m/ratings.csv")?;
            return Ok(Some(movielens::prepare(
                job,
                input,
                tempfile::tempdir_in("target")?,
            )?));
        }
        Case::Taxi | Case::TaxiFeb => return Ok(Some(taxi::prepare(job)?)),
        Case::Rcv1 => return Ok(Some(rcv1::prepare(job)?)),
        Case::Criteo | Case::CriteoSmall => {
            return Ok(Some(criteo::prepare(
                job,
                CRITEO.open(0)?,
                job.case.spec().3,
                tempfile::tempdir_in("target")?,
            )?));
        }
        case if case.images() => idx::load(job, source(case).expect("image dataset"))?,
        Case::Higgs | Case::Susy => {
            let dataset = source(job.case).expect("online datasets have a cache entry");
            return Ok(Some(numeric::prepare(
                job,
                MultiGzDecoder::new(dataset.open(0)?),
                job.case.spec().3,
                tempfile::tempdir_in("target")?,
            )?));
        }
        Case::Year => {
            let mut archive = zip::ZipArchive::new(YEAR.open(0)?)?;
            let input = archive.by_name("YearPredictionMSD.txt")?;
            return Ok(Some(numeric::prepare(
                job,
                input,
                job.case.spec().3,
                tempfile::tempdir_in("target")?,
            )?));
        }
        Case::Poker => return Ok(Some(poker::prepare(job, POKER.open(0)?, POKER.open(1)?)?)),
        Case::Adult | Case::AdultHist => adult::load(ADULT.open(0)?, ADULT.open(1)?)?,
        Case::Bike | Case::BikeHist => {
            let mut archive = zip::ZipArchive::new(BIKE.open(0)?)?;
            bike::load(archive.by_name("hour.csv")?)?
        }
        Case::Covertype => {
            let (_, _, _, pool, _, _) = job.case.spec();
            let mut split = covertype(
                GzDecoder::new(COVERTYPE.open(0)?),
                pool,
                job.train,
                job.test,
                job.seed,
            )?;
            // Standardize only quantitative columns. Soil and wilderness
            // indicators stay binary, including categories absent in training.
            let mut train = split.x.slice_axis(Axis(1), (..10).into()).to_owned();
            let scaler = StandardScaler::fit(&train).map_err(Error::msg)?;
            scaler.transform_inplace(&mut train).map_err(Error::msg)?;
            split
                .x
                .slice_axis_mut(Axis(1), (..10).into())
                .assign(&train);
            let mut test = split.test.slice_axis_mut(Axis(1), (..10).into());
            test -= scaler.mean();
            test /= &scaler.scale();
            split
        }
        _ => return Ok(None),
    };
    Ok(Some(split.stage(job)?))
}

fn covertype(input: impl Read, pool: usize, train: usize, test: usize, seed: u32) -> Result<Split> {
    ensure!(train <= pool, "training prefix exceeds the training pool");
    // Shuffle destination ranks, not rows. A smaller run skips the tail of
    // the training pool, never moving it into the fixed holdout.
    let mut ranks: Vec<_> = (0..pool + test).collect();
    ranks.shuffle(&mut StdRng::seed_from_u64(seed.into()));
    let mut data = Split {
        x: Matrix::zeros((train, 54)),
        y: Vector::zeros(train),
        test: Matrix::zeros((test, 54)),
        truth: Vector::zeros(test),
    };
    let mut csv = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(input);
    let mut record = csv::StringRecord::new();
    let mut values = [0_i32; 55];
    for rank in ranks {
        ensure!(
            csv.read_record(&mut record)? && record.len() == 55,
            "expected 55 Covertype columns"
        );
        for (value, field) in values.iter_mut().zip(&record) {
            *value = field.parse()?;
        }
        ensure!((1..=7).contains(&values[54]), "invalid Covertype class");
        for block in [&values[10..14], &values[14..54]] {
            ensure!(
                block.iter().all(|&v| v == 0 || v == 1) && block.iter().sum::<i32>() == 1,
                "invalid Covertype indicator block"
            );
        }
        let (mut row, label) = if rank < train {
            (data.x.row_mut(rank), &mut data.y[rank])
        } else if rank >= pool {
            (data.test.row_mut(rank - pool), &mut data.truth[rank - pool])
        } else {
            continue;
        };
        for (cell, value) in row.iter_mut().zip(values) {
            *cell = f64::from(value);
        }
        *label = f64::from(values[54]);
    }
    ensure!(
        !csv.read_record(&mut record)?,
        "unexpected extra Covertype rows"
    );
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> String {
        (0..20)
            .map(|i| {
                let mut row = [0; 55];
                row[0] = i;
                row[10] = 1;
                row[14] = 1;
                row[54] = 1 + i % 7;
                row.map(|x| x.to_string()).join(",") + "\n"
            })
            .collect()
    }

    #[test]
    fn prefixes_keep_holdout_disjoint_fixed_and_labels_aligned() -> Result<()> {
        let csv = fixture();
        let a = covertype(csv.as_bytes(), 16, 7, 4, 42)?;
        let b = covertype(csv.as_bytes(), 16, 16, 4, 42)?;
        assert_eq!(a.test, b.test);
        assert_eq!(a.x, b.x.slice_axis(Axis(0), (..7).into()));
        for (&id, &class) in b.x.column(0).iter().zip(&b.y) {
            assert!(!b.test.column(0).iter().any(|&t| t == id));
            assert_eq!(class, 1. + id % 7.);
        }
        assert_ne!(b.test, covertype(csv.as_bytes(), 16, 16, 4, 7)?.test);
        Ok(())
    }

    #[test]
    fn malformed_or_partial_tables_are_rejected_even_outside_the_prefix() {
        let csv = fixture();
        for bad in [
            csv.replace(",1\n", ",8\n"),
            csv.replace(",1,0,0,0,", ",0,0,0,0,"),
            csv.lines().take(19).collect::<Vec<_>>().join("\n"),
            format!("{csv}{csv}"),
        ] {
            assert!(covertype(bad.as_bytes(), 16, 2, 4, 42).is_err());
        }
    }
}
