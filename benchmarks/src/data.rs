use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use flate2::read::GzDecoder;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sklearn_rust::{Axis, Matrix, Vector, array};
use std::{fs::File, io::Read, path::PathBuf};

/// Nonnegative sensor readings for the one-class sigmoid experiment.
/// Separate seeds keep the queries fixed as the training set grows.
pub fn sigmoid_samples(rows: usize, width: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((rows, width), |_| rng.random::<f64>())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Case {
    Ridge,
    Logistic,
    Digits,
    Kmeans,
    Scale,
    Kde,
    Forest,
    Covertype,
    Adult,
    AdultHist,
    Bike,
    BikeHist,
    Poker,
    Year,
    Higgs,
    Susy,
    Mnist,
    FashionMnist,
    MnistKnn,
    FashionMnistKnn,
    MnistMlp,
    FashionMnistMlp,
    Rcv1,
    Taxi,
    TaxiFeb,
    Movielens,
    Criteo,
    CriteoSmall,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub case: Case,
    pub train: usize,
    pub test: usize,
    pub features: usize,
    pub seed: u32,
    pub threads: usize,
    pub repeats: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub average: Option<bool>,
}

/// A private directory is shared by the two workers, never published in reports.
#[derive(Serialize, Deserialize)]
pub struct Request {
    pub job: Job,
    pub prepared: Option<PathBuf>,
}

impl Request {
    pub fn split(&self, training: bool) -> Result<(Matrix, Vector)> {
        ensure!(!self.job.case.criteo(), "Criteo requires CSR batches");
        let Some(dir) = &self.prepared else {
            return self.job.split(training);
        };
        let rows = if training {
            self.job.train
        } else {
            self.job.test
        };
        let mut f = File::open(dir.join(if training { "train" } else { "test" }))?;
        let mut x = Matrix::zeros((rows, self.job.features));
        // Held-out labels stay with the coordinator.
        let mut y = Vector::zeros(if training { rows } else { 0 });
        f.read_exact(bytemuck::cast_slice_mut(x.as_slice_mut().unwrap()))?;
        f.read_exact(bytemuck::cast_slice_mut(y.as_slice_mut().unwrap()))?;
        ensure!(
            f.read(&mut [0])? == 0,
            "unexpected trailing data in prepared split"
        );
        Ok((x, y))
    }
}

impl Case {
    pub fn criteo(self) -> bool {
        matches!(self, Self::Criteo | Self::CriteoSmall)
    }

    pub fn taxi(self) -> bool {
        matches!(self, Self::Taxi | Self::TaxiFeb)
    }

    pub fn images(self) -> bool {
        matches!(
            self,
            Self::Mnist
                | Self::FashionMnist
                | Self::MnistKnn
                | Self::FashionMnistKnn
                | Self::MnistMlp
                | Self::FashionMnistMlp
        )
    }

    pub fn image_knn(self) -> bool {
        matches!(self, Self::MnistKnn | Self::FashionMnistKnn)
    }

    pub fn prefix(self) -> bool {
        self.online() || self.images() || matches!(self, Self::Covertype | Self::Year)
    }

    /// A generated sensor stream can grow beyond the default suite size.
    pub fn train_limit(self) -> Option<usize> {
        match self {
            Self::Scale => Some(2_000_000),
            _ if self.prefix() => Some(self.spec().3),
            _ => None,
        }
    }

    pub fn online(self) -> bool {
        self.criteo() || matches!(self, Self::Higgs | Self::Susy)
    }

    pub fn spec(
        self,
    ) -> (
        &'static str,
        &'static str,
        &'static str,
        usize,
        usize,
        usize,
    ) {
        match self {
            Self::Ridge => (
                "Energy demand",
                "Ridge",
                "α = 1, intercept",
                100_000,
                20_000,
                16,
            ),
            Self::Logistic => (
                "Customer churn",
                "LogisticRegression",
                "L-BFGS, C = 1, tol = 1e-7, predict_proba",
                50_000,
                10_000,
                12,
            ),
            Self::Digits => (
                "Handwritten digits",
                "KNeighborsClassifier",
                "UCI digits, k = 5, uniform Euclidean vote",
                1437,
                360,
                64,
            ),
            Self::Kmeans => (
                "Delivery zones",
                "KMeans",
                "4 fixed initial centers, one Lloyd run, tol = 1e-4",
                40_000,
                10_000,
                2,
            ),
            Self::Scale => (
                "Sensor calibration",
                "StandardScaler",
                "Center and scale, transform held-out rows",
                200_000,
                50_000,
                16,
            ),
            Self::Kde => (
                "Sensor density",
                "KernelDensity",
                "Exact Gaussian, h = 0.45, score_samples",
                10_000,
                512,
                4,
            ),
            Self::Forest => (
                "House prices",
                "RandomForestRegressor",
                "16 bootstrap trees, depth ≤ 10, all features",
                10_000,
                2_000,
                8,
            ),
            Self::Covertype => (
                "UCI Covertype",
                "SGDClassifier",
                "One-vs-rest log loss, L2 α = 1e-4, constant η = 0.01, one averaged epoch",
                464_809,
                116_203,
                54,
            ),
            Self::Adult => (
                "UCI Adult Income",
                "LogisticRegression",
                "L-BFGS, C = 1, tol = 1e-7, max_iter = 1000, predict_proba",
                32_561,
                16_281,
                108,
            ),
            Self::AdultHist | Self::BikeHist => {
                let (base, model) = if self == Self::AdultHist {
                    (Self::Adult, "HistGradientBoostingClassifier")
                } else {
                    (Self::Bike, "HistGradientBoostingRegressor")
                };
                let (name, _, _, train, test, width) = base.spec();
                (
                    name,
                    model,
                    "40 stages, η = 0.1, 64 bins, ≤15 leaves, min 20 rows, L2 = 1, no early stopping",
                    train,
                    test,
                    width,
                )
            }
            Self::Bike => (
                "UCI Bike Sharing",
                "Ridge",
                "α = 1, intercept, calendar-only 2011 → 2012",
                8_645,
                8_734,
                68,
            ),
            Self::Poker => (
                "UCI Poker Hand",
                "DecisionTreeClassifier",
                "Gini, depth ≤ 12, 8,192-row prediction batches",
                25_010,
                1_000_000,
                10,
            ),
            Self::Year => (
                "UCI YearPredictionMSD",
                "Ridge",
                "α = 1, intercept, artist-disjoint split",
                463_715,
                51_630,
                90,
            ),
            Self::Higgs => (
                "UCI HIGGS",
                "SGDClassifier",
                "Log loss, L2 α = 1e-4, constant η = 0.01, one epoch, original order",
                10_500_000,
                500_000,
                28,
            ),
            Self::Susy => (
                "UCI SUSY",
                "SGDClassifier",
                "Log loss, L2 α = 1e-4, constant η = 0.01, one epoch, original order",
                4_500_000,
                500_000,
                18,
            ),
            Self::Mnist
            | Self::FashionMnist
            | Self::MnistKnn
            | Self::FashionMnistKnn
            | Self::MnistMlp
            | Self::FashionMnistMlp => {
                let name = match self {
                    Self::Mnist | Self::MnistKnn | Self::MnistMlp => "MNIST",
                    _ => "Fashion-MNIST",
                };
                let (model, settings) = if self.image_knn() {
                    (
                        "KNeighborsClassifier",
                        "Exact Euclidean, k = 5, uniform vote, 256 queries per batch",
                    )
                } else if matches!(self, Self::MnistMlp | Self::FashionMnistMlp) {
                    (
                        "MLPClassifier",
                        "32 ReLU units, L2 α = 1e-4, SGD η = 0.05, no momentum, 128-row batches, 3 ordered epochs",
                    )
                } else {
                    (
                        "SGDClassifier",
                        "One-vs-rest log loss, L2 α = 1e-4, constant η = 0.01, one averaged epoch",
                    )
                };
                (name, model, settings, 60_000, 10_000, 784)
            }
            Self::Rcv1 => (
                "Reuters RCV1-v2",
                "SGDClassifier",
                "Four binary logistic models, L2 α = 1e-4, constant η = 0.1, five averaged epochs, file order",
                23_149,
                781_265,
                47_236,
            ),
            Self::Criteo | Self::CriteoSmall => (
                "Criteo Display Advertising Challenge",
                "SGDClassifier",
                "CSR log loss, L2 α = 1e-4, constant η = 0.01, one chronological pass",
                45_340_617,
                500_000,
                crate::criteo::NUMERIC
                    + if self == Self::Criteo {
                        1 << 20
                    } else {
                        1 << 16
                    },
            ),
            // Raw files. The loader updates both row counts after filtering.
            Self::Taxi | Self::TaxiFeb => (
                "NYC yellow taxi duration",
                "Ridge",
                if self == Self::Taxi {
                    "α = 1, Jan–Feb → March 2024, minutes"
                } else {
                    "α = 1, February → March 2024, minutes"
                },
                if self == Self::Taxi {
                    5_972_150
                } else {
                    3_007_526
                },
                3_582_628,
                13,
            ),
            // The timestamp split and training-only ID dictionaries determine the shape.
            Self::Movielens => (
                "MovieLens 25M",
                "SGDRegressor",
                "User + movie biases about the pre-2019 mean, L2 α = 5e-7, η = 0.05, three averaged epochs, one shared shuffle",
                25_000_095,
                0,
                0,
            ),
        }
    }

    pub fn centers() -> Matrix {
        array![[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]]
    }
}

impl Job {
    /// Test rows have their own random stream, so increasing training size
    /// doesn't silently change the test set. The real data uses one permutation.
    pub fn split(&self, training: bool) -> Result<(Matrix, Vector)> {
        let rows = if training { self.train } else { self.test };
        if self.case == Case::Digits {
            let path = crate::digits_path();
            let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            let mut csv = csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(GzDecoder::new(file));
            let mut values = Vec::new();
            for row in csv.records() {
                let row = row?;
                ensure!(row.len() == 65, "unexpected digits columns");
                for cell in &row {
                    values.push(cell.parse::<f64>()?);
                }
            }
            let digits = Matrix::from_shape_vec((1797, 65), values)?;
            let mut ids: Vec<usize> = (0..1797).collect();
            ids.shuffle(&mut StdRng::seed_from_u64(self.seed.into()));
            let ids = if training {
                &ids[..self.train]
            } else {
                &ids[self.train..]
            };
            let x = digits
                .slice_axis(Axis(1), (..64).into())
                .select(Axis(0), ids);
            return Ok((x, digits.column(64).select(Axis(0), ids)));
        }
        let mut rng = StdRng::seed_from_u64(u64::from(self.seed) | (u64::from(!training) << 32));
        let mut x = Matrix::from_shape_fn((rows, self.features), |_| normal(&mut rng));
        let mut y = Vector::zeros(rows);
        for (mut r, target) in x.rows_mut().into_iter().zip(&mut y) {
            match self.case {
                Case::Ridge => {
                    *target = 42. + 6. * r[0] - 2. * r[1] + 3. * r[2] + 1.5 * normal(&mut rng)
                }
                Case::Logistic => {
                    let logit = -1.6 + 1.3 * r[0] - 0.9 * r[1] + 0.6 * r[2];
                    *target = f64::from(rng.random::<f64>() < 1. / (1. + (-logit).exp()));
                }
                Case::Kmeans => {
                    let zone = rng.random_range(0..4);
                    r[0] += if zone < 2 { -1.8 } else { 1.8 };
                    r[1] += if zone % 2 == 0 { -1.6 } else { 1.6 };
                    *target = zone as f64;
                }
                Case::Scale => {
                    for (j, v) in r.iter_mut().enumerate() {
                        *v = 20. * j as f64 + (1. + j as f64) * *v;
                    }
                }
                Case::Kde => {
                    // Known log density of independent standard normal features.
                    *target =
                        -0.5 * (r.dot(&r) + self.features as f64 * std::f64::consts::TAU.ln());
                }
                Case::Forest => {
                    *target = 320.
                        + 44. * r[0]
                        + 35. * r[1].sin()
                        + 27. * r[2] * r[3]
                        + 60. * f64::from(r[4] > 0.5)
                        + 9. * normal(&mut rng)
                }
                _ => anyhow::bail!("expected prepared public dataset"),
            }
        }
        // Discard synthetic ground truth before profiling unsupervised fits.
        if training && matches!(self.case, Case::Kmeans | Case::Scale | Case::Kde) {
            y = Vector::zeros(0);
        }
        Ok((x, y))
    }
}

fn normal(rng: &mut StdRng) -> f64 {
    (-2. * (1. - rng.random::<f64>()).ln()).sqrt()
        * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

#[test]
fn sensor_training_prefixes_have_an_independent_fixed_holdout() -> Result<()> {
    let mut job = Job {
        case: Case::Scale,
        train: 1_000,
        test: 97,
        features: Case::Scale.spec().5,
        seed: 42,
        threads: 1,
        repeats: 1,
        average: None,
        batch_rows: None,
    };
    let (prefix, _) = job.split(true)?;
    let holdout = job.split(false)?;
    job.train = 5_000;
    let (larger, _) = job.split(true)?;
    assert_eq!(
        prefix,
        larger.slice_axis(Axis(0), (..prefix.nrows()).into())
    );
    assert_eq!(holdout, job.split(false)?);
    assert_ne!(holdout.0.row(0), larger.row(0));
    Ok(())
}
