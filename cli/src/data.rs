//! Read at most one batch at a time, arranging features by training header.
use anyhow::{Context, Result, ensure};
use csv::{Reader, ReaderBuilder, StringRecord, Trim};
use sklearn_rust::{Matrix, Vector};
use std::{collections::HashMap, fs::File, path::Path};

pub struct Batch {
    pub x: Matrix,
    pub targets: Vec<String>,
}

impl Batch {
    pub fn numeric(&self) -> Result<Vector> {
        self.targets
            .iter()
            .map(|s| number(s).context("expected a finite numeric target"))
            .collect()
    }
}

pub fn number(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

pub fn reader(path: &Path, trim: Trim) -> Result<Reader<File>> {
    ReaderBuilder::new()
        .trim(trim)
        .from_path(path)
        .with_context(|| format!("opening {}", path.display()))
}

pub fn columns(header: &StringRecord) -> Result<HashMap<&str, usize>> {
    let mut names = HashMap::new();
    for (i, name) in header.iter().enumerate() {
        ensure!(
            !name.is_empty() && names.insert(name, i).is_none(),
            "CSV headers must be nonempty and unique"
        );
    }
    Ok(names)
}

pub struct Data {
    reader: Reader<File>,
    pub features: Vec<String>,
    positions: Vec<usize>,
    target: Option<usize>,
    pub batch_size: usize,
    seen: usize,
}

impl Data {
    pub fn open(
        path: &Path,
        target: Option<&str>,
        expected: Option<&[String]>,
        labeled: bool,
        batch_size: usize,
    ) -> Result<Self> {
        let mut reader = reader(path, Trim::All)?;
        let header = reader.headers()?;
        let mut names = columns(header)?;
        let label = target.and_then(|s| names.remove(s));
        if let Some(name) = target {
            ensure!(
                !labeled || label.is_some(),
                "missing target column {name:?}"
            );
        }
        let features = match expected {
            Some(features) => features.to_vec(),
            None => header
                .iter()
                .filter(|&h| Some(h) != target)
                .map(str::to_owned)
                .collect(),
        };
        ensure!(!features.is_empty(), "expected at least one feature");
        let positions = features
            .iter()
            .map(|h| {
                names
                    .get(h.as_str())
                    .copied()
                    .with_context(|| format!("missing feature {h:?}"))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(names.len() == features.len(), "unexpected feature columns");
        Ok(Self {
            reader,
            features,
            positions,
            target: label.filter(|_| labeled),
            batch_size,
            seen: 0,
        })
    }

    pub fn next_batch(&mut self) -> Result<Option<Batch>> {
        let mut values = Vec::new();
        let mut targets = Vec::new();
        let mut row = StringRecord::new();
        let mut n = 0;
        while n < self.batch_size && self.reader.read_record(&mut row)? {
            self.seen += 1;
            for (name, &j) in self.features.iter().zip(&self.positions) {
                values.push(number(&row[j]).with_context(|| {
                    format!(
                        "expected a finite number at record {}, column {name:?}",
                        self.seen
                    )
                })?);
            }
            if let Some(j) = self.target {
                ensure!(!row[j].is_empty(), "empty target at record {}", self.seen);
                targets.push(row[j].to_owned());
            }
            n += 1;
        }
        ensure!(self.seen > 0, "CSV has no data rows");
        if n == 0 {
            return Ok(None);
        }
        let x = Matrix::from_shape_vec((n, self.positions.len()), values)?;
        Ok(Some(Batch { x, targets }))
    }
}
