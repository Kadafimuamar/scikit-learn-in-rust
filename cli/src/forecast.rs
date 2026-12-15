//! A delayed label belongs to the row that asked the question. Keep that
//! row and its predictions until the answer arrives, even across CSV reads.
use crate::data;
use anyhow::{Context, Error, Result, ensure};
use clap::Args;
use csv::{StringRecord, Trim, Writer};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sklearn_rust::{
    linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate, SgdRegressorFit},
    metrics::native::{RegressionMetric, RegressionStats},
};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

mod bands;
mod changes;
mod checkpoint;

const MAX_PENDING: usize = 10_000;

#[derive(Args)]
pub struct Settings {
    #[command(flatten)]
    series: Ordered,
    /// Number of subsequent readings until the answer, not clock time.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=MAX_PENDING as i64))]
    steps: u32,
    /// Instead of steps, take the first measurement MIN to MAX time units after issue (inclusive).
    #[arg(long, requires = "issued", conflicts_with = "steps", num_args = 2, action = clap::ArgAction::Set,
          value_names = ["MIN", "MAX"], value_parser = clap::value_parser!(u64).range(1..))]
    lead: Vec<u64>,
    /// Compare fixed and rolling forecast widths from 19 past errors (steps only).
    #[arg(long, conflicts_with = "lead")]
    bands: bool,
}

#[derive(Args)]
pub struct ChangeSettings {
    #[command(flatten)]
    series: Ordered,
    /// Compare with the last 32 eligible answers; include log losses and recent average precision.
    #[arg(long)]
    recent: bool,
    /// Compare Gaussian naive Bayes with full history and online SGD on the same questions.
    #[arg(long)]
    gaussian: bool,
    /// Learn the --recent and --gaussian blend after warm-up from issue row N.
    /// N is one-based and must be at or before --score-from-row.
    #[arg(long, value_name = "N", requires_all = ["recent", "gaussian"],
          value_parser = clap::value_parser!(u64).range(1..))]
    blend_from_row: Option<u64>,
}

#[derive(Args)]
struct Ordered {
    /// Headered CSV in observation order. Only the named columns are used.
    input: PathBuf,
    #[command(flatten)]
    policy: Policy,
    /// Start with the saved state and process only new rows. Repeat the original settings.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Save the model, outstanding forecasts and scores to a new checkpoint.
    #[arg(long, conflicts_with = "trace")]
    save: Option<PathBuf>,
    /// Write answers received in this segment, including warm-up, to a new CSV.
    #[arg(long)]
    trace: Option<PathBuf>,
}

#[derive(Args, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    /// Numeric series to observe.
    #[arg(long)]
    target: String,
    /// Positive scale for the current level, chosen before the run.
    #[arg(long)]
    level_scale: f64,
    /// Positive scale for the most recent change.
    #[arg(long)]
    change_scale: f64,
    // Keep the version-one checkpoint field order. Only the level
    // forecaster exposes horizons other than the next measurement.
    #[arg(skip = 1_u32)]
    steps: u32,
    #[arg(skip)]
    lead: Vec<u64>,
    /// Score only forecasts issued at or after this data row (one-based). Train from the start.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
    score_from_row: u64,
    /// Require this many earlier updates for scoring. Forecast freezes a reference model here.
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u32).range(1..))]
    warmup: u32,
    /// Constant SGD learning rate in (0, 0.5].
    #[arg(long, default_value_t = 0.05)]
    eta: f64,
    /// Optional strictly increasing integer time column.
    #[arg(long)]
    time: Option<String>,
    /// Forecast issue clock, in the same units as --time. Require positive lead.
    #[arg(long, requires = "time")]
    issued: Option<String>,
    /// Clear pending forecasts on larger gaps, in the time column's units.
    #[arg(long, requires = "time", value_parser = clap::value_parser!(u64).range(1..))]
    max_gap: Option<u64>,
    /// For regular samples, reset on any time increment other than this one.
    #[arg(long, requires = "time", conflicts_with = "max_gap", value_parser = clap::value_parser!(u64).range(1..))]
    interval: Option<u64>,
    #[arg(skip)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    bands: bool,
    #[arg(skip)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    recent: bool,
    #[arg(skip)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    gaussian: bool,
    #[arg(skip)]
    #[serde(skip_serializing_if = "Option::is_none")]
    blend_from_row: Option<u64>,
}

impl Policy {
    fn learner(&self) -> SGDRegressor {
        SGDRegressor {
            options: SgdOptions {
                learning_rate: SgdRate::Constant(self.eta),
                penalty: SgdPenalty::None,
                shuffle: false,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn gap(&self, elapsed: u64) -> bool {
        self.max_gap.is_some_and(|gap| elapsed > gap)
            || self.interval.is_some_and(|tick| elapsed != tick)
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    row: usize,
    measured: Option<i64>,
    issued: Option<i64>,
    level: f64,
}

type Trace = Option<Writer<NamedTempFile>>;

// Both experiments advance on identical checked clocks. Each owns what it
// must remember between rows, including predictions from before a restart.
trait Experiment: Serialize + DeserializeOwned + Sized {
    fn columns(&self) -> impl Iterator<Item = &'static str>;
    fn empty(cfg: &Policy) -> Result<Self>;
    fn check(&self, cfg: &Policy) -> Result<()>;
    fn latest(&self) -> Option<Observation>;
    fn observe(
        &mut self,
        cfg: &Policy,
        obs: Observation,
        gap: bool,
        change: f64,
        trace: &mut Trace,
    ) -> Result<()>;
    fn report(&self, cfg: &Policy) -> Result<Value>;
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Issue {
    row: usize,
    measured: Option<i64>,
    issued: Option<i64>,
    features: [f64; 2],
    online: f64,
    frozen: Option<f64>,
    persistence: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    bands: Option<bands::AtIssue>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecasts {
    model: Option<SgdRegressorFit>,
    frozen: Option<SgdRegressorFit>,
    pending: VecDeque<Issue>,
    errors: [RegressionStats; 3],
    discarded: usize,
    nonpositive_lead: usize,
    expired: usize,
    training_only: usize,
    distinct_answers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    bands: Option<bands::Bands>,
}

impl Forecasts {
    fn learn(&mut self, cfg: &Policy, issue: Issue, observed: f64) -> Result<()> {
        let include = issue.row as u64 >= cfg.score_from_row;
        if let Some(bands) = &mut self.bands {
            bands.answer(&issue, observed, include)?;
        }
        if let Some(frozen) = issue.frozen
            && include
        {
            let saved = [issue.online, frozen, issue.persistence];
            for (stats, forecast) in self.errors.iter_mut().zip(saved) {
                stats
                    .partial_fit_one(observed, forecast)
                    .map_err(Error::msg)?;
            }
        } else if issue.frozen.is_some() {
            self.training_only += 1;
        }
        let change = observed - issue.persistence;
        if let Some(model) = &mut self.model {
            model
                .partial_fit_one(&issue.features, change)
                .map_err(Error::msg)?;
        } else {
            self.model = Some(
                cfg.learner()
                    .partial_fit_one(&issue.features, change)
                    .map_err(Error::msg)?,
            );
        }
        if self.updates() == cfg.warmup as usize {
            self.frozen = self.model.clone();
        }
        Ok(())
    }

    fn updates(&self) -> usize {
        self.model.as_ref().map_or(0, SgdRegressorFit::samples_seen)
    }

    fn resolve(
        &mut self,
        cfg: &Policy,
        row: usize,
        measured: Option<i64>,
        observed: f64,
        trace: &mut Trace,
    ) -> Result<()> {
        let before = self.errors[0].count();
        while let Some(p) = self.pending.front() {
            // Subtract in a wider type: both clocks may span all of i64.
            let lead = measured
                .zip(p.issued)
                .map(|(end, start)| i128::from(end) - i128::from(start));
            if let [min, max] = cfg.lead[..] {
                let elapsed = lead.context("--lead requires measurement and issue clocks")?;
                // Later issues are at least as recent as this one.
                if elapsed < i128::from(min) {
                    break;
                }
                if elapsed > i128::from(max) {
                    self.pending.pop_front();
                    self.expired += 1;
                    continue;
                }
            } else {
                if row - p.row < cfg.steps as usize {
                    break;
                }
                if lead.is_some_and(|dt| dt <= 0) {
                    self.pending.pop_front();
                    self.nonpositive_lead += 1;
                    continue;
                }
            }
            let p = self.pending.pop_front().unwrap();
            if let Some(writer) = trace {
                let fields = (p.row, row, observed, p.online, p.frozen, p.persistence);
                if let Some(bands) = &self.bands {
                    let at = p.bands.context("missing pending band")?;
                    let include = p.row as u64 >= cfg.score_from_row && p.frozen.is_some();
                    writer.serialize((fields, bands.trace(at, include)))?;
                } else {
                    writer.serialize(fields)?;
                }
            }
            self.learn(cfg, p, observed)
                .with_context(|| format!("learning at record {row}"))?;
        }
        // One measurement can answer several forecasts. Count it only once.
        self.distinct_answers += usize::from(self.errors[0].count() > before);
        Ok(())
    }

    fn issue(
        &mut self,
        cfg: &Policy,
        row: usize,
        level: f64,
        change: f64,
        measured: Option<i64>,
        issued: Option<i64>,
    ) -> Result<()> {
        ensure!(
            self.pending.len() < MAX_PENDING,
            "more than {MAX_PENDING} pending forecasts at record {row}; check clock units or shorten --lead"
        );
        let features = [
            (level / cfg.level_scale).clamp(-1., 1.),
            (change / cfg.change_scale).clamp(-1., 1.),
        ];
        let predict = |model: &SgdRegressorFit| -> Result<f64> {
            let forecast = level + model.predict_one(&features).map_err(Error::msg)?;
            ensure!(
                forecast.is_finite(),
                "prediction overflow; rescale the series"
            );
            Ok(forecast)
        };
        self.pending.push_back(Issue {
            row,
            measured,
            issued,
            features,
            online: self.model.as_ref().map_or(Ok(level), predict)?,
            frozen: self.frozen.as_ref().map(predict).transpose()?,
            persistence: level,
            bands: self.bands.as_ref().map(bands::Bands::snapshot),
        });
        Ok(())
    }
}

impl Experiment for Forecasts {
    fn columns(&self) -> impl Iterator<Item = &'static str> {
        const COLUMNS: &[&str] = &[
            "issue_row",
            "answer_row",
            "observed",
            "online",
            "frozen",
            "persistence",
            "available",
            "online_fixed_width",
            "online_rolling_width",
            "persistence_fixed_width",
            "persistence_rolling_width",
            "band_scored",
        ];
        let count = if self.bands.is_some() {
            COLUMNS.len()
        } else {
            6
        };
        COLUMNS[..count].iter().copied()
    }

    fn empty(cfg: &Policy) -> Result<Self> {
        Ok(Self {
            bands: cfg.bands.then(bands::Bands::new).transpose()?,
            ..Self::default()
        })
    }

    fn check(&self, cfg: &Policy) -> Result<()> {
        checkpoint::check(cfg, self)
    }

    fn latest(&self) -> Option<Observation> {
        self.pending.back().map(|p| Observation {
            row: p.row,
            measured: p.measured,
            issued: p.issued,
            level: p.persistence,
        })
    }

    fn observe(
        &mut self,
        cfg: &Policy,
        obs: Observation,
        gap: bool,
        change: f64,
        trace: &mut Trace,
    ) -> Result<()> {
        if gap {
            self.discarded += self.pending.len();
            self.pending.clear();
        }
        self.resolve(cfg, obs.row, obs.measured, obs.level, trace)?;
        self.issue(cfg, obs.row, obs.level, change, obs.measured, obs.issued)
    }

    fn report(&self, cfg: &Policy) -> Result<Value> {
        let last = self.pending.back().context("CSV has no data rows")?;
        let scored = self.errors[0].count();
        let mut scores = Value::Null;
        if scored > 0 {
            for (name, stats) in ["online", "frozen", "persistence"]
                .into_iter()
                .zip(&self.errors)
            {
                scores[name] = json!({
                    "mae":stats.score(RegressionMetric::Mae).map_err(Error::msg)?,
                    "rmse":stats.score(RegressionMetric::Rmse).map_err(Error::msg)?,
                });
            }
        }
        let steps = cfg.lead.is_empty().then_some(cfg.steps);
        let target_row = steps.and_then(|n| last.row.checked_add(n as usize));
        let mut result = json!({
            "target":cfg.target, "time":cfg.time, "issued":cfg.issued,
            "max_gap":cfg.max_gap, "interval":cfg.interval, "steps":steps,
            "lead":(!cfg.lead.is_empty()).then_some(&cfg.lead), "score_from_row":cfg.score_from_row,
            "level_scale":cfg.level_scale, "change_scale":cfg.change_scale,
            "eta":cfg.eta, "warmup_updates":cfg.warmup,
            "rows":last.row, "updates":self.updates(), "scored":scored,
            "warmup":self.updates() - scored - self.training_only, "pending":self.pending.len(), "discarded":self.discarded,
            "expired":self.expired, "training_only":self.training_only, "distinct_answers":self.distinct_answers,
            "nonpositive_lead":self.nonpositive_lead,
            "scores":scores,
            "latest":{"issue_row":last.row, "target_row":target_row, "issued":last.issued,
                "online":last.online, "frozen":last.frozen, "persistence":last.persistence}
        });
        if let Some(bands) = &self.bands {
            result["bands"] = bands.report(scored);
            result["latest"]["bands"] = bands.latest();
        }
        Ok(result)
    }
}

fn trace(
    path: &Path,
    columns: impl Iterator<Item = &'static str>,
) -> Result<Writer<NamedTempFile>> {
    ensure!(!path.try_exists()?, "choose a new trace file");
    let tmp = NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    let mut writer = Writer::from_writer(tmp);
    writer.write_record(columns)?;
    Ok(writer)
}

pub fn run(settings: Settings) -> Result<()> {
    let mut series = settings.series;
    series.policy.steps = settings.steps;
    series.policy.lead = settings.lead;
    series.policy.bands = settings.bands;
    process::<Forecasts>(series)
}

pub fn changes(mut settings: ChangeSettings) -> Result<()> {
    let cfg = &mut settings.series.policy;
    cfg.recent = settings.recent;
    cfg.gaussian = settings.gaussian;
    cfg.blend_from_row = settings.blend_from_row;
    ensure!(
        cfg.blend_from_row
            .is_none_or(|from| from <= cfg.score_from_row),
        "--blend-from-row must be at or before --score-from-row"
    );
    process::<changes::Changes>(settings.series)
}

fn process<S: Experiment>(settings: Ordered) -> Result<()> {
    let cfg = settings.policy;
    ensure!(cfg.eta > 0. && cfg.eta <= 0.5, "--eta must be in (0, 0.5]");
    ensure!(
        matches!(cfg.lead.as_slice(), [] | [_, _]) && cfg.lead.is_sorted(),
        "--lead requires MIN <= MAX"
    );
    ensure!(
        [cfg.level_scale, cfg.change_scale]
            .iter()
            .all(|s| s.is_finite() && *s > 0.),
        "both scales must be finite and positive"
    );
    // csv 1.4's Trim::All copies each row twice (ASCII, then Unicode).
    // Let read_record check width and UTF-8 across the whole row, then
    // trim only the borrowed fields we parse.
    let mut reader = data::reader(&settings.input, Trim::Headers)?;
    let columns = data::columns(reader.headers()?)?;
    let column = |name: &str| {
        columns
            .get(name)
            .copied()
            .with_context(|| format!("missing column {name:?}"))
    };
    let target = column(&cfg.target)?;
    let time = cfg.time.as_deref().map(column).transpose()?;
    let issued = cfg.issued.as_deref().map(column).transpose()?;
    ensure!(
        time != Some(target) && issued != Some(target) && (issued.is_none() || issued != time),
        "--time, --issued and --target must be different columns"
    );
    if let Some(path) = &settings.save {
        ensure!(!path.try_exists()?, "choose a new checkpoint file");
    }
    let mut series = match &settings.resume {
        Some(path) => checkpoint::load::<S>(path, &cfg)?,
        None => S::empty(&cfg)?,
    };
    let mut trace = settings
        .trace
        .as_deref()
        .map(|path| trace(path, series.columns()))
        .transpose()?;
    let start = series.latest().map_or(0, |p| p.row);
    let mut row = start;
    let mut record = StringRecord::new();
    while reader.read_record(&mut record)? {
        row = row.checked_add(1).context("CSV row count overflow")?;
        let level = data::number(record[target].trim())
            .with_context(|| format!("expected a finite value at record {row}"))?;
        let clock = |t: usize| {
            record[t]
                .trim()
                .parse::<i64>()
                .with_context(|| format!("expected integer time at record {row}"))
        };
        let event = time.map(clock).transpose()?;
        let issue = issued.map(clock).transpose()?;
        let last = series.latest();
        let mut gap = false;
        if let Some(now) = event {
            if let Some(at) = issue {
                ensure!(at >= now, "issue precedes measurement at record {row}");
                ensure!(
                    last.and_then(|p| p.issued).is_none_or(|last| at >= last),
                    "issue time went backwards at record {row}"
                );
            }
            if let Some(last) = last.and_then(|p| p.measured) {
                ensure!(now > last, "time did not increase at record {row}");
                gap = cfg.gap(now.abs_diff(last));
            }
        }
        // The most recent reading supplies the change feature, even when
        // the label arriving now belongs to a much earlier forecast.
        let change = last.filter(|_| !gap).map_or(0., |p| level - p.level);
        ensure!(change.is_finite(), "change overflow at record {row}");
        let obs = Observation {
            row,
            measured: event,
            issued: issue,
            level,
        };
        series.observe(&cfg, obs, gap, change, &mut trace)?;
    }
    ensure!(row > start, "CSV has no new data rows");
    let result = series.report(&cfg)?;
    if let Some(path) = settings.save {
        checkpoint::save(&path, cfg, series)?;
    }
    if let (Some(writer), Some(path)) = (trace, &settings.trace) {
        writer.into_inner()?.persist_noclobber(path)?;
    }
    println!("{result}");
    Ok(())
}
