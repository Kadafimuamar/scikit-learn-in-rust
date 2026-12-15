use crate::quality::{Comparison, Score};
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde::Serialize;
use sklearn_bench::{Job, Phase, Worker};
use std::{env, fmt::Write, fs, path::Path, process::Command, thread, time::SystemTime};
use sysinfo::{CpuRefreshKind, System};

const SITE: &str = "docs/benchmarks";

#[derive(Serialize)]
struct Report {
    unix_seconds: u64,
    quick: bool,
    system: String,
    reference: String,
    experiments: Vec<Experiment>,
}

#[derive(Serialize)]
struct Measurements {
    fit: Phase,
    inference: Phase,
}

impl Measurements {
    fn bytes_per_nnz(&self, data: &crate::real::rcv1::SparseReport) -> [f64; 2] {
        [
            self.fit.peak_mib * 1048576. / data.train_nnz as f64,
            self.inference.peak_mib * 1048576. / data.test_nnz as f64,
        ]
    }
}

#[derive(Serialize)]
struct Clicks {
    hash_width: usize,
    train_prevalence: f64,
    test_prevalence: f64,
}

#[derive(Serialize)]
pub struct Preparation {
    prepare_ms: f64,
    prepare_peak_mib: f64,
    prepare_extra_mib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    rejected: Option<[usize; 2]>,
    #[serde(flatten)]
    clicks: Option<Clicks>,
}

impl Preparation {
    pub fn new(
        job: &Job,
        targets: &crate::real::Targets,
        elapsed: std::time::Duration,
        baseline: usize,
        peak: usize,
    ) -> Self {
        Self {
            prepare_ms: elapsed.as_secs_f64() * 1e3,
            prepare_peak_mib: peak as f64 / 1048576.,
            prepare_extra_mib: (peak - baseline) as f64 / 1048576.,
            rejected: job.case.taxi().then(|| {
                let (_, _, _, train, test, _) = job.case.spec();
                [train - job.train, test - job.test]
            }),
            clicks: match targets {
                crate::real::Targets::Dense { truth, dummy } if job.case.criteo() => Some(Clicks {
                    hash_width: job.features - sklearn_bench::criteo::NUMERIC,
                    train_prevalence: dummy[1],
                    test_prevalence: truth.sum() / job.test as f64,
                }),
                _ => None,
            },
        }
    }
}

#[derive(Serialize)]
pub struct Experiment {
    #[serde(flatten)]
    job: Job,
    name: &'static str,
    model: &'static str,
    parameters: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset: Option<&'static crate::cache::Dataset>,
    #[serde(flatten)]
    preparation: Option<Preparation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    train_prefix: Option<usize>,
    rust: Measurements,
    python: Measurements,
    fit_ratio: f64,
    inference_ratio: f64,
    scores: Vec<Score>,
    comparison: Comparison,
}

impl Experiment {
    pub fn new(
        job: Job,
        rust: Worker,
        python: Worker,
        scores: Vec<Score>,
        comparison: Comparison,
        preparation: Option<Preparation>,
    ) -> Self {
        let (name, model, parameters, train, test, _) = job.case.spec();
        let parameters = match job.batch_rows {
            Some(n) if job.case.online() => {
                format!(
                    "{parameters}, average = {}, both engines partial_fit in batches of {n}",
                    job.average.unwrap_or(false)
                )
            }
            Some(n) => format!("{parameters}, Rust {n}-row updates / scikit-learn dense"),
            None => parameters.into(),
        };
        let measurements = |w: Worker| Measurements {
            fit: w.fit,
            inference: w.inference,
        };
        Self {
            dataset: crate::real::source(job.case),
            train_prefix: (job.case.train_limit().is_some()
                && job.train != train
                && job.test == test)
                .then_some(job.train),
            preparation,
            job,
            name,
            model,
            parameters,
            fit_ratio: python.fit.median_ms / rust.fit.median_ms,
            inference_ratio: python.inference.median_ms / rust.inference.median_ms,
            rust: measurements(rust),
            python: measurements(python),
            scores,
            comparison,
        }
    }
}

fn markdown(report: &Report) -> Result<String> {
    let first = &report.experiments[0].job;
    let mut md = format!(
        "# Rust vs Python scikit-learn\n\n{}\n\n{}\n\nThread budget: {} per engine · seed {} · median of {} timed calls after warm-up{}\n\n",
        report.system,
        report.reference,
        first.threads,
        first.seed,
        first.repeats,
        if report.quick { " · quick run" } else { "" }
    );
    md.push_str("Times are milliseconds per full pass. RAM is sampled peak process RSS in MiB, including the runtime and inputs. Each phase has a separate baseline. Ratios are Python time / Rust time; above 1 favors Rust.\n\n");
    for e in &report.experiments {
        if let Some(p) = &e.preparation {
            writeln!(
                md,
                "{} · shared input preparation: {:.1} ms (outside estimator times), {:.2} MiB peak / {:.2} MiB extra RSS.\n",
                e.name, p.prepare_ms, p.prepare_peak_mib, p.prepare_extra_mib
            )?;
            if let Some([train, test]) = p.rejected {
                writeln!(md, "Rejected rows: {train} training / {test} test.\n")?;
            }
            if let Some(c) = &p.clicks {
                writeln!(
                    md,
                    "{} categorical buckets. Click prevalence: {:.4}% training (dummy prior) / {:.4}% test. Training rows/s: {:.0} Rust / {:.0} Python.\n",
                    c.hash_width,
                    c.train_prevalence * 100.,
                    c.test_prevalence * 100.,
                    e.rust.fit.rows_per_second,
                    e.python.fit.rows_per_second
                )?;
            }
        }
    }
    md.push_str("| Experiment | Train / test × features | Engine | Fit ms | Test ms | Fit RAM | Test RAM | Test rows/s |\n|---|---|---|---:|---:|---:|---:|---:|\n");
    for e in &report.experiments {
        for (engine, m) in [("Rust", &e.rust), ("Python", &e.python)] {
            writeln!(
                md,
                "| {} | {} / {} × {} | {engine} | {:.4} | {:.4} | {:.2} | {:.2} | {:.0} |",
                e.name,
                e.job.train,
                e.job.test,
                e.job.features,
                m.fit.median_ms,
                m.inference.median_ms,
                m.fit.peak_mib,
                m.inference.peak_mib,
                m.inference.rows_per_second
            )?;
        }
    }
    md.push_str("\n## Relative time and prediction agreement\n\n| Model | Settings | Fit ratio | Test ratio | Output check |\n|---|---|---:|---:|---|\n");
    for e in &report.experiments {
        writeln!(
            md,
            "| {} | {} | {:.3}× | {:.3}× | {}: {:.4e} |",
            e.model,
            e.parameters,
            e.fit_ratio,
            e.inference_ratio,
            e.comparison.name,
            e.comparison.value
        )?;
    }
    let baseline = report.experiments.iter().any(|e| e.dataset.is_some());
    md.push_str("\n## Held-out quality\n\n");
    for e in &report.experiments {
        if let Some(counts) = &e.comparison.test_counts {
            writeln!(md, "Test counts by class (starting at 0): {counts:?}\n")?;
        }
        if let Some(entities) = e.comparison.entity_means {
            md.push_str("The dummy is the global training mean. Per-entity means fall back to it on cold rows.\n\n| Training mean | Known IDs | Cold test rows | RMSE | MAE |\n|---|---:|---:|---:|---:|\n");
            for b in entities {
                writeln!(
                    md,
                    "| {} | {} | {} | {:.6} | {:.6} |",
                    b.entity, b.known, b.cold_rows, b.rmse, b.mae
                )?;
            }
            md.push('\n');
        }
        if let Some(data) = &e.comparison.sparse {
            writeln!(
                md,
                "Train / test nonzeros: {} / {}. Sampled process peak bytes per nonzero:\n",
                data.train_nnz, data.test_nnz
            )?;
            for (engine, measurement) in [("Rust", &e.rust), ("Python", &e.python)] {
                let [train, test] = measurement.bytes_per_nnz(data);
                writeln!(md, "- {engine}: {train:.2} / {test:.2}")?;
            }
            md.push_str("\n| Topic | Train prevalence | Test prevalence |\n|---|---:|---:|\n");
            for (i, name) in data.topics.iter().enumerate() {
                writeln!(
                    md,
                    "| {name} | {:.3}% | {:.3}% |",
                    data.train_positive[i] as f64 * 100. / e.job.train as f64,
                    data.test_positive[i] as f64 * 100. / e.job.test as f64
                )?;
            }
            md.push('\n');
        }
    }
    if baseline {
        md.push_str(
            "| Model | Metric | Rust | Python | Train-only dummy |\n|---|---|---:|---:|---:|\n",
        );
    } else {
        md.push_str("| Model | Metric | Rust | Python |\n|---|---|---:|---:|\n");
    }
    for e in &report.experiments {
        for s in &e.scores {
            writeln!(
                md,
                "| {} | {} {} | {:.6} | {:.6} |{}",
                e.model,
                s.name.replace('|', "\\|"),
                if s.higher_is_better { "↑" } else { "↓" },
                s.rust,
                s.python,
                s.dummy.map(|v| format!(" {v:.6} |")).unwrap_or_default()
            )?;
        }
    }
    md.push_str("\n[Method and limits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/BENCHMARKS.md) · [CSV](report.csv) · [Raw trials](report.json)\n");
    Ok(md)
}

fn csv(report: &Report) -> Result<Vec<u8>> {
    let mut out = csv::Writer::from_writer(Vec::new());
    let mut header = vec![
        "case",
        "experiment",
        "model",
        "train_rows",
        "test_rows",
        "features",
        "seed",
        "threads",
        "repeats",
        "engine",
        "fit_ms",
        "inference_ms",
        "fit_rows_s",
        "inference_rows_s",
        "fit_baseline_mib",
        "fit_peak_mib",
        "fit_extra_mib",
        "inference_baseline_mib",
        "inference_peak_mib",
        "inference_extra_mib",
        "python_over_rust_fit",
        "python_over_rust_inference",
        "output_check",
        "output_value",
    ];
    let metrics: std::collections::BTreeSet<_> = report
        .experiments
        .iter()
        .flat_map(|e| e.scores.iter().map(|s| s.name))
        .collect();
    header.extend(&metrics);
    let prepared = report.experiments.iter().any(|e| e.preparation.is_some());
    if prepared {
        header.extend(["shared_prepare_ms", "prepare_peak_mib", "prepare_extra_mib"]);
    }
    let filtered = report.experiments.iter().any(|e| e.job.case.taxi());
    if filtered {
        header.extend(["rejected_train", "rejected_test"]);
    }
    let clicks = report.experiments.iter().any(|e| e.job.case.criteo());
    if clicks {
        header.extend(["hash_width", "train_prevalence", "test_prevalence"]);
    }
    let batched = report
        .experiments
        .iter()
        .any(|e| e.job.batch_rows.is_some());
    if batched {
        header.push("batch_rows");
    }
    let online = report.experiments.iter().any(|e| e.job.average.is_some());
    if online {
        header.push("average");
    }
    let sparse = report
        .experiments
        .iter()
        .any(|e| e.comparison.sparse.is_some());
    if sparse {
        header.extend([
            "train_nnz",
            "test_nnz",
            "fit_peak_bytes_per_nnz",
            "inference_peak_bytes_per_nnz",
        ]);
    }
    let ratings = report
        .experiments
        .iter()
        .any(|e| e.comparison.entity_means.is_some());
    if ratings {
        header.extend([
            "users",
            "cold_user_rows",
            "user_mean_rmse",
            "user_mean_mae",
            "movies",
            "cold_movie_rows",
            "movie_mean_rmse",
            "movie_mean_mae",
        ]);
    }
    let dummy: std::collections::BTreeSet<_> = report
        .experiments
        .iter()
        .flat_map(|e| &e.scores)
        .filter_map(|s| s.dummy.map(|_| s.name))
        .collect();
    out.write_record(
        header
            .into_iter()
            .map(String::from)
            .chain(dummy.iter().map(|name| format!("Dummy {name}"))),
    )?;
    for e in &report.experiments {
        let j = &e.job;
        for (engine, m) in [("Rust", &e.rust), ("Python", &e.python)] {
            let mut row = vec![
                j.case.to_possible_value().unwrap().get_name().to_string(),
                e.name.to_string(),
                e.model.to_string(),
                j.train.to_string(),
                j.test.to_string(),
                j.features.to_string(),
                j.seed.to_string(),
                j.threads.to_string(),
                j.repeats.to_string(),
                engine.to_string(),
            ];
            row.extend(
                [
                    m.fit.median_ms,
                    m.inference.median_ms,
                    m.fit.rows_per_second,
                    m.inference.rows_per_second,
                    m.fit.baseline_mib,
                    m.fit.peak_mib,
                    m.fit.extra_mib,
                    m.inference.baseline_mib,
                    m.inference.peak_mib,
                    m.inference.extra_mib,
                    e.fit_ratio,
                    e.inference_ratio,
                ]
                .map(|v| v.to_string()),
            );
            row.extend([e.comparison.name.to_owned(), e.comparison.value.to_string()]);
            for metric in &metrics {
                let score = e.scores.iter().find(|s| s.name == *metric);
                row.push(
                    score
                        .map(|s| if engine == "Rust" { s.rust } else { s.python })
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                );
            }
            if prepared {
                if let Some(p) = &e.preparation {
                    row.extend(
                        [p.prepare_ms, p.prepare_peak_mib, p.prepare_extra_mib]
                            .map(|n| n.to_string()),
                    );
                } else {
                    row.resize(row.len() + 3, String::new());
                }
            }
            if filtered {
                if let Some(counts) = e.preparation.as_ref().and_then(|p| p.rejected) {
                    row.extend(counts.map(|n| n.to_string()));
                } else {
                    row.resize(row.len() + 2, String::new());
                }
            }
            if clicks {
                if let Some(c) = e.preparation.as_ref().and_then(|p| p.clicks.as_ref()) {
                    row.extend([
                        c.hash_width.to_string(),
                        c.train_prevalence.to_string(),
                        c.test_prevalence.to_string(),
                    ]);
                } else {
                    row.resize(row.len() + 3, String::new());
                }
            }
            if batched {
                let rows = j.batch_rows.filter(|_| j.case.online() || engine == "Rust");
                row.push(rows.map(|n| n.to_string()).unwrap_or_default());
            }
            if online {
                row.push(j.average.map(|v| v.to_string()).unwrap_or_default());
            }
            if sparse {
                if let Some(data) = &e.comparison.sparse {
                    row.extend([data.train_nnz.to_string(), data.test_nnz.to_string()]);
                    row.extend(m.bytes_per_nnz(data).map(|v| v.to_string()));
                } else {
                    row.resize(row.len() + 4, String::new());
                }
            }
            if ratings {
                if let Some(entities) = e.comparison.entity_means {
                    for b in entities {
                        row.extend([
                            b.known.to_string(),
                            b.cold_rows.to_string(),
                            b.rmse.to_string(),
                            b.mae.to_string(),
                        ]);
                    }
                } else {
                    row.resize(row.len() + 8, String::new());
                }
            }
            for metric in &dummy {
                row.push(
                    e.scores
                        .iter()
                        .find(|s| s.name == *metric)
                        .and_then(|s| s.dummy)
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                );
            }
            out.write_record(row)?;
        }
    }
    Ok(out.into_inner()?)
}

pub fn prepare_output(out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    ensure!(
        out.canonicalize()? != Path::new(SITE).canonicalize()?,
        "use --publish to update the website"
    );
    // An accidental `--output .` must not overwrite the project's README.
    let files = ["index.html", "README.md", "report.json", "report.csv"];
    if files.iter().any(|name| out.join(name).exists()) {
        ensure!(
            fs::read_to_string(out.join("index.html")).is_ok_and(
                |html| html.contains(r#"<script type="application/json" id="snapshot">"#)
            ),
            "choose an empty directory or a previous benchmark output: {}",
            out.display()
        );
    }
    Ok(())
}

pub fn system() -> Result<String> {
    let rustc = Command::new("rustc").arg("--version").output()?;
    ensure!(rustc.status.success(), "could not query rustc");
    let mut host = System::new();
    host.refresh_cpu_list(CpuRefreshKind::default());
    host.refresh_memory();
    Ok(format!(
        "{} {} · {} · {} available CPUs · {:.1} GiB RAM · {} · {}",
        System::long_os_version()
            .as_deref()
            .unwrap_or(env::consts::OS)
            .trim(),
        env::consts::ARCH,
        host.cpus()
            .first()
            .map_or("unknown CPU", |cpu| cpu.brand())
            .trim(),
        thread::available_parallelism()?,
        host.total_memory() as f64 / 1073741824.,
        String::from_utf8(rustc.stdout)?.trim(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ))
}

pub fn write(
    out: &Path,
    publish: bool,
    quick: bool,
    reference: String,
    experiments: Vec<Experiment>,
) -> Result<()> {
    let report = Report {
        system: system()?,
        quick,
        reference,
        experiments,
        unix_seconds: SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)?
            .as_secs(),
    };
    let md = markdown(&report)?;
    let json = serde_json::to_string_pretty(&report)? + "\n";
    let csv = csv(&report)?;
    let save = |dir: &Path| -> Result<()> {
        fs::write(dir.join("README.md"), &md)?;
        fs::write(dir.join("report.json"), &json)?;
        fs::write(dir.join("report.csv"), &csv)?;
        Ok(())
    };
    save(out)?;
    let embed = format!(
        r#"<script type="application/json" id="snapshot">{}</script>"#,
        json.replace('<', "\\u003c")
    );
    fs::write(
        out.join("index.html"),
        include_str!("../../docs/benchmarks/index.html").replace("<!--snapshot-->", &embed),
    )?;
    if publish {
        save(Path::new(SITE))?;
    }
    println!("{md}\nOpen {}/index.html", out.display());
    Ok(())
}
