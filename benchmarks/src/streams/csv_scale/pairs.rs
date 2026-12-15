//! Measure complete commands, including startup, UTF-8 validation and saving.
//! Generate both files once. The ordered observations and answers are identical.
use super::{Mode, SIZES, SOURCE, digest, read_bounded, replay, workload};
use crate::streams::trials;
use anyhow::{Result, ensure};
use std::{
    fmt::Write as _,
    fs::{self, File},
    io::Write as _,
    path::Path,
    time::Instant,
};

const ROWS: usize = SIZES[1];

// Make the 29 ignored fields visible to the CSV parser and exercise quoting.
// Select from the beginning, middle and end, in a different order than before.
fn widen(dir: &Path) -> Result<()> {
    let mut input = csv::Reader::from_path(dir.join("full.csv"))?;
    let mut out = csv::Writer::from_writer(File::create_new(dir.join("wide.csv"))?);
    let mut columns: Vec<_> = (0..32).map(|i| format!("sensor_{i}")).collect();
    for (i, name) in [(0, "issued"), (15, "flow"), (31, "t")] {
        columns[i] = format!("\u{2003}{name}\u{a0}");
    }
    out.write_record(columns)?;
    let mut row = csv::StringRecord::new();
    while input.read_record(&mut row)? {
        for index in 0..32 {
            match index {
                0 => out.write_field(format!("\u{a0}{}\u{2003}", &row[1]))?,
                15 => out.write_field(format!(" {} ", &row[2]))?,
                31 => out.write_field(format!("\u{2003}{}\u{a0}", &row[0]))?,
                1 => out.write_field(" Espoo, FI ")?,
                2 => out.write_field(" 20002 ")?,
                3 => out.write_field(" 5116 ")?,
                _ => out.write_field(" 0 ")?,
            }
        }
        out.write_record(None::<&[u8]>)?;
    }
    out.flush()?;
    Ok(())
}

#[derive(PartialEq)]
struct Answer {
    summary: Vec<u8>,
    state: Vec<u8>,
}

fn timed(
    cli: &Path,
    mode: Mode,
    dir: &Path,
    input: &str,
    key: &str,
    expected: &mut Option<Answer>,
) -> Result<f64> {
    let mut command = mode.command(cli, dir, input, key)?;
    let start = Instant::now();
    let status = command.status()?;
    let ns = start.elapsed().as_nanos();
    ensure!(
        status.success() && ns > 0,
        "invalid process timing: {key}, {status}"
    );

    let answer = Answer {
        summary: read_bounded(&dir.join(format!("{key}.out")), 64 * 1024)?,
        state: read_bounded(&dir.join(key), 4 * 1024 * 1024)?,
    };
    if let Some(reference) = expected {
        ensure!(
            *reference == answer,
            "summary or checkpoint differs for {key}"
        );
    } else {
        ensure!(!answer.state.is_empty(), "empty checkpoint");
        *expected = Some(answer);
    }
    Ok(ns as f64 / ROWS as f64)
}

pub(in crate::streams) fn run(a: &Path, b: &Path, output: &Path) -> Result<()> {
    ensure!(!output.try_exists()?, "choose a new CSV timing file");
    let programs = [a.canonicalize()?, b.canonicalize()?];
    let hashes = || -> Result<_> { Ok([digest(&programs[0])?, digest(&programs[1])?]) };
    let binaries = hashes()?;
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    workload::generate(dir, ROWS)?;
    widen(dir)?;
    let mut log = format!(
        "{}\nCLI A SHA-256 {}\nCLI B SHA-256 {}\nSource SHA-256 {}\n",
        crate::report::system()?,
        binaries[0],
        binaries[1],
        replay::digest(SOURCE)
    );
    let mut expected = [None, None];
    for (cols, file) in [(3, "full.csv"), (32, "wide.csv")] {
        let input = dir.join(file);
        let hash = digest(&input)?;
        writeln!(
            log,
            "{file} · {} bytes · SHA-256 {hash}",
            fs::metadata(&input)?.len()
        )?;
        for (mode, reference) in [Mode::Forecast, Mode::Changes]
            .into_iter()
            .zip(&mut expected)
        {
            let mut id = 0;
            let label = format!("{}, {cols} columns · {ROWS} rows", mode.name());
            let times = trials::collect("baseline", "candidate", true, |side| {
                id += 1;
                let key = format!("{}-{cols}-{id}", mode.name());
                timed(
                    &programs[usize::from(side)],
                    mode,
                    dir,
                    file,
                    &key,
                    reference,
                )
            })?;
            let answer = reference.as_ref().unwrap();
            workload::check(
                &serde_json::from_slice(&answer.summary)?,
                ROWS,
                matches!(mode, Mode::Forecast),
            )?;
            writeln!(
                log,
                "Summary SHA-256 {} · checkpoint {} bytes · SHA-256 {}",
                replay::digest(&answer.summary),
                answer.state.len(),
                replay::digest(&answer.state)
            )?;
            writeln!(log, "{label}")?;
            log.push_str(&times);
            println!("{label} · {id} matching summaries and checkpoints");
        }
        ensure!(hash == digest(&input)?, "input changed during trials");
    }
    ensure!(binaries == hashes()?, "CSV binary changed during trials");
    File::create_new(output)?.write_all(log.as_bytes())?;
    super::super::timings::run(Some(output), None)
}

#[test]
fn wide_rows_preserve_the_three_clock_and_flow_columns() -> Result<()> {
    let dir = tempfile::tempdir()?;
    workload::generate(dir.path(), 8192)?;
    widen(dir.path())?;
    let read = |name| {
        csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_path(dir.path().join(name))
    };
    let mut narrow = read("full.csv")?;
    let mut wide = read("wide.csv")?;
    let header = wide.headers()?;
    assert_eq!(header.len(), 32);
    assert_eq!(
        [&header[31], &header[0], &header[15]],
        ["t", "issued", "flow"]
    );
    let mut extra = wide.records();
    for old in narrow.records() {
        let row = extra.next().unwrap()?;
        assert_eq!(&row[1], "Espoo, FI");
        assert!(old?.iter().eq([&row[31], &row[0], &row[15]]));
    }
    assert!(extra.next().is_none());
    Ok(())
}
