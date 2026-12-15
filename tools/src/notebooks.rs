//! Run notebook cells in order in a downstream Rust binary. Evcxr's Git
//! dependency becomes a local path so previews test the current checkout.
use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use pulldown_cmark::{Parser, html};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Stdio};

// Model ID and the frame shown before the visitor presses Play.
pub const BOOKS: [(&str, usize); 14] = [
    ("kde", 2),
    ("kmeans", 2),
    ("target-encoding", 5),
    ("ridge-cv", 4),
    ("select-fdr", 5),
    ("sigmoid-step", 0),
    ("variance-layout", 7),
    ("batch-loss", 19),
    ("rfecv-step", 10),
    ("blank-note", 0),
    ("repeat-sensor", 0),
    ("signed-votes", 0),
    ("fourth-row", 11),
    ("rain-rule", 20),
];
const SETUP: &str = r#":opt 0
:dep sklearn_notebooks = { git = "https://github.com/dmoliveira/scikit-learn-in-rust" }"#;

fn run(books: &[Value]) -> Result<String> {
    let mut rust = String::from("fn main() -> sklearn_notebooks::sklearn_rust::Result<()> {\n");
    for book in books {
        ensure!(
            book["nbformat"] == 4 && book["metadata"]["kernelspec"]["name"] == "rust",
            "expected a Rust notebook"
        );
        rust.push_str("{\n");
        for cell in book["cells"].as_array().context("missing cells")? {
            if cell["cell_type"] != "code" {
                continue;
            }
            let lines: Vec<String> = serde_json::from_value(cell["source"].clone())?;
            let src = lines.concat();
            rust.push_str("print!(\"\\x1e\");\n");
            if src.starts_with(':') {
                ensure!(src.trim() == SETUP, "unexpected notebook setup");
            } else {
                rust.push_str(&src);
                rust.push('\n');
            }
        }
        // Capture the Jupyter replay and the individual frames for scrubbing.
        rust.push_str(
            "print!(\"\\x1e\"); sklearn_notebooks::play(&frames);
             print!(\"\\x1e\"); for f in frames { println!(\"{}\\t{}\",f.summary,f.svg); }\n}\n",
        );
    }
    rust.push_str("Ok(())\n}");
    let dir = super::project(
        "notebook_check",
        r#"sklearn_notebooks={path="../../notebooks"}"#,
    )?;
    fs::write(dir.path().join("src/main.rs"), rust)?;
    let out = super::cargo()
        .current_dir(dir.path())
        .args(["run", "--quiet", "--offline", "--target-dir", ".."])
        .stderr(Stdio::inherit())
        .output()?;
    ensure!(out.status.success(), "notebook execution failed");
    Ok(String::from_utf8(out.stdout)?)
}

fn outputs(record: &str) -> Result<Value> {
    let mut result = vec![];
    let mut lines = record.lines().peekable();
    while let Some(line) = lines.next() {
        if line == "EVCXR_BEGIN_CONTENT image/svg+xml" {
            let svg = lines.next().context("missing chart")?;
            ensure!(
                lines.next() == Some("EVCXR_END_CONTENT"),
                "incomplete chart"
            );
            let title = svg
                .split_once("<title>")
                .and_then(|(_, s)| s.split_once("</title>"))
                .context("missing chart description")?
                .0;
            result.push(json!({"output_type":"display_data","metadata":{},
                "data":{"image/svg+xml":svg,"text/plain":title}}));
        } else {
            let mut text = vec![format!("{line}\n")];
            while let Some(next) = lines.next_if(|s| !s.starts_with("EVCXR_BEGIN_CONTENT ")) {
                text.push(format!("{next}\n"));
            }
            result.push(json!({"output_type":"stream","name":"stdout","text":text}));
        }
    }
    Ok(Value::Array(result))
}

// The fast reader uses the notebook's own prose, code and outputs. Its first
// chart can also play the full series, starting at the saved cell's setting.
fn reader(id: &str, book: &Value, frames: &[(&str, &str)]) -> Result<String> {
    let (intro, cells) = book["cells"]
        .as_array()
        .and_then(|cells| cells.split_first())
        .context("missing cells")?;
    let title = intro["source"][0]
        .as_str()
        .and_then(|s| s.strip_prefix("# "))
        .context("missing notebook title")?
        .trim();
    let mut heading = String::new();
    let src = serde_json::from_value::<Vec<String>>(intro["source"].clone())?.concat();
    html::push_html(&mut heading, Parser::new(&src));
    let mut body = String::new();
    let mut interactive = true;
    for cell in cells {
        let src = serde_json::from_value::<Vec<String>>(cell["source"].clone())?.concat();
        if cell["cell_type"] == "markdown" {
            let md = src.replace(
                "https://dmoliveira.github.io/scikit-learn-in-rust/#",
                "../#",
            );
            html::push_html(&mut body, Parser::new(&md));
            continue;
        }
        html::push_html(&mut body, Parser::new(&format!("```rust\n{src}\n```")));
        for output in cell["outputs"].as_array().context("missing outputs")? {
            if output["output_type"] == "stream" {
                let text = serde_json::from_value::<Vec<String>>(output["text"].clone())?.concat();
                html::push_html(&mut body, Parser::new(&format!("```output\n{text}```")));
                continue;
            }
            let svg = output["data"]["image/svg+xml"]
                .as_str()
                .context("expected SVG")?;
            let idx = frames
                .iter()
                .position(|f| f.1 == svg)
                .context("chart missing from animation")?;
            let attrs = if interactive {
                format!(r#"id="chart" data-chart="{id}" data-frame="{idx}""#)
            } else {
                String::new()
            };
            interactive = false;
            body.push_str(&format!(
                r#"<div class="chart" {attrs}><img src="data:image/svg+xml;base64,{}" width="480" height="308" alt="{}"></div>"#,
                BASE64_STANDARD.encode(svg),frames[idx].0
            ));
        }
    }
    Ok(include_str!("reader.html")
        .replace("{id}", id)
        .replace("{title}", title)
        .replace("{intro}", &heading)
        .replace("{body}", &body))
}

pub fn build(out: &Path, write: bool) -> Result<()> {
    fs::create_dir_all(out)?;
    let mut books = Vec::new();
    for (id, _) in BOOKS {
        books.push(serde_json::from_slice(&fs::read(format!(
            "notebooks/{id}.ipynb"
        ))?)?);
    }
    let raw = run(&books)?;
    let mut records = raw.split('\x1e').skip(1);
    for ((id, initial), book) in BOOKS.into_iter().zip(&mut books) {
        let path = format!("notebooks/{id}.ipynb");
        for (i, cell) in book["cells"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .filter(|c| c["cell_type"] == "code")
            .enumerate()
        {
            let value = outputs(records.next().context("missing cell output")?)?;
            ensure!(
                write || (cell["outputs"] == value && cell["execution_count"] == i + 1),
                "stale {path} cell {}: run cargo xtask notebooks --write",
                i + 1
            );
            cell["execution_count"] = json!(i + 1);
            cell["outputs"] = value;
        }
        let replay = outputs(records.next().context("missing replay")?)?;
        fs::write(
            out.join(format!("{id}-motion.svg")),
            replay[0]["data"]["image/svg+xml"]
                .as_str()
                .context("expected an animated SVG")?,
        )?;
        let frames = records
            .next()
            .context("missing animation")?
            .lines()
            .map(|line| {
                line.split_once('\t')
                    .context("expected a chart and its description")
            })
            .collect::<Result<Vec<_>>>()?;
        let poster = frames.get(initial).context("missing preview frame")?.1;
        fs::write(out.join(format!("{id}.svg")), poster)?;
        fs::write(
            out.join(format!("{id}.json")),
            serde_json::to_vec(&json!({"initial":initial,"frames":frames}))?,
        )?;
        fs::write(out.join(format!("{id}.html")), reader(id, book, &frames)?)?;
        if write {
            fs::write(&path, format!("{}\n", serde_json::to_string_pretty(book)?))?;
        }
        fs::copy(&path, out.join(format!("{id}.ipynb")))?;
        println!("Ran {path} · {} frames", frames.len());
    }
    ensure!(records.next().is_none(), "unexpected extra cell output");
    Ok(())
}
