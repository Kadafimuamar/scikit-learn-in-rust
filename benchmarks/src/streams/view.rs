//! A portable copy of the replay and drift parts of the playbook. Rebuild
//! scores from checked observations rather than trusting a saved chart.
use super::{drift, read_bounded, replay, soak};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs::File, io::Write, path::Path};

const PAGE: &str = include_str!("../../../docs/streams/index.html");
const STYLE: &str = include_str!("../../../docs/streams/style.css");
const SCRIPT: &str = include_str!("../../../docs/streams/app.js");

fn section(start: &str, end: &str) -> Result<&'static str> {
    let (_, rest) = PAGE.split_once(start).context("missing lesson section")?;
    Ok(rest
        .split_once(end)
        .context("missing end of lesson section")?
        .0)
}

fn load_preview(dir: &Path) -> Result<Option<Value>> {
    let meta: Value = serde_json::from_slice(&read_bounded(&dir.join("preview.json"), 8192)?)?;
    // A reproduced observation-only preview has no synthetic load attached.
    if meta.get("load").is_none() && meta.get("windows_sha256").is_none() {
        return Ok(None);
    }
    let rate = meta["load"]["offered_per_second"]
        .as_u64()
        .context("missing paced rate")?;
    let windows = read_bounded(&dir.join("windows.jsonl"), 2 * 1024 * 1024)?;
    ensure!(
        meta["windows_sha256"] == replay::digest(&windows),
        "preview load SHA-256 mismatch"
    );
    soak::preview(&windows, rate).map(Some)
}

pub(super) fn export(dir: &Path, path: &Path) -> Result<()> {
    let input = replay::Snapshot::open(dir)?;
    let partial = input.manifest.is_none();
    let (sha256, minutes, polls, reports) = (input.hash, input.minutes, input.polls, input.reports);
    let data = json!({
        "partial": partial, "minutes": minutes, "polls": polls.len(),
        "resumed": input.resumed,
        "first_ms": polls[0].received_ms, "last_ms": polls.last().unwrap().received_ms,
        "reports": reports, "timeline": replay::timeline(&reports), "shift": drift::run()?,
        "load": if partial { load_preview(dir)? } else { None }
    });
    let embedded = serde_json::to_string(&data)?.replace('<', "\\u003c");
    let lesson = section("<!-- offline lesson -->", "<!-- end offline lesson -->")?;
    let credits = section("<!-- source credits -->", "<!-- end source credits -->")?;
    // The web fonts belong to Pages. Local copies use the system fallbacks.
    let css = STYLE
        .lines()
        .filter(|s| !s.starts_with("@font-face"))
        .collect::<Vec<_>>()
        .join("\n");
    let title = if partial {
        "Partial stream snapshot"
    } else {
        "Completed stream capture"
    };
    let mut out = File::create_new(path).context("choose a new HTML file")?;
    write!(
        out,
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{title} · Scikit-learn in Rust</title>
<style>{css}</style></head>
<body><main class="wrap"><div class="intro">
<div class="tag">Offline replay · no live feeds</div>
<h1>{title}</h1><p id="status" role="status"></p>
<p>Event log SHA-256: <code style="overflow-wrap:anywhere">{sha256}</code></p>
<p id="snapshot-load"></p></div>
{lesson}
<section>{credits}</section>
<footer>Experimental open-source software for scientific learning. Built by the community with AI assistance.</footer>
</main>
<script type="application/json" id="recording">{embedded}</script>
<script>{SCRIPT}</script></body></html>"#
    )?;
    println!("{title} · {} polls · {}", polls.len(), path.display());
    Ok(())
}
