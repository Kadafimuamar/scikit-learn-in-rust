use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const INDEX: &str = "docs/estimators.json";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

#[derive(Deserialize)]
pub struct Entry {
    pub module: String,
    pub name: String,
    pub source: String,
    #[serde(default)]
    pub python: bool,
}

pub fn entries() -> Result<Vec<Entry>> {
    let rows: Vec<Entry> = serde_json::from_slice(&fs::read(root().join(INDEX))?)?;
    let valid = |name: &str| {
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    };
    ensure!(
        rows.len() == 207 && rows.iter().all(|r| valid(&r.module) && valid(&r.name)),
        "expected the pinned 207-estimator inventory"
    );
    ensure!(
        rows.windows(2)
            .all(|w| (&w[0].module, &w[0].name) < (&w[1].module, &w[1].name)),
        "inventory must contain sorted, unique paths"
    );
    Ok(rows)
}

pub fn definitions() -> Result<BTreeMap<String, String>> {
    let mut native = BTreeMap::new();
    collect(&root().join("src"), &mut native)?;
    Ok(native)
}

fn collect(path: &Path, names: &mut BTreeMap<String, String>) -> Result<()> {
    for file in fs::read_dir(path)? {
        let file = file?;
        let path = file.path();
        if file.file_type()?.is_dir() {
            collect(&path, names)?;
        } else if path.extension().is_some_and(|s| s == "rs") {
            for line in fs::read_to_string(&path)?.lines() {
                if let Some(decl) = line
                    .strip_prefix("pub struct ")
                    .or_else(|| line.strip_prefix("pub enum "))
                {
                    let name = decl
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .next()
                        .unwrap();
                    let file = path
                        .strip_prefix(root())?
                        .to_string_lossy()
                        .replace('\\', "/");
                    names
                        .entry(name.to_owned())
                        .and_modify(|prev| {
                            if file < *prev {
                                prev.clone_from(&file);
                            }
                        })
                        .or_insert(file);
                }
            }
        }
    }
    Ok(())
}

pub fn check(write: bool) -> Result<()> {
    let mut rows = entries()?;
    let native = definitions()?;
    let init = fs::read_to_string("python/sklearn_rust/__init__.py")?;
    let list = init
        .split_once("__all__ = [")
        .and_then(|(_, s)| s.split_once(']'))
        .context("expected a literal __all__ list")?
        .0;
    let exports: BTreeSet<_> = list
        .split(',')
        .map(|s| s.trim().trim_matches(['"', '\'']))
        .filter(|s| !s.is_empty())
        .collect();
    ensure!(
        exports
            .iter()
            .all(|&name| rows.iter().any(|r| r.name == name)),
        "unknown binding in __all__"
    );
    let mut changed = false;
    let mut lines = Vec::new();
    for entry in &mut rows {
        let name = &entry.name;
        let module = &entry.module;
        let source = if native.contains_key(name) {
            "core"
        } else {
            "ferrolearn"
        };
        let python = exports.contains(name.as_str());
        changed |= entry.source != source || entry.python != python;
        entry.source = source.into();
        let py = if python { r#", "python": true"# } else { "" };
        lines.push(format!(
            r#"  {{"module": "{module}", "name": "{name}", "source": "{source}"{py}}}"#
        ));
    }
    // Populate the registry cache with the locked versions on a fresh clone.
    super::run(super::cargo().args(["check", "--locked", "--quiet", "--features", "full"]))?;
    for full in [false, true] {
        let mut code = String::from("#![allow(unused_imports)]\n");
        // A qualified path may compile even when another module leaks a
        // different type with the same name through a backend glob (#159).
        let mut together = String::from("mod together {\n");
        let mut previous = "";
        let mut n = 0;
        for e in rows.iter().filter(|e| full || e.source == "core") {
            code.push_str(&format!("use sklearn_rust::{}::{};\n", e.module, e.name));
            if previous != e.module {
                together.push_str(&format!("use sklearn_rust::{}::*;\n", e.module));
                previous = &e.module;
            }
            together.push_str(&format!("use self::{} as _;\n", e.name));
            n += 1;
        }
        code.push_str(&together);
        code.push_str("}\n");
        super::external(&code, full, false)?;
        println!(
            "Compiled {n} {} paths individually and together",
            if full { "full" } else { "core" }
        );
    }
    if write {
        fs::write(INDEX, format!("[\n{}\n]\n", lines.join(",\n")))?;
    } else {
        ensure!(!changed, "stale inventory: run cargo xtask catalog --write");
    }
    Ok(())
}
