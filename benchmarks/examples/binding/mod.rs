//! Import one frozen wrapper in an isolated package. The other Python
//! sources and the built extension are common to both sides of a pair.
use anyhow::{Result, ensure};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use sklearn_bench::{builds::hex, packages};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn with_module<T>(
    extension: &Path,
    module: &str,
    wrapper: &[u8],
    run: impl FnOnce(Python<'_>, Bound<'_, PyModule>, String) -> Result<T>,
) -> Result<T> {
    let root = tempfile::tempdir_in("target")?;
    let package = root.path().canonicalize()?.join("sklearn_rust");
    fs::create_dir(&package)?;
    let mut shared = Sha256::new();
    let mut sources = fs::read_dir("python/sklearn_rust")?.collect::<std::io::Result<Vec<_>>>()?;
    sources.sort_by_key(|s| s.file_name());
    for source in sources {
        let name = source.file_name();
        if !source.path().extension().is_some_and(|ext| ext == "py") || name == module {
            continue;
        }
        let bytes = fs::read(source.path())?;
        shared.update(name.as_encoded_bytes());
        shared.update(&bytes);
        fs::write(package.join(name), bytes)?;
    }
    fs::write(package.join(module), wrapper)?;
    let bytes = fs::read(extension)?;
    shared.update(&bytes);
    fs::write(
        package.join(if cfg!(windows) {
            "_native.pyd"
        } else {
            "_native.so"
        }),
        bytes,
    )?;
    Python::initialize();
    Python::attach(|py| {
        let path = py.import("sys")?.getattr("path")?;
        for dir in [packages(), root.path().to_owned()] {
            path.call_method1("insert", (0, dir.canonicalize()?.to_string_lossy()))?;
        }
        let lib = py.import("sklearn_rust")?;
        ensure!(
            lib.getattr("__file__")?
                .extract::<PathBuf>()?
                .starts_with(&package)
        );
        run(py, lib, hex(shared))
    })
}
