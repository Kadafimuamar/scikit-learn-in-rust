use anyhow::{Context, Result, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha512};
use std::{
    fs,
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    thread,
    time::Duration,
};

pub const SITE: &str = "target/site";

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let dest = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &dest)?;
        } else if entry.file_type()?.is_file() {
            fs::copy(entry.path(), dest)?;
        }
    }
    Ok(())
}

// Download only the pinned browser asset. Never run package install scripts.
fn three(out: &Path) -> Result<()> {
    let lock: serde_json::Value = serde_json::from_slice(&fs::read("package-lock.json")?)?;
    let pkg = &lock["packages"]["node_modules/three"];
    let version = pkg["version"]
        .as_str()
        .context("missing Three.js version")?;
    ensure!(
        version.split('.').all(|s| s.parse::<u32>().is_ok()),
        "invalid Three.js version"
    );
    let url = format!("https://registry.npmjs.org/three/-/three-{version}.tgz");
    ensure!(pkg["resolved"] == url, "unexpected Three.js registry");
    let cache = PathBuf::from(format!("target/three-{version}.tgz"));
    let bytes = if cache.is_file() {
        fs::read(&cache)?
    } else {
        let mut response = ureq::get(&url)
            .config()
            .timeout_global(Some(Duration::from_secs(45)))
            .build()
            .call()?;
        response
            .body_mut()
            .with_config()
            .limit(32 * 1024 * 1024)
            .read_to_vec()?
    };
    let digest = BASE64_STANDARD.encode(Sha512::digest(&bytes));
    ensure!(
        pkg["integrity"] == format!("sha512-{digest}"),
        "Three.js integrity check failed for {}",
        cache.display()
    );
    if !cache.exists() {
        fs::write(&cache, &bytes)?;
    }
    fs::create_dir_all(out)?;
    for f in tar::Archive::new(GzDecoder::new(bytes.as_slice())).entries()? {
        let mut f = f?;
        let path = f.path()?.into_owned();
        if matches!(
            path.to_str(),
            Some(
                "package/build/three.module.min.js"
                    | "package/build/three.core.min.js"
                    | "package/LICENSE"
            )
        ) {
            let mut dest = fs::File::create(out.join(path.file_name().unwrap()))?;
            io::copy(&mut f, &mut dest)?;
        }
    }
    for name in ["three.module.min.js", "three.core.min.js", "LICENSE"] {
        ensure!(out.join(name).is_file(), "missing Three.js file {name}");
    }
    Ok(())
}

pub fn stage() -> Result<()> {
    super::reliability::check(false)?;
    super::run(super::cargo().args([
        "doc",
        "--locked",
        "--quiet",
        "--features",
        "full",
        "--no-deps",
        "--target-dir",
        "target",
    ]))?;
    let build = tempfile::Builder::new()
        .prefix("stage-")
        .tempdir_in("target")?;
    let out = build.path();
    copy_tree(Path::new("docs"), out)?;
    three(&out.join("three"))?;
    super::notebooks::build(&out.join("notebooks"), false)?;
    for (name, example) in [
        ("forest", "forest_surface"),
        ("kernel", "kernel_surfaces"),
        ("imputation", "imputation_surface"),
        ("uncertainty", "uncertainty_surface"),
        ("rate", "rate_surface"),
        ("projection", "projection_surface"),
        ("cluster", "cluster_surfaces"),
        ("manifold", "manifold_surfaces"),
        ("paired", "paired_surfaces"),
        ("penalty", "penalty_surfaces"),
        ("robust", "robust_surfaces"),
        ("validation", "validation_surfaces"),
        ("online", "online_surfaces"),
        ("nonnegative", "nonnegative_surfaces"),
        ("sparse", "sparse_surfaces"),
        ("marginal", "marginal_surfaces"),
        ("feature", "feature_surfaces"),
    ] {
        let data = fs::File::create(out.join(format!("{name}-data.js")))?;
        super::run(
            super::cargo()
                .args(["run", "--locked", "--quiet", "--example", example])
                .stdout(Stdio::from(data)),
        )?;
    }
    copy_tree(Path::new("target/doc"), &out.join("api"))?;
    let rows = super::catalog::entries()?;
    for entry in &rows {
        let kind = if entry.name == "GenericUnivariateSelect" {
            "enum"
        } else {
            "struct"
        };
        let path = out
            .join("api/sklearn_rust")
            .join(&entry.module)
            .join(format!("{kind}.{}.html", entry.name));
        ensure!(
            path.is_file(),
            "missing documentation for {}",
            path.display()
        );
    }
    let live = Path::new(SITE);
    if live.exists() {
        fs::remove_dir_all(live)?;
    }
    fs::rename(out, live)?;
    println!("Staged {SITE} and checked {} Rust API links", rows.len());
    Ok(())
}

fn file(root: &Path, url: &str) -> Option<(fs::File, &'static str)> {
    let path = url.split('?').next()?.strip_prefix('/')?;
    let mut path = root.join(path);
    if path.is_dir() {
        path.push("index.html");
    }
    let path = path.canonicalize().ok()?;
    if !path.starts_with(root) || !path.is_file() {
        return None;
    }
    let mime = match path.extension()?.to_str()? {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css",
        "js" | "mjs" => "text/javascript",
        "json" => "application/json",
        "jsonl" => "application/x-ndjson",
        "txt" | "md" => "text/plain; charset=utf-8",
        "csv" => "text/csv; charset=utf-8",
        "ipynb" => "application/x-ipynb+json",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    };
    Some((fs::File::open(path).ok()?, mime))
}

/// Only bind loopback; tests request port zero to avoid colliding with a preview.
pub fn serve(port: u16) -> Result<String> {
    let root = Path::new(SITE)
        .canonicalize()
        .context("run cargo xtask site first")?;
    preview(root, port)
}

fn preview(root: PathBuf, port: u16) -> Result<String> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let addr = format!("http://{}/", listener.local_addr()?);
    // Accept directly on each worker. Queuing persistent connections in a
    // shared task pool can strand a module behind Chrome's idle sockets.
    let listener = Arc::new(listener);
    for _ in 0..12 {
        let listener = Arc::clone(&listener);
        let root = root.clone();
        thread::spawn(move || {
            for stream in listener.incoming().map_while(io::Result::ok) {
                let _ = respond(stream, &root);
            }
        });
    }
    Ok(addr)
}

// One bounded GET or HEAD per connection. A stalled reader or preconnect
// releases its worker even if the browser never sends another request.
fn respond(mut stream: TcpStream, root: &Path) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    let mut buf = [0; 16384];
    let mut len = 0;
    loop {
        let n = stream.read(&mut buf[len..])?;
        if n == 0 {
            return Ok(());
        }
        len += n;
        let mut headers = [httparse::EMPTY_HEADER; 64];
        let mut request = httparse::Request::new(&mut headers);
        if request.parse(&buf[..len])?.is_partial() {
            continue;
        }
        let head = match request.method {
            Some("GET") => false,
            Some("HEAD") => true,
            _ => {
                stream.write_all(b"HTTP/1.1 405 Method Not Allowed\r\nAllow: GET, HEAD\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
                return Ok(());
            }
        };
        let Some((mut body, mime)) = request.path.and_then(|url| file(root, url)) else {
            stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )?;
            return Ok(());
        };
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.metadata()?.len()
        )?;
        if !head {
            io::copy(&mut body, &mut stream)?;
        }
        return Ok(());
    }
}

#[test]
fn modules_load_while_other_connections_are_idle() -> Result<()> {
    let root = tempfile::tempdir()?;
    fs::write(root.path().join("viewer.js"), "export const ready = true;")?;
    let url = preview(root.path().canonicalize()?, 0)?;
    let addr = url.trim_start_matches("http://").trim_end_matches('/');
    let _idle = (0..6)
        .map(|_| TcpStream::connect(addr))
        .collect::<io::Result<Vec<_>>>()?;
    let mut client = TcpStream::connect(addr)?;
    client.set_read_timeout(Some(Duration::from_secs(2)))?;
    client.write_all(b"GET /viewer.js?v=1 HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let mut response = String::new();
    client.read_to_string(&mut response)?;
    ensure!(
        response.starts_with("HTTP/1.1 200 OK")
            && response.ends_with("\r\n\r\nexport const ready = true;"),
        "unexpected response {response}"
    );
    Ok(())
}
