use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use clap::Parser;
use flate2::Compression;
use flate2::write::GzEncoder;
use tiny_http::{Header, Response, Server};

#[derive(Parser)]
#[command(about = "Serve gaussamer-web + a single scene file over HTTP.")]
struct Cli {
    /// Path to the scene (.ply or .splat). Served at /<filename>.
    scene: PathBuf,

    /// TCP port.
    #[arg(short, long, default_value_t = 8000)]
    port: u16,

    /// Override the web/ static directory (default: <gaussamer-serve>/../../web).
    #[arg(long)]
    web: Option<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    let scene_path = cli.scene.canonicalize().unwrap();
    let scene_name = scene_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let web_dir = cli
        .web
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("web")
        })
        .canonicalize()
        .unwrap();

    let server = Server::http(("0.0.0.0", cli.port)).unwrap();
    eprintln!("scene: {}", scene_path.display());
    eprintln!("web:   {}", web_dir.display());
    eprintln!("open:  http://localhost:{}/", cli.port);

    for req in server.incoming_requests() {
        let raw_url = req.url().to_string();
        let (path_part, has_query) = match raw_url.split_once('?') {
            Some((p, _)) => (p, true),
            None => (raw_url.as_str(), false),
        };

        // Bare "/" with no scene query → redirect to /?scene=<scene_name>.
        if path_part == "/" && !has_query {
            let location = format!("/?scene={scene_name}");
            let resp = Response::empty(302)
                .with_header(Header::from_bytes(&b"Location"[..], location.as_bytes()).unwrap());
            if let Err(e) = req.respond(resp) {
                eprintln!("respond 302: {e}");
            }
            continue;
        }

        let rel = {
            let trimmed = path_part.trim_start_matches('/');
            if trimmed.is_empty() {
                "index.html"
            } else {
                trimmed
            }
        };

        // The scene file lives wherever the user pointed us. Anything else in
        // the same directory is also accessible (useful when benching multiple
        // scenes in one serve session) — fall back to the web dir for the JS
        // / wasm bundle.
        let scene_dir = scene_path.parent().unwrap();
        let resolved: Option<PathBuf> = if rel == scene_name {
            Some(scene_path.clone())
        } else {
            let sibling = scene_dir.join(rel);
            if sibling.starts_with(scene_dir) && sibling.is_file() {
                Some(sibling)
            } else {
                let candidate = web_dir.join(rel);
                if candidate.starts_with(&web_dir) && candidate.is_file() {
                    Some(candidate)
                } else {
                    None
                }
            }
        };

        match resolved {
            Some(path) => match fs::read(&path) {
                Ok(bytes) => respond(req, &path, bytes),
                Err(e) => {
                    eprintln!("read {}: {e}", path.display());
                    if let Err(e) = req.respond(Response::empty(500)) {
                        eprintln!("respond 500: {e}");
                    }
                }
            },
            None => {
                eprintln!("404 {rel}");
                if let Err(e) = req.respond(Response::empty(404)) {
                    eprintln!("respond 404: {e}");
                }
            }
        }
    }
}

fn respond(req: tiny_http::Request, path: &Path, bytes: Vec<u8>) {
    let ct = Header::from_bytes(&b"Content-Type"[..], content_type(path).as_bytes()).unwrap();
    // COOP+COEP unlock SharedArrayBuffer for future rayon-on-wasm work.
    let coop = Header::from_bytes(&b"Cross-Origin-Opener-Policy"[..], &b"same-origin"[..]).unwrap();
    let coep =
        Header::from_bytes(&b"Cross-Origin-Embedder-Policy"[..], &b"require-corp"[..]).unwrap();

    // gzip the text/wasm assets when the client offers it — mirrors what a
    // production CDN does. The 6.7 MiB wasm bundle drops to ~2 MiB over the
    // wire, the biggest single cut to cold first-frame on a throttled link.
    // Scene files (.spz/.ply/.splat) are already compressed, so skip them.
    let gzip = compressible(path) && accepts_gzip(&req);
    let body = if gzip { gzip_bytes(&bytes) } else { bytes };
    let mut resp = Response::from_data(body)
        .with_header(ct)
        .with_header(coop)
        .with_header(coep);
    if gzip {
        resp =
            resp.with_header(Header::from_bytes(&b"Content-Encoding"[..], &b"gzip"[..]).unwrap());
    }
    if let Err(e) = req.respond(resp) {
        eprintln!("respond 200 {}: {e}", path.display());
    }
}

fn accepts_gzip(req: &tiny_http::Request) -> bool {
    req.headers()
        .iter()
        .any(|h| h.field.equiv("Accept-Encoding") && h.value.as_str().contains("gzip"))
}

fn compressible(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("css" | "html" | "js" | "json" | "wasm")
    )
}

fn gzip_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(bytes).unwrap();
    enc.finish().unwrap()
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("css") => "text/css; charset=utf-8",
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "application/javascript",
        Some("json") => "application/json",
        Some("ply") => "application/octet-stream",
        Some("splat") => "application/octet-stream",
        Some("wasm") => "application/wasm",
        _other => "application/octet-stream",
    }
}
