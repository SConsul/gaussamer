use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use tiny_http::{Header, Response, Server};

fn main() {
    let mut args = env::args().skip(1);
    let dir: PathBuf = args.next().unwrap_or_else(|| "web".to_string()).into();
    let port: u16 = args
        .next()
        .unwrap_or_else(|| "8000".to_string())
        .parse()
        .unwrap();

    let dir = dir.canonicalize().unwrap();
    let server = Server::http(("0.0.0.0", port)).unwrap();
    eprintln!("serving {} on http://localhost:{port}", dir.display());

    for req in server.incoming_requests() {
        let rel: String = {
            let url = req.url().split('?').next().unwrap();
            let trimmed = url.trim_start_matches('/');
            if trimmed.is_empty() {
                "index.html"
            } else {
                trimmed
            }
            .to_string()
        };
        let path = dir.join(&rel);

        // Block path traversal.
        if !path.starts_with(&dir) {
            if let Err(e) = req.respond(Response::empty(403)) {
                eprintln!("respond 403: {e}");
            }
            continue;
        }

        match fs::read(&path) {
            Ok(bytes) => {
                let ct = Header::from_bytes(&b"Content-Type"[..], content_type(&path).as_bytes())
                    .unwrap();
                // COOP+COEP unlock SharedArrayBuffer for future rayon-on-wasm work.
                let coop =
                    Header::from_bytes(&b"Cross-Origin-Opener-Policy"[..], &b"same-origin"[..])
                        .unwrap();
                let coep =
                    Header::from_bytes(&b"Cross-Origin-Embedder-Policy"[..], &b"require-corp"[..])
                        .unwrap();
                let resp = Response::from_data(bytes)
                    .with_header(ct)
                    .with_header(coop)
                    .with_header(coep);
                if let Err(e) = req.respond(resp) {
                    eprintln!("respond 200 {rel}: {e}");
                }
            }
            Err(_) => {
                eprintln!("404 {rel}");
                if let Err(e) = req.respond(Response::empty(404)) {
                    eprintln!("respond 404: {e}");
                }
            }
        }
    }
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
