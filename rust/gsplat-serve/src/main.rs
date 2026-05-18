use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use tiny_http::{Header, Response, Server};

fn main() {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut port: u16 = 8000;
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        let a = &raw[i];
        if a == "--port" || a == "-p" {
            port = raw[i + 1].parse().unwrap();
            i += 2;
        } else if a == "-h" || a == "--help" {
            eprintln!("usage: gsplat-serve <dir>... [--port N]");
            eprintln!("  later <dir>s are searched for files not found in earlier <dir>s");
            std::process::exit(0);
        } else {
            dirs.push(PathBuf::from(a));
            i += 1;
        }
    }
    if dirs.is_empty() {
        dirs.push("web".into());
    }
    let dirs: Vec<PathBuf> = dirs.iter().map(|d| d.canonicalize().unwrap()).collect();

    let server = Server::http(("0.0.0.0", port)).unwrap();
    eprintln!("serving on http://localhost:{port}");
    for d in &dirs {
        eprintln!("  {}", d.display());
    }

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

        let hit = dirs.iter().find_map(|root| {
            let path = root.join(&rel);
            if !path.starts_with(root) {
                return None;
            }
            fs::read(&path).ok().map(|bytes| (path, bytes))
        });

        match hit {
            Some((path, bytes)) => {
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
            None => {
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
