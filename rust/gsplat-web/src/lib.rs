#![cfg(target_arch = "wasm32")]

use gsplat_viewer::IoTimings;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_rayon::init_thread_pool;
use web_sys::Response;
use web_sys::console;
use web_time::Instant;

fn log(msg: &str) {
    console::log_1(&JsValue::from_str(msg));
}

// Re-export `init_thread_pool` under the conventional name `initThreadPool`
// so the bootstrap snippet wasm-bindgen-rayon generates is reachable from
// our generated JS. wasm-bindgen-rayon already does this internally, but
// being explicit makes the surface obvious in `web/pkg`.

/// Pool size to request from `wasm_bindgen_rayon::init_thread_pool`. We
/// cap at 8 — beyond that, contention on the small per-frame work tends to
/// hurt more than it helps, and the bench corpus (1-6M splats) fits inside
/// 8 cores. Always at least 2 so a single-core/hyperthread-disabled host
/// still gets *some* parallelism vs the sequential fallback.
fn target_pool_size(nav_concurrency: u32) -> usize {
    (nav_concurrency.max(2).min(8)) as usize
}

/// `?threads=<N>` URL-param override for `target_pool_size`. Used by the
/// browser A/B harness in `scratch/web-bench/` to compare threaded vs
/// near-sequential (`threads=1`) runs of the same bundle without
/// rebuilding. Returns `None` if the param is missing / malformed; the
/// caller falls back to `target_pool_size(hardware_concurrency)`.
fn threads_from_query(win: &web_sys::Window) -> Option<usize> {
    query_param_u32(win, "threads").map(|n| (n as usize).clamp(1, 16))
}

/// Bench mode: `?bench=1[&warmup=N][&timed=M]`. Drives a fixed orbit-yaw
/// trajectory inside `gsplat-viewer` and emits `bench.*` console.log lines
/// once the timed range completes. The defaults match `gsplat_viewer::BenchSpec`.
fn bench_from_query(win: &web_sys::Window) -> Option<gsplat_viewer::BenchSpec> {
    if query_param_u32(win, "bench")? == 0 {
        return None;
    }
    let mut spec = gsplat_viewer::BenchSpec::default();
    if let Some(w) = query_param_u32(win, "warmup") {
        spec.warmup = w;
    }
    if let Some(t) = query_param_u32(win, "timed") {
        spec.timed = t;
    }
    Some(spec)
}

fn query_param_u32(win: &web_sys::Window, key: &str) -> Option<u32> {
    let search = win.location().search().ok()?;
    let q = search.strip_prefix('?').unwrap_or(&search);
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return v.parse::<u32>().ok();
        }
    }
    None
}

#[wasm_bindgen(start)]
pub async fn start() -> Result<(), JsValue> {
    console_error_panic_hook::set_once();

    let win = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;

    // Spin up the rayon pool BEFORE any rayon work (parse + per-frame cull
    // + per-frame sort are all parallelized through it). Workers are spawned
    // as ES modules; they share the wasm linear memory via SharedArrayBuffer,
    // which requires the page be served cross-origin-isolated (COOP+COEP).
    // `gsplat-serve` already sets both headers.
    let nav = win.navigator();
    let pool_size = threads_from_query(&win)
        .unwrap_or_else(|| target_pool_size(nav.hardware_concurrency() as u32));
    let pool_start = Instant::now();
    JsFuture::from(init_thread_pool(pool_size)).await?;
    let pool_ms = pool_start.elapsed().as_secs_f64() * 1e3;
    let rayon_threads = rayon::current_num_threads();
    log(&format!(
        "gsplat-web: io.pool_size={pool_size} io.pool_init_ms={pool_ms:.1} io.rayon_num_threads={rayon_threads}"
    ));

    let scene_url = scene_url_from_query(&win).unwrap_or_else(|| "scene.ply".to_string());
    log(&format!("gsplat-web: fetching {scene_url}"));
    let start = Instant::now();

    // Fetch the file. `performance.now()` lives behind `web_time::Instant`,
    // so this includes the network RTT + the browser's body read.
    let fetch_start = Instant::now();
    let resp_value = JsFuture::from(win.fetch_with_str(&scene_url)).await?;
    let resp: Response = resp_value.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "fetch {scene_url} failed with status {}",
            resp.status()
        )));
    }
    let array_buffer = JsFuture::from(resp.array_buffer()?).await?;
    let bytes = js_sys::Uint8Array::new(&array_buffer).to_vec();
    let fetch_ns = fetch_start.elapsed().as_nanos() as u64;
    let fetch_ms = fetch_ns as f64 / 1e6;
    vor::record_io(fetch_ns, bytes.len() as u64);

    // Parse PLY/splat bytes into a `Gaussians`. Now parallelized over the
    // rayon thread pool we just initialized.
    let parse_start = Instant::now();
    let mut gaussians = gsplat_io::read_scene_bytes(&scene_url, &bytes);
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1e3;

    // Try fetching the matching `<scene>.transform.txt` sidecar. It carries
    // the rigid orientation transform applied to positions/rotations and an
    // optional `init_scale:` orbit-radius multiplier. Missing sidecar → no
    // transform, init_scale = 1.0 (the same as identity).
    let sidecar_url = format!("{scene_url}.transform.txt");
    let (transform, init_scale) = match fetch_sidecar(&win, &sidecar_url).await {
        Some(pose) => {
            log(&format!(
                "gsplat-web: io.sidecar={sidecar_url} transform={}, init_scale={:?}",
                if pose.transform == glam::Mat4::IDENTITY {
                    "identity"
                } else {
                    "non-identity"
                },
                pose.init_scale,
            ));
            if pose.transform != glam::Mat4::IDENTITY {
                gsplat_io::apply_transform(&mut gaussians, &pose.transform);
            }
            (pose.transform, pose.init_scale.unwrap_or(1.0))
        }
        None => {
            log(&format!(
                "gsplat-web: io.sidecar={sidecar_url} (missing or unparseable)"
            ));
            (glam::Mat4::IDENTITY, 1.0)
        }
    };

    let scene_file_bytes = bytes.len() as u64;
    let mut io = IoTimings::new();
    io.scene_file_bytes = Some(scene_file_bytes);
    io.fetch_ms = Some(fetch_ms);
    io.parse_ms = Some(parse_ms);

    // Console output is what a browser tester or perf bot has to work with —
    // log each measured stat on its own line in `io.<key>=<value>` form so
    // `grep` from a Playwright/console-capture script picks it up cleanly.
    let mbps = io.fetch_mb_per_s().unwrap_or(0.0);
    log(&format!(
        "gsplat-web: io.scene_file_mb={:.2}",
        scene_file_bytes as f64 / (1024.0 * 1024.0)
    ));
    log(&format!(
        "gsplat-web: io.fetch_ms={fetch_ms:.1} io.fetch_mb_per_s={mbps:.1}"
    ));
    log(&format!("gsplat-web: io.parse_ms={parse_ms:.1}"));
    log(&format!(
        "gsplat-web: parsed {} gaussians, sh_degree={}, total_pre_viewer_ms={:.1}",
        gaussians.count(),
        gaussians.sh_degree.get(),
        start.elapsed().as_secs_f64() * 1e3,
    ));

    // Forward the per-frame fetch/parse timings to the viewer's IO tab,
    // and the bench spec (if any) so `?bench=1` triggers the headless
    // fixed-orbit benchmark.
    let bench = bench_from_query(&win);
    if let Some(spec) = bench {
        log(&format!(
            "gsplat-web: bench.requested warmup={} timed={}",
            spec.warmup, spec.timed
        ));
    }
    gsplat_viewer::run_app_with_options(gaussians, transform.inverse(), io, bench, init_scale);
    Ok(())
}

/// Fetch and parse the sidecar at `url`. Returns `None` on any failure
/// (404, network error, parse failure) — callers fall through to the
/// identity transform + default `init_scale = 1.0`.
async fn fetch_sidecar(win: &web_sys::Window, url: &str) -> Option<gsplat_io::ScenePose> {
    let resp_value = JsFuture::from(win.fetch_with_str(url)).await.ok()?;
    let resp: Response = resp_value.dyn_into().ok()?;
    if !resp.ok() {
        return None;
    }
    let array_buffer = JsFuture::from(resp.array_buffer().ok()?).await.ok()?;
    let bytes = js_sys::Uint8Array::new(&array_buffer).to_vec();
    let text = std::str::from_utf8(&bytes).ok()?;
    gsplat_io::parse_pose_text(text)
}

fn scene_url_from_query(win: &web_sys::Window) -> Option<String> {
    let search = win.location().search().ok()?;
    let q = search.strip_prefix('?').unwrap_or(&search);
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "scene"
        {
            return Some(v.replace("%20", " "));
        }
    }
    None
}
