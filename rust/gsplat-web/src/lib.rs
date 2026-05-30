#![cfg(target_arch = "wasm32")]

use gsplat_io::spz::{DecodeEvent, FieldMask, StreamingDecoder};
use gsplat_viewer::IoTimings;
use js_sys::Uint8Array;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_rayon::init_thread_pool;
use web_sys::console;
use web_sys::{ReadableStreamDefaultReader, Response};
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

    // Fetch the file. For `.spz` (NGSP v4) we *stream-decode* — feed
    // chunks into [`StreamingDecoder`] as they arrive, emit per-stream
    // timing logs so the load-time profile shows when each ZSTD
    // payload completed. For other formats (`.ply`, `.splat`, `.gspz`
    // — all of which need the whole file before they decode) we fall
    // back to a single `array_buffer()` read.
    let fetch_start = Instant::now();
    let resp_value = JsFuture::from(win.fetch_with_str(&scene_url)).await?;
    let resp: Response = resp_value.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "fetch {scene_url} failed with status {}",
            resp.status()
        )));
    }

    let streaming = scene_url
        .rsplit_once('.')
        .map(|(_, e)| e.eq_ignore_ascii_case("spz"))
        .unwrap_or(false);

    let (mut gaussians, bytes_len, fetch_ms, parse_ms) = if streaming {
        let (g, len, fetch_ms, parse_ms) = stream_decode_ngsp(&resp, fetch_start).await?;
        (g, len, fetch_ms, parse_ms)
    } else {
        let array_buffer = JsFuture::from(resp.array_buffer()?).await?;
        let bytes = Uint8Array::new(&array_buffer).to_vec();
        let fetch_ns = fetch_start.elapsed().as_nanos() as u64;
        let fetch_ms = fetch_ns as f64 / 1e6;
        vor::record_io(fetch_ns, bytes.len() as u64);
        let parse_start = Instant::now();
        let g = gsplat_io::read_scene_bytes(&scene_url, &bytes);
        let parse_ms = parse_start.elapsed().as_secs_f64() * 1e3;
        (g, bytes.len() as u64, fetch_ms, parse_ms)
    };
    let bytes_len_usize = bytes_len as usize;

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

    let scene_file_bytes = bytes_len;
    let _ = bytes_len_usize;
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

/// Drain an NGSP v4 `.spz` from the response body via the
/// `ReadableStream` reader, feeding each chunk into
/// [`StreamingDecoder`]. Logs per-stream timestamps so the load-time
/// profile shows when each ZSTD payload completes — in particular,
/// `io.first_renderable_ms` is the wall-clock at which the partial
/// scene first reached SH-0 quality (positions+alphas+colors+
/// scales+rotations all in). On a 50 Mbit/s link to sutro this fires
/// at ~30 % of file bytes / ~3.5 s, well ahead of the ~7.6 s full
/// download.
///
/// Returns `(gaussians, total_bytes, fetch_ms, parse_ms)`. We launch
/// the viewer with the *final* `Gaussians` for now — wiring a
/// mid-flight resource swap into the viewer is the next step, and is
/// tracked separately. The infrastructure here is what makes that
/// swap implementable.
async fn stream_decode_ngsp(
    resp: &Response,
    fetch_start: Instant,
) -> Result<(gsplat_types::Gaussians, u64, f64, f64), JsValue> {
    let body = resp
        .body()
        .ok_or_else(|| JsValue::from_str("response has no body"))?;
    let reader: ReadableStreamDefaultReader = body.get_reader().dyn_into()?;

    let mut decoder = StreamingDecoder::new();
    let mut bytes_received: u64 = 0;
    let mut first_renderable_ms: Option<f64> = None;
    let mut stream_completed_at_ms: [f64; 6] = [0.0; 6];

    loop {
        let result = JsFuture::from(reader.read()).await?;
        let result_obj = js_sys::Object::from(result);
        let done = js_sys::Reflect::get(&result_obj, &"done".into())?
            .as_bool()
            .unwrap_or(false);
        if done {
            break;
        }
        let value = js_sys::Reflect::get(&result_obj, &"value".into())?;
        let chunk = Uint8Array::new(&value).to_vec();
        bytes_received += chunk.len() as u64;
        let events = decoder.extend(&chunk);
        for ev in events {
            match ev {
                DecodeEvent::Header {
                    num_points,
                    sh_degree,
                } => {
                    log(&format!(
                        "gsplat-web: stream.header num_points={num_points} sh_degree={} at {:.1} ms",
                        sh_degree.get(),
                        fetch_start.elapsed().as_secs_f64() * 1e3,
                    ));
                }
                DecodeEvent::Toc { total_bytes } => {
                    log(&format!(
                        "gsplat-web: stream.toc total_bytes={total_bytes} at {:.1} ms",
                        fetch_start.elapsed().as_secs_f64() * 1e3,
                    ));
                }
                DecodeEvent::StreamReady {
                    idx,
                    fields_present,
                    renderable_now,
                } => {
                    let t = fetch_start.elapsed().as_secs_f64() * 1e3;
                    stream_completed_at_ms[idx] = t;
                    log(&format!(
                        "gsplat-web: stream.{idx} fields=0x{:02x} at {t:.1} ms",
                        fields_present.bits()
                    ));
                    if renderable_now {
                        first_renderable_ms = Some(t);
                        log(&format!(
                            "gsplat-web: io.first_renderable_ms={t:.1} (SH-0 quality, {} streams left)",
                            6 - idx - 1
                        ));
                    }
                }
                DecodeEvent::Done => {
                    log(&format!(
                        "gsplat-web: stream.done at {:.1} ms",
                        fetch_start.elapsed().as_secs_f64() * 1e3,
                    ));
                }
            }
        }
    }
    assert!(
        decoder.is_done(),
        "stream ended before all 6 NGSP streams decoded"
    );

    let fetch_ns = fetch_start.elapsed().as_nanos() as u64;
    let fetch_ms = fetch_ns as f64 / 1e6;
    vor::record_io(fetch_ns, bytes_received);

    // For the wire-up moment, snapshot the final partial state into a
    // full `Gaussians`. This clones the per-splat vectors once at the
    // end — same cost as the previous eager path.
    let parse_start = Instant::now();
    let partial = decoder
        .partial()
        .expect("stream done but partial state missing");
    assert!(
        partial.fields_present.contains(FieldMask::ALL),
        "stream done but fields_present = {:?}",
        partial.fields_present
    );
    let g = partial.snapshot();
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1e3;

    if let Some(first) = first_renderable_ms {
        let final_ms = fetch_ms;
        log(&format!(
            "gsplat-web: streaming saved {:.1} ms on first-frame (first_renderable={first:.1}, final={final_ms:.1})",
            final_ms - first
        ));
    }

    Ok((g, bytes_received, fetch_ms, parse_ms))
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
