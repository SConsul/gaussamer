#![cfg(target_arch = "wasm32")]

use gaussamer_viewer::IoTimings;
use js_sys::Uint8Array;
use spz4::{DecodeEvent, FieldMask, StreamingDecoder};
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
/// trajectory inside `gaussamer-viewer` and emits `bench.*` console.log lines
/// once the timed range completes. The defaults match `gaussamer_viewer::BenchSpec`.
fn bench_from_query(win: &web_sys::Window) -> Option<gaussamer_viewer::BenchSpec> {
    if query_param_u32(win, "bench")? == 0 {
        return None;
    }
    let mut spec = gaussamer_viewer::BenchSpec::default();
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

    // wasm-bindgen-rayon spawns its worker pool by re-instantiating this
    // same wasm module inside dedicated workers; each worker's init still
    // runs `#[wasm_bindgen(start)]`. In a worker `web_sys::window()` is
    // None, and there's nothing here for a worker to do — the actual
    // worker entry point is `wbg_rayon_start_worker`, which
    // `workerHelpers.js` calls right after this returns. Returning an
    // error here makes the worker's async-start Promise reject; Chrome's
    // rayon spinlock takes over before the microtask queue processes the
    // rejection so nothing shows, but Safari 26 fires the rejection first
    // — killing the worker before it can postMessage('ready'), so the
    // main thread hangs forever in `Promise.all(workers…'ready')`. Return
    // Ok early instead so the worker cleanly proceeds into
    // `wbg_rayon_start_worker`.
    let Some(win) = web_sys::window() else {
        return Ok(());
    };

    // Spin up the rayon pool BEFORE any rayon work (parse + per-frame cull
    // + per-frame sort are all parallelized through it). Workers are spawned
    // as ES modules; they share the wasm linear memory via SharedArrayBuffer,
    // which requires the page be served cross-origin-isolated (COOP+COEP).
    // `gaussamer-serve` already sets both headers; hosts that can't (GitHub
    // Pages) rely on a service-worker shim that only controls the page from
    // the SECOND load onward. On a non-isolated first visit, skip the pool
    // and run rayon in its sequential fallback instead of dying in
    // `initThreadPool` — decode is slower, rendering is unaffected (GPU
    // cull+sort path is thread-independent).
    let isolated =
        js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("crossOriginIsolated"))
            .map(|v| v.as_bool() == Some(true))?;

    // Safari 26.2 hangs inside wasm-bindgen-rayon's pool init — even with
    // pool_size=1, the worker posts 'ready' but the rayon channel handshake
    // (Atomics.wait/notify over shared memory) never completes on Safari's
    // WebKit build. Chrome/WebKit-trunk are unaffected. Skip the pool on
    // Safari and run rayon's sequential fallback — decode is slower but
    // rendering (GPU cull+sort path) is thread-independent.
    //
    // Detection: real Safari's UA is `... Version/26.x Safari/...` with no
    // `Chrome/` or `Chromium/` token. Chrome-on-macOS carries `Chrome/`;
    // Safari Technology Preview (which we do want threads for) carries
    // `Safari/605...` too, so we key on the `Version/` product token that
    // ships in shipping Safari only.
    let is_shipping_safari = win
        .navigator()
        .user_agent()
        .map(|ua| {
            ua.contains("Version/")
                && ua.contains("Safari/")
                && !ua.contains("Chrome/")
                && !ua.contains("Chromium/")
        })
        .unwrap_or(false);

    if isolated && !is_shipping_safari {
        let nav = win.navigator();
        let pool_size = threads_from_query(&win)
            .unwrap_or_else(|| target_pool_size(nav.hardware_concurrency() as u32));
        let pool_start = Instant::now();
        JsFuture::from(init_thread_pool(pool_size)).await?;
        let pool_ms = pool_start.elapsed().as_secs_f64() * 1e3;
        let rayon_threads = rayon::current_num_threads();
        log(&format!(
            "gaussamer-web: io.pool_size={pool_size} io.pool_init_ms={pool_ms:.1} io.rayon_num_threads={rayon_threads}"
        ));
    } else if is_shipping_safari {
        log(
            "gaussamer-web: shipping Safari detected — skipping rayon pool (Safari 26.2 hangs in wasm-bindgen-rayon Atomics.wait); rendering runs single-threaded",
        );
    } else {
        log(
            "gaussamer-web: not crossOriginIsolated (COOP/COEP absent — first visit before the isolation service worker activates?); running single-threaded",
        );
    }

    let scene_url = scene_url_from_query(&win).unwrap_or_else(|| "scene.ply".to_string());
    let start = Instant::now();

    // Fetch the sidecar first — it's a few hundred bytes, and the
    // transform + camera pose it carries are needed before we can
    // launch the viewer.
    let sidecar_url = format!("{scene_url}.transform.txt");
    let (transform, camera_pose) = match fetch_sidecar(&win, &sidecar_url).await {
        Some(pose) => {
            log(&format!(
                "gaussamer-web: io.sidecar={sidecar_url} transform={}, camera={:?}",
                if pose.t_standard_dataset == glam::Mat4::IDENTITY {
                    "identity"
                } else {
                    "non-identity"
                },
                pose.camera,
            ));
            (pose.t_standard_dataset, pose.camera)
        }
        None => {
            log(&format!(
                "gaussamer-web: io.sidecar={sidecar_url} (missing or unparseable)"
            ));
            (glam::Mat4::IDENTITY, None)
        }
    };

    log(&format!("gaussamer-web: fetching {scene_url}"));
    let fetch_start = Instant::now();
    let resp_value = JsFuture::from(win.fetch_with_str(&scene_url)).await?;
    let resp: Response = resp_value.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "fetch {scene_url} failed with status {}",
            resp.status()
        )));
    }

    let ext = scene_url
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase());
    let progressive = ext.as_deref() == Some("pspz");
    let streaming = ext.as_deref() == Some("spz");

    let bench = bench_from_query(&win);
    if let Some(spec) = bench {
        log(&format!(
            "gaussamer-web: bench.requested warmup={} timed={}",
            spec.warmup, spec.timed
        ));
    }

    if progressive {
        launch_progressive(resp, transform, camera_pose, bench, fetch_start, start).await?;
    } else if streaming {
        launch_streaming(resp, transform, camera_pose, bench, fetch_start, start).await?;
    } else {
        launch_eager(
            &resp,
            &scene_url,
            transform,
            camera_pose,
            bench,
            fetch_start,
            start,
        )
        .await?;
    }
    Ok(())
}

/// Stream an NGSP v4 `.spz` with progressive refinement:
///
/// 1. Drain network chunks into [`StreamingDecoder`] until the COARSE
///    threshold (positions + alphas + colors + scales — NOT rotations)
///    is met. Rotations are the largest, least-compressible SH-0 stream
///    and arrive last, so skipping them gets a frame on glass sooner;
///    splats render as identity-oriented (axis-aligned) ellipsoids.
/// 2. Snapshot that coarse scene, apply the sidecar transform, launch
///    the viewer with a [`SceneUpdate`] queue it drains each frame.
/// 3. Spawn a continuation that keeps reading and pushes two refinements
///    through the queue, in order:
///    * swap 1 — real rotations (still SH-0, full rebuild): fires as
///      soon as the rotations stream lands, correcting orientation
///      ~one SH-stream-download before full quality.
///    * swap 2 — SH-rest (SH-0 → SH-3, fast sh_rest-only swap): the
///      view-dependent shading pops in once the last stream decodes.
///
/// On a 50 Mbit/s home link to sutro the coarse frame lands ~3.3 s in
/// (vs ~7.6 s for the whole file); rotations correct ~0.3 s later; full
/// SH-3 lands once the SH stream finishes downloading.
async fn launch_streaming(
    resp: Response,
    transform: glam::Mat4,
    camera_pose: Option<gaussamer_io::CameraPose>,
    bench: Option<gaussamer_viewer::BenchSpec>,
    fetch_start: Instant,
    start: Instant,
) -> Result<(), JsValue> {
    let body = resp
        .body()
        .ok_or_else(|| JsValue::from_str("response has no body"))?;
    let reader: ReadableStreamDefaultReader = body.get_reader().dyn_into()?;

    let mut decoder = StreamingDecoder::new();
    let mut bytes_received: u64 = 0;
    let mut first_renderable_ms: Option<f64> = None;
    // Reusable scratch buffer for the JS Uint8Array → wasm linear-memory
    // copy. Avoids a `Vec::with_capacity + grow` cycle per chunk; the
    // browser hands us ~16-64 KB chunks at a time and we'd otherwise
    // hit the allocator hundreds of times for a sutro-class file.
    let mut scratch: Vec<u8> = Vec::with_capacity(1 << 16);

    // Phase 1: drain until SH-0 fields are all in.
    while first_renderable_ms.is_none() {
        let result = JsFuture::from(reader.read()).await?;
        let result_obj = js_sys::Object::from(result);
        let done = js_sys::Reflect::get(&result_obj, &"done".into())?
            .as_bool()
            .unwrap_or(false);
        if done {
            return Err(JsValue::from_str(
                "stream ended before first-renderable threshold",
            ));
        }
        let value = js_sys::Reflect::get(&result_obj, &"value".into())?;
        let chunk = copy_uint8_array_into(&value, &mut scratch);
        bytes_received += chunk.len() as u64;
        for ev in decoder.extend(chunk) {
            log_event(ev, fetch_start);
            if let DecodeEvent::StreamReady {
                renderable_now: true,
                ..
            } = ev
            {
                first_renderable_ms = Some(fetch_start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }

    // Snapshot the SH-0 partial. Clone of the per-splat vectors —
    // ~25 MB for sutro — paid once, well-amortised against the
    // download time the streaming pipeline saved.
    let parse_start = Instant::now();
    let partial = decoder
        .partial()
        .expect("first_renderable but no partial state");
    assert!(
        partial.fields_present.contains(FieldMask::COARSE),
        "first_renderable fired but fields_present = {:?}",
        partial.fields_present
    );
    let mut partial_g = partial.snapshot_sh0_only();
    let snapshot_ms = parse_start.elapsed().as_secs_f64() * 1e3;
    let transform_start = Instant::now();
    if transform != glam::Mat4::IDENTITY {
        gaussamer_io::apply_transform(&mut partial_g, &transform);
    }
    let transform_ms = transform_start.elapsed().as_secs_f64() * 1e3;
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1e3;
    log(&format!(
        "gaussamer-web: phase1.snapshot_ms={snapshot_ms:.1} phase1.transform_ms={transform_ms:.1}"
    ));

    let bytes_so_far = bytes_received;
    let mut io = IoTimings::new();
    io.scene_file_bytes = Some(bytes_so_far);
    io.fetch_ms = first_renderable_ms;
    io.parse_ms = Some(parse_ms);
    log(&format!(
        "gaussamer-web: io.first_renderable_ms={:.1} bytes_so_far={bytes_so_far} pre_viewer_ms={:.1}",
        first_renderable_ms.unwrap_or(0.0),
        start.elapsed().as_secs_f64() * 1e3,
    ));
    log(&format!(
        "gaussamer-web: parsed {} gaussians (SH-0 partial), sh_degree={}",
        partial_g.count(),
        partial_g.sh_degree.get(),
    ));

    // Hand off the producer-side of the channel to the spawned task;
    // the viewer keeps the consumer-side and drains it per frame.
    let pending = gaussamer_viewer::SceneUpdate::new();
    let pending_for_task = pending.clone();

    // Move the coarse SH-0 fields (rotations are still identity) out of
    // the decoder now. Phase 2 reads the remaining two streams —
    // rotations then SH-rest — and pushes two updates:
    //   swap 1: real rotations (SH-0, full rebuild — upgrades the
    //           identity-rotation coarse frame to correct orientation),
    //   swap 2: SH-rest (SH-0 → SH-3, fast sh_rest-only swap).
    let (rot_compressed_size, rot_uncompressed_size) = decoder
        .rotation_stream_size()
        .expect("decoder past header/toc but no rotations TOC entry");
    let (sh_rest_compressed_size, sh_rest_uncompressed_size) = decoder
        .sh_rest_stream_size()
        .expect("decoder past header/toc but no SH-rest TOC entry");
    let (partial, tail_prefix) = decoder
        .take_partial()
        .expect("decoder past FIRST RENDERABLE but no partial");
    let num_points = partial.num_points;
    let sh_degree_full = gaussamer_types::ShDegree::new(3);
    // The coarse frame already shows these (rotations identity until
    // swap 1). Cloned into swap 1; moved into swap 2.
    let (opacity, positions, scale, sh_dc) = (
        partial.opacity,
        partial.positions,
        partial.scale,
        partial.sh_dc,
    );

    wasm_bindgen_futures::spawn_local(async move {
        let tail_target = rot_compressed_size + sh_rest_compressed_size;
        // Phase 1's last chunk may have spilled the start of the
        // rotations stream into the decoder's stream_buf; `take_partial`
        // returned it. Accumulate the whole tail (rotations ++ SH) into
        // one buffer and slice each stream out by its TOC offset.
        let mut tail: Vec<u8> = Vec::with_capacity(tail_target);
        tail.extend_from_slice(&tail_prefix);
        let mut scratch = scratch;
        // Swap 1 decodes rotations on a worker; it hands them back here
        // so swap 2's full `Gaussians` carries the real orientation too
        // (the viewer's sh_rest-only fast path ignores rotation, but
        // keeping `state.gaussians` self-consistent avoids a latent bug
        // if anything later triggers a full rebuild).
        let (rot_back_tx, rot_back_rx) = futures_channel::oneshot::channel::<Vec<[f32; 4]>>();
        let mut rot_back_tx = Some(rot_back_tx);
        let mut rotation_dispatched = false;
        loop {
            // Swap 1 fires as soon as the rotations stream is fully here,
            // without waiting for SH — the coarse frame's wrong
            // orientations are corrected ~one SH-stream-download early.
            // Dispatched as an INDEPENDENT task so the rotation decode +
            // rebuild never pause this read loop (keeping the SH stream
            // draining at full network rate behind it).
            if !rotation_dispatched && tail.len() >= rot_compressed_size {
                rotation_dispatched = true;
                let rot_ms = fetch_start.elapsed().as_secs_f64() * 1e3;
                let rot_bytes = tail[..rot_compressed_size].to_vec();
                let (opacity, positions, scale, sh_dc) = (
                    opacity.clone(),
                    positions.clone(),
                    scale.clone(),
                    sh_dc.clone(),
                );
                let pending_rot = pending_for_task.clone();
                let rot_back_tx = rot_back_tx.take().unwrap();
                wasm_bindgen_futures::spawn_local(async move {
                    let (tx, rx) = futures_channel::oneshot::channel::<(
                        gaussamer_types::Gaussians,
                        Vec<[f32; 4]>,
                    )>();
                    rayon::spawn(move || {
                        let rot = spz4::decode_rotations_stream(
                            &rot_bytes,
                            rot_uncompressed_size,
                            num_points,
                        );
                        let mut rot_g = gaussamer_types::Gaussians::new(
                            opacity,
                            positions,
                            rot.clone(),
                            scale,
                            sh_dc,
                            gaussamer_types::ShDegree::new(0),
                            Vec::new(),
                        );
                        if transform != glam::Mat4::IDENTITY {
                            gaussamer_io::apply_transform(&mut rot_g, &transform);
                        }
                        let _ = tx.send((rot_g, rot));
                    });
                    let Ok((rot_g, rot)) = rx.await else {
                        log("gaussamer-web: phase 2 rotations worker channel dropped");
                        return;
                    };
                    log(&format!(
                        "gaussamer-web: stream.4 (rotations) ready ~{rot_ms:.1} ms — swap 1 (orientation)"
                    ));
                    pending_rot.push(gaussamer_viewer::SceneOp::Replace(rot_g));
                    let _ = rot_back_tx.send(rot);
                });
            }
            if tail.len() >= tail_target {
                break;
            }
            let result = match JsFuture::from(reader.read()).await {
                Ok(v) => v,
                Err(e) => {
                    log(&format!("gaussamer-web: stream tail read error: {e:?}"));
                    return;
                }
            };
            let result_obj = js_sys::Object::from(result);
            let done = js_sys::Reflect::get(&result_obj, &"done".into())
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if done {
                if tail.len() < tail_target {
                    log(&format!(
                        "gaussamer-web: stream ended early: got {} of {tail_target} tail bytes",
                        tail.len()
                    ));
                    return;
                }
                break;
            }
            let value = match js_sys::Reflect::get(&result_obj, &"value".into()) {
                Ok(v) => v,
                Err(_) => return,
            };
            let chunk = copy_uint8_array_into(&value, &mut scratch);
            bytes_received += chunk.len() as u64;
            tail.extend_from_slice(chunk);
        }
        let stream_end_ms = fetch_start.elapsed().as_secs_f64() * 1e3;
        let fetch_ns = fetch_start.elapsed().as_nanos() as u64;
        let fetch_ms = fetch_ns as f64 / 1e6;
        vor::record_io(fetch_ns, bytes_received);
        // Rotations were dispatched mid-loop; by now the worker is long
        // done, so this resolves immediately (no network stall).
        let Ok(real_rotation) = rot_back_rx.await else {
            log("gaussamer-web: phase 2 rotation hand-back channel dropped");
            return;
        };
        let sh_rest_compressed = tail[rot_compressed_size..tail_target].to_vec();
        log(&format!(
            "gaussamer-web: stream.5 received at {stream_end_ms:.1} ms (compressed {} B) — dispatching decode to worker",
            sh_rest_compressed.len()
        ));

        // Swap 2: SH-rest on a worker. Main thread keeps rendering the
        // (now correctly oriented) SH-0 scene until this lands.
        let worker_start = Instant::now();
        let (tx, rx) = futures_channel::oneshot::channel::<gaussamer_types::Gaussians>();
        rayon::spawn(move || {
            let sh_rest = spz4::decode_sh_rest(
                &sh_rest_compressed,
                sh_rest_uncompressed_size,
                num_points,
                sh_degree_full,
            );
            let mut full_g = gaussamer_types::Gaussians::new(
                opacity,
                positions,
                real_rotation,
                scale,
                sh_dc,
                sh_degree_full,
                sh_rest,
            );
            if transform != glam::Mat4::IDENTITY {
                gaussamer_io::apply_transform(&mut full_g, &transform);
            }
            let _ = tx.send(full_g);
        });
        let Ok(full_g) = rx.await else {
            log("gaussamer-web: phase 2 worker channel dropped");
            return;
        };
        let worker_ms = worker_start.elapsed().as_secs_f64() * 1e3;
        log(&format!(
            "gaussamer-web: io.fetch_ms={fetch_ms:.1} io.scene_file_mb={:.2} phase2.worker_ms={worker_ms:.1} (full scene queued)",
            bytes_received as f64 / (1024.0 * 1024.0)
        ));
        pending_for_task.push(gaussamer_viewer::SceneOp::Replace(full_g));
    });

    // Hand the partial to the viewer NOW. `gaussamer-viewer` is
    // fire-and-forget on wasm — control returns to `start()` (which
    // ends) and the spawned task above keeps draining the network in
    // the background.
    gaussamer_viewer::run_app_with_options(
        partial_g,
        transform.inverse(),
        io,
        bench,
        camera_pose,
        Some(pending),
    );
    Ok(())
}

/// Read one network chunk into `scratch`. `Ok(None)` means the stream ended.
async fn read_chunk<'a>(
    reader: &ReadableStreamDefaultReader,
    scratch: &'a mut Vec<u8>,
) -> Result<Option<&'a [u8]>, JsValue> {
    let result = JsFuture::from(reader.read()).await?;
    let obj = js_sys::Object::from(result);
    let done = js_sys::Reflect::get(&obj, &"done".into())?
        .as_bool()
        .unwrap_or(false);
    if done {
        return Ok(None);
    }
    let value = js_sys::Reflect::get(&obj, &"value".into())?;
    Ok(Some(copy_uint8_array_into(&value, scratch)))
}

/// Stream an importance-ordered progressive `NGPR` (`.pspz`) scene.
///
/// The viewer opens **before** any tier decodes: an empty 1-splat
/// placeholder + a `SceneUpdate` queue lets `winit` create the canvas /
/// egui / TAB profiler as soon as the WebGPU device is ready, instead
/// of blocking on ZSTD decompression of tier 0 (which is hundreds of
/// milliseconds on Safari's single-threaded fallback). A background
/// task then drains the network stream and pushes:
///   * tier 0 as [`SceneOp::ReplaceWithCapacity`] — rebuilds GPU buffers
///     at the real `num_points` (learned from the pspz header),
///   * every later tier as [`SceneOp::AppendTier`] — cheap tail-appends
///     into the pre-sized buffers.
/// The progressive-JPEG analog: coarse whole scene fast, sharpening as
/// bytes arrive. [`pspz::StreamingDecoder`] overlaps each tier's ZSTD
/// decompression with its network arrival.
async fn launch_progressive(
    resp: Response,
    transform: glam::Mat4,
    camera_pose: Option<gaussamer_io::CameraPose>,
    bench: Option<gaussamer_viewer::BenchSpec>,
    fetch_start: Instant,
    start: Instant,
) -> Result<(), JsValue> {
    let body = resp
        .body()
        .ok_or_else(|| JsValue::from_str("response has no body"))?;
    let reader: ReadableStreamDefaultReader = body.get_reader().dyn_into()?;

    // Launch the viewer immediately with an 8-splat placeholder;
    // the background task below fills it in as tiers decode.
    // `with_capacity(8)` puts the initial resources on the capacity path
    // (8-splat buffers) so the first `ReplaceWithCapacity` swap has
    // matching resource shape and later `AppendTier`s just work. The
    // placeholder is the 8 corners of a unit cube around the origin, all
    // fully transparent — invisible but gives `Bbox` a non-degenerate
    // volume so both `Bbox::from_positions_robust` and the depth-range
    // assert in `cull_split_opt` pass during initial camera setup.
    let placeholder = {
        let mut positions = Vec::with_capacity(8);
        for i in 0..8u32 {
            positions.push(glam::Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            ));
        }
        gaussamer_types::Gaussians::new(
            vec![0.0; 8],
            positions,
            vec![[0.0, 0.0, 0.0, 1.0]; 8],
            vec![glam::Vec3::splat(-10.0); 8],
            vec![glam::Vec3::ZERO; 8],
            gaussamer_types::ShDegree::new(0),
            Vec::new(),
        )
    };
    let pending = gaussamer_viewer::SceneUpdate::with_capacity(8);
    let pending_for_task = pending.clone();

    wasm_bindgen_futures::spawn_local(async move {
        let mut scratch: Vec<u8> = Vec::with_capacity(1 << 16);
        let mut decoder = pspz::StreamingDecoder::new();
        let mut bytes_received: u64 = 0;
        let mut num_points: usize = 0;
        let mut first_renderable_logged = false;
        while !decoder.is_done() {
            let chunk = match read_chunk(&reader, &mut scratch).await {
                Ok(Some(c)) => c,
                Ok(None) => {
                    log("gaussamer-web: progressive stream ended early");
                    return;
                }
                Err(e) => {
                    log(&format!("gaussamer-web: progressive read error: {e:?}"));
                    return;
                }
            };
            bytes_received += chunk.len() as u64;
            for ev in decoder.extend(chunk) {
                match ev {
                    pspz::StreamEvent::Header(h) => {
                        num_points = h.num_points;
                        log(&format!(
                            "gaussamer-web: progressive.header_ms={:.1} num_points={num_points}",
                            fetch_start.elapsed().as_secs_f64() * 1e3,
                        ));
                    }
                    pspz::StreamEvent::TierReady {
                        index,
                        mut gaussians,
                    } => {
                        if transform != glam::Mat4::IDENTITY {
                            gaussamer_io::apply_transform(&mut gaussians, &transform);
                        }
                        let tm = fetch_start.elapsed().as_secs_f64() * 1e3;
                        let n = gaussians.count();
                        if index == 0 {
                            if !first_renderable_logged {
                                log(&format!(
                                    "gaussamer-web: io.first_renderable_ms={tm:.1} progressive.tier0_splats={n} of {num_points} pre_viewer_ms={:.1}",
                                    start.elapsed().as_secs_f64() * 1e3,
                                ));
                                first_renderable_logged = true;
                            }
                            pending_for_task.push(gaussamer_viewer::SceneOp::ReplaceWithCapacity {
                                gaussians,
                                capacity: num_points,
                            });
                        } else {
                            log(&format!(
                                "gaussamer-web: progressive.tier{index}_ms={tm:.1} tier_splats={n}"
                            ));
                            pending_for_task.push(gaussamer_viewer::SceneOp::AppendTier(gaussians));
                        }
                    }
                }
            }
        }
        let done_ms = fetch_start.elapsed().as_secs_f64() * 1e3;
        vor::record_io(fetch_start.elapsed().as_nanos() as u64, bytes_received);
        log(&format!("gaussamer-web: progressive.done_ms={done_ms:.1}"));
    });

    let io = IoTimings::new();
    gaussamer_viewer::run_app_with_options(
        placeholder,
        transform.inverse(),
        io,
        bench,
        camera_pose,
        Some(pending),
    );
    Ok(())
}

async fn launch_eager(
    resp: &Response,
    scene_url: &str,
    transform: glam::Mat4,
    camera_pose: Option<gaussamer_io::CameraPose>,
    bench: Option<gaussamer_viewer::BenchSpec>,
    fetch_start: Instant,
    start: Instant,
) -> Result<(), JsValue> {
    let array_buffer = JsFuture::from(resp.array_buffer()?).await?;
    let bytes = Uint8Array::new(&array_buffer).to_vec();
    let fetch_ns = fetch_start.elapsed().as_nanos() as u64;
    let fetch_ms = fetch_ns as f64 / 1e6;
    vor::record_io(fetch_ns, bytes.len() as u64);
    let parse_start = Instant::now();
    let mut gaussians = gaussamer_io::read_scene_bytes(scene_url, &bytes);
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1e3;

    if transform != glam::Mat4::IDENTITY {
        gaussamer_io::apply_transform(&mut gaussians, &transform);
    }

    let mut io = IoTimings::new();
    io.scene_file_bytes = Some(bytes.len() as u64);
    io.fetch_ms = Some(fetch_ms);
    io.parse_ms = Some(parse_ms);
    let mbps = io.fetch_mb_per_s().unwrap_or(0.0);
    log(&format!(
        "gaussamer-web: io.scene_file_mb={:.2}",
        bytes.len() as f64 / (1024.0 * 1024.0)
    ));
    log(&format!(
        "gaussamer-web: io.fetch_ms={fetch_ms:.1} io.fetch_mb_per_s={mbps:.1}"
    ));
    log(&format!("gaussamer-web: io.parse_ms={parse_ms:.1}"));
    log(&format!(
        "gaussamer-web: parsed {} gaussians, sh_degree={}, total_pre_viewer_ms={:.1}",
        gaussians.count(),
        gaussians.sh_degree.get(),
        start.elapsed().as_secs_f64() * 1e3,
    ));

    gaussamer_viewer::run_app_with_options(
        gaussians,
        transform.inverse(),
        io,
        bench,
        camera_pose,
        None,
    );
    Ok(())
}

/// Copy a `Uint8Array` (JS-side) into the caller-provided scratch
/// `Vec` (wasm linear memory), reusing the existing allocation when
/// possible. Returns a slice borrowed from `scratch` covering exactly
/// the chunk's bytes. The browser hands us many small chunks during a
/// streaming fetch; recycling one `Vec` avoids hundreds of allocations
/// per file.
fn copy_uint8_array_into<'a>(value: &JsValue, scratch: &'a mut Vec<u8>) -> &'a [u8] {
    let arr = Uint8Array::new(value);
    let len = arr.length() as usize;
    if scratch.capacity() < len {
        scratch.reserve(len - scratch.len());
    }
    // SAFETY: u8 has no Drop and we're about to overwrite every byte
    // via `copy_to`. Resize via `set_len` skips the bzero that
    // `Vec::resize` does, which is the whole point of the scratch
    // buffer.
    unsafe {
        scratch.set_len(len);
    }
    arr.copy_to(&mut scratch[..]);
    scratch.as_slice()
}

fn log_event(ev: DecodeEvent, fetch_start: Instant) {
    let t = fetch_start.elapsed().as_secs_f64() * 1e3;
    match ev {
        DecodeEvent::Header {
            num_points,
            sh_degree,
        } => log(&format!(
            "gaussamer-web: stream.header num_points={num_points} sh_degree={} at {t:.1} ms",
            sh_degree.get()
        )),
        DecodeEvent::Toc { total_bytes } => log(&format!(
            "gaussamer-web: stream.toc total_bytes={total_bytes} at {t:.1} ms"
        )),
        DecodeEvent::StreamReady {
            idx,
            fields_present,
            renderable_now,
        } => {
            let tag = if renderable_now {
                " (FIRST RENDERABLE)"
            } else {
                ""
            };
            log(&format!(
                "gaussamer-web: stream.{idx} fields=0x{:02x} at {t:.1} ms{tag}",
                fields_present.bits()
            ));
        }
        DecodeEvent::Done => log(&format!("gaussamer-web: stream.done at {t:.1} ms")),
    }
}

/// Fetch and parse the sidecar at `url`. Returns `None` on any failure
/// (404, network error, parse failure) — callers fall through to the
/// identity transform + default camera pose.
async fn fetch_sidecar(win: &web_sys::Window, url: &str) -> Option<gaussamer_io::ScenePose> {
    let resp_value = JsFuture::from(win.fetch_with_str(url)).await.ok()?;
    let resp: Response = resp_value.dyn_into().ok()?;
    if !resp.ok() {
        return None;
    }
    let array_buffer = JsFuture::from(resp.array_buffer().ok()?).await.ok()?;
    let bytes = js_sys::Uint8Array::new(&array_buffer).to_vec();
    let text = std::str::from_utf8(&bytes).ok()?;
    gaussamer_io::parse_pose_text(text)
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
