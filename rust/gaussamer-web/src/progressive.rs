//! Loading of progressive `.pspz` scenes.

use gaussamer_viewer::{BenchSpec, IoTimings, SceneOp, SceneUpdate, run_app_with_options};
use pspz::{CompactEvent, StreamingDecoder};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{ReadableStreamDefaultReader, Response};
use web_time::{Duration, Instant};

use super::{log, read_chunk};

/// WebAssembly memory never shrinks, so the largest batch ever decoded sets the page's footprint.
const BATCH_SPLATS: usize = 1 << 17;
const MAX_PENDING: usize = 2;
/// The viewer stops drawing while its canvas is hidden, and loading must carry on without it.
const MAX_WAIT: Duration = Duration::from_millis(200);
const POLL_MS: i32 = 1;

/// Lets the viewer upload queued batches, so that decoded splats do not pile up.
///
/// Returns whether it caught up within `max_wait`.
async fn viewer_caught_up(scene_update: &SceneUpdate, max_wait: Duration) -> bool {
    let start = Instant::now();
    while scene_update.pending() >= MAX_PENDING {
        if start.elapsed() >= max_wait {
            return false;
        }
        let timeout = js_sys::Promise::new(&mut |resolve, _reject| {
            web_sys::window()
                .unwrap()
                .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, POLL_MS)
                .unwrap();
        });
        JsFuture::from(timeout).await.unwrap();
    }
    true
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
pub(super) async fn launch(
    resp: Response,
    transform: glam::Mat4,
    camera_pose: Option<gaussamer_io::CameraPose>,
    bench: Option<BenchSpec>,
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
    let pending = SceneUpdate::with_capacity(8);
    let pending_for_task = pending.clone();

    wasm_bindgen_futures::spawn_local(async move {
        let mut scratch: Vec<u8> = Vec::with_capacity(1 << 16);
        let mut decoder = StreamingDecoder::new();
        let mut bytes_received: u64 = 0;
        let mut num_points: usize = 0;
        let mut first_renderable_logged = false;
        let mut viewer_paused = false;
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
            for ev in decoder.extend_compact(chunk) {
                match ev {
                    CompactEvent::Header(h) => {
                        num_points = h.num_points;
                        log(&format!(
                            "gaussamer-web: progressive.header_ms={:.1} num_points={num_points}",
                            fetch_start.elapsed().as_secs_f64() * 1e3,
                        ));
                    }
                    CompactEvent::TierReady { index, tier } => {
                        let n = tier.count();
                        for mut gaussians in tier.batches(BATCH_SPLATS) {
                            if transform != glam::Mat4::IDENTITY {
                                gaussamer_io::apply_transform(&mut gaussians, &transform);
                            }
                            let max_wait = if viewer_paused {
                                Duration::ZERO
                            } else {
                                MAX_WAIT
                            };
                            viewer_paused = !viewer_caught_up(&pending_for_task, max_wait).await;
                            if first_renderable_logged {
                                pending_for_task.push(SceneOp::AppendTier(gaussians));
                                continue;
                            }
                            first_renderable_logged = true;
                            log(&format!(
                                "gaussamer-web: io.first_renderable_ms={:.1} progressive.tier0_splats={n} of {num_points} pre_viewer_ms={:.1}",
                                fetch_start.elapsed().as_secs_f64() * 1e3,
                                start.elapsed().as_secs_f64() * 1e3,
                            ));
                            pending_for_task.push(SceneOp::ReplaceWithCapacity {
                                gaussians,
                                capacity: num_points,
                            });
                        }
                        log(&format!(
                            "gaussamer-web: progressive.tier{index}_ms={:.1} tier_splats={n}",
                            fetch_start.elapsed().as_secs_f64() * 1e3,
                        ));
                    }
                }
            }
        }
        let done_ms = fetch_start.elapsed().as_secs_f64() * 1e3;
        vor::record_io(fetch_start.elapsed().as_nanos() as u64, bytes_received);
        log(&format!("gaussamer-web: progressive.done_ms={done_ms:.1}"));
    });

    let io = IoTimings::new();
    run_app_with_options(
        placeholder,
        transform.inverse(),
        io,
        bench,
        camera_pose,
        Some(pending),
    );
    Ok(())
}
