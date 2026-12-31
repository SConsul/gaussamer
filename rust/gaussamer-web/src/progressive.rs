//! Loading of progressive `.pspz` scenes.

use std::cell::Cell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_channel::oneshot;
use gaussamer_render::{CompactBatch, CompactScene};
use gaussamer_types::Gaussians;
use gaussamer_viewer::{BenchSpec, IoTimings, SceneOp, SceneUpdate, run_app_with_options};
use pspz::{DecompressedTier, ProgHeader, TierPiece, TierSplitter};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{ReadableStreamDefaultReader, Response};
use web_time::{Duration, Instant};

use super::background::{TierJob, run};
use super::compact;
use super::{log, read_chunk};

/// WebAssembly memory never shrinks, so the largest batch ever decoded sets the page's footprint.
const BATCH_SPLATS: usize = 1 << 17;
/// Batches decoded ahead of the viewer.
const MAX_AHEAD: usize = 3;
/// Compressed bytes read ahead of the workers.
const MAX_BACKLOG: usize = 16 << 20;
const MAX_PENDING: usize = 4;
/// Decompressed bytes held for the viewer, unless a single tier is larger.
const MAX_DECOMPRESSED: usize = 64 << 20;
/// The viewer stops drawing while its canvas is hidden, and loading must carry on without it.
const MAX_WAIT: Duration = Duration::from_millis(200);
const POLL_MS: i32 = 1;

async fn sleep(ms: i32) {
    let timeout = js_sys::Promise::new(&mut |resolve, _reject| {
        web_sys::window()
            .unwrap()
            .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms)
            .unwrap();
    });
    JsFuture::from(timeout).await.unwrap();
}

/// Lets the viewer upload queued batches, so that decoded splats do not pile up.
///
/// Returns whether it caught up within `max_wait`.
async fn viewer_caught_up(scene_update: &SceneUpdate, max_wait: Duration) -> bool {
    let start = Instant::now();
    while scene_update.pending() >= MAX_PENDING {
        if start.elapsed() >= max_wait {
            return false;
        }
        sleep(POLL_MS).await;
    }
    true
}

fn ms_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/// Hands decoded batches to the viewer in file order.
struct Feeder {
    decompressed: Rc<Cell<usize>>,
    fetch_start: Instant,
    has_started: bool,
    header: Arc<ProgHeader>,
    scene_update: SceneUpdate,
    transform: glam::Mat4,
    viewer_paused: bool,
}

impl Feeder {
    async fn feed_tiers(mut self, tiers: Vec<oneshot::Receiver<DecompressedTier>>) {
        let compact_scene = self.compact_scene().await;
        for (index, tier) in tiers.into_iter().enumerate() {
            let tier = Arc::new(tier.await.unwrap());
            let count = tier.count();
            let mut starts = (0..count).step_by(BATCH_SPLATS);
            let mut batches = VecDeque::new();
            loop {
                while batches.len() < MAX_AHEAD
                    && let Some(start) = starts.next()
                {
                    let batch = Batch {
                        start,
                        tier: Arc::clone(&tier),
                        transform: self.transform,
                    };
                    batches.push_back(match &compact_scene {
                        Some(scene) => {
                            let sh_start = scene.sh_start(index);
                            run(move || SceneOp::AppendCompact(batch.pack(sh_start)))
                        }
                        None => run(move || SceneOp::AppendTier(batch.decode())),
                    });
                }
                let Some(batch) = batches.pop_front() else {
                    break;
                };
                let op = batch.await.unwrap();
                if !self.has_started {
                    self.has_started = true;
                    log(&format!(
                        "gaussamer-web: io.first_renderable_ms={:.1}",
                        ms_since(self.fetch_start),
                    ));
                    let preview = Batch {
                        start: 0,
                        tier: Arc::clone(&tier),
                        transform: self.transform,
                    }
                    .decode();
                    self.push(match &compact_scene {
                        Some(scene) => SceneOp::OpenCompact {
                            scene: scene.clone(),
                            preview,
                        },
                        None => SceneOp::ReplaceWithCapacity {
                            gaussians: preview,
                            capacity: self.header.num_points,
                        },
                    })
                    .await;
                    if compact_scene.is_none() {
                        continue;
                    }
                }
                self.push(op).await;
            }
            let size = self.header.tiers[index].uncompressed_size;
            self.decompressed.set(self.decompressed.get() - size);
            log(&format!(
                "gaussamer-web: progressive.tier{index}_ms={:.1} tier_splats={count}",
                ms_since(self.fetch_start),
            ));
        }
        log(&format!(
            "gaussamer-web: progressive.done_ms={:.1}",
            ms_since(self.fetch_start)
        ));
    }

    /// The scene in its compact form, if the file and the renderer support that.
    async fn compact_scene(&self) -> Option<CompactScene> {
        let max_binding_bytes = loop {
            match self.scene_update.max_compact_binding_bytes() {
                Some(bytes) => break bytes?,
                None => sleep(POLL_MS).await,
            }
        };
        if !self.header.has_columns() || !compact::is_rotation(&self.transform) {
            return None;
        }
        let scene = compact::scene(&self.header);
        (scene.max_binding_bytes() <= max_binding_bytes).then_some(scene)
    }

    async fn push(&mut self, op: SceneOp) {
        let max_wait = if self.viewer_paused {
            Duration::ZERO
        } else {
            MAX_WAIT
        };
        self.viewer_paused = !viewer_caught_up(&self.scene_update, max_wait).await;
        self.scene_update.push(op);
    }
}

/// Up to [`BATCH_SPLATS`] splats of a tier.
struct Batch {
    start: usize,
    tier: Arc<DecompressedTier>,
    transform: glam::Mat4,
}

impl Batch {
    fn end(&self) -> usize {
        (self.start + BATCH_SPLATS).min(self.tier.count())
    }

    fn decode(&self) -> Gaussians {
        let mut gaussians = self.tier.decode_range(self.start, self.end());
        if self.transform != glam::Mat4::IDENTITY {
            gaussamer_io::apply_transform(&mut gaussians, &self.transform);
        }
        gaussians
    }

    fn pack(&self, sh_start: usize) -> CompactBatch {
        compact::pack(
            &self.tier.columns(),
            self.start..self.end(),
            &self.transform,
            sh_start,
        )
    }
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
/// bytes arrive. Workers decompress each tier while it arrives.
pub(super) async fn launch(
    resp: Response,
    transform: glam::Mat4,
    camera_pose: Option<gaussamer_io::CameraPose>,
    bench: Option<BenchSpec>,
    fetch_start: Instant,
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
        let mut scratch = Vec::with_capacity(1 << 16);
        let mut splitter = TierSplitter::new();
        let mut jobs = Vec::new();
        let decompressed = Rc::new(Cell::new(0));
        let mut sizes = Vec::new();
        let mut started_tiers = 0;
        let backlog = Arc::new(AtomicUsize::new(0));
        let mut bytes_received = 0;
        while !splitter.is_done() {
            while backlog.load(Ordering::SeqCst) > MAX_BACKLOG {
                sleep(POLL_MS).await;
            }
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
            for piece in splitter.extend(chunk) {
                match piece {
                    TierPiece::Header(header) => {
                        let num_points = header.num_points;
                        log(&format!(
                            "gaussamer-web: progressive.header_ms={:.1} num_points={num_points}",
                            ms_since(fetch_start),
                        ));
                        let header = Arc::new(header);
                        sizes = header.tiers.iter().map(|t| t.uncompressed_size).collect();
                        let (tier_jobs, tiers) = (0..header.tiers.len())
                            .map(|index| {
                                TierJob::new(Arc::clone(&header), index, Arc::clone(&backlog))
                            })
                            .unzip();
                        jobs = tier_jobs;
                        let feeder = Feeder {
                            decompressed: Rc::clone(&decompressed),
                            fetch_start,
                            has_started: false,
                            header,
                            scene_update: pending_for_task.clone(),
                            transform,
                            viewer_paused: false,
                        };
                        wasm_bindgen_futures::spawn_local(feeder.feed_tiers(tiers));
                    }
                    TierPiece::Bytes {
                        index,
                        bytes,
                        is_last,
                    } => {
                        if index == started_tiers {
                            let size: usize = sizes[index];
                            while decompressed.get() > 0
                                && decompressed.get() + size > MAX_DECOMPRESSED
                            {
                                sleep(POLL_MS).await;
                            }
                            decompressed.set(decompressed.get() + size);
                            started_tiers += 1;
                        }
                        jobs[index].push(bytes, is_last);
                    }
                }
            }
        }
        vor::record_io(fetch_start.elapsed().as_nanos() as u64, bytes_received);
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
