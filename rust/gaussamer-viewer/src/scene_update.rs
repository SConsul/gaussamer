use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use gaussamer_types::Gaussians;

/// A queued scene refinement applied by the viewer's redraw.
pub enum SceneOp {
    /// Replace the whole scene and frame the camera on it.
    Open(Gaussians),
    /// Replace the whole scene — full rebuild (or fast SH-rest-only swap
    /// when only SH-rest changed). Used by the NGSP streaming swaps.
    Replace(Gaussians),
    /// Rebuild resources with the given capacity target, seeded with the
    /// given gaussians. Used by the progressive path's first tier so the
    /// viewer can be launched with a 1-splat placeholder up front (the
    /// window, WebGPU device and egui / TAB profiler come up while the scene
    /// is still being fetched) and then re-sized correctly when tier 0
    /// arrives with the real `num_points`.
    ReplaceWithCapacity {
        gaussians: Gaussians,
        capacity: usize,
    },
    /// Append a progressive tier's splats to the tail of capacity-built
    /// resources — cheap incremental GPU upload, no rebuild.
    AppendTier(Gaussians),
}

/// FIFO queue the launcher writes to and the viewer's per-frame redraw
/// drains one [`SceneOp`] at a time, in push order — order matters since
/// each op layers on the previous (rotation swap → SH-rest swap; tier →
/// tier). `capacity` is `Some` for progressive loads, telling the viewer
/// to pre-size GPU buffers for the full splat count so tiers append.
///
/// On wasm the producer and consumer share one thread (the
/// `wasm_bindgen_futures::spawn_local` task and the `winit` event
/// loop), but the type is still `Send` so the same shape works on
/// native if a future caller decides to stream there too.
#[derive(Clone, Default)]
pub struct SceneUpdate {
    inner: Arc<Mutex<VecDeque<SceneOp>>>,
    /// Splat capacity to pre-size GPU buffers for, when the viewer should
    /// build incrementally (progressive). `None` → build sized to the
    /// initial scene (the eager / NGSP-swap path).
    capacity: Option<usize>,
}

impl SceneUpdate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct for incremental (progressive) loading: GPU buffers are
    /// pre-sized for `capacity` splats and grown by [`SceneOp::AppendTier`].
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(VecDeque::new())),
            capacity: Some(capacity),
        }
    }

    pub const fn capacity(&self) -> Option<usize> {
        self.capacity
    }

    /// Enqueue an op for the viewer to apply on a later frame, in push order.
    pub fn push(&self, op: SceneOp) {
        self.inner.lock().unwrap().push_back(op);
    }

    /// Number of ops the viewer has not applied yet.
    pub fn pending(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    pub fn take(&self) -> Option<SceneOp> {
        self.inner.lock().unwrap().pop_front()
    }
}
