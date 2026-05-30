use std::cell::{Cell, RefCell};
use std::sync::mpsc;

/// Single-pair wgpu timestamp query that records GPU-side
/// begin/end of the splats render pass and ships the resolved
/// nanosecond delta to `vantage::record_gpu("splats", _)`.
///
/// Constructed only when the device exposes
/// `wgpu::Features::TIMESTAMP_QUERY`. One frame of latency: the
/// readback from frame N is drained at the start of frame N+1.
/// Skips instrumentation while a previous frame's readback is
/// still in flight to keep the single ping-pong slot consistent.
pub(crate) struct GpuTimer {
    pub(crate) query_set: wgpu::QuerySet,
    pub(crate) resolve_buf: wgpu::Buffer,
    pub(crate) readback_buf: wgpu::Buffer,
    timestamp_period_ns: f32,
    rx: RefCell<Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>>,
    pending: Cell<bool>,
}

impl GpuTimer {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("vantage.gpu_timer.queries"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vantage.gpu_timer.resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vantage.gpu_timer.readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buf,
            readback_buf,
            timestamp_period_ns: queue.get_timestamp_period(),
            rx: RefCell::new(None),
            pending: Cell::new(false),
        }
    }

    /// `true` when no previous-frame readback is outstanding —
    /// safe to record into the query set this frame.
    pub(crate) const fn ready(&self) -> bool {
        !self.pending.get()
    }

    /// Try to drain the previous frame's mapped readback. Pushes
    /// `("splats", ns)` to vantage when the GPU finished the
    /// pending frame; otherwise no-op.
    pub(crate) fn drain_previous(&self, device: &wgpu::Device) {
        if !self.pending.get() {
            return;
        }
        device.poll(wgpu::PollType::Poll).unwrap();
        let mut rx_borrow = self.rx.borrow_mut();
        let Some(rx) = rx_borrow.as_ref() else {
            return;
        };
        let Ok(result) = rx.try_recv() else {
            return;
        };
        result.unwrap();
        let slice = self.readback_buf.slice(..);
        let data = slice.get_mapped_range();
        let ticks: &[u64] = bytemuck::cast_slice(&data);
        let delta = ticks[1].saturating_sub(ticks[0]);
        drop(data);
        self.readback_buf.unmap();
        let ns = (delta as f64 * self.timestamp_period_ns as f64) as u64;
        vantage::record_gpu("splats", ns);
        self.pending.set(false);
        *rx_borrow = None;
    }

    /// Queue an async map of the readback buffer that will mature
    /// once the most recent submit finishes on the GPU. Pair with
    /// [`Self::drain_previous`] on the next frame.
    pub(crate) fn submit_readback(&self) {
        let (tx, rx) = mpsc::channel();
        self.readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        *self.rx.borrow_mut() = Some(rx);
        self.pending.set(true);
    }
}
