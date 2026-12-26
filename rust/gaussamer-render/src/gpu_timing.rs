//! Env-gated (`GSPLAT_TS=1`) GPU pass-timestamp telemetry for the native
//! GPU-cull render path.
//!
//! Wraps the cull compute pass, the radix-sort passes, and the splat render
//! pass in begin/end timestamps, resolves them into a staging buffer, and
//! reads the previous frame's result back one frame later so the render path
//! never stalls on a map. Disabled by default — one `Option` check per frame.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Query-set slot count: cull begin/end, sort begin/end, render begin/end.
pub(crate) const TS_COUNT: u32 = 6;
const TS_BYTES: u64 = TS_COUNT as u64 * 8;

/// Query-set slot indices, in GPU-timeline order.
pub(crate) const CULL_BEGIN: u32 = 0;
pub(crate) const CULL_END: u32 = 1;
pub(crate) const SORT_BEGIN: u32 = 2;
pub(crate) const SORT_END: u32 = 3;
pub(crate) const RENDER_BEGIN: u32 = 4;
pub(crate) const RENDER_END: u32 = 5;

/// Latest per-pass GPU times in milliseconds. `span_ms` is the wall span from
/// the cull begin to the render end (includes the gaps between passes).
#[derive(Clone, Copy, Debug)]
pub struct GpuPassTimes {
    pub cull_ms: f32,
    pub sort_ms: f32,
    pub render_ms: f32,
    pub span_ms: f32,
}

/// `true` when `GSPLAT_TS=1`. Opt-in telemetry; unset ⇒ disabled.
pub(crate) fn requested() -> bool {
    match std::env::var("GSPLAT_TS") {
        Ok(value) => value == "1",
        Err(std::env::VarError::NotPresent) => false,
        Err(e @ std::env::VarError::NotUnicode(_)) => panic!("GSPLAT_TS: {e:?}"),
    }
}

pub(crate) struct GpuTiming {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    period_ns: f32,
    latest: Cell<Option<GpuPassTimes>>,
    /// A resolve+copy has been recorded (and submitted) but not yet read back.
    /// While set, no new measurement is started so the staging buffer is free
    /// to be mapped.
    in_flight: Cell<bool>,
    map_requested: Cell<bool>,
    map_done: Arc<AtomicBool>,
    readbacks: Cell<u64>,
}

impl GpuTiming {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu_timing.query_set"),
            ty: wgpu::QueryType::Timestamp,
            count: TS_COUNT,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_timing.resolve"),
            size: TS_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_timing.staging"),
            size: TS_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buf,
            staging_buf,
            period_ns: queue.get_timestamp_period(),
            latest: Cell::new(None),
            in_flight: Cell::new(false),
            map_requested: Cell::new(false),
            map_done: Arc::new(AtomicBool::new(false)),
            readbacks: Cell::new(0),
        }
    }

    pub(crate) const fn query_set(&self) -> &wgpu::QuerySet {
        &self.query_set
    }

    pub(crate) const fn latest(&self) -> Option<GpuPassTimes> {
        self.latest.get()
    }

    /// Advance the readback state machine and report whether this frame should
    /// be measured. Called once at the top of an instrumented encode, after
    /// the previous frame's command buffer has been submitted.
    ///
    /// Returns `true` only when idle — a measurement in flight keeps the
    /// staging buffer reserved for its map, so no new timestamps are written
    /// until the pending result has been read.
    pub(crate) fn before_encode(&self) -> bool {
        if self.map_requested.get() && self.map_done.load(Ordering::Acquire) {
            self.read_mapped();
            self.staging_buf.unmap();
            self.map_requested.set(false);
            self.map_done.store(false, Ordering::Release);
            self.in_flight.set(false);
        } else if self.in_flight.get() && !self.map_requested.get() {
            self.map_done.store(false, Ordering::Release);
            let done = Arc::clone(&self.map_done);
            self.staging_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    r.unwrap();
                    done.store(true, Ordering::Release);
                });
            self.map_requested.set(true);
        }
        !self.in_flight.get()
    }

    fn read_mapped(&self) {
        let view = self.staging_buf.slice(..).get_mapped_range().unwrap();
        let tick = |slot: u32| -> u64 {
            let i = slot as usize * 8;
            u64::from_le_bytes(view[i..i + 8].try_into().unwrap())
        };
        let span = |begin: u32, end: u32| -> f32 {
            (tick(end).saturating_sub(tick(begin)) as f32) * self.period_ns / 1e6
        };
        let times = GpuPassTimes {
            cull_ms: span(CULL_BEGIN, CULL_END),
            sort_ms: span(SORT_BEGIN, SORT_END),
            render_ms: span(RENDER_BEGIN, RENDER_END),
            span_ms: span(CULL_BEGIN, RENDER_END),
        };
        drop(view);
        self.latest.set(Some(times));
        let n = self.readbacks.get() + 1;
        self.readbacks.set(n);
        if n.is_multiple_of(32) {
            let GpuPassTimes {
                cull_ms,
                sort_ms,
                render_ms,
                span_ms,
            } = times;
            eprintln!(
                "ts.cull_ms={cull_ms:.3} ts.sort_ms={sort_ms:.3} \
                 ts.render_ms={render_ms:.3} ts.span_ms={span_ms:.3}"
            );
        }
    }

    /// Resolve the query set into the staging buffer. Recorded after the render
    /// pass on a measured frame; the caller submits the encoder.
    pub(crate) fn record_resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.query_set, 0..TS_COUNT, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.staging_buf, 0, TS_BYTES);
        self.in_flight.set(true);
    }
}
