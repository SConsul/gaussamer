use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use hdrhistogram::Histogram;
use tracing_chrome::{ChromeLayerBuilder, FlushGuard};
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::prelude::*;

static EMPTY_SPAN_NS: AtomicU64 = AtomicU64::new(0);

pub fn calibrate() {
    let mut samples = [0u64; 1024];
    for s in &mut samples {
        let t = Instant::now();
        {
            let _span = tracing::trace_span!("__empty").entered();
        }
        *s = t.elapsed().as_nanos() as u64;
    }
    samples.sort_unstable();
    EMPTY_SPAN_NS.store(samples[samples.len() / 2], Ordering::Relaxed);
}

pub fn empty_span_ns() -> u64 {
    EMPTY_SPAN_NS.load(Ordering::Relaxed)
}

pub struct ChromeTraceGuard {
    _guard: FlushGuard,
}

pub fn init_chrome_trace(path: &Path) -> ChromeTraceGuard {
    let (chrome_layer, guard) = ChromeLayerBuilder::new()
        .file(path)
        .include_args(true)
        .build();
    tracing_subscriber::registry()
        .with(LevelFilter::TRACE)
        .with(chrome_layer)
        .init();
    ChromeTraceGuard { _guard: guard }
}

pub struct FrameStats {
    histogram: Histogram<u64>,
}

impl FrameStats {
    pub fn new() -> Self {
        Self {
            histogram: Histogram::new(3).unwrap(),
        }
    }

    pub fn record_ns(&mut self, ns: u64) {
        self.histogram.record(ns).unwrap();
    }

    pub fn count(&self) -> u64 {
        self.histogram.len()
    }

    pub fn p50_ns(&self) -> u64 {
        self.histogram.value_at_quantile(0.5)
    }

    pub fn p95_ns(&self) -> u64 {
        self.histogram.value_at_quantile(0.95)
    }

    pub fn p99_ns(&self) -> u64 {
        self.histogram.value_at_quantile(0.99)
    }

    pub fn mean_ns(&self) -> f64 {
        self.histogram.mean()
    }

    pub fn clear(&mut self) {
        self.histogram.reset();
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn current_rss_bytes() -> Option<u64> {
    memory_stats::memory_stats().map(|s| s.physical_mem as u64)
}

#[cfg(target_arch = "wasm32")]
pub fn current_rss_bytes() -> Option<u64> {
    None
}

#[macro_export]
macro_rules! profile_cpu {
    ($name:literal) => {
        let _span = ::tracing::trace_span!($name).entered();
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_span_calibration_is_measurable() {
        calibrate();
        let ns = empty_span_ns();
        assert!(
            ns > 0,
            "calibrate produced 0 ns — Instant::now resolution issue?"
        );
        assert!(
            ns < 100_000,
            "empty span took {ns} ns — > 100us suggests instrumentation regression",
        );
    }

    #[test]
    fn frame_stats_percentiles() {
        let mut s = FrameStats::new();
        for i in 1..=1000u64 {
            s.record_ns(i * 1_000);
        }
        let p50 = s.p50_ns();
        let p99 = s.p99_ns();
        assert!((490_000..=510_000).contains(&p50), "p50 = {p50}");
        assert!((980_000..=1_000_000).contains(&p99), "p99 = {p99}");
    }
}
