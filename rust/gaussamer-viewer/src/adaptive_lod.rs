// Runtime adaptive-quality (LOD) controller.
//
// Holds ~60 fps on any device by measuring the recent frame *present interval*
// and dialing the importance-prefix LOD fraction up or down. Because the
// `.pspz` scene is hybrid-ordered, dropping the low-importance tail thins the
// scene uniformly (no prefix hole), so a K reduction reads as a mild global
// detail loss rather than a popping edge.
//
// This is the one legitimate measured-fallback loop in the viewer: it reacts
// to observed timing rather than asserting an invariant. The design leans hard
// on avoiding *false* engagement on capable hardware, which is worse than the
// judder it fixes:
//   - it does not adapt until the scene is fully loaded AND a warmup window of
//     continuous post-load frames has elapsed (the cold pipeline and the big
//     per-tier GPU uploads produce genuinely janky intervals that must not
//     count);
//   - a tier append / rebuild frame is excluded outright and restarts warmup;
//   - the *first* down-step needs the miss sustained across a long window
//     (~2 s), so brief contention can't slide a capable device to the floor;
//   - a wide dead-band, coarse quantized steps, and asymmetric confirmation
//     (reduce cautiously, restore slowly) keep a settled scene from hunting.

use std::collections::VecDeque;

use gaussamer_render::PrefixLodParams;

/// Recent present-interval samples the p95 is taken over. ~30 frames ≈ 0.5 s
/// at 60 fps — long enough to reject one-off hitches, short enough to react.
const WINDOW_LEN: usize = 30;

/// Sustained present-p95 above this (ms) ⇒ the device is dropping vsync slots
/// (60 fps budget is 16.7 ms; 19 ms means frames are landing a slot late).
const REDUCE_ABOVE_MS: f32 = 19.0;

/// Present-p95 below this (ms) with quality already reduced ⇒ enough headroom
/// to restore a step. The [13, 19] dead-band is wide enough that the loop
/// settles instead of hunting across the vsync boundary.
const RESTORE_BELOW_MS: f32 = 13.0;

/// Coarse multiplicative step on the K-fraction (~15 % per step).
const STEP: f32 = 0.85;

/// Floor on the K-fraction — below this, quality is unacceptable regardless of
/// frame rate, so the loop stops shedding and accepts the miss.
const MIN_FRAC: f32 = 0.4;

/// Continuous post-load frames required before the controller may adapt at
/// all (~1.5 s at 60 fps). Excludes the cold-pipeline / GPU-upload transient
/// that follows scene load, which would otherwise knock a capable device down.
const WARMUP_FRAMES: u32 = 90;

/// Frames the reduce condition must hold before the *first* down-step (~2 s).
/// Deliberately long so brief contention or a hitch can't start a slide to the
/// floor on hardware that actually has headroom.
const FIRST_REDUCE_FRAMES: u32 = 120;

/// Frames the reduce condition must hold before each *subsequent* down-step —
/// once we know the device is genuinely over budget, react faster.
const REDUCE_FRAMES: u32 = 20;

/// Frames the restore condition must hold before a step up. Longer than
/// `REDUCE_FRAMES` (asymmetric): quality creeps back slowly so a device that
/// just cleared the dead-band doesn't immediately re-overload.
const RESTORE_FRAMES: u32 = 60;

/// A present interval longer than this (ms) is an idle wake-up or a stall, not
/// part of a continuous render stream — it restarts measurement so the
/// controller only ever acts on back-to-back frames.
const CONTINUITY_CAP_MS: f32 = 200.0;

pub struct AdaptiveLod {
    /// K as a fraction of the scene splat count, in `[MIN_FRAC, 1.0]`. `1.0`
    /// ⇒ LOD off (K = N, full quality); the controller starts here so a strong
    /// device with headroom never leaves full quality.
    quality_frac: f32,
    /// `false` until the viewer reports the scene fully loaded; blocks all
    /// adaptation during progressive load.
    loaded: bool,
    window: VecDeque<f32>,
    /// Continuous frames observed since load / the last interruption. Gates the
    /// warmup window; reset by a gap or a tier append.
    steady_frames: u32,
    reduce_streak: u32,
    restore_streak: u32,
}

impl AdaptiveLod {
    pub fn new() -> Self {
        Self {
            quality_frac: 1.0,
            loaded: false,
            window: VecDeque::with_capacity(WINDOW_LEN),
            steady_frames: 0,
            reduce_streak: 0,
            restore_streak: 0,
        }
    }

    /// Report the scene fully loaded (all tiers appended). Idempotent.
    pub const fn set_loaded(&mut self) {
        self.loaded = true;
    }

    /// Exclude this frame from measurement and restart the warmup window —
    /// called on a tier-append / rebuild frame, whose present interval carries
    /// the GPU-upload cost rather than steady render time.
    pub fn interrupt(&mut self) {
        self.window.clear();
        self.steady_frames = 0;
        self.reduce_streak = 0;
        self.restore_streak = 0;
    }

    /// Feed one present interval (ms). A gap past the continuity cap restarts
    /// measurement; otherwise it enters the sliding window.
    pub fn observe(&mut self, present_ms: f32) {
        if present_ms > CONTINUITY_CAP_MS {
            self.interrupt();
            return;
        }
        if self.window.len() == WINDOW_LEN {
            self.window.pop_front();
        }
        self.window.push_back(present_ms);
        self.steady_frames = self.steady_frames.saturating_add(1);
    }

    /// Advance one frame; return the new K-fraction iff a step was taken.
    ///
    /// No-op until loaded, warmed up, and the window is full. A step clears the
    /// window so the next decision is measured against post-step frame time,
    /// not the pre-step samples that triggered it (the key anti-oscillation
    /// guard, on top of the sustained-streak confirmation).
    pub fn tick(&mut self) -> Option<f32> {
        if !self.loaded || self.steady_frames < WARMUP_FRAMES || self.window.len() < WINDOW_LEN {
            return None;
        }
        let p95 = self.p95_ms();
        if p95 > REDUCE_ABOVE_MS && self.quality_frac > MIN_FRAC {
            self.restore_streak = 0;
            self.reduce_streak += 1;
            let needed = if self.quality_frac >= 1.0 {
                FIRST_REDUCE_FRAMES
            } else {
                REDUCE_FRAMES
            };
            if self.reduce_streak >= needed {
                return self.commit((self.quality_frac * STEP).max(MIN_FRAC));
            }
        } else if p95 < RESTORE_BELOW_MS && self.quality_frac < 1.0 {
            self.reduce_streak = 0;
            self.restore_streak += 1;
            if self.restore_streak >= RESTORE_FRAMES {
                return self.commit((self.quality_frac / STEP).min(1.0));
            }
        } else {
            self.reduce_streak = 0;
            self.restore_streak = 0;
        }
        None
    }

    /// LOD params for the current fraction, sized to `count`. At full quality
    /// this is `disabled()` (K = N, byte-identical to no LOD).
    pub fn params(&self, count: u32) -> PrefixLodParams {
        if self.quality_frac >= 1.0 {
            PrefixLodParams::disabled()
        } else {
            let k = ((self.quality_frac * count as f32) as u32).max(1);
            PrefixLodParams::fixed_prefix(k)
        }
    }

    pub const fn quality_frac(&self) -> f32 {
        self.quality_frac
    }

    fn commit(&mut self, new_frac: f32) -> Option<f32> {
        if (new_frac - self.quality_frac).abs() < f32::EPSILON {
            return None;
        }
        self.quality_frac = new_frac;
        self.window.clear();
        self.reduce_streak = 0;
        self.restore_streak = 0;
        Some(new_frac)
    }

    fn p95_ms(&self) -> f32 {
        assert_eq!(self.window.len(), WINDOW_LEN);
        let mut v: Vec<f32> = self.window.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let k = ((v.len() - 1) as f32 * 0.95).round() as usize;
        v[k]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive `frames` frames at a constant present interval, returning the
    /// K-fraction trajectory (one entry per step taken).
    fn drive(lod: &mut AdaptiveLod, present_ms: f32, frames: u32) -> Vec<f32> {
        let mut trace = Vec::new();
        for _ in 0..frames {
            lod.observe(present_ms);
            if let Some(f) = lod.tick() {
                trace.push(f);
            }
        }
        trace
    }

    #[test]
    fn headroom_never_reduces() {
        // A strong device holding 60 fps (8 ms present) must stay at K = N.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        let trace = drive(&mut lod, 8.0, 600);
        assert!(trace.is_empty(), "strong device stepped: {trace:?}");
        assert_eq!(lod.quality_frac(), 1.0);
    }

    #[test]
    fn not_loaded_never_adapts() {
        // Overloaded but load not reported ⇒ no adaptation at all.
        let mut lod = AdaptiveLod::new();
        let trace = drive(&mut lod, 25.0, 2000);
        assert!(trace.is_empty(), "adapted before load: {trace:?}");
    }

    #[test]
    fn warmup_blocks_early_reduction() {
        // Overloaded, loaded, but only a short post-load window: the warmup
        // guard + first-reduce streak must both still hold it at full quality.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        let trace = drive(&mut lod, 25.0, WARMUP_FRAMES + 30);
        assert!(trace.is_empty(), "reduced during warmup: {trace:?}");
        assert_eq!(lod.quality_frac(), 1.0);
    }

    #[test]
    fn interrupt_restarts_warmup() {
        // A tier append partway through must reset the warmup so the sustained
        // window has to be re-earned.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        drive(&mut lod, 25.0, WARMUP_FRAMES + FIRST_REDUCE_FRAMES - 20);
        assert_eq!(lod.quality_frac(), 1.0);
        lod.interrupt();
        let trace = drive(&mut lod, 25.0, WARMUP_FRAMES + 30);
        assert!(trace.is_empty(), "reduced without re-warmup: {trace:?}");
    }

    #[test]
    fn overload_steps_down_then_settles() {
        // 25 ms present (~40 fps) sustained ⇒ step down toward the floor.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        let trace = drive(&mut lod, 25.0, 3000);
        assert!(!trace.is_empty(), "overload never reduced");
        assert_eq!(*trace.last().unwrap(), MIN_FRAC);
        for w in trace.windows(2) {
            assert!(w[1] < w[0]);
        }
        // Once at the floor it must not keep emitting steps (settled).
        let tail = drive(&mut lod, 25.0, 500);
        assert!(tail.is_empty(), "kept stepping at floor: {tail:?}");
    }

    #[test]
    fn recovers_slowly_when_budget_returns() {
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        drive(&mut lod, 25.0, 3000);
        let reduced = lod.quality_frac();
        assert!(reduced < 1.0);
        // Budget returns (8 ms) ⇒ steps back up to full, and stops at 1.0.
        let up = drive(&mut lod, 8.0, 6000);
        assert!(!up.is_empty());
        for w in up.windows(2) {
            assert!(w[1] > w[0]);
        }
        assert_eq!(lod.quality_frac(), 1.0);
    }

    #[test]
    fn dead_band_holds_steady() {
        // 16 ms present (right at the 60 fps budget, inside the dead-band):
        // never reduce, never restore.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        let trace = drive(&mut lod, 16.0, 1000);
        assert!(trace.is_empty(), "dead-band stepped: {trace:?}");
    }

    #[test]
    fn idle_gaps_dont_trigger() {
        // Long gaps (idle wake-ups) restart measurement, so warmup never
        // completes and no reduction fires.
        let mut lod = AdaptiveLod::new();
        lod.set_loaded();
        let trace = drive(&mut lod, 500.0, 600);
        assert!(trace.is_empty(), "idle gaps stepped: {trace:?}");
        assert_eq!(lod.quality_frac(), 1.0);
    }
}
