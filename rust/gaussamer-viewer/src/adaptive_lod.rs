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
// on anti-oscillation — a wide dead-band, a full-window confirmation, an
// asymmetric rate limit (reduce fast, restore slow), and coarse quantized
// steps — so a settled scene stops changing K entirely.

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

/// Minimum frames between reductions. A reduction also clears the window, so
/// the next decision waits `WINDOW_LEN` frames to refill on top of this.
const REDUCE_COOLDOWN_FRAMES: u32 = 30;

/// Minimum frames between restorations — deliberately longer than the
/// reduction cooldown so quality creeps back up slowly (asymmetric): a device
/// that just barely cleared the dead-band shouldn't immediately re-overload.
const RESTORE_COOLDOWN_FRAMES: u32 = 90;

/// A present interval longer than this (ms) is an idle wake-up or a stall, not
/// part of a continuous render stream — it clears the window so the controller
/// only ever measures back-to-back frames (during orbit / drag / auto-spin).
const CONTINUITY_CAP_MS: f32 = 200.0;

pub struct AdaptiveLod {
    /// K as a fraction of the scene splat count, in `[MIN_FRAC, 1.0]`. `1.0`
    /// ⇒ LOD off (K = N, full quality); the controller starts here so a strong
    /// device with headroom never leaves full quality.
    quality_frac: f32,
    window: VecDeque<f32>,
    frames_since_adjust: u32,
}

impl AdaptiveLod {
    pub fn new() -> Self {
        Self {
            quality_frac: 1.0,
            window: VecDeque::with_capacity(WINDOW_LEN),
            frames_since_adjust: 0,
        }
    }

    /// Feed one present interval (ms). A gap past the continuity cap restarts
    /// measurement; otherwise it enters the sliding window.
    pub fn observe(&mut self, present_ms: f32) {
        if present_ms > CONTINUITY_CAP_MS {
            self.window.clear();
            return;
        }
        if self.window.len() == WINDOW_LEN {
            self.window.pop_front();
        }
        self.window.push_back(present_ms);
    }

    /// Advance one frame; return the new K-fraction iff a step was taken.
    ///
    /// Acts only on a full window (sustained condition) past the direction's
    /// cooldown, and clears the window after acting so the next decision is
    /// measured against the post-step frame time — not the pre-step samples
    /// that triggered it (the key anti-oscillation guard).
    pub fn tick(&mut self) -> Option<f32> {
        self.frames_since_adjust = self.frames_since_adjust.saturating_add(1);
        if self.window.len() < WINDOW_LEN {
            return None;
        }
        let p95 = self.p95_ms();
        if p95 > REDUCE_ABOVE_MS && self.quality_frac > MIN_FRAC {
            if self.frames_since_adjust < REDUCE_COOLDOWN_FRAMES {
                return None;
            }
            let new = (self.quality_frac * STEP).max(MIN_FRAC);
            return self.commit(new);
        }
        if p95 < RESTORE_BELOW_MS && self.quality_frac < 1.0 {
            if self.frames_since_adjust < RESTORE_COOLDOWN_FRAMES {
                return None;
            }
            let new = (self.quality_frac / STEP).min(1.0);
            return self.commit(new);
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
        self.frames_since_adjust = 0;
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
        let trace = drive(&mut lod, 8.0, 600);
        assert!(trace.is_empty(), "strong device stepped: {trace:?}");
        assert_eq!(lod.quality_frac(), 1.0);
    }

    #[test]
    fn overload_steps_down_then_settles() {
        // 25 ms present (~40 fps) sustained ⇒ step down toward the floor.
        let mut lod = AdaptiveLod::new();
        let trace = drive(&mut lod, 25.0, 2000);
        assert!(!trace.is_empty(), "overload never reduced");
        // Monotonically decreasing, clamped at the floor, and it stops there.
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
        drive(&mut lod, 25.0, 2000);
        let reduced = lod.quality_frac();
        assert!(reduced < 1.0);
        // Budget returns (8 ms) ⇒ steps back up to full, and stops at 1.0.
        let up = drive(&mut lod, 8.0, 4000);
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
        let trace = drive(&mut lod, 16.0, 1000);
        assert!(trace.is_empty(), "dead-band stepped: {trace:?}");
    }

    #[test]
    fn idle_gaps_dont_trigger() {
        // Long gaps (idle wake-ups) clear the window, so no reduction fires
        // even though each sample is far over budget.
        let mut lod = AdaptiveLod::new();
        let trace = drive(&mut lod, 500.0, 600);
        assert!(trace.is_empty(), "idle gaps stepped: {trace:?}");
        assert_eq!(lod.quality_frac(), 1.0);
    }
}
