// Importance-prefix level-of-detail for the GPU cull + draw path.
//
// The `.pspz` progressive format stores splats in descending importance
// (tier 0 = most visually significant), and the decode preserves that order
// in memory. Rendering only the first K of N splats is therefore a valid
// LOD: it keeps the most significant splats and drops minor ones, degrading
// like a lower progressive tier. Capping the GPU cull dispatch to K
// workgroups shrinks the O(N) heavy-arc floor (cull + sort + vertex stage)
// roughly linearly, without touching render resolution.
//
// K is derived per frame from a splats-per-pixel budget, so at a fixed view
// it is stable (no popping) and during an orbit it drifts smoothly. Config
// lives on `SplatsResources` (see [`PrefixLodParams`]): native seeds it from
// env (default off → byte-identical), wasm defaults it on (view-adaptive,
// degrades gracefully, K→N on zoom-in).

#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

use crate::camera::{Bbox, Camera};

/// Splats-per-pixel budget for the view-adaptive prefix. K targets roughly
/// this many splats per covered screen pixel. Tuned on sutro_tower at full res
/// (1920×1080, ≈2.07M px): a screen-filling view caps K at density·2.07M ≈
/// 1.49M, which — together with the resolution-scaled importance cull — drops
/// the heavy-arc p95 from ~18-22 ms (no prefix) to ~12.5 ms at ~38 dB PSNR vs
/// the full render. A larger density leaves K at the scene count on full-res
/// views (the budget exceeds the splat count) and the prefix does nothing.
const DEFAULT_DENSITY: f32 = 0.72;

/// Cliff-safety floor on the adaptive prefix, as a fraction of the scene's
/// splat count. The `.pspz` default tier fractions place a boundary at 0.5·N;
/// cutting into that tier is where PSNR cliffs (sutro: 38→24 dB below ~1.0M).
/// A 0.6·N floor stays just above that always-present boundary for any scene
/// on the default tiering, so K never selects into the cliff when zoomed out.
/// (True tier-boundary alignment would need `pspz` — a rev-pinned git dep — to
/// surface boundaries through `Gaussians`; this fraction approximates it.)
const DEFAULT_MIN_FRAC: f32 = 0.6;

/// View-adaptive importance-prefix LOD configuration, held per scene on
/// [`crate::SplatsResources`]. `enabled == false` ⇒ the cull processes the
/// full count (byte-identical to no LOD).
#[derive(Clone, Copy)]
pub struct PrefixLodParams {
    pub enabled: bool,
    pub density: f32,
    pub min_frac: f32,
    /// Fixed absolute cap that overrides the adaptive budget when `Some` —
    /// used only by the native `GSPLAT_LOD_PREFIX` measurement sweep.
    pub fixed_cap: Option<u32>,
}

impl PrefixLodParams {
    /// Per-platform seed used when a scene's resources are built: native reads
    /// env (default off), wasm defaults on.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn platform_default() -> Self {
        Self::from_env()
    }

    #[cfg(target_arch = "wasm32")]
    pub const fn platform_default() -> Self {
        Self::web_default()
    }

    /// Web default: view-adaptive LOD on, tuned density + cliff-safe floor.
    pub const fn web_default() -> Self {
        Self {
            enabled: true,
            density: DEFAULT_DENSITY,
            min_frac: DEFAULT_MIN_FRAC,
            fixed_cap: None,
        }
    }

    /// LOD off: the cull processes the full count (byte-identical to no LOD).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            density: DEFAULT_DENSITY,
            min_frac: DEFAULT_MIN_FRAC,
            fixed_cap: None,
        }
    }

    /// Fixed absolute prefix cap: the cull processes `min(k, count)` splats,
    /// independent of view. The runtime adaptive controller owns `k`.
    pub const fn fixed_prefix(k: u32) -> Self {
        Self {
            enabled: true,
            density: DEFAULT_DENSITY,
            min_frac: DEFAULT_MIN_FRAC,
            fixed_cap: Some(k),
        }
    }

    /// Native default, seeded from env. `GSPLAT_LOD=1` enables the adaptive
    /// path; `GSPLAT_LOD_PREFIX=<K>` forces a fixed cap (measurement). Both
    /// absent ⇒ disabled ⇒ the default render path is byte-identical.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_env() -> Self {
        let fixed_cap = env_prefix_cap();
        Self {
            enabled: fixed_cap.is_some() || env_adaptive_enabled(),
            density: env_density(),
            min_frac: DEFAULT_MIN_FRAC,
            fixed_cap,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn env_prefix_cap() -> Option<u32> {
    static CAP: OnceLock<Option<u32>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("GSPLAT_LOD_PREFIX").ok().map(|s| {
            let k: u32 = s.parse().unwrap();
            assert!(k > 0, "GSPLAT_LOD_PREFIX must be > 0, got {k}");
            k
        })
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn env_adaptive_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GSPLAT_LOD").is_ok_and(|s| s == "1"))
}

#[cfg(not(target_arch = "wasm32"))]
fn env_density() -> f32 {
    static D: OnceLock<f32> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("GSPLAT_LOD_DENSITY")
            .ok()
            .map(|s| {
                let d: f32 = s.parse().unwrap();
                assert!(d > 0.0, "GSPLAT_LOD_DENSITY must be > 0, got {d}");
                d
            })
            .unwrap_or(DEFAULT_DENSITY)
    })
}

/// Number of splats the cull should consider this frame.
///
/// Disabled ⇒ full count. A fixed cap (measurement) wins over the adaptive
/// budget; else the view-adaptive splats-per-pixel budget.
pub(crate) fn effective_count(
    params: &PrefixLodParams,
    count: u32,
    bbox: &Bbox,
    camera: &Camera,
    viewport: (u32, u32),
) -> u32 {
    let PrefixLodParams {
        enabled,
        density,
        min_frac,
        fixed_cap,
    } = *params;
    if !enabled {
        return count;
    }
    if let Some(k) = fixed_cap {
        return k.min(count);
    }
    adaptive_prefix(count, density, min_frac, bbox, camera, viewport)
}

/// View-adaptive prefix from a splats-per-pixel budget.
///
/// Projects the scene's bounding sphere to a screen-space disc and targets
/// `density` splats per covered pixel: `K = density · covered_px`, clamped to
/// `[min_frac·count, count]`. `covered_px` is capped at the viewport area — a
/// splat can never cover more pixels than exist, and without the cap a camera
/// *inside* the scene projects an unbounded disc and the budget degenerates to
/// K = count (exactly the high-overdraw views that judder). Zoomed out → few
/// covered px → K floors at `min_frac·count`; zoomed in / inside → covered_px
/// saturates the viewport → K plateaus at `density · viewport`. Monotonic in
/// screen coverage and a pure function of the camera, so at a fixed view K is
/// stable frame-to-frame (no popping) and during an orbit it drifts smoothly.
fn adaptive_prefix(
    count: u32,
    density: f32,
    min_frac: f32,
    bbox: &Bbox,
    camera: &Camera,
    viewport: (u32, u32),
) -> u32 {
    let center = bbox.center();
    // Bounding-sphere radius = half the bbox diagonal.
    let world_radius = 0.5 * bbox.diag();
    let view_center = camera.view.transform_point3(center);
    // Distance along the view axis (camera looks down -z); guard the near side.
    let dist = (-view_center.z).max(1e-3);
    // focal_x in pixels: proj00 = 2·f_px / width  ⇒  f_px = proj00·width/2.
    let proj00 = camera.proj.x_axis.x;
    let focal_px = proj00 * viewport.0 as f32 * 0.5;
    let radius_px = world_radius * focal_px / dist;
    let viewport_px = viewport.0 as f32 * viewport.1 as f32;
    let covered_px = (std::f32::consts::PI * radius_px * radius_px).min(viewport_px);
    let budget = density * covered_px;
    let floor = (min_frac * count as f32).min(count as f32);
    let k = budget.clamp(floor, count as f32);
    k as u32
}
