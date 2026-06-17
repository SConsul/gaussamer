/// IO + startup timings populated by app entry points (gaussamer-web,
/// gaussamer-viewer). Every field is optional so callers fill only
/// what their platform can measure. Native CLIs `Display` it as
/// `key: value` lines; gaussamer-web `console.log`s it as
/// `gaussamer-web: io.<key>=<value>` so a browser test can grep.
#[derive(Debug, Default, Clone)]
pub struct IoTimings {
    /// Bytes of the scene file (.ply / .splat).
    pub scene_file_bytes: Option<u64>,
    /// Wall time fetching the scene file (HTTP on web, disk on native).
    pub fetch_ms: Option<f64>,
    /// Wall time parsing file bytes into a `Gaussians`.
    pub parse_ms: Option<f64>,
    /// Wall time creating the wgpu `Renderer` (pipelines, layouts).
    pub renderer_init_ms: Option<f64>,
    /// Wall time in `build_splats_resources`: CPU repack + GPU upload.
    pub build_resources_ms: Option<f64>,
    /// Time from fetch start to first rendered frame.
    pub time_to_first_frame_ms: Option<f64>,
}

impl IoTimings {
    pub fn new() -> Self {
        Self::default()
    }

    /// Throughput of the fetch step in MB/s; `None` when either
    /// input is missing or elapsed time is non-positive.
    pub fn fetch_mb_per_s(&self) -> Option<f64> {
        let (bytes, ms) = (self.scene_file_bytes?, self.fetch_ms?);
        if ms <= 0.0 {
            return None;
        }
        Some((bytes as f64 / (1024.0 * 1024.0)) / (ms / 1e3))
    }
}

impl std::fmt::Display for IoTimings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(b) = self.scene_file_bytes {
            writeln!(
                f,
                "scene_file_mb:        {:.2}",
                b as f64 / (1024.0 * 1024.0)
            )?;
        }
        if let Some(ms) = self.fetch_ms {
            write!(f, "fetch_ms:             {ms:.1}")?;
            if let Some(mbps) = self.fetch_mb_per_s() {
                writeln!(f, " ({mbps:.1} MB/s)")?;
            } else {
                writeln!(f)?;
            }
        }
        if let Some(ms) = self.parse_ms {
            writeln!(f, "parse_ms:             {ms:.1}")?;
        }
        if let Some(ms) = self.renderer_init_ms {
            writeln!(f, "renderer_init_ms:     {ms:.1}")?;
        }
        if let Some(ms) = self.build_resources_ms {
            writeln!(f, "build_resources_ms:   {ms:.1}")?;
        }
        if let Some(ms) = self.time_to_first_frame_ms {
            writeln!(f, "time_to_first_frame_ms: {ms:.1}")?;
        }
        Ok(())
    }
}
