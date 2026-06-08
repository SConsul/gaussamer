use std::path::PathBuf;

use clap::Parser;
use gsplat_io::{
    ply, splat,
    spz::{self, SpzEncoder},
};

#[derive(Parser)]
#[command(about = "Convert a .ply / .splat / .spz / .gspz scene to a compact .spz or .gspz")]
struct Cli {
    /// Input scene (.ply, .splat, .spz, or .gspz).
    input: PathBuf,
    /// Output path. Defaults to the input with the extension replaced
    /// by `.gspz` (--format gspz) or `.spz` (--format ngsp).
    output: Option<PathBuf>,
    /// Wire format. `gspz` (default, ext = .gspz) is the legacy
    /// in-house format kept for backward compat. `ngsp` (ext = .spz)
    /// is the Niantic SPZ v4 standard — smaller files, multi-stream
    /// ZSTD, on the Khronos `KHR_gaussian_splatting` track.
    #[arg(long, value_enum, default_value_t = Encoder::Gspz)]
    format: Encoder,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Encoder {
    Gspz,
    Ngsp,
    /// Importance-ordered progressive tiers (NGPR), for streaming.
    Prog,
}

impl From<Encoder> for SpzEncoder {
    fn from(e: Encoder) -> Self {
        match e {
            Encoder::Gspz => SpzEncoder::Gspz,
            Encoder::Ngsp => SpzEncoder::NgspV4,
            Encoder::Prog => SpzEncoder::NgspProgressive,
        }
    }
}

fn main() {
    let cli = Cli::parse();
    // Default extension matches the chosen format: `.gspz` for the
    // in-house gzip format, `.spz` for Niantic SPZ v4.
    let output = cli.output.unwrap_or_else(|| {
        let ext = match cli.format {
            Encoder::Gspz => "gspz",
            Encoder::Ngsp => "spz",
            Encoder::Prog => "spzp",
        };
        cli.input.with_extension(ext)
    });
    // Read raw — no sidecar transform applied. The output lives in the
    // source frame and pairs with the same sidecar as the input.
    // Applying the sidecar here would bake an extra rotation into the
    // bytes that the viewer would then double-apply at load time.
    let gaussians = match cli.input.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(&cli.input),
        Some("splat") => splat::read_splat_file(&cli.input),
        Some("spz" | "gspz") => spz::read_spz_file(&cli.input),
        Some(ext) => panic!("unsupported scene extension: {ext}"),
        None => panic!("scene path has no extension: {}", cli.input.display()),
    };
    spz::write_spz_file(&output, &gaussians, cli.format.into());
    eprintln!(
        "wrote {}: {} gaussians, sh_degree {}, {} bytes ({:?})",
        output.display(),
        gaussians.count(),
        gaussians.sh_degree.get(),
        std::fs::metadata(&output).unwrap().len(),
        cli.format,
    );
}
