use std::path::PathBuf;

use clap::Parser;
use gsplat_io::{
    ply, splat,
    spz::{self, SpzEncoder},
};

#[derive(Parser)]
#[command(about = "Convert a .ply, .splat, or .spz scene to a different .spz format")]
struct Cli {
    /// Input scene (.ply, .splat, or .spz).
    input: PathBuf,
    /// Output .spz path. Defaults to the input with the extension replaced.
    output: Option<PathBuf>,
    /// Wire format. `gspz` is the legacy in-house format kept for
    /// backward compat; `ngsp` is the standardised Niantic SPZ v4
    /// (smaller, multi-stream ZSTD).
    #[arg(long, value_enum, default_value_t = Encoder::Gspz)]
    format: Encoder,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Encoder {
    Gspz,
    Ngsp,
}

impl From<Encoder> for SpzEncoder {
    fn from(e: Encoder) -> Self {
        match e {
            Encoder::Gspz => SpzEncoder::Gspz,
            Encoder::Ngsp => SpzEncoder::NgspV4,
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let output = cli.output.unwrap_or_else(|| cli.input.with_extension("spz"));
    // Read raw — no sidecar transform applied. The output `.spz` lives
    // in the source frame and pairs with the same sidecar as the input
    // (just like the existing on-disk SPZ files). Applying the sidecar
    // here would bake an extra rotation into the bytes that the viewer
    // would then double-apply at load time.
    let gaussians = match cli.input.extension().and_then(|s| s.to_str()) {
        Some("ply") => ply::read_ply_file(&cli.input),
        Some("splat") => splat::read_splat_file(&cli.input),
        Some("spz") => spz::read_spz_file(&cli.input),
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
