use std::path::PathBuf;

use clap::Parser;
use gsplat_io::{read_scene, spz};

#[derive(Parser)]
#[command(about = "Convert a .ply or .splat scene to .spz")]
struct Cli {
    /// Input scene (.ply or .splat).
    input: PathBuf,
    /// Output .spz path. Defaults to the input with the extension replaced.
    output: Option<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    let output = cli
        .output
        .unwrap_or_else(|| cli.input.with_extension("spz"));
    let gaussians = read_scene(&cli.input);
    spz::write_spz_file(&output, &gaussians);
    eprintln!(
        "wrote {}: {} gaussians, sh_degree {}, {} bytes",
        output.display(),
        gaussians.count(),
        gaussians.sh_degree.get(),
        std::fs::metadata(&output).unwrap().len(),
    );
}
