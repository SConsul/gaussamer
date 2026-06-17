use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use gaussamer_io::ply;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let slow = args.iter().any(|a| a == "--slow");
    let path: PathBuf = args.iter().find(|a| !a.starts_with("--")).unwrap().into();

    let file_bytes = fs::metadata(&path).unwrap().len();

    let t = Instant::now();
    let g = if slow {
        ply::read_ply_file_slow(&path)
    } else {
        ply::read_ply_file(&path)
    };
    let elapsed = t.elapsed();

    let mb = file_bytes as f64 / 1e6;
    let s = elapsed.as_secs_f64();
    let m_gauss = g.count() as f64 / 1e6;
    let path_label = if slow { "[slow] " } else { "[fast] " };
    println!(
        "{path_label}{} | {:.2}M gaussians | sh_deg {} | {:.1} MB in {:.3}s ({:.1} MB/s, {:.2} Mg/s)",
        path.display(),
        m_gauss,
        g.sh_degree.get(),
        mb,
        s,
        mb / s,
        m_gauss / s,
    );
}
