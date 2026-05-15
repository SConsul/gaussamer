use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use gsplat_io::ply::read_ply_file;

fn main() {
    let arg = env::args().nth(1).unwrap();
    let path: PathBuf = arg.into();
    let file_bytes = fs::metadata(&path).unwrap().len();

    let t = Instant::now();
    let g = read_ply_file(&path);
    let elapsed = t.elapsed();

    let mb = file_bytes as f64 / 1e6;
    let s = elapsed.as_secs_f64();
    let m_gauss = g.count() as f64 / 1e6;
    println!(
        "{} | {:.2}M gaussians | sh_deg {} | {:.1} MB in {:.3}s ({:.1} MB/s, {:.2} Mg/s)",
        path.display(),
        m_gauss,
        g.sh_degree.get(),
        mb,
        s,
        mb / s,
        m_gauss / s,
    );
}
