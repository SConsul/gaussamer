fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/sarthak/gaussamer/data/sutro_tower.ply".to_string());
    let g = gaussamer_io::read_scene(std::path::Path::new(&path));
    println!("count: {}", g.count());
    let raw = gaussamer_render::Bbox::from_positions(&g.positions);
    let robust = gaussamer_render::Bbox::from_positions_robust(&g.positions);
    println!(
        "raw bbox:    min={:?} max={:?} size={:?} diag={}",
        raw.min,
        raw.max,
        raw.max - raw.min,
        raw.diag()
    );
    println!(
        "robust bbox: min={:?} max={:?} size={:?} diag={}",
        robust.min,
        robust.max,
        robust.max - robust.min,
        robust.diag()
    );
}
