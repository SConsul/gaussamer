fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/sarthak/gsplat_rs/data/sutro_tower.ply".to_string());
    let g = gsplat_io::read_scene(std::path::Path::new(&path));
    println!("count: {}", g.count());
    let raw = gsplat_render::Bbox::from_positions(&g.positions);
    let robust = gsplat_render::Bbox::from_positions_robust(&g.positions);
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
