use std::io::Read;
use std::net::TcpListener;

use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

use crate::SceneUpdate;

const MAGIC: u32 = 0x4753_5054; // "GSPT"
const VERSION: u32 = 1;

fn read_f32_vec(stream: &mut impl Read, count: usize) -> Vec<f32> {
    let mut buf = vec![0f32; count];
    stream
        .read_exact(bytemuck::cast_slice_mut(&mut buf))
        .unwrap();
    buf
}

fn try_read_gaussians(stream: &mut impl Read) -> Option<Gaussians> {
    let mut magic_buf = [0u8; 4];
    match stream.read_exact(&mut magic_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return None,
        Err(e) => panic!("{e}"),
    }
    assert_eq!(u32::from_le_bytes(magic_buf), MAGIC);

    let mut rest = [0u8; 8];
    stream.read_exact(&mut rest).unwrap();
    let version = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
    assert_eq!(version, VERSION);
    let count = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;

    let mut tail = [0u8; 4];
    stream.read_exact(&mut tail).unwrap();
    let sh_degree = tail[0];
    let sh_deg = ShDegree::new(sh_degree);
    let rest_per = sh_deg.rest_floats_per_gaussian();

    let pos = read_f32_vec(stream, count * 3);
    let positions: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(&pos).to_vec();

    let rot = read_f32_vec(stream, count * 4);
    let rotations: Vec<[f32; 4]> = bytemuck::cast_slice::<f32, [f32; 4]>(&rot).to_vec();

    let sc = read_f32_vec(stream, count * 3);
    let scales: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(&sc).to_vec();

    let dc = read_f32_vec(stream, count * 3);
    let sh_dc: Vec<Vec3> = bytemuck::cast_slice::<f32, Vec3>(&dc).to_vec();

    let opacity = read_f32_vec(stream, count);
    let sh_rest = read_f32_vec(stream, count * rest_per);

    Some(Gaussians::new(
        opacity, positions, rotations, scales, sh_dc, sh_deg, sh_rest,
    ))
}

pub fn spawn_listener(addr: &str, scene_update: SceneUpdate) {
    let listener = TcpListener::bind(addr).unwrap();
    eprintln!("gaussamer: listening on {addr}");
    std::thread::Builder::new()
        .name("ipc-listener".into())
        .spawn(move || {
            for conn in listener.incoming() {
                let mut stream = conn.unwrap();
                eprintln!("gaussamer: client connected");
                if let Some(gaussians) = try_read_gaussians(&mut stream) {
                    scene_update.push(crate::SceneOp::Open(gaussians));
                }
                while let Some(gaussians) = try_read_gaussians(&mut stream) {
                    scene_update.push(crate::SceneOp::Replace(gaussians));
                }
                eprintln!("gaussamer: client disconnected");
            }
        })
        .unwrap();
}
