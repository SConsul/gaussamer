use gaussamer_types::{Gaussians, ShDegree};
use glam::Vec3;

use super::Renderer;
use super::device::Device;
use super::params::Params;
use super::sort::{ScanSums, SortBuffers};
use crate::camera::Camera;

const SIZES: [u32; 7] = [1, 255, 2047, 2048, 2049, 100_000, 5_000_000];

/// Deterministic noise.
fn random(count: u32) -> Vec<u32> {
    (0..count)
        .scan(0x9e37_79b9_u32, |state, _| {
            *state ^= *state << 13;
            *state ^= *state >> 17;
            *state ^= *state << 5;
            Some(*state)
        })
        .collect()
}

/// Copies the array at `address`, which must hold `count` values in CPU memory.
fn read_cpu(address: u64, count: u32) -> Vec<u32> {
    // SAFETY: callers pass the address of a live CPU buffer.
    unsafe { std::slice::from_raw_parts(address as *const u32, count as usize) }.to_vec()
}

const fn write_cpu(address: u64, data: &[u32]) {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(address as *mut u32, data.len()) }
        .copy_from_slice(data);
}

#[test]
fn params_match_the_kernel_layout() {
    assert_eq!(size_of::<Params>(), 256 + 15 * 8 + 8 * 4);
}

#[test]
fn scan_matches_a_running_sum() {
    for count in SIZES {
        let values: Vec<u32> = random(count).into_iter().map(|v| v % 7).collect();
        let data = Device::Cpu.upload(&values);
        ScanSums::new(&Device::Cpu, count).scan(&Device::Cpu, Device::Cpu.address(&data), count);
        let expected: Vec<u32> = values
            .iter()
            .scan(0, |sum, v| {
                *sum += v;
                Some(*sum - v)
            })
            .collect();
        assert!(
            Device::Cpu.read(&data, count as usize) == expected,
            "{count}"
        );
    }
}

#[test]
fn sort_is_stable() {
    for (count, key_bits) in SIZES.into_iter().flat_map(|n| [(n, 13), (n, 32)]) {
        let mask = u32::MAX >> (u32::BITS - key_bits);
        let mut pairs: Vec<(u32, u32)> = random(count)
            .into_iter()
            .map(|k| k & mask)
            .zip(0..)
            .collect();
        let buffers = SortBuffers::new(&Device::Cpu, count);
        let input = buffers.input(&Device::Cpu);
        let (keys, values): (Vec<_>, Vec<_>) = pairs.iter().copied().unzip();
        write_cpu(input.keys, &keys);
        write_cpu(input.values, &values);
        let output = buffers.sort(&Device::Cpu, count, key_bits);
        pairs.sort_by_key(|&(key, _)| key);
        let (keys, values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        assert!(read_cpu(output.keys, count) == keys, "{count} {key_bits}");
        assert!(
            read_cpu(output.values, count) == values,
            "{count} {key_bits}"
        );
    }
}

fn camera() -> Camera {
    Camera::look_at(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    )
}

/// Opaque balls of the given colours, plus two specks that give the scene an extent.
fn balls(balls: &[(Vec3, Vec3)]) -> Gaussians {
    let specks = [Vec3::splat(-5.0), Vec3::splat(5.0)];
    let count = balls.len() + specks.len();
    let mut opacity = vec![9.0; balls.len()];
    opacity.resize(count, -9.0);
    Gaussians::new(
        opacity,
        balls.iter().map(|b| b.0).chain(specks).collect(),
        vec![[1.0, 0.0, 0.0, 0.0]; count],
        vec![Vec3::splat(0.2_f32.ln()); count],
        balls
            .iter()
            .map(|b| (b.1 - 0.5) / 0.282_094_8)
            .chain(specks)
            .collect(),
        ShDegree::new(0),
        vec![],
    )
}

fn pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
    pixels[4 * (y * width + x)..][..3].try_into().unwrap()
}

#[test]
fn nearer_splats_cover_farther_ones() {
    let (red, green) = (Vec3::X, Vec3::Y);
    let mut renderer = Renderer::on_cpu();
    for (near, far, expected) in [(red, green, 0), (green, red, 1)] {
        let scene = balls(&[(Vec3::new(0.0, 0.0, -1.0), far), (Vec3::Z, near)]);
        let resources = renderer.build_splats_resources(&scene);
        let center = pixel(
            &renderer.render(&resources, &camera(), (101, 101)),
            101,
            50,
            50,
        );
        assert!(
            center[expected] > 240 && center[1 - expected] < 15,
            "{center:?}"
        );
    }
}

#[test]
fn up_is_up() {
    let mut renderer = Renderer::on_cpu();
    let resources = renderer.build_splats_resources(&balls(&[(Vec3::Y, Vec3::ONE)]));
    let pixels = renderer.render(&resources, &camera(), (100, 100));
    let row = (0..100)
        .max_by_key(|&y| pixel(&pixels, 100, 50, y)[0])
        .unwrap();
    assert!((20..35).contains(&row), "{row}");
}

#[test]
fn an_empty_view_is_background() {
    let mut renderer = Renderer::on_cpu();
    let resources = renderer.build_splats_resources(&balls(&[(Vec3::Z * 50.0, Vec3::ONE)]));
    let pixels = renderer.render(&resources, &camera(), (33, 17));
    assert_eq!(pixels.len(), 33 * 17 * 4);
    assert!(pixels.chunks(4).all(|p| p == [5, 5, 10, 255]));
}
