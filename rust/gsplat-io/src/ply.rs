#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::BufReader;
use std::io::{Cursor, Read};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use glam::Vec3;
use gsplat_types::{Gaussians, ShDegree};
use ply_rs::parser::Parser;
use ply_rs::ply::{DefaultElement, ElementDef, Property};

#[cfg(not(target_arch = "wasm32"))]
pub fn read_ply_file(path: &Path) -> Gaussians {
    let file = File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    read_ply_bytes(&mmap)
}

pub fn read_ply_bytes(bytes: &[u8]) -> Gaussians {
    match try_read_fast(bytes) {
        Some(g) => g,
        None => read_ply_bytes_slow(bytes),
    }
}

pub fn read_ply_bytes_slow(bytes: &[u8]) -> Gaussians {
    let mut cursor = Cursor::new(bytes);
    read_ply_slow_reader(&mut cursor)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_ply_file_slow(path: &Path) -> Gaussians {
    let file = File::open(path).unwrap();
    let mut reader = BufReader::new(file);
    read_ply_slow_reader(&mut reader)
}

fn read_ply_slow_reader<R: Read>(reader: &mut R) -> Gaussians {
    let parser = Parser::<DefaultElement>::new();
    let ply = parser.read_ply(reader).unwrap();

    let vertex_def = ply.header.elements.get("vertex").unwrap();
    let sh_degree = detect_sh_degree_slow(vertex_def);
    let vertices = ply.payload.get("vertex").unwrap();

    let count = vertices.len();
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let mut positions = Vec::with_capacity(count);
    let mut sh_dc = Vec::with_capacity(count);
    let mut sh_rest = Vec::with_capacity(count * rest_per);
    let mut opacity = Vec::with_capacity(count);
    let mut scale = Vec::with_capacity(count);
    let mut rotation = Vec::with_capacity(count);

    for vertex in vertices {
        positions.push(Vec3::new(
            f32_prop(vertex, "x"),
            f32_prop(vertex, "y"),
            f32_prop(vertex, "z"),
        ));
        sh_dc.push(Vec3::new(
            f32_prop(vertex, "f_dc_0"),
            f32_prop(vertex, "f_dc_1"),
            f32_prop(vertex, "f_dc_2"),
        ));
        for i in 0..rest_per {
            sh_rest.push(f32_prop(vertex, &format!("f_rest_{i}")));
        }
        opacity.push(f32_prop(vertex, "opacity"));
        scale.push(Vec3::new(
            f32_prop(vertex, "scale_0"),
            f32_prop(vertex, "scale_1"),
            f32_prop(vertex, "scale_2"),
        ));
        rotation.push([
            f32_prop(vertex, "rot_0"),
            f32_prop(vertex, "rot_1"),
            f32_prop(vertex, "rot_2"),
            f32_prop(vertex, "rot_3"),
        ]);
    }

    Gaussians::new(
        opacity, positions, rotation, scale, sh_dc, sh_degree, sh_rest,
    )
}

fn detect_sh_degree_slow(vertex_def: &ElementDef) -> ShDegree {
    let mut rest_count = 0usize;
    for (name, _) in &vertex_def.properties {
        if name.starts_with("f_rest_") {
            rest_count += 1;
        }
    }
    match rest_count {
        0 => ShDegree::new(0),
        9 => ShDegree::new(1),
        24 => ShDegree::new(2),
        45 => ShDegree::new(3),
        n => panic!("unexpected f_rest property count: {n}"),
    }
}

fn f32_prop(elem: &DefaultElement, name: &str) -> f32 {
    let prop = elem.get(name).unwrap();
    let Property::Float(v) = prop else {
        panic!("property {name} is {prop:?}, expected Float");
    };
    *v
}

struct FastHeader {
    body_offset: usize,
    pos_off: [usize; 3],
    rot_off: [usize; 4],
    scale_off: [usize; 3],
    sh_dc_off: [usize; 3],
    sh_degree: ShDegree,
    sh_rest_off: Vec<usize>,
    opacity_off: usize,
    stride: usize,
    vertex_count: usize,
}

fn try_read_fast(bytes: &[u8]) -> Option<Gaussians> {
    let header = parse_header_with_index(bytes)?;
    let body = &bytes[header.body_offset..];
    Some(decode_body_with_index(body, header))
}

/// Parse a binary-little-endian PLY with only `property float` fields,
/// indexing each known gaussian field by name → byte offset within a vertex.
/// Works regardless of property ordering (Inria-canonical or otherwise).
fn parse_header_with_index(bytes: &[u8]) -> Option<FastHeader> {
    let terminator = b"\nend_header\n";
    let end = bytes
        .windows(terminator.len())
        .position(|w| w == terminator)?;
    let header_text = std::str::from_utf8(&bytes[..end]).ok()?;
    let body_offset = end + terminator.len();

    let mut lines = header_text.lines();
    if lines.next()? != "ply" {
        return None;
    }
    if !lines.next()?.starts_with("format binary_little_endian") {
        return None;
    }

    let mut vertex_count: Option<usize> = None;
    let mut properties: Vec<&str> = Vec::new();
    for line in lines {
        if let Some(rest) = line.strip_prefix("element vertex ") {
            vertex_count = Some(rest.parse().ok()?);
        } else if let Some(rest) = line.strip_prefix("property float ") {
            properties.push(rest);
        } else if line.starts_with("comment") || line.is_empty() {
            continue;
        } else {
            return None;
        }
    }

    let vertex_count = vertex_count?;
    let sh_degree = detect_sh_degree_from_props(&properties)?;
    let stride = properties.len() * 4;

    let find =
        |name: &str| -> Option<usize> { properties.iter().position(|p| *p == name).map(|i| i * 4) };

    let pos_off = [find("x")?, find("y")?, find("z")?];
    let sh_dc_off = [find("f_dc_0")?, find("f_dc_1")?, find("f_dc_2")?];
    let opacity_off = find("opacity")?;
    let scale_off = [find("scale_0")?, find("scale_1")?, find("scale_2")?];
    let rot_off = [
        find("rot_0")?,
        find("rot_1")?,
        find("rot_2")?,
        find("rot_3")?,
    ];
    let rest_per = sh_degree.rest_floats_per_gaussian();
    let mut sh_rest_off = Vec::with_capacity(rest_per);
    for i in 0..rest_per {
        sh_rest_off.push(find(&format!("f_rest_{i}"))?);
    }

    Some(FastHeader {
        body_offset,
        pos_off,
        rot_off,
        scale_off,
        sh_dc_off,
        sh_degree,
        sh_rest_off,
        opacity_off,
        stride,
        vertex_count,
    })
}

fn detect_sh_degree_from_props(properties: &[&str]) -> Option<ShDegree> {
    let rest_count = properties
        .iter()
        .filter(|p| p.starts_with("f_rest_"))
        .count();
    match rest_count {
        0 => Some(ShDegree::new(0)),
        9 => Some(ShDegree::new(1)),
        24 => Some(ShDegree::new(2)),
        45 => Some(ShDegree::new(3)),
        _ => None,
    }
}

fn decode_body_with_index(body: &[u8], header: FastHeader) -> Gaussians {
    let FastHeader {
        body_offset: _,
        pos_off,
        rot_off,
        scale_off,
        sh_dc_off,
        sh_degree,
        sh_rest_off,
        opacity_off,
        stride,
        vertex_count,
    } = header;
    let rest = sh_degree.rest_floats_per_gaussian();
    assert_eq!(body.len(), vertex_count * stride);

    // Body fields are independent per gaussian. Parallelize the per-field decode:
    // each `par_chunks_exact` pass is O(N) memory-bound, so multiple passes beat
    // a single sequential pass on multi-core machines.
    #[cfg(not(target_arch = "wasm32"))]
    let (positions, rotation, scale, sh_dc, opacity, sh_rest) = {
        use rayon::prelude::*;
        if vertex_count < 50_000 {
            decode_sequential(
                body,
                stride,
                &pos_off,
                &rot_off,
                &scale_off,
                &sh_dc_off,
                opacity_off,
                &sh_rest_off,
            )
        } else {
            let positions: Vec<Vec3> = body
                .par_chunks_exact(stride)
                .map(|chunk| read_vec3(chunk, &pos_off))
                .collect();
            let rotation: Vec<[f32; 4]> = body
                .par_chunks_exact(stride)
                .map(|chunk| {
                    [
                        read_f32(chunk, rot_off[0]),
                        read_f32(chunk, rot_off[1]),
                        read_f32(chunk, rot_off[2]),
                        read_f32(chunk, rot_off[3]),
                    ]
                })
                .collect();
            let scale: Vec<Vec3> = body
                .par_chunks_exact(stride)
                .map(|chunk| read_vec3(chunk, &scale_off))
                .collect();
            let sh_dc: Vec<Vec3> = body
                .par_chunks_exact(stride)
                .map(|chunk| read_vec3(chunk, &sh_dc_off))
                .collect();
            let opacity: Vec<f32> = body
                .par_chunks_exact(stride)
                .map(|chunk| read_f32(chunk, opacity_off))
                .collect();
            let sh_rest: Vec<f32> = body
                .par_chunks_exact(stride)
                .flat_map_iter(|chunk| sh_rest_off.iter().map(move |o| read_f32(chunk, *o)))
                .collect();
            (positions, rotation, scale, sh_dc, opacity, sh_rest)
        }
    };
    #[cfg(target_arch = "wasm32")]
    let (positions, rotation, scale, sh_dc, opacity, sh_rest) = decode_sequential(
        body,
        stride,
        &pos_off,
        &rot_off,
        &scale_off,
        &sh_dc_off,
        opacity_off,
        &sh_rest_off,
    );

    assert_eq!(sh_rest.len(), vertex_count * rest);
    Gaussians::new(
        opacity, positions, rotation, scale, sh_dc, sh_degree, sh_rest,
    )
}

fn read_f32(chunk: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(chunk[offset..offset + 4].try_into().unwrap())
}

fn read_vec3(chunk: &[u8], offsets: &[usize; 3]) -> Vec3 {
    Vec3::new(
        read_f32(chunk, offsets[0]),
        read_f32(chunk, offsets[1]),
        read_f32(chunk, offsets[2]),
    )
}

type DecodedFields = (
    Vec<Vec3>,
    Vec<[f32; 4]>,
    Vec<Vec3>,
    Vec<Vec3>,
    Vec<f32>,
    Vec<f32>,
);

#[expect(clippy::too_many_arguments)]
fn decode_sequential(
    body: &[u8],
    stride: usize,
    pos_off: &[usize; 3],
    rot_off: &[usize; 4],
    scale_off: &[usize; 3],
    sh_dc_off: &[usize; 3],
    opacity_off: usize,
    sh_rest_off: &[usize],
) -> DecodedFields {
    let count = body.len() / stride;
    let mut positions = Vec::with_capacity(count);
    let mut rotation = Vec::with_capacity(count);
    let mut scale = Vec::with_capacity(count);
    let mut sh_dc = Vec::with_capacity(count);
    let mut opacity = Vec::with_capacity(count);
    let mut sh_rest = Vec::with_capacity(count * sh_rest_off.len());
    for chunk in body.chunks_exact(stride) {
        positions.push(read_vec3(chunk, pos_off));
        rotation.push([
            read_f32(chunk, rot_off[0]),
            read_f32(chunk, rot_off[1]),
            read_f32(chunk, rot_off[2]),
            read_f32(chunk, rot_off[3]),
        ]);
        scale.push(read_vec3(chunk, scale_off));
        sh_dc.push(read_vec3(chunk, sh_dc_off));
        opacity.push(read_f32(chunk, opacity_off));
        for o in sh_rest_off {
            sh_rest.push(read_f32(chunk, *o));
        }
    }
    (positions, rotation, scale, sh_dc, opacity, sh_rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_deg0_blob() -> Vec<u8> {
        let header = b"ply\nformat binary_little_endian 1.0\n\
                       element vertex 1\n\
                       property float x\nproperty float y\nproperty float z\n\
                       property float nx\nproperty float ny\nproperty float nz\n\
                       property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
                       property float opacity\n\
                       property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
                       property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
                       end_header\n";
        let body: [f32; 17] = [
            1.0, 2.0, 3.0, // pos
            0.0, 0.0, 0.0, // normal (unused)
            0.5, 0.6, 0.7,  // sh_dc
            -1.0, // opacity
            -2.0, -2.0, -2.0, // log-scale
            1.0, 0.0, 0.0, 0.0, // rot
        ];
        let mut bytes = header.to_vec();
        for f in body {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes
    }

    fn expect_minimal_deg0(g: &Gaussians) {
        assert_eq!(g.count(), 1);
        assert_eq!(g.sh_degree.get(), 0);
        assert_eq!(g.positions[0], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(g.sh_dc[0], Vec3::new(0.5, 0.6, 0.7));
        assert_eq!(g.opacity[0], -1.0);
        assert_eq!(g.scale[0], Vec3::new(-2.0, -2.0, -2.0));
        assert_eq!(g.rotation[0], [1.0, 0.0, 0.0, 0.0]);
        assert!(g.sh_rest.is_empty());
    }

    #[test]
    fn fast_and_slow_paths_agree_on_minimal_blob() {
        let bytes = make_deg0_blob();
        expect_minimal_deg0(&read_ply_bytes(&bytes));
        expect_minimal_deg0(&read_ply_bytes_slow(&bytes));
    }
}
