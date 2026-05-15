use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use glam::Vec3;
use gsplat_types::{Gaussians, ShDegree};
use ply_rs::parser::Parser;
use ply_rs::ply::{DefaultElement, ElementDef, Property};

pub fn read_ply_file(path: &Path) -> Gaussians {
    let file = File::open(path).unwrap();
    let mut reader = BufReader::new(file);
    read_ply(&mut reader)
}

pub fn read_ply_bytes(bytes: &[u8]) -> Gaussians {
    let mut cursor = Cursor::new(bytes);
    read_ply(&mut cursor)
}

pub fn read_ply<R: Read>(reader: &mut R) -> Gaussians {
    let parser = Parser::<DefaultElement>::new();
    let ply = parser.read_ply(reader).unwrap();

    let vertex_def = ply.header.elements.get("vertex").unwrap();
    let sh_degree = detect_sh_degree(vertex_def);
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

fn detect_sh_degree(vertex_def: &ElementDef) -> ShDegree {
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
            -1.0, // opacity (logit)
            -2.0, -2.0, -2.0, // log-scale
            1.0, 0.0, 0.0, 0.0, // rot (w, x, y, z)
        ];
        let mut bytes = header.to_vec();
        for f in body {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parse_minimal_sh_deg0_blob() {
        let g = read_ply_bytes(&make_deg0_blob());
        assert_eq!(g.count(), 1);
        assert_eq!(g.sh_degree.get(), 0);
        assert_eq!(g.positions[0], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(g.sh_dc[0], Vec3::new(0.5, 0.6, 0.7));
        assert_eq!(g.opacity[0], -1.0);
        assert_eq!(g.scale[0], Vec3::new(-2.0, -2.0, -2.0));
        assert_eq!(g.rotation[0], [1.0, 0.0, 0.0, 0.0]);
        assert!(g.sh_rest.is_empty());
    }
}
