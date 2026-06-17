use std::io::Write;
use std::net::TcpStream;
use std::process::{Child, Command};
use std::sync::Mutex;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

const MAGIC: u32 = 0x4753_5054;
const VERSION: u32 = 1;

struct ViewerInner {
    process: Child,
    stream: TcpStream,
}

#[pyclass]
pub struct Viewer {
    inner: Mutex<ViewerInner>,
}

#[allow(clippy::too_many_arguments)]
fn send_gaussians(
    stream: &mut TcpStream,
    positions: PyReadonlyArray2<'_, f32>,
    rotations: PyReadonlyArray2<'_, f32>,
    scales: PyReadonlyArray2<'_, f32>,
    sh_dc: PyReadonlyArray2<'_, f32>,
    opacity: PyReadonlyArray1<'_, f32>,
    sh_degree: u8,
    sh_rest: Option<PyReadonlyArray2<'_, f32>>,
) {
    let n = positions.shape()[0];
    assert_eq!(positions.shape(), [n, 3]);
    assert_eq!(rotations.shape(), [n, 4]);
    assert_eq!(scales.shape(), [n, 3]);
    assert_eq!(sh_dc.shape(), [n, 3]);
    assert_eq!(opacity.shape(), [n]);

    let mut header = [0u8; 16];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4..8].copy_from_slice(&VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&(n as u32).to_le_bytes());
    header[12] = sh_degree;
    stream.write_all(&header).unwrap();

    let pos = positions.as_slice().unwrap();
    stream
        .write_all(bytemuck::cast_slice::<f32, u8>(pos))
        .unwrap();

    let rot = rotations.as_slice().unwrap();
    stream
        .write_all(bytemuck::cast_slice::<f32, u8>(rot))
        .unwrap();

    let sc = scales.as_slice().unwrap();
    stream
        .write_all(bytemuck::cast_slice::<f32, u8>(sc))
        .unwrap();

    let dc = sh_dc.as_slice().unwrap();
    stream
        .write_all(bytemuck::cast_slice::<f32, u8>(dc))
        .unwrap();

    let op = opacity.as_slice().unwrap();
    stream
        .write_all(bytemuck::cast_slice::<f32, u8>(op))
        .unwrap();

    if let Some(rest) = sh_rest {
        let r = rest.as_slice().unwrap();
        stream
            .write_all(bytemuck::cast_slice::<f32, u8>(r))
            .unwrap();
    }

    stream.flush().unwrap();
}

#[pymethods]
impl Viewer {
    #[new]
    #[pyo3(signature = (viewer_bin="gaussamer-viewer", port=9876))]
    fn new(viewer_bin: &str, port: u16) -> Self {
        let addr = format!("127.0.0.1:{port}");
        let process = Command::new(viewer_bin)
            .args(["--listen", &addr])
            .spawn()
            .unwrap();
        let stream = {
            let mut attempts = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                match TcpStream::connect(&addr) {
                    Ok(s) => break s,
                    Err(_) if attempts < 30 => attempts += 1,
                    Err(e) => panic!("{e}"),
                }
            }
        };
        Self {
            inner: Mutex::new(ViewerInner { process, stream }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (positions, rotations, scales, sh_dc, opacity, sh_degree=0, sh_rest=None))]
    fn update(
        &self,
        positions: PyReadonlyArray2<'_, f32>,
        rotations: PyReadonlyArray2<'_, f32>,
        scales: PyReadonlyArray2<'_, f32>,
        sh_dc: PyReadonlyArray2<'_, f32>,
        opacity: PyReadonlyArray1<'_, f32>,
        sh_degree: u8,
        sh_rest: Option<PyReadonlyArray2<'_, f32>>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        send_gaussians(
            &mut inner.stream,
            positions,
            rotations,
            scales,
            sh_dc,
            opacity,
            sh_degree,
            sh_rest,
        );
    }

    fn close(&self) {
        let mut inner = self.inner.lock().unwrap();
        drop(inner.stream.shutdown(std::net::Shutdown::Both));
        drop(inner.process.kill());
        drop(inner.process.wait());
    }
}
