"""Compiles kernels.cu to kernels.ptx with NVIDIA's NVRTC. Needs Linux, but no GPU.

pip install nvidia-cuda-nvrtc-cu12==12.0.76
python build_ptx.py

The old NVRTC is deliberate: drivers reject PTX from a compiler newer than themselves.
"""

import ctypes
import importlib.metadata
from pathlib import Path

HERE = Path(__file__).parent
OPTIONS = [
    b"--gpu-architecture=compute_60",
    b"--std=c++17",
    b"-I" + str(HERE).encode(),
]


def load_nvrtc() -> ctypes.CDLL:
    files = importlib.metadata.files("nvidia-cuda-nvrtc-cu12")
    assert files is not None
    [path] = [f for f in files if f.name.startswith("libnvrtc.so")]
    return ctypes.CDLL(str(path.locate()))


def main() -> None:
    nvrtc = load_nvrtc()
    program = ctypes.c_void_p()
    source = (HERE / "kernels.cu").read_bytes()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, b"kernels.cu", 0, None, None) == 0
    options = (ctypes.c_char_p * len(OPTIONS))(*OPTIONS)
    status = nvrtc.nvrtcCompileProgram(program, len(OPTIONS), options)

    size = ctypes.c_size_t()
    assert nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)) == 0
    log = ctypes.create_string_buffer(size.value)
    assert nvrtc.nvrtcGetProgramLog(program, log) == 0
    print(log.value.decode())
    assert status == 0, status

    assert nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)) == 0
    ptx = ctypes.create_string_buffer(size.value)
    assert nvrtc.nvrtcGetPTX(program, ptx) == 0
    (HERE / "kernels.ptx").write_bytes(ptx.value)


main()
