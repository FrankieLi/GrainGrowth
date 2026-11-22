"""Minimal INRIMAGE-4 reader/writer (the format CGAL::Image_3 reads natively).

Array convention here: numpy (nz, ny, nx); the file stores x fastest.
Spacing and origin are (dz, dy, dx) and (z0, y0, x0), in mm. Origin is the centre
of voxel (0,0,0) and is written as TX/TY/TZ, which CGAL adds to every point.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_TYPES = {
    np.dtype(np.uint8): ("unsigned fixed", 8),
    np.dtype(np.uint16): ("unsigned fixed", 16),
    np.dtype(np.int16): ("signed fixed", 16),
    np.dtype(np.int32): ("signed fixed", 32),
    np.dtype(np.uint32): ("unsigned fixed", 32),
    np.dtype(np.float32): ("float", 32),
}


def write_inr(path: str | Path, a: np.ndarray, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    a = np.ascontiguousarray(a)
    if a.dtype not in _TYPES:
        raise ValueError(f"unsupported dtype {a.dtype}")
    typ, bits = _TYPES[a.dtype]
    nz, ny, nx = a.shape
    dz, dy, dx = spacing
    z0, y0, x0 = origin
    lines = [
        "#INRIMAGE-4#{", f"XDIM={nx}", f"YDIM={ny}", f"ZDIM={nz}", "VDIM=1",
        f"TYPE={typ}", f"PIXSIZE={bits} bits", "SCALE=2**0", "CPU=decm",
        f"VX={dx:.9g}", f"VY={dy:.9g}", f"VZ={dz:.9g}",
        f"TX={x0:.9g}", f"TY={y0:.9g}", f"TZ={z0:.9g}",
    ]
    head = "\n".join(lines) + "\n"
    head = head + "\n" * (256 - 4 - len(head)) + "##}\n"
    assert len(head) == 256, len(head)
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(a.astype(a.dtype.newbyteorder("<")).tobytes())


def read_inr(path: str | Path):
    raw = Path(path).read_bytes()
    end = raw.index(b"##}\n") + 4
    hdr = dict(l.split("=", 1) for l in raw[:end].decode().splitlines() if "=" in l)
    nx, ny, nz = int(hdr["XDIM"]), int(hdr["YDIM"]), int(hdr["ZDIM"])
    bits = int(hdr["PIXSIZE"].split()[0])
    typ = hdr["TYPE"]
    dt = {("unsigned fixed", 8): np.uint8, ("unsigned fixed", 16): np.uint16,
          ("signed fixed", 16): np.int16, ("signed fixed", 32): np.int32,
          ("unsigned fixed", 32): np.uint32, ("float", 32): np.float32}[(typ, bits)]
    a = np.frombuffer(raw[end:], dtype=np.dtype(dt).newbyteorder("<"), count=nx * ny * nz)
    sp = tuple(float(hdr[k]) for k in ("VZ", "VY", "VX"))
    org = tuple(float(hdr.get(k, 0)) for k in ("TZ", "TY", "TX"))
    return a.reshape(nz, ny, nx), sp, org
