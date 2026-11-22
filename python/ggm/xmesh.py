"""Reader for the .xmesh files written by mesher/src/xdm_mesh.cpp, plus point location."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class XMesh:
    verts: np.ndarray   # (nv, 3) x, y, z (mm)
    tets: np.ndarray    # (nt, 4) vertex ids
    tet_label: np.ndarray  # (nt,)
    tris: np.ndarray    # (nf, 3)
    tri_labels: np.ndarray  # (nf, 2) label pair (a, b); 0 = outside
    edges: np.ndarray   # (ne, 2) feature edges (triple/quad junction lines)

    def relabel(self, labelmap: np.ndarray) -> "XMesh":
        """Map mesher labels 1..G back to original labels via labelmap[i-1]; 0 stays 0."""
        lut = np.concatenate([[0], labelmap]).astype(np.int64)
        return XMesh(self.verts, self.tets, lut[self.tet_label], self.tris,
                     lut[self.tri_labels], self.edges)


def read_xmesh(path: str | Path) -> XMesh:
    raw = Path(path).read_bytes()
    assert raw[:8] == b"XMESH001", "not an xmesh file"
    nv, nt, nf, ne = np.frombuffer(raw, np.uint64, 4, 8).astype(int)
    off = 40
    V = np.frombuffer(raw, np.float64, nv * 3, off).reshape(nv, 3); off += nv * 24
    T = np.frombuffer(raw, np.int32, nt * 5, off).reshape(nt, 5); off += nt * 20
    F = np.frombuffer(raw, np.int32, nf * 5, off).reshape(nf, 5); off += nf * 20
    E = np.frombuffer(raw, np.int32, ne * 2, off).reshape(ne, 2)
    return XMesh(V, T[:, :4], T[:, 4], F[:, :3], np.sort(F[:, 3:5], 1), E)


def locate_labels(mesh: XMesh, pts: np.ndarray, k: int = 16, chunk: int = 100_000) -> np.ndarray:
    """Label of the tetrahedron containing each point (xyz). Points in no tet get 0.

    Candidates are the k tets with nearest centroids; the first one whose barycentric
    coordinates are all >= -eps wins.
    """
    P = mesh.verts[mesh.tets]                      # (nt, 4, 3)
    cent = P.mean(1)
    tree = cKDTree(cent)
    # inverse of the 3x3 edge matrices, for barycentric coordinates
    A = np.transpose(P[:, 1:] - P[:, :1], (0, 2, 1))   # (nt, 3, 3) columns = edges
    det = np.linalg.det(A)
    good = np.abs(det) > 1e-30
    Ainv = np.zeros_like(A)
    Ainv[good] = np.linalg.inv(A[good])
    out = np.zeros(len(pts), np.int64)
    todo_all = np.arange(len(pts))
    for kk in (k, 4 * k, 16 * k):            # widen the search for points not yet found
        if len(todo_all) == 0:
            break
        kk = min(kk, len(cent))
        nxt = []
        for s in range(0, len(todo_all), chunk):
            ids = todo_all[s:s + chunk]
            q = pts[ids]
            _, cand = tree.query(q, k=kk)
            cand = cand.reshape(len(q), -1)
            found = np.zeros(len(q), bool)
            for j in range(kk):
                todo = ~found
                if not todo.any():
                    break
                cj = cand[todo, j]
                lam = np.einsum("nij,nj->ni", Ainv[cj], q[todo] - P[cj, 0])
                l0 = 1 - lam.sum(1)
                inside = (lam.min(1) >= -1e-9) & (l0 >= -1e-9) & good[cj]
                idx = np.nonzero(todo)[0][inside]
                out[ids[idx]] = mesh.tet_label[cj[inside]]
                found[idx] = True
            nxt.append(ids[~found])
        todo_all = np.concatenate(nxt) if nxt else todo_all[:0]
    return out
