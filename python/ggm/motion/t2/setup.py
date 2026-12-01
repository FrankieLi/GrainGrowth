"""Initial structure and per-pair properties for the T2 simulator: periodic Voronoi labels,
grain orientations from a simple texture, M gamma and gamma tables from a property model."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..properties import PropertyModel


def voronoi_labels(n: int, n_grains: int, seed: int, workers: int = 3):
    """Periodic Poisson-Voronoi labels 1..n_grains on an n^3 grid. Returns (labels, seeds),
    seeds in voxel coordinates (z, y, x). Seeds are drawn in unit-cube coordinates, so the
    same seed gives the same structure at every n (refinement studies)."""
    rng = np.random.default_rng(seed)
    unit = rng.random((n_grains, 3))
    pts = unit * n
    tree = cKDTree(pts, boxsize=n)
    lab = np.empty((n, n, n), np.int16)
    yx = np.stack(np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij"), -1)
    yx = yx.reshape(-1, 2)
    for z in range(n):
        q = np.concatenate([np.full((len(yx), 1), z + 0.5), yx], 1)
        lab[z] = (tree.query(q, workers=workers)[1] + 1).reshape(n, n)
    return lab, pts


def orientations(n_grains: int, seed: int, texture: dict | None = None) -> np.ndarray:
    """Passive quaternions (w, x, y, z), row 0 unused (identity).

    texture = None: uniform random. Otherwise {"components": k, "fraction": f,
    "spread_deg": s}: a fraction f of the grains lies around k random components with a
    Gaussian rotation spread of s degrees (rotation vector with that std per axis); it raises
    the share of low-angle boundaries above the 2% of a random texture."""
    rng = np.random.default_rng(seed)
    rot = Rotation.random(n_grains, random_state=rng)
    if texture:
        k = int(texture["components"])
        comps = Rotation.random(k, random_state=rng)
        pick = rng.random(n_grains) < float(texture["fraction"])
        which = rng.integers(0, k, n_grains)
        dev = Rotation.from_rotvec(np.radians(texture["spread_deg"])
                                   * rng.normal(size=(n_grains, 3)))
        q = rot.as_quat()
        q[pick] = (dev * comps[which])[pick].as_quat()
        rot = Rotation.from_quat(q)
    q = rot.as_quat()                                   # (x, y, z, w)
    out = np.zeros((n_grains + 1, 4))
    out[0, 0] = 1
    out[1:] = np.concatenate([q[:, 3:], q[:, :3]], 1)
    out[out[:, 0] < 0] *= -1
    return out


def pair_tables(quats: np.ndarray, model: PropertyModel | None, seed: int,
                m_iso: float = 1.0, chunk: int = 4000) -> dict:
    """Per-pair tables (G+1, G+1), symmetric: reduced mobility `m` = M gamma, `gamma`, class
    `cls` (-1 without a model). Every pair is drawn once, whether or not the grains ever
    meet, so a pair's properties do not depend on the run."""
    G1 = len(quats)
    m = np.full((G1, G1), float(m_iso))
    gam = np.ones((G1, G1))
    cls = np.full((G1, G1), -1, np.int64)
    if model is not None:
        rng = np.random.default_rng(seed)
        i, j = np.triu_indices(G1, 1)
        keep = i > 0
        i, j = i[keep], j[keep]
        for k0 in range(0, len(i), chunk):
            s = slice(k0, k0 + chunk)
            r = model.assign(quats[i[s]], quats[j[s]], rng)
            m[i[s], j[s]] = m[j[s], i[s]] = r["M_gamma"]
            gam[i[s], j[s]] = gam[j[s], i[s]] = r["gamma"]
            cls[i[s], j[s]] = cls[j[s], i[s]] = r["cls"]
    return dict(m=m, gamma=gam, cls=cls)
