"""Generalized balanced power diagram (GBPD) bed, step T1g (D-20261130-N99 to N103).

Grain i owns the points x where

    phi_i(x, t) = (x - s_i)^T A_i (x - s_i) - w_i

is smallest, with seed s_i (3), weight w_i (1) and a symmetric positive-definite matrix
A_i = expm(S_i) (S_i symmetric, 6): 10 parameters per grain. Faces are patches of the
quadrics phi_i = phi_j; cells may be non-convex or disconnected (checked by `topology`).
A_i = I gives Laguerre (power) cells, A_i = I with equal weights Voronoi cells.
Literature: Petrich et al., Front. Mater. 2021 (doi 10.3389/fmats.2021.760602); Alpers,
Fiedler, Gritzmann, Klemm, Phil. Mag. 2023; Telley, Liebling, Mocellin 1992-1996;
Weisz-Patrault et al., Mech. Ind. 2020; Jung and Redenbach, arXiv 2303.15275; Ballani,
arXiv 2601.18593.

Periodic box. Every grain has copies translated by whole box periods, so the diagram tiles
space and its faces never enter or leave through the walls: in a cut (non-periodic) box,
every quadruple point that crosses a wall adds or removes a small face, which made a
moving bed with v dt / h near 1 impossible to keep free of events (D-20261130-N100). Labels
in the box are the grain of the nearest copy; a face (i, j) of the label field is the union
of the pieces of its copies inside the box.

Motion: every parameter follows p(t) = p0 + v t + sum_k a_k sin(omega_k t + phase_k), a
drift, slow "wander" modes and fast modes (the short-time fluctuation knob of the plan's
assumption A4). Exact kinematics on the face F = phi_i - phi_j = 0 (conventions
D-20261130-N23: face (i, j) with i < j, normal i -> j, velocity positive when i grows,
kappa = k1 + k2 positive with the centre of curvature on j's side):

    n = grad F / |grad F|,  v_n = -(dF/dt) / |grad F|,
    kappa = -(tr H / |g| - g^T H g / |g|^3),  H = 2 (A_i - A_j).

Face meshes: each copy face is a graph over its mean plane; a regular triangle lattice in
that plane is lifted onto the exact quadric (closed-form root of a quadratic along the plane
normal) and clipped by marching triangles on c = min(phi_k - phi_i over all other copies k,
distance to the box walls); clip vertices are found by bisection on the exact surface, so
every vertex lies on the quadric and rim vertices on the exact triple curve or wall. Triple
lines are rim chains, quadruple points are solved by Newton from where a rim chain changes
its third copy. Internal units um and "interval"; `to_state` writes the groundtruth format
(mm, zyx).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm_frechet

from .groundtruth import FaceTable, FineLabels, Grains, GroundTruthState, Junctions, PatchMesh

MM = 1e-3                          # mm per um
SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))   # order of the 6 matrix entries
WALL = -1                          # constraint code of walls: WALL - (2 axis + side)
NONE = -100                        # vertex not on a rim


def _sym(v: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) symmetric."""
    m = np.zeros(v.shape[:-1] + (3, 3))
    for k, (a, b) in enumerate(SYM):
        m[..., a, b] = v[..., k]
        m[..., b, a] = v[..., k]
    return m


# ===================================================================== the diagram
@dataclass
class GBPD:
    """Time-dependent periodic GBPD in the box [lo, hi] (um, zyx). Per grain a 10-vector
    p = (s (3), w, S entries (6, order SYM)); p(t) = p0 + v t + sum_k amp sin(om t + ph).
    `copies` (C, 4) int: owner grain (0-based) and the period shift (kz, ky, kx)."""
    lo: np.ndarray
    hi: np.ndarray
    p0: np.ndarray                     # (N, 10)
    v: np.ndarray                      # (N, 10) per interval
    amp: np.ndarray                    # (N, 10, K)
    omega: np.ndarray                  # (K,) rad per interval
    phase: np.ndarray                  # (N, 10, K)
    copies: np.ndarray                 # (C, 4)
    meta: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_grains(self) -> int:
        return len(self.p0)

    @property
    def n(self) -> int:
        return len(self.copies)

    @property
    def owner(self) -> np.ndarray:
        return self.copies[:, 0]

    @property
    def period(self) -> np.ndarray:
        return self.hi - self.lo

    # ------------------------------------------------------------ parameters
    def grain_params(self, t: float):
        """Per grain (s, w, A, ds, dw, dA) at time t; A (N, 3, 3) SPD, dA = dA/dt."""
        key = ("g", float(t))
        if key in self._cache:
            return self._cache[key]
        arg = self.omega * t + self.phase
        p = self.p0 + self.v * t + (self.amp * np.sin(arg)).sum(-1)
        dp = self.v + (self.amp * self.omega * np.cos(arg)).sum(-1)
        S, dS = _sym(p[:, 4:]), _sym(dp[:, 4:])
        A = np.empty_like(S)
        dA = np.empty_like(S)
        for i in range(self.n_grains):
            A[i], dA[i] = expm_frechet(S[i], dS[i])
        out = (p[:, :3].copy(), p[:, 3].copy(), A, dp[:, :3].copy(), dp[:, 3].copy(), dA)
        self._put(key, out)
        return out

    def params(self, t: float):
        """Per copy (s, w, A, ds, dw, dA)."""
        s, w, A, ds, dw, dA = self.grain_params(t)
        o = self.owner
        sc = s[o] + self.copies[:, 1:] * self.period
        return sc, w[o], A[o], ds[o], dw[o], dA[o]

    def _put(self, key, val):
        if len(self._cache) > 128:
            self._cache.clear()
        self._cache[key] = val

    def quad_coeffs(self, t: float):
        """Per copy: phi(x) = x^T A x + b . x + c, and the same for d phi / dt."""
        key = ("q", float(t))
        if key in self._cache:
            return self._cache[key]
        s, w, A, ds, dw, dA = self.params(t)
        As = np.einsum("nab,nb->na", A, s)
        b = -2 * As
        c = np.einsum("na,na->n", s, As) - w
        dAs = np.einsum("nab,nb->na", dA, s)
        Ads = np.einsum("nab,nb->na", A, ds)
        db = -2 * (dAs + Ads)
        dc = np.einsum("na,na->n", s, dAs) + 2 * np.einsum("na,na->n", ds, As) - dw
        out = (A, b, c, dA, db, dc)
        self._put(key, out)
        return out

    # ------------------------------------------------------------ fields
    def phi(self, x: np.ndarray, t: float, copies=None, rate: bool = False) -> np.ndarray:
        """phi (or d phi / dt with rate=True) of copies (indices, default all) at points
        x (P, 3); returns (P, C')."""
        A, b, c, dA, db, dc = self.quad_coeffs(t)
        if rate:
            A, b, c = dA, db, dc
        g = np.arange(self.n) if copies is None else np.asarray(copies)
        x = np.asarray(x, float)
        z, y, xx = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        Ag = A[g]
        return (Ag[:, 0, 0] * z * z + Ag[:, 1, 1] * y * y + Ag[:, 2, 2] * xx * xx
                + 2 * (Ag[:, 0, 1] * z * y + Ag[:, 0, 2] * z * xx + Ag[:, 1, 2] * y * xx)
                + b[g, 0] * z + b[g, 1] * y + b[g, 2] * xx + c[g])

    def grad(self, x: np.ndarray, t: float, c) -> np.ndarray:
        """grad phi of copy c (scalar or (P,)) at points x (P, 3)."""
        A, b, *_ = self.quad_coeffs(t)
        c = np.broadcast_to(np.asarray(c), (len(x),))
        return 2 * np.einsum("pab,pb->pa", A[c], x) + b[c]

    def labels(self, x: np.ndarray, t: float, chunk: int = 200_000) -> np.ndarray:
        """Exact grain label (1-based) at points x (P, 3) um."""
        out = np.empty(len(x), np.int32)
        o = self.owner
        for a in range(0, len(x), chunk):
            out[a:a + chunk] = o[self.phi(x[a:a + chunk], t).argmin(1)] + 1
        return out

    def grid(self, spacing: float):
        """Voxel-centre axes of the box at `spacing` um."""
        shape = np.maximum(1, np.round((self.hi - self.lo) / spacing).astype(int))
        return [self.lo[k] + spacing * (np.arange(shape[k]) + 0.5) for k in range(3)]

    def label_grid(self, t: float, spacing: float, *, copies: bool = False,
                   gap: bool = False):
        """Grain labels (1-based; copy index + 1 with copies=True) on the voxel-centre grid
        (int16), optionally the gap between the two smallest phi of different grains."""
        cz, cy, cx = self.grid(spacing)
        lab = np.empty((len(cz), len(cy), len(cx)), np.int16)
        gp = np.empty(lab.shape, np.float32) if gap else None
        yy, xx = np.meshgrid(cy, cx, indexing="ij")
        o = self.owner
        sz = self.params(t)[0][:, 0]
        for k, z in enumerate(cz):
            pts = np.stack([np.full(yy.size, z), yy.ravel(), xx.ravel()], 1)
            use = self.slab_copies(sz, z)
            ph = self.phi(pts, t, use)
            am = ph.argmin(1)
            if gap:
                best = ph[np.arange(len(am)), am]
                ph[o[use][None, :] == o[use][am][:, None]] = np.inf
                gp[k] = (ph.min(1) - best).reshape(yy.shape)
            am = use[am]
            lab[k] = (am + 1 if copies else o[am] + 1).reshape(yy.shape)
        return (lab, gp) if gap else lab

    def slab_copies(self, sz: np.ndarray, z: float) -> np.ndarray:
        """Copies whose seed lies within `reach` um of the plane z (meta "reach", default
        the largest cell step); a cell never extends farther from its seed (checked against
        all copies in the tests)."""
        reach = self.meta.get("reach", float(self.period.max()) / 2)
        return np.flatnonzero(np.abs(sz - z) <= reach)

    def describe(self) -> dict:
        return dict(type="gbpd", lo_um=self.lo.tolist(), hi_um=self.hi.tolist(),
                    p0=self.p0.tolist(), v=self.v.tolist(), amp=self.amp.tolist(),
                    omega=self.omega.tolist(), phase=self.phase.tolist(),
                    copies=self.copies.tolist(), meta=self.meta)

    @staticmethod
    def from_dict(d: dict) -> "GBPD":
        a = {k: np.asarray(d[k], float) for k in ("p0", "v", "amp", "omega", "phase")}
        return GBPD(lo=np.asarray(d["lo_um"], float), hi=np.asarray(d["hi_um"], float),
                    copies=np.asarray(d["copies"], np.int64), meta=d.get("meta", {}), **a)

    @staticmethod
    def from_state(state: GroundTruthState) -> "GBPD":
        return GBPD.from_dict(json.loads(state.notes)["gbpd"])


# ===================================================================== bed generator
def bcc_seeds(box: np.ndarray, counts, offset) -> np.ndarray:
    """Body-centred lattice with `counts` cells per axis in a periodic box: points at
    (offset + m) step and (offset + 0.5 + m) step per axis, wrapped into the box."""
    step = box / np.asarray(counts)
    pts = []
    for sub in (0.0, 0.5):
        axes = [step[k] * (offset[k] + sub + np.arange(counts[k])) for k in range(3)]
        pts.append(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
    return np.mod(np.concatenate(pts), box)


def make_bed(seed: int = 0, *, box: float = 256.0, counts: tuple = (2, 2, 3),
             jitter: float = 0.02, aniso: float = 0.15, w_scale: float = 0.003,
             v_seed: float = 3.0, v_w: float = 0.018, v_S: float = 0.06,
             drift: float = 0.3, wander: float = 1.0, wander_period: tuple = (2.5, 5.0),
             fluct: float = 0.25, fluct_period: tuple = (0.4, 0.9), n_modes: int = 2,
             copy_margin: float = 0.6, t_range: tuple = (0.0, 5.0)) -> GBPD:
    """Random periodic GBPD on a body-centred lattice with `counts` cells per axis
    (2 prod(counts) grains). A common base metric S_base = log diag(1 / step^2), scaled to
    unit determinant, makes the lattice body-centred cubic in the metric of A, so the
    unperturbed cells are generic truncated octahedra (no degenerate vertices). Per grain:
    seed jitter `jitter` a, a random symmetric S of entry scale `aniso` added to S_base, a
    weight of scale w_scale a^2 (a = geometric mean cell step). Rate scales per interval:
    seeds v_seed um, weights v_w a^2, S entries v_S. Motion per parameter: drift (`drift`
    times the rate scale), `n_modes` slow sinusoids ("wander", periods uniform in
    `wander_period` intervals, peak rate `wander` times the scale) and `n_modes` fast ones
    (the A4 short-time fluctuation knob: periods in `fluct_period`, peak rate `fluct` times
    the scale). Wander keeps v dt / h near 1 without a cumulative drift that would make
    faces vanish within 5 intervals. Copies: every shift in {-1, 0, 1}^3 whose seed lies
    within `copy_margin` times the largest step of the box over `t_range`."""
    rng = np.random.default_rng(seed)
    L = np.full(3, float(box))
    lo, hi = np.zeros(3), L.copy()
    step = L / np.asarray(counts)
    a = float(np.exp(np.log(step).mean()))
    s = bcc_seeds(L, counts, rng.uniform(0, 1, 3))
    s = np.mod(s + rng.normal(0, jitter * a, s.shape), L)
    n = len(s)
    base = -2 * np.log(step)
    base -= base.mean()
    p0 = np.zeros((n, 10))
    p0[:, :3] = s
    p0[:, 3] = rng.normal(0, w_scale * a * a, n)
    p0[:, 4:] = rng.normal(0, aniso, (n, 6)) * np.array([1, 1, 1, .7, .7, .7])
    p0[:, 4:7] += base
    scale = np.r_[[v_seed] * 3, v_w * a * a, [v_S] * 6]
    v = drift * scale[None, :] * rng.normal(0, 1, (n, 10))
    om = np.r_[2 * np.pi / rng.uniform(*wander_period, n_modes),
               2 * np.pi / rng.uniform(*fluct_period, n_modes)]
    rel = np.r_[[wander] * n_modes, [fluct] * n_modes]
    # amplitude / omega: the peak rate of each sinusoid is rel * scale (times a normal draw)
    amp = (rel[None, None, :] * scale[None, :, None]
           * rng.normal(0, 1, (n, 10, 2 * n_modes)) / np.sqrt(n_modes)) / om[None, None, :]
    phase = rng.uniform(0, 2 * np.pi, (n, 10, 2 * n_modes))
    meta = dict(seed=seed, box=box, counts=list(counts), jitter=jitter, aniso=aniso,
                w_scale=w_scale, v_seed=v_seed, v_w=v_w, v_S=v_S, drift=drift,
                wander=wander, wander_period=list(wander_period), fluct=fluct,
                fluct_period=list(fluct_period), n_modes=n_modes, copy_margin=copy_margin)
    shifts = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    allc = np.array([(i, *k) for i in range(n) for k in shifts], np.int64)
    g = GBPD(lo=lo, hi=hi, p0=p0, v=v, amp=amp, omega=om, phase=phase, copies=allc, meta=meta)
    m = copy_margin * step.max()
    keep = np.zeros(len(allc), bool)
    for t in np.linspace(*t_range, 11):
        sc = g.params(t)[0]
        keep |= np.all((sc >= lo - m) & (sc <= hi + m), 1)
    g.copies = allc[keep]
    g._cache.clear()
    return g


# ===================================================================== topology
def pair_support(lab: np.ndarray, axes) -> dict:
    """Midpoints between 6-neighbour voxels of different labels, keyed by (a, b), a < b
    (labels as in `lab`). Values: (points (P, 3), count)."""
    pts, codes = [], []
    base = int(lab.max()) + 1
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        d = a[1:] != a[:-1]
        idx = np.nonzero(d)
        la, lb = a[1:][idx].astype(np.int64), a[:-1][idx].astype(np.int64)
        lo_, hi_ = np.minimum(la, lb), np.maximum(la, lb)
        rest = [k for k in range(3) if k != ax]
        coord = [None, None, None]
        coord[ax] = 0.5 * (axes[ax][idx[0]] + axes[ax][idx[0] + 1])
        coord[rest[0]] = axes[rest[0]][idx[1]]
        coord[rest[1]] = axes[rest[1]][idx[2]]
        pts.append(np.stack(coord, 1))
        codes.append(lo_ * base + hi_)
    P = np.concatenate(pts)
    C = np.concatenate(codes)
    o = np.argsort(C, kind="stable")
    P, C = P[o], C[o]
    u, start, cnt = np.unique(C, return_index=True, return_counts=True)
    return {(int(c // base), int(c % base)): (P[s:s + k], int(k))
            for c, s, k in zip(u, start, cnt)}


def topology(g: GBPD, t: float, spacing: float = 2.0, components: bool = True) -> dict:
    """Grain-pair face set and voxel-face counts, copy pairs of one grain that touch
    (self faces), and connected components of every grain (periodic) on a label grid."""
    from scipy import ndimage
    clab = g.label_grid(t, spacing, copies=True)
    o = np.r_[-1, g.owner]
    lab = (o[clab] + 1).astype(np.int16)
    axes = g.grid(spacing)
    csup = pair_support(clab, axes)
    self_faces = sum(c for (a, b), (_, c) in csup.items() if o[a] == o[b])
    sup = pair_support(lab, axes)
    count = {p: c for p, (_, c) in sup.items()}
    comp = {}
    if components:
        for i in range(1, g.n_grains + 1):
            m = lab == i
            if not m.any():
                comp[i] = 0
                continue
            lb, k = ndimage.label(m)
            if k > 1:                    # merge labels across the periodic walls
                parent = list(range(k + 1))

                def find(x):
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x
                for ax in range(3):
                    a0 = np.take(lb, 0, axis=ax)
                    a1 = np.take(lb, -1, axis=ax)
                    both = (a0 > 0) & (a1 > 0)
                    for u, w in set(zip(a0[both].tolist(), a1[both].tolist())):
                        parent[find(u)] = find(w)
                k = len({find(x) for x in range(1, k + 1)})
            comp[i] = int(k)
    return dict(faces=set(count), count=count, components=comp, self_faces=int(self_faces),
                lab=lab)


# ===================================================================== face meshes
@dataclass
class FaceMesh:
    pair: tuple                        # grain pair (i, j) 1-based, i < j
    cpair: tuple                       # copy pair (a, b), owner(a) + 1 = i
    V: np.ndarray                      # (nv, 3) um
    T: np.ndarray                      # (nt, 3)
    active: np.ndarray                 # (nv,) constraint code at rim vertices, NONE inside
    rim: np.ndarray                    # (nv,) bool: vertex on the mesh boundary
    info: dict
    corner_v: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    corner_codes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int64))

    def vertex_codes(self) -> dict:
        """Constraint codes of rim vertices: one code, or two at a corner."""
        d = {int(v): {int(c)} for v, c in zip(np.flatnonzero(self.active > NONE + 1),
                                               self.active[self.active > NONE + 1])}
        for v, cc in zip(self.corner_v, self.corner_codes):
            d[int(v)] = {int(cc[0]), int(cc[1])}
        return d


def _plane_frame(n0):
    a = np.array([1.0, 0, 0]) if abs(n0[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n0, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n0, e1)                       # e1 x e2 = n0
    return e1, e2


class _FaceGeom:
    """Lifting from a face's plane onto the quadric F = phi_a - phi_b = 0 (copies a, b)
    and the clip function there."""

    def __init__(self, g: GBPD, a: int, b: int, t: float, p0, n0):
        self.g, self.a, self.b, self.t = g, a, b, t
        A, bb, c, *_ = g.quad_coeffs(t)
        self.Ad = A[a] - A[b]
        self.bd = bb[a] - bb[b]
        self.cd = c[a] - c[b]
        self.p0, self.n0 = p0, n0
        self.e1, self.e2 = _plane_frame(n0)
        self.a2 = n0 @ self.Ad @ n0
        self.others = np.array([k for k in range(g.n) if k not in (a, b)], int)

    def lift(self, uv):
        q = self.p0 + uv[:, :1] * self.e1 + uv[:, 1:2] * self.e2
        Fq = np.einsum("pa,ab,pb->p", q, self.Ad, q) + q @ self.bd + self.cd
        b1 = 2 * q @ self.Ad @ self.n0 + self.bd @ self.n0
        disc = b1 * b1 - 4 * self.a2 * Fq
        ok = disc >= 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        den = b1 + np.where(b1 >= 0, sq, -sq)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = np.where(np.abs(den) > 0, -2 * Fq / den, np.nan)
        ok &= np.isfinite(tau)
        return q + np.nan_to_num(tau)[:, None] * self.n0, ok

    def clip(self, x):
        """c(x) = min over other copies (phi_k - phi_a) and wall distances, and the code of
        the active constraint (copy index >= 0, or WALL - (2 axis + side))."""
        g = self.g
        ph = g.phi(x, self.t, np.r_[self.a, self.others])
        C = np.concatenate([ph[:, 1:] - ph[:, :1], x - g.lo, g.hi - x], 1)
        k = C.argmin(1)
        no = len(self.others)
        wk = k - no                                   # 0..2 lo walls, 3..5 hi walls
        code = np.where(k < no, self.others[np.minimum(k, no - 1)],
                        WALL - (2 * (wk % 3) + (wk // 3)))
        return C[np.arange(len(x)), k], code


def mesh_face(g: GBPD, a: int, b: int, t: float, support: np.ndarray, edge: float = 1.0,
              margin: float = 4.0, n_bisect: int = 48, rim_refine: int = 4) -> FaceMesh:
    """Fine mesh of the face between copies a and b (owner(a) < owner(b)) at time t, from
    support points near the face (label-pair midpoints). Rim edges are split into
    `rim_refine` pieces on the exact triple curve (or wall curve), so the chords of
    neighbouring faces along a triple line leave gaps of order (edge / rim_refine)^2 times
    the line curvature."""
    p0 = support.mean(0)
    gF0 = g.grad(p0[None], t, a)[0] - g.grad(p0[None], t, b)[0]
    if len(support) >= 3:
        _, _, vt = np.linalg.svd(support - p0, full_matrices=False)
        n0 = vt[-1]
    else:
        n0 = gF0 / np.linalg.norm(gF0)
    if gF0 @ n0 < 0:
        n0 = -n0
    geo = _FaceGeom(g, a, b, t, p0, n0)
    rel = support - p0
    u, v = rel @ geo.e1, rel @ geo.e2
    u0, u1 = u.min() - margin, u.max() + margin
    v0, v1 = v.min() - margin, v.max() + margin
    hv = edge * np.sqrt(3) / 2
    nu = int(np.ceil((u1 - u0) / edge)) + 2
    nv = int(np.ceil((v1 - v0) / hv)) + 1
    iu, iv = np.meshgrid(np.arange(nu), np.arange(nv), indexing="xy")
    UV = np.stack([(u0 + edge * (iu + 0.5 * (iv % 2))).ravel(), (v0 + hv * iv).ravel()], 1)
    X, ok = geo.lift(UV)
    c, _ = geo.clip(X)
    inside = ok & (c >= 0)
    vid = lambda i, r: r * nu + i
    tris = []
    for r in range(nv - 1):
        i = np.arange(nu - 1)
        if r % 2 == 0:
            tris += [np.stack([vid(i, r), vid(i + 1, r), vid(i, r + 1)], 1),
                     np.stack([vid(i + 1, r), vid(i + 1, r + 1), vid(i, r + 1)], 1)]
        else:
            tris += [np.stack([vid(i, r), vid(i + 1, r + 1), vid(i, r + 1)], 1),
                     np.stack([vid(i, r), vid(i + 1, r), vid(i + 1, r + 1)], 1)]
    T = np.concatenate(tris)
    cnt = inside[T].sum(1)
    keep_full = T[cnt == 3]
    part = T[(cnt == 1) | (cnt == 2)]
    bad = ~ok[part].all(1)
    info = dict(n_lattice=int(len(UV)), unliftable=int(bad.sum()))
    part = part[~bad]
    pins = inside[part]
    one = pins.sum(1) == 1
    odd = np.where(one, pins.argmax(1), (~pins).argmax(1))
    rot = np.stack([part[np.arange(len(part)), (odd + k) % 3] for k in range(3)], 1)
    ea = np.concatenate([rot[:, [0, 1]], rot[:, [0, 2]]])
    uk, inv = np.unique(np.sort(ea, 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    ia = np.where(inside[uk[:, 0]], uk[:, 0], uk[:, 1])
    ib = np.where(inside[uk[:, 0]], uk[:, 1], uk[:, 0])
    lo_s, hi_s = np.zeros(len(uk)), np.ones(len(uk))
    for _ in range(n_bisect):
        mid = 0.5 * (lo_s + hi_s)
        xm, okm = geo.lift(UV[ia] + mid[:, None] * (UV[ib] - UV[ia]))
        cm, _ = geo.clip(xm)
        inn = okm & (cm >= 0)
        lo_s = np.where(inn, mid, lo_s)
        hi_s = np.where(inn, hi_s, mid)
    s_ = 0.5 * (lo_s + hi_s)
    XE, okE = geo.lift(UV[ia] + s_[:, None] * (UV[ib] - UV[ia]))
    _, codeE = geo.clip(XE)
    info["unliftable"] += int((~okE).sum())
    nV = len(UV)
    Vall = np.concatenate([X, XE])
    active = np.concatenate([np.full(nV, NONE), codeE])
    n_p = len(rot)
    e01, e02 = nV + inv[:n_p], nV + inv[n_p:]
    r2 = rot[~one]                 # odd vertex outside: (o, p, q), keep p, q
    # a corner of the face (third copy or wall changes between the two crossings) inside
    # a triangle: insert the exact corner point instead of cutting it off
    ca, cb = codeE[inv[:n_p]], codeE[inv[n_p:]]
    corner = ca != cb
    cpts, cidx, ccodes = [], np.full(n_p, -1), []
    nxt = len(Vall)
    for k in np.flatnonzero(corner):
        x0 = 0.5 * (XE[inv[k]] + XE[inv[n_p + k]])
        x = _solve_point(geo, x0, [int(ca[k]), int(cb[k])])
        if x is not None and np.linalg.norm(x - x0) < 2 * edge:
            cpts.append(x)
            ccodes.append((int(ca[k]), int(cb[k])))
            cidx[k] = nxt
            nxt += 1
    info["corners"] = int(len(cpts))
    n_corner0 = len(Vall)
    if cpts:
        Vall = np.concatenate([Vall, np.array(cpts)])
        active = np.concatenate([active, np.full(len(cpts), NONE + 1)])  # two constraints
    c1 = one & (cidx >= 0)
    c2 = ~one & (cidx >= 0)
    p1, p2 = one & ~c1, ~one & ~c2
    Tall = np.concatenate([
        keep_full,
        np.stack([rot[p1][:, 0], e01[p1], e02[p1]], 1),
        np.stack([rot[c1][:, 0], e01[c1], cidx[c1]], 1),
        np.stack([rot[c1][:, 0], cidx[c1], e02[c1]], 1),
        np.stack([rot[~one][:, 1], rot[~one][:, 2], e02[~one]], 1),
        np.stack([rot[p2][:, 1], e02[p2], e01[p2]], 1),
        np.stack([rot[c2][:, 1], e02[c2], cidx[c2]], 1),
        np.stack([rot[c2][:, 1], cidx[c2], e01[c2]], 1)])
    if rim_refine > 1:
        Vall, Tall, active = _refine_rim(geo, Vall, Tall, active, rim_refine)
    edge_lat = np.zeros(len(Vall), bool)              # lattice vertices on the domain edge
    edge_lat[:nV] = ((iu == 0) | (iu == nu - 1) | (iv == 0) | (iv == nv - 1)).ravel()
    used = np.unique(Tall)
    remap = np.full(len(Vall), -1)
    remap[used] = np.arange(len(used))
    V, T, active = Vall[used], remap[Tall], active[used]
    ed = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    ue, ce = np.unique(ed, axis=0, return_counts=True)
    rim = np.zeros(len(V), bool)
    rim[ue[ce == 1].ravel()] = True
    info["truncated"] = int((rim & edge_lat[used]).sum())     # face reaches the lattice edge
    gF = g.grad(V, t, a) - g.grad(V, t, b)
    info["min_cos_graph"] = float(((gF @ n0) / np.linalg.norm(gF, axis=1)).min()) \
        if len(V) else np.nan
    o = g.owner
    cv = remap[np.arange(len(cpts)) + n_corner0] if cpts else np.zeros(0, np.int64)
    return FaceMesh(pair=(int(o[a]) + 1, int(o[b]) + 1), cpair=(a, b), V=V, T=T,
                    active=active, rim=rim, info=info, corner_v=cv,
                    corner_codes=np.array(ccodes, np.int64).reshape(-1, 2))


def _constraint(geo: "_FaceGeom", code: int, x: np.ndarray):
    """Value and gradient of one clip constraint at points x (P, 3)."""
    g = geo.g
    if code >= 0:
        ph = g.phi(x, geo.t, [geo.a, code])
        return ph[:, 1] - ph[:, 0], g.grad(x, geo.t, code) - g.grad(x, geo.t, geo.a)
    idx = WALL - code
    ax, side = idx // 2, idx % 2
    e = np.zeros((len(x), 3))
    if side == 0:
        e[:, ax] = 1.0
        return x[:, ax] - g.lo[ax], e
    e[:, ax] = -1.0
    return g.hi[ax] - x[:, ax], e


def _surface(geo: "_FaceGeom", x: np.ndarray):
    g = geo.g
    ph = g.phi(x, geo.t, [geo.a, geo.b])
    return ph[:, 0] - ph[:, 1], g.grad(x, geo.t, geo.a) - g.grad(x, geo.t, geo.b)


def _solve_point(geo, x0, codes, iters: int = 30, tol: float = 1e-11):
    """Point on the face surface where both constraints vanish (Newton, 3 x 3)."""
    x = np.asarray(x0, float)[None].copy()
    for _ in range(iters):
        f0, g0 = _surface(geo, x)
        f1, g1 = _constraint(geo, codes[0], x)
        f2, g2 = _constraint(geo, codes[1], x)
        J = np.stack([g0[0], g1[0], g2[0]])
        if abs(np.linalg.det(J)) < 1e-12 * np.prod(np.linalg.norm(J, axis=1)):
            return None
        dx = np.linalg.solve(J, -np.array([f0[0], f1[0], f2[0]]))
        x = x + dx
        if np.linalg.norm(dx) < tol:
            return x[0]
    return x[0] if np.linalg.norm(dx) < 1e-6 else None


def _project_curve(geo, x, code, iters: int = 8):
    """Project points onto the curve {surface = 0, constraint `code` = 0} (Gauss-Newton,
    minimum-norm steps)."""
    for _ in range(iters):
        f0, g0 = _surface(geo, x)
        f1, g1 = _constraint(geo, code, x)
        J = np.stack([g0, g1], 1)                         # (P, 2, 3)
        r = np.stack([f0, f1], 1)
        x = x - np.einsum("pam,pm->pa", np.linalg.pinv(J), r)
    return x


def _refine_rim(geo, V, T, active, r):
    """Split every rim edge whose two ends share one constraint into r pieces on the exact
    curve; its triangle becomes a fan from the opposite vertex."""
    ed = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = np.sort(ed, 1)
    ue, inv, ce = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nT = len(T)
    is_rim = ce[inv] == 1
    tri = np.arange(3 * nT) % nT
    loc = np.arange(3 * nT) // nT                         # edge k of the triangle: (k, k+1)
    p, q = ed[:, 0], ed[:, 1]
    same = (active[p] == active[q]) & (active[p] > NONE + 1)
    sel = np.flatnonzero(is_rim & same)
    # one refined edge per triangle at most
    _, first = np.unique(tri[sel], return_index=True)
    sel = sel[first]
    if not len(sel):
        return V, T, active
    newV, newA = [V], [active]
    nxt = len(V)
    out_t = np.ones(nT, bool)
    fans = []
    for code in np.unique(active[p[sel]]):
        ss = sel[active[p[sel]] == code]
        P0, Q0 = V[p[ss]], V[q[ss]]
        fr = (np.arange(1, r) / r)
        X = P0[:, None, :] + fr[None, :, None] * (Q0 - P0)[:, None, :]
        X = _project_curve(geo, X.reshape(-1, 3), int(code)).reshape(len(ss), r - 1, 3)
        ids = nxt + np.arange(len(ss) * (r - 1)).reshape(len(ss), r - 1)
        nxt += ids.size
        newV.append(X.reshape(-1, 3))
        newA.append(np.full(ids.size, code))
        opp = T[tri[ss], (loc[ss] + 2) % 3]
        chain = np.concatenate([p[ss][:, None], ids, q[ss][:, None]], 1)
        for k in range(r):
            fans.append(np.stack([chain[:, k], chain[:, k + 1], opp], 1))
        out_t[tri[ss]] = False
    return (np.concatenate(newV), np.concatenate([T[out_t]] + fans),
            np.concatenate(newA))


# ===================================================================== exact face fields
def vertex_fields(g: GBPD, a: int, b: int, t: float, X: np.ndarray) -> dict:
    """Exact unit normal (a -> b), v_n, kappa and |grad F| at points on the face of copies
    a and b."""
    A, *_ = g.quad_coeffs(t)
    gF = g.grad(X, t, a) - g.grad(X, t, b)
    gn = np.linalg.norm(gF, axis=1)
    rate = g.phi(X, t, [a, b], rate=True)
    H = 2 * (A[a] - A[b])
    kappa = -(np.trace(H) / gn - np.einsum("pa,ab,pb->p", gF, H, gF) / gn ** 3)
    return dict(n=gF / gn[:, None], v=-(rate[:, 0] - rate[:, 1]) / gn, kappa=kappa, gnorm=gn)


def tri_area_vec(V, T):
    p = V[T]
    return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


@dataclass
class Snapshot:
    t: float
    pairs: np.ndarray                   # (F, 2) grain pairs, 1-based
    meshes: list                        # FaceMesh per copy face
    mface: np.ndarray                   # (M,) face row of each mesh
    fields: list                        # vertex fields per mesh
    area: np.ndarray                    # (F,) um^2
    flux: np.ndarray                    # (F,) um^3 per interval: integral of v_n
    kappa: np.ndarray                   # (F,) area-weighted mean
    plane: np.ndarray                   # (F, 3)
    vstd: np.ndarray                    # (F,) area-weighted std of v_n along the face
    info: dict


def copy_faces(g: GBPD, t: float, spacing: float = 2.0) -> dict:
    """Copy pairs (a, b) with owner(a) < owner(b) that share a face in the box, with their
    support points, grouped by grain pair."""
    clab = g.label_grid(t, spacing, copies=True)
    sup = pair_support(clab, g.grid(spacing))
    o = g.owner
    out = {}
    for (a1, b1), (P, c) in sup.items():
        a, b = a1 - 1, b1 - 1
        if o[a] == o[b]:
            continue
        if o[a] > o[b]:
            a, b = b, a
        out.setdefault((int(o[a]) + 1, int(o[b]) + 1), []).append(((a, b), P))
    return out


def snapshot(g: GBPD, t: float, *, edge: float = 1.0, support_spacing: float = 2.0,
             pairs=None) -> Snapshot:
    """Face meshes and exact per-face integrals at time t."""
    cf = copy_faces(g, t, support_spacing)
    if pairs is None:
        pairs = sorted(cf)
    pairs = [tuple(int(x) for x in p) for p in pairs]
    F = len(pairs)
    meshes, mface, fields = [], [], []
    area, flux, kap, vstd = (np.zeros(F) for _ in range(4))
    pl = np.zeros((F, 3))
    vsum2 = np.zeros(F)
    missing = [p for p in pairs if p not in cf]
    for f, p in enumerate(pairs):
        for (a, b), P in cf.get(p, []):
            for margin in (4.0, 12.0, 30.0):         # grow the lattice if the face reaches it
                m = mesh_face(g, a, b, t, P, edge=edge, margin=margin)
                if not m.info["truncated"]:
                    break
            if not len(m.T):
                continue
            fv = vertex_fields(g, a, b, t, m.V)
            av = tri_area_vec(m.V, m.T)
            ar = np.linalg.norm(av, axis=1)
            vt = fv["v"][m.T].mean(1)
            area[f] += ar.sum()
            flux[f] += (ar * vt).sum()
            vsum2[f] += (ar * vt * vt).sum()
            kap[f] += (ar * fv["kappa"][m.T].mean(1)).sum()
            pl[f] += av.sum(0)
            meshes.append(m)
            mface.append(f)
            fields.append(fv)
    with np.errstate(invalid="ignore", divide="ignore"):
        kap = kap / area
        vm = flux / area
        vstd = np.sqrt(np.maximum(vsum2 / area - vm * vm, 0))
        pl = pl / np.linalg.norm(pl, axis=1, keepdims=True)
    info = dict(missing=missing, n_copy_faces=len(meshes),
                truncated=int(sum(m.info["truncated"] for m in meshes)),
                unliftable=int(sum(m.info["unliftable"] for m in meshes)),
                min_cos_graph=float(min(m.info["min_cos_graph"] for m in meshes)),
                n_tri=int(sum(len(m.T) for m in meshes)))
    return Snapshot(t=t, pairs=np.asarray(pairs, np.int64).reshape(-1, 2), meshes=meshes,
                    mface=np.asarray(mface, np.int64), fields=fields, area=area, flux=flux,
                    kappa=kap, plane=pl, vstd=vstd, info=info)


def interval_integrals(g: GBPD, t0: float, t1: float, pairs, *, n_sub: int = 4,
                       order: int = 3, edge: float = 2.0) -> dict:
    """Composite Gauss-Legendre integrals over [t0, t1] per face: displacement
    D = int (flux / area) dt (as the T1 tracker accumulates it), swept volume
    V = int flux dt and the time-mean area."""
    xg, wg = np.polynomial.legendre.leggauss(order)
    F = len(pairs)
    D, V, Abar = np.zeros(F), np.zeros(F), np.zeros(F)
    h = (t1 - t0) / n_sub
    for k in range(n_sub):
        for x, w in zip(xg, wg):
            tq = t0 + k * h + 0.5 * h * (x + 1)
            sn = snapshot(g, tq, edge=edge, pairs=pairs)
            ww = 0.5 * h * w
            V += ww * sn.flux
            D += ww * sn.flux / np.maximum(sn.area, 1e-300)
            Abar += ww * sn.area / (t1 - t0)
    return dict(D=D, V=V, Abar=Abar)


# ===================================================================== junctions
def _chains(edges) -> list:
    """Order undirected edges into vertex chains (open or closed)."""
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    seen = set()
    out = []
    for s in [v for v in adj if len(adj[v]) != 2] + list(adj):
        for nb in adj[s]:
            if (min(s, nb), max(s, nb)) in seen:
                continue
            seen.add((min(s, nb), max(s, nb)))
            ch, cur = [s], nb
            while True:
                ch.append(cur)
                nxt = [w for w in adj[cur] if (min(cur, w), max(cur, w)) not in seen]
                if len(adj[cur]) != 2 or not nxt:
                    break
                seen.add((min(cur, nxt[0]), max(cur, nxt[0])))
                cur = nxt[0]
            out.append(ch)
    return out


def junction_velocity(g: GBPD, t: float, X: np.ndarray, copies: list) -> np.ndarray:
    """Velocity of points where phi of all `copies` agree: min-norm solution of
    grad(phi_c0 - phi_ck) . u = -d(phi_c0 - phi_ck)/dt."""
    rate = g.phi(X, t, copies, rate=True)
    g0 = g.grad(X, t, copies[0])
    J = np.stack([g0 - g.grad(X, t, c) for c in copies[1:]], 1)        # (P, m, 3)
    r = -np.stack([rate[:, 0] - rate[:, k] for k in range(1, len(copies))], 1)
    return np.einsum("pam,pm->pa", np.linalg.pinv(J), r)


def _rim_edges(m: FaceMesh):
    ed = np.sort(np.concatenate([m.T[:, [0, 1]], m.T[:, [1, 2]], m.T[:, [2, 0]]]), 1)
    ue, ce = np.unique(ed, axis=0, return_counts=True)
    return ue[ce == 1]


def triple_lines(g: GBPD, sn: Snapshot) -> dict:
    """Rim chains of the copy face (a, b) along third copy c > a, b (each piece once),
    ending at the exact corner points (quadruple points or wall contacts)."""
    lines = []
    o = g.owner
    for m in sn.meshes:
        a, b = m.cpair
        be = _rim_edges(m)
        vc = m.vertex_codes()
        allc = {c for cs in vc.values() for c in cs if c >= 0 and c > max(a, b)}
        for c in sorted(allc):
            sel = [(p, q) for p, q in be if c in vc.get(int(p), ()) and c in vc.get(int(q), ())]
            for ch in _chains(sel):
                if len(ch) >= 2:
                    lines.append(((a, b, int(c)), m.V[ch]))
    if not lines:
        return {}
    vel = [junction_velocity(g, sn.t, P, list(cp)) for cp, P in lines]
    return dict(tl_grains=np.array([sorted(o[list(cp)] + 1) for cp, _ in lines], np.int64),
                tl_offsets=np.r_[0, np.cumsum([len(P) for _, P in lines])].astype(np.int64),
                tl_points=np.concatenate([P for _, P in lines]),
                tl_velocity=np.concatenate(vel))


def quad_points(g: GBPD, sn: Snapshot) -> dict:
    """Quadruple points in the box: the corner points of copy faces where two third
    copies meet (solved exactly when meshing), merged across the faces that share them."""
    keys, pos = [], []
    for m in sn.meshes:
        a, b = m.cpair
        for v, (c1, c2) in zip(m.corner_v, m.corner_codes):
            if c1 < 0 or c2 < 0:
                continue
            x = m.V[v]
            if np.all((x >= g.lo) & (x <= g.hi)) and \
                    not any(np.linalg.norm(x - p2) < 1e-4 for p2 in pos):
                keys.append(tuple(sorted((a, b, int(c1), int(c2)))))
                pos.append(x)
    if not keys:
        return dict(qp_grains=np.zeros((0, 4), np.int64), qp_position=np.zeros((0, 3)),
                    qp_velocity=np.zeros((0, 3)))
    o = g.owner
    vel = np.array([junction_velocity(g, sn.t, p[None], list(k))[0] for k, p in zip(keys, pos)])
    return dict(qp_grains=np.array([sorted(o[list(k)] + 1) for k in keys], np.int64),
                qp_position=np.array(pos), qp_velocity=vel)


def _cluster(P: np.ndarray, r: float) -> list:
    out, left = [], P
    while len(left):
        near = np.linalg.norm(left - left[0], axis=1) < r
        out.append(left[near].mean(0))
        left = left[~near]
    return out


# ===================================================================== groundtruth states
def merged_mesh(sn: Snapshot):
    """All copy-face meshes as one triangle set (um): V, T, tri_face, tri_v, tri_kappa."""
    Vs, Ts, tf, tv, tk = [], [], [], [], []
    off = 0
    for f, m, fv in zip(sn.mface, sn.meshes, sn.fields):
        Vs.append(m.V)
        Ts.append(m.T + off)
        tf.append(np.full(len(m.T), f))
        tv.append(fv["v"][m.T].mean(1))
        tk.append(fv["kappa"][m.T].mean(1))
        off += len(m.V)
    return (np.concatenate(Vs), np.concatenate(Ts), np.concatenate(tf), np.concatenate(tv),
            np.concatenate(tk))


def to_state(g: GBPD, sn: Snapshot, *, name: str, index: int, disp=None, prev_id=None,
             dt=None, fine_spacing: float = 0.8, fine_lab=None, events=None,
             extra_notes=None) -> GroundTruthState:
    """Groundtruth state (mm, zyx) of a snapshot; `disp` (F,) um since the previous state.
    Per-triangle displacement is left NaN (patch displacement truth is not defined for a
    moving lattice; patch velocity and curvature are exact)."""
    faces = FaceTable.empty_like_pairs(sn.pairs)
    faces.area[:] = sn.area * MM ** 2
    faces.velocity[:] = sn.flux / sn.area * MM
    faces.curvature[:] = sn.kappa / MM
    faces.displacement[:] = np.nan if disp is None else np.asarray(disp) * MM
    faces.plane[:] = sn.plane
    V, T, tf, tv, tk = merged_mesh(sn)
    mesh = PatchMesh(vertices=V * MM, triangles=T.astype(np.int64),
                     tri_face=tf.astype(np.int64), tri_velocity=tv * MM,
                     tri_curvature=tk / MM, tri_displacement=np.full(len(T), np.nan))
    tl = triple_lines(g, sn)
    qp = quad_points(g, sn)
    scale = ("tl_points", "tl_velocity", "qp_position", "qp_velocity")
    junc = Junctions(**{k: np.asarray(v) * MM if k in scale else np.asarray(v)
                        for k, v in {**tl, **qp}.items()})
    if fine_lab is None:
        fine_lab = g.label_grid(sn.t, fine_spacing)
    vol = np.bincount(fine_lab.ravel().astype(np.int64),
                      minlength=g.n_grains + 1)[1:] * fine_spacing ** 3
    rate = np.zeros(g.n_grains)
    np.add.at(rate, sn.pairs[:, 0] - 1, sn.flux)
    np.add.at(rate, sn.pairs[:, 1] - 1, -sn.flux)
    grains = Grains(grain_id=np.arange(1, g.n_grains + 1, dtype=np.int64),
                    volume=vol * MM ** 3, volume_rate=rate * MM ** 3,
                    quat=np.full((g.n_grains, 4), np.nan))
    fine = FineLabels(labels=fine_lab, spacing=np.full(3, fine_spacing * MM),
                      origin=(g.lo + fine_spacing / 2) * MM)
    notes = dict(source="ggm.motion.gbpd", gbpd=g.describe(), mesh_info=sn.info,
                 face_vstd_um=sn.vstd.tolist(), **(extra_notes or {}))
    return GroundTruthState(
        state_id=f"{name}_s{index}", time=float(sn.t), faces=faces, grains=grains,
        mesh=mesh, junctions=junc, fine=fine, time_unit="interval", prev_state=prev_id,
        dt=dt, domain={"lo": (g.lo * MM).tolist(), "hi": (g.hi * MM).tolist()},
        events=events or [], notes=json.dumps(notes, default=float))


# ===================================================================== exact sampling
def exact_experiment_class():
    """A VirtualExperiment whose label source is the exact GBPD formula (read from the
    state's notes), so sub-voxel shifts sample the diagram itself, not the fine grid."""
    from .vexp import VirtualExperiment

    class GBPDExperiment(VirtualExperiment):
        @staticmethod
        def source(state):
            g = GBPD.from_state(state)
            t = float(state.time)
            return lambda p: g.labels(np.asarray(p) / MM, t)
    return GBPDExperiment
