"""Multiphase threshold dynamics with per-pair energy and mobility (step T2).

One step (Esedoglu-Otto, with the two-Gaussian kernels of Salvador-Esedoglu):

    A_j = G_alpha * u_j,  B_j = G_beta * u_j           (Gaussians of std s_alpha > s_beta voxels)
    phi_i = sum_{j != i} a_ij A_j + b_ij B_j
    voxel -> the phase with the smallest phi_i

For a pair with energy sigma and "mobility variance" v = 2 m dt / dx^2 (the Gaussian variance
the pair would use alone, s_beta^2 <= v <= s_alpha^2)

    a s_alpha + b s_beta = sigma          (energy: junction angles follow Herring)
    a / s_alpha + b / s_beta = sigma / v  (mobility)

so a flat-enough interface moves by kappa v / 2 voxels per step, that is v_n = m kappa, with
a >= 0 and b >= 0. With one mobility for all pairs a single Gaussian is used.

Limit of the construction: the kernel mass a + b = sigma (1 + s_alpha s_beta / v) /
(s_alpha + s_beta) must satisfy the triangle inequality on every triple that meets, or the
third grain is nucleated along the heaviest (slowest) boundary. For equal energies this needs
m_hi / m_lo < 4; `mass_margin` and `triangle_violations` report it.

Two changes against the textbook scheme, both to make it usable as groundtruth on a grid only
4 to 8 times finer than the measurement voxel:

- sub-voxel threshold: each voxel keeps its best phase, its second-best phase and the fraction
  f = clip(1/2 + D / g) of the best one, D = phi_second - phi_best and g the slope of D across
  a flat interface of that pair (known in closed form). The interface position is then held
  to a fraction of a voxel and the scheme does not pin when it moves less than a voxel a step.
- one small FFT per grain on its padded bounding box instead of one field per grain: memory is
  a few arrays of the grid, cost is the sum of the box volumes.

The domain is periodic. Units: lengths in the unit of dx, time in the unit of dx^2 / m.
Arrays are (z, y, x). Labels run 1..G; 0 is never a phase.

`exterior=True` (step T3a) allows label 0 as a fixed exterior: its voxels are never updated and
no grain enters them. With one grain-exterior energy and kernel for every grain, the exterior's
term in phi_i is the same for every i and cancels from the choice, so leaving it out is exact:
neutral wetting, boundaries meet the wall at 90 degrees. The domain must leave at least `pad`
voxels of exterior around the grains so that no box wraps.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft as sfft

SQRT2PI = float(np.sqrt(2 * np.pi))


def _gauss_tf(n: int, s: float, real: bool) -> np.ndarray:
    k = 2 * np.pi * (sfft.rfftfreq(n) if real else sfft.fftfreq(n))
    return np.exp(-0.5 * (s * k) ** 2).astype(np.float32)


def circular_extent(occ: np.ndarray) -> tuple[int, int]:
    """Smallest circular window (start, length) holding every True of a periodic 1D mask."""
    idx = np.flatnonzero(occ)
    n = len(occ)
    if len(idx) == 0:
        return 0, 0
    gaps = np.diff(np.concatenate([idx, [idx[0] + n]]))
    k = int(gaps.argmax())
    start = int(idx[(k + 1) % len(idx)])
    return start, int(n - gaps[k] + 1)


def initial_boxes(labels: np.ndarray, n_grains: int) -> tuple[np.ndarray, np.ndarray]:
    """Periodic bounding box (lo, size) of every label 1..n_grains."""
    lo = np.zeros((n_grains + 1, 3), np.int64)
    size = np.zeros((n_grains + 1, 3), np.int64)
    for ax in range(3):
        n = labels.shape[ax]
        occ = np.zeros((n_grains + 1, n), bool)
        for c in range(n):
            occ[np.unique(labels.take(c, axis=ax)), c] = True
        for g in range(1, n_grains + 1):
            lo[g, ax], size[g, ax] = circular_extent(occ[g])
    return lo, size


class ThresholdDynamics:
    """State and stepping of the simulator. See the module docstring.

    labels      (nz, ny, nx) int, values 1..G
    m_tab       (G+1, G+1) reduced mobility m = M gamma per pair (dx^2 per time unit)
    gamma_tab   (G+1, G+1) energy per pair (any unit; only ratios matter)
    s_min       std of the narrow Gaussian in voxels; it carries the slowest pair
    m_lo, m_hi  mobility range the kernels span (default: the range of m_tab off the diagonal);
                mobilities outside are clipped and `m_tab` holds the values actually used
    """

    def __init__(self, labels, m_tab, gamma_tab, *, dx: float = 1.0, s_min: float = 1.5,
                 m_lo: float | None = None, m_hi: float | None = None,
                 theta_c: float = 3e-3, theta_band: float = 2e-2, kmax: int = 8,
                 workers: int = 3, exterior: bool = False):
        labels = np.asarray(labels)
        self.exterior = bool(exterior)
        self.shape = tuple(int(s) for s in labels.shape)
        self.nvox = int(labels.size)
        self.G = int(labels.max())
        if labels.min() < (0 if self.exterior else 1):
            raise ValueError("labels must be 1..G (0 allowed only with exterior=True)")
        G1 = self.G + 1
        self.dx = float(dx)
        off = ~np.eye(G1, dtype=bool)
        off[0, :] = off[:, 0] = False
        m = np.array(m_tab, float)
        m_lo = float(m[off].min()) if m_lo is None else float(m_lo)
        m_hi = float(m[off].max()) if m_hi is None else float(m_hi)
        out = (m[off] < m_lo * (1 - 1e-12)) | (m[off] > m_hi * (1 + 1e-12))
        self.n_clipped = int(out.sum() // 2)
        m = np.clip(m, m_lo, m_hi)
        self.m_tab = m
        self.gamma_tab = np.array(gamma_tab, float)
        self.m_lo, self.m_hi = m_lo, m_hi
        self.s_b = float(s_min)
        self.single = m_hi / m_lo < 1 + 1e-9
        self.s_a = self.s_b if self.single else self.s_b * float(np.sqrt(m_hi / m_lo))
        self.dt = (self.s_b * self.dx) ** 2 / (2 * m_lo)
        v = 2 * m * self.dt / self.dx ** 2                       # mobility variance, voxels^2
        sig = self.gamma_tab
        if self.single:
            a = sig / self.s_a
            b = np.zeros_like(a)
        else:
            al, be = self.s_a ** 2, self.s_b ** 2
            a = self.s_a * sig * (1 - be / v) / (al - be)
            b = self.s_b * sig * (al / v - 1) / (al - be)
        g = 2 / SQRT2PI * sig / v
        for t in (a, b, g):
            t[~off] = 0
        # kernel mass per pair. A third phase k is not nucleated on a flat (i, j) interface
        # only if mass_ij < mass_ik + mass_jk; slow pairs have heavy kernels, which limits the
        # mobility contrast (equal energies: m_hi / m_lo < 4 with this construction).
        self.mass_tab = a + b
        mm = self.mass_tab[off]
        self.mass_margin = float(2 * mm.min() / mm.max())   # > 1: no triple can violate it
        self.a_tab = a.astype(np.float32).ravel()
        self.b_tab = b.astype(np.float32).ravel()
        g[~off] = 1.0
        self.g_tab = g.astype(np.float32).ravel()
        self.theta_c, self.theta_band = float(theta_c), float(theta_band)
        z = np.sqrt(2) * _erfcinv(2 * self.theta_c)
        self.pad = int(np.ceil(z * self.s_a)) + 1
        self.kmax = int(kmax)
        self.workers = int(workers)

        self.l1 = labels.astype(np.int16).copy()
        self.l2 = self.l1.copy()
        self.f = np.ones(self.shape, np.float32)
        self.lo, self.size = initial_boxes(self.l1, self.G)
        self.alive = np.zeros(G1, bool)
        self.vol = np.bincount(self.l1.ravel(), minlength=G1).astype(float)   # voxels
        self.n_exterior = int(self.vol[0])
        self.vol[0] = 0.0                                   # label 0 is never a phase
        self._inside = (self.l1.reshape(-1) > 0) if self.exterior else None
        self.alive[1:] = self.vol[1:] > 0
        self.t = 0.0
        self.n_steps = 0
        self.overflow = 0
        self._cnt = np.zeros(self.nvox, np.int8)
        self._pure = np.zeros(self.nvox, bool)
        self._ids = np.zeros((self.nvox, self.kmax), np.int16)
        self._A = np.zeros((self.nvox, self.kmax), np.float32)
        self._B = self._A if self.single else np.zeros((self.nvox, self.kmax), np.float32)
        self._tf = {}

    # ------------------------------------------------------------------ boxes
    def extract(self, j: int, pad: int | None = None):
        """Fraction field u_j on the padded tight box of grain j.

        Returns (u, idx) with idx the three arrays of global indices of the box, or None when
        the grain is gone. Also returns the tight (lo, size) found."""
        p = self.pad if pad is None else pad
        idx = []
        full = []
        for a in range(3):
            n = self.shape[a]
            w = int(self.size[j, a]) + 2 * p
            if w >= n:
                idx.append(np.arange(n))
                full.append(True)
            else:
                idx.append((int(self.lo[j, a]) - p + np.arange(w)) % n)
                full.append(False)
        ix = np.ix_(*idx)
        s1, s2, sf = self.l1[ix], self.l2[ix], self.f[ix]
        u = np.where(s1 == j, sf, np.float32(0)) + np.where(s2 == j, 1 - sf, np.float32(0))
        nz = u > 0
        lo = np.zeros(3, np.int64)
        size = np.zeros(3, np.int64)
        for a in range(3):
            n = self.shape[a]
            occ = nz.any(axis=tuple(b for b in range(3) if b != a))
            if full[a]:
                st, ln = circular_extent(occ)
            else:
                w = np.flatnonzero(occ)
                st, ln = (int(w[0]), int(w[-1] - w[0] + 1)) if len(w) else (0, 0)
            if ln == 0:
                return None
            if ln + 2 * p >= n:
                if not full[a]:      # cannot happen: a non-full box only shrinks
                    raise RuntimeError("box grew past the domain without bookkeeping")
                lo[a], size[a] = 0, n
            else:
                sel = (st - p + np.arange(ln + 2 * p)) % len(idx[a]) if full[a] \
                    else st - p + np.arange(ln + 2 * p)
                lo[a], size[a] = idx[a][st], ln
                u = u.take(sel, axis=a)
                idx[a] = idx[a][sel]
        return u, idx, lo, size

    def _fft_shape(self, shp):
        return tuple(n if n == self.shape[a] else sfft.next_fast_len(n, real=True)
                     for a, n in enumerate(shp))

    def _tfs(self, fs, s):
        key = (fs, s)
        tf = self._tf.get(key)
        if tf is None:
            # kept in a local: another worker thread may clear the cache meanwhile (T3a hit a
            # KeyError here with 2,000 grains, where the cache passes 4,000 shapes)
            tf = (_gauss_tf(fs[0], s, False)[:, None, None]
                  * _gauss_tf(fs[1], s, False)[None, :, None]
                  * _gauss_tf(fs[2], s, True)[None, None, :])
            if len(self._tf) > 4000:
                self._tf.clear()
            self._tf[key] = tf
        return tf

    def lin_index(self, idx):
        ny, nx = self.shape[1], self.shape[2]
        return ((idx[0][:, None, None] * ny + idx[1][None, :, None]) * nx
                + idx[2][None, None, :])

    # ------------------------------------------------------------------ one grain
    def _conv(self, j: int):
        ex = self.extract(j)
        if ex is None:
            return j, None
        u, idx, lo, size = ex
        shp = u.shape
        fs = self._fft_shape(shp)
        F = sfft.rfftn(u, s=fs)
        A = sfft.irfftn(F * self._tfs(fs, self.s_a), s=fs)[:shp[0], :shp[1], :shp[2]]
        hi = A >= 1 - self.theta_band
        emit = (A > self.theta_c) & ~hi
        lin = self.lin_index(idx)
        own_pure = lin[hi]
        e = lin[emit]
        Av = A[emit]
        if self.single:
            Bv = None
        else:
            B = sfft.irfftn(F * self._tfs(fs, self.s_b), s=fs)[:shp[0], :shp[1], :shp[2]]
            Bv = B[emit]
        return j, (e, Av, Bv, own_pure, lo, size)

    # ------------------------------------------------------------------ step
    def step(self):
        """One threshold-dynamics step. Returns the transfer matrix T (G+1, G+1) of this
        step: T[i, j] = volume (voxels) that went from phase i to phase j."""
        G1 = self.G + 1
        cnt, pure = self._cnt, self._pure
        cnt.fill(0)
        pure.fill(False)
        l1, l2, f = self.l1.reshape(-1), self.l2.reshape(-1), self.f.reshape(-1)
        grains = np.flatnonzero(self.alive)
        with ThreadPoolExecutor(self.workers) as ex:
            for k0 in range(0, len(grains), 48):
                for j, res in ex.map(self._conv, grains[k0:k0 + 48].tolist()):
                    if res is None:
                        self.alive[j] = False
                        continue
                    e, Av, Bv, own_pure, lo, size = res
                    self.lo[j], self.size[j] = lo, size
                    pure[own_pure[l1[own_pure] == j]] = True
                    c = cnt[e]
                    ok = c < self.kmax
                    if not ok.all():
                        # more than kmax phases reach this voxel: keep the kmax largest A
                        bad = ~ok
                        self.overflow += int(bad.sum())
                        eb, ab = e[bad], Av[bad]
                        kmin = self._A[eb].argmin(1)
                        rep = ab > self._A[eb, kmin]
                        eb, kmin = eb[rep], kmin[rep]
                        self._ids[eb, kmin] = j
                        self._A[eb, kmin] = ab[rep]
                        if Bv is not None:
                            self._B[eb, kmin] = Bv[bad][rep]
                        e, c, Av = e[ok], c[ok], Av[ok]
                        Bv = None if Bv is None else Bv[ok]
                    self._ids[e, c] = j
                    self._A[e, c] = Av
                    if Bv is not None:
                        self._B[e, c] = Bv
                    cnt[e] = c + 1
        if self._inside is None:
            act = np.flatnonzero((cnt >= 2) & ~pure)
        else:
            act = np.flatnonzero((cnt >= 2) & ~pure & self._inside)
        c_act = cnt[act]
        T = np.zeros(G1 * G1)
        new_lab, new_vox = [], []
        for n in range(2, self.kmax + 1):
            sel = act[c_act == n]
            if len(sel) == 0:
                continue
            ids = self._ids[:, :n][sel].astype(np.int64)
            A = self._A[:, :n][sel]
            B = A if self.single else self._B[:, :n][sel]
            phi = np.zeros((len(sel), n), np.float32)
            for s in range(n):
                for t in range(s + 1, n):
                    code = ids[:, s] * G1 + ids[:, t]
                    aa = self.a_tab[code]
                    if self.single:
                        phi[:, s] += aa * A[:, t]
                        phi[:, t] += aa * A[:, s]
                    else:
                        bb = self.b_tab[code]
                        phi[:, s] += aa * A[:, t] + bb * B[:, t]
                        phi[:, t] += aa * A[:, s] + bb * B[:, s]
            r = np.arange(len(sel))
            k1 = phi.argmin(1)
            p1 = phi[r, k1]
            phi[r, k1] = np.inf
            k2 = phi.argmin(1)
            D = phi[r, k2] - p1
            n1, n2 = ids[r, k1], ids[r, k2]
            fn = np.clip(0.5 + D / self.g_tab[n1 * G1 + n2], 0.5, 1.0).astype(np.float32)
            o1, o2, fo = l1[sel].astype(np.int64), l2[sel].astype(np.int64), f[sel]
            ch = (fo < 1) | (fn < 1) | (o1 != n1)
            if ch.any():
                a1, a2, wo = o1[ch], o2[ch], fo[ch].astype(float)
                b1, b2, wn = n1[ch], n2[ch], fn[ch].astype(float)
                T += np.bincount(a1 * G1 + b1, wo * wn, G1 * G1)
                T += np.bincount(a1 * G1 + b2, wo * (1 - wn), G1 * G1)
                T += np.bincount(a2 * G1 + b1, (1 - wo) * wn, G1 * G1)
                T += np.bincount(a2 * G1 + b2, (1 - wo) * (1 - wn), G1 * G1)
            had2 = fo < 1
            grow = ~((n1 == o1) | ((n1 == o2) & had2))
            new_lab.append(n1[grow])
            new_vox.append(sel[grow])
            grow = (fn < 1) & ~((n2 == o1) | ((n2 == o2) & had2))
            new_lab.append(n2[grow])
            new_vox.append(sel[grow])
            l1[sel], l2[sel], f[sel] = n1, n2, fn
        T = T.reshape(G1, G1)
        np.fill_diagonal(T, 0)
        self.vol += T.sum(0) - T.sum(1)
        self._grow_boxes(np.concatenate(new_lab) if new_lab else np.zeros(0, np.int64),
                         np.concatenate(new_vox) if new_vox else np.zeros(0, np.int64))
        self.t += self.dt
        self.n_steps += 1
        return T

    def _grow_boxes(self, lab, vox):
        if len(lab) == 0:
            return
        coords = np.unravel_index(vox, self.shape)
        for a in range(3):
            n = self.shape[a]
            lo, size = self.lo[lab, a], self.size[lab, a]
            rel = (coords[a] - lo) % n
            rel = np.where(rel >= size + (n - size + 1) // 2, rel - n, rel)
            mn = np.zeros(self.G + 1, np.int64)
            mx = self.size[:, a] - 1
            np.minimum.at(mn, lab, rel)
            np.maximum.at(mx, lab, rel)
            new_size = mx - mn + 1
            wrap = new_size >= n
            self.lo[:, a] = np.where(wrap, 0, (self.lo[:, a] + mn) % n)
            self.size[:, a] = np.where(wrap, n, new_size)

    # ------------------------------------------------------------------ views
    @property
    def labels(self) -> np.ndarray:
        return self.l1

    def volumes_direct(self) -> np.ndarray:
        """Fractional grain volumes recomputed from the fields (voxels)."""
        G1 = self.G + 1
        l1, l2, f = self.l1.ravel(), self.l2.ravel(), self.f.ravel().astype(float)
        return np.bincount(l1, f, G1) + np.bincount(l2, 1 - f, G1)

    def triangle_violations(self, triples: np.ndarray) -> int:
        """Number of triples (n, 3) whose kernel masses break the triangle inequality."""
        triples = triples[(triples > 0).all(1)] if len(triples) else triples
        if len(triples) == 0:
            return 0
        m = self.mass_tab
        a = m[triples[:, 0], triples[:, 1]]
        b = m[triples[:, 0], triples[:, 2]]
        c = m[triples[:, 1], triples[:, 2]]
        return int(((a >= b + c) | (b >= a + c) | (c >= a + b)).sum())

    def naive_adjacency(self) -> np.ndarray:
        """(G+1, G+1) symmetric count of voxel faces between different labels (periodic);
        row and column 0 (exterior) are zero."""
        G1 = self.G + 1
        out = np.zeros(G1 * G1)
        for ax in range(3):
            a = self.l1
            b = np.roll(a, -1, axis=ax)
            m = a != b
            out += np.bincount(a[m].astype(np.int64) * G1 + b[m], minlength=G1 * G1)
        out = out.reshape(G1, G1)
        out[0, :] = out[:, 0] = 0                # the exterior (label 0) is not a face
        return out + out.T


def _erfcinv(y: float) -> float:
    from scipy.special import erfcinv
    return float(erfcinv(y))
