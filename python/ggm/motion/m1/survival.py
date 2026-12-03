"""M1c survival terms with bracketed vanishing times (no truth timing).

A grain (or face) present in the measured volume at state k - 1 and gone at state k vanished
somewhere in the bracket (t_{k-1}, t_k]. Its remaining life t_life = t_v - t_{k-1} is
estimated inside the bracket, never from the simulator's event time:
- `extrapolate`: self-similar shrinkage from the previous interval. A grain under
  MacPherson-Srolovitz shrinkage keeps V^(2/3) linear in time (exact for a sphere,
  R^2 = R0^2 - 4 M gamma t); a face whose rim retracts at a constant rate keeps A^(1/2) linear.
  With the size s at k - 2 and k - 1 (s = V^(2/3) or A^(1/2)), t_life = s1 dt_prev / (s0 - s1),
  clipped into the bracket [f_lo dt, dt]; where there is no state k - 2, the object did not
  shrink over the previous interval or the extrapolation is undefined, the midpoint dt / 2.
- `midpoint`: dt / 2 for every object.

Grain term (MS): rate = 1.5 V(k-1) / t_life (V ~ (t_v - t)^1.5), curvature integral K from
the mesh at k - 1; face rows y = s rate / A_g, x = s K / A_g.
Face term (shrinking face, both grains survive): a face of area A0 at k - 1 whose radius
shrinks linearly to 0 at t_life sweeps v A0 t_life / 3; D1 divides the swept volume by the
time-mean area (A0 + A1 + sqrt(A0 A1)) / 3 = A0 / 3, so d1 = v t_life and v = d1 / t_life.
(The M1/M1b constant-rate term d1 / (3 t_life) had this factor inverted.)
"""
from __future__ import annotations

import numpy as np


def bracket_life(s_prev, s_now, dt_prev, dt, *, mode: str = "extrapolate",
                 f_lo: float = 0.05):
    """Estimated remaining life inside (0, dt] (see module docstring). s_prev may be NaN
    (no state k - 2). Returns (t_life, extrapolated flag)."""
    s_prev, s_now, dt_prev, dt = (np.asarray(v, float) for v in (s_prev, s_now, dt_prev, dt))
    mid = 0.5 * dt
    if mode == "midpoint":
        return mid, np.zeros(mid.shape, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        drop = s_prev - s_now
        t = s_now * dt_prev / drop
    ok = np.isfinite(t) & (drop > 0) & (s_now > 0)
    t = np.where(ok, np.clip(t, f_lo * dt, dt), mid)
    return t, ok


def grain_term(vol, K, area, t_life, sign):
    """MS face rows of a vanishing grain: (y, x) = (s 1.5 V / t_life / A_g, s K / A_g)."""
    rate = 1.5 * np.asarray(vol, float) / np.asarray(t_life, float)
    return sign * rate / area, sign * np.asarray(K, float) / area


def face_term(d1, t_life):
    """Shrinking-face velocity d1 / t_life (module docstring)."""
    return np.asarray(d1, float) / np.asarray(t_life, float)
