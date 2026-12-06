"""Exact ground truth and the numpy twins of the shader's estimator (design sections 3.1, 13.4).

de_table, removal_row and march are float32 copies of common.glsl and march.frag, operation for
operation.  They are the references in the shader tests and must change together with the GLSL.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .levels import BIG, Table
from .mask import Mask, depth_np


# ------------------------------------------------------------------------------------------
# exact ground truth (Fractions)
# ------------------------------------------------------------------------------------------
def removal_level(x, m, max_level: int) -> int:
    """First level that removes the point, 0 = never up to max_level.  x: Fractions in [0, 1).
    m: the rule's m or a Mask."""
    for k in range(1, max_level + 1):
        dig = [int(xi * 3 ** k) % 3 for xi in x]
        if isinstance(m, Mask):
            if not m.is_kept(dig):
                return k
        elif sum(1 for v in dig if v == 1) >= m:
            return k
    return 0


def de_exact(x, m, max_level: int) -> Fraction:
    """The estimator in world units, exact.  At most 0 on the solid S_L, positive outside."""
    d = max(max(-xi, xi - 1) for xi in x)            # inside the cube: negative
    for k in range(1, max_level + 1):
        s = 3 ** k
        if isinstance(m, Mask):
            # coordinates within the level-k period, cell j at [j - 1, j) in cell units
            v = [(xi * s) % 3 - 1 for xi in x]
            dig = [int(vi // 1) + 1 for vi in v]
            i = sum(dj * 3 ** a for a, dj in enumerate(dig))
            for b in range(m.boxes.shape[1]):
                lo, hi = m.boxes[i, b, 0], m.boxes[i, b, 1]
                if lo[0] > hi[0]:
                    break
                dd = min(min(v[a] - Fraction(int(lo[a])) if abs(lo[a]) < 1e8 else Fraction(10 ** 9),
                             Fraction(int(hi[a])) - v[a] if abs(hi[a]) < 1e8 else Fraction(10 ** 9))
                         for a in range(len(x)))
                d = max(d, dd / s)
        else:
            a = sorted(abs((xi * s) % 3 - Fraction(3, 2)) - Fraction(1, 2) for xi in x)
            d = max(d, -a[m - 1] / s)
    return d


# ------------------------------------------------------------------------------------------
# the shader's estimator, float32, vectorised over points
# ------------------------------------------------------------------------------------------
def _wall_dist(q, lo_i, hi_i, wi, off, dtype):
    u = q - lo_i
    a = np.maximum(lo_i - q, q - hi_i)
    farm = np.abs(u - dtype(0.5) * wi) > dtype(1.5) * wi
    if farm.any():
        v = np.mod(u + wi, dtype(3.0) * wi) - wi
        a = np.where(farm, np.maximum(-v, v - wi), a)
    a[:, off] = dtype(BIG)
    return a


def _period(q, lo_i, wi, dtype):
    """Coordinates within the period of a row (cell j at [(j - 1) w, j w)) and the cell digits,
    as wallDist reads them: exact near the camera, mod for far points."""
    u = q - lo_i
    v = np.mod(u + wi, dtype(3.0) * wi) - wi
    x = np.where(np.abs(u - dtype(0.5) * wi) > dtype(1.5) * wi, v, u)
    d = (x >= 0).astype(np.int64) + (x >= wi)            # as the shader: step(0, x) + step(w, x)
    return x, d


def _mask_term(q, lo_i, wi, mask: Mask, dtype):
    n = mask.n
    if wi > dtype(0.5 * BIG):                         # the table's empty row
        return np.full(len(q), -dtype(BIG), dtype=dtype), np.zeros(len(q), dtype=np.int64)
    x, d = _period(q[:, :n], lo_i[:n], wi, dtype)
    return depth_np(mask, d, x, wi, dtype, want_axis=True)


def de_table(q, tb: Table, lodcut=None, dtype=np.float32, want_info: bool = False):
    """The shader's de (and deInfo) for camera-relative points q (N, 4) in local units.  Rows
    narrower than lodcut (scalar or (N,)) are skipped.  With want_info also returns the row
    (-1 = outer cube) and the axis (0..3) that set the maximum."""
    q = np.asarray(q, dtype=dtype)
    lo, hi, w, blo, bhi = tb.arrays(dtype)
    N = q.shape[0]
    big = dtype(BIG)
    off = tb.off.astype(bool)
    b = np.maximum(blo - q, q - bhi)
    b[:, off] = -big
    bmax = b.max(axis=1)
    d = np.sqrt(np.sum(np.maximum(b, 0) ** 2, axis=1)) + np.minimum(bmax, 0)
    row = np.full(N, -1)
    axis = b.argmax(axis=1)
    mask = tb.m if isinstance(tb.m, Mask) else None
    for i in range(len(w)):
        if mask is not None:
            term, ax = _mask_term(q, lo[i], w[i], mask, dtype)
            am = None
        else:
            a = _wall_dist(q, lo[i], hi[i], w[i], off, dtype)
            am = np.sort(a, axis=1)[:, tb.m - 1]
            term = -am
        if lodcut is not None:
            term = np.where(w[i] >= lodcut, term, -big)
        better = term > d
        d = np.where(better, term, d)
        if want_info:
            row = np.where(better, i, row)
            # the first axis holding the m-th smallest value, as the shader picks it
            pick = ax if am is None else np.argmax(a == am[:, None], axis=1)
            axis = np.where(better, pick, axis)
    if want_info:
        return d, row, axis
    return d


def removal_row(q, tb: Table, lodcut: float, dtype=np.float32):
    """The shader's removalRow: first row that removes each point, -1 kept, -2 outside the cube."""
    q = np.asarray(q, dtype=dtype)
    lo, hi, w, blo, bhi = tb.arrays(dtype)
    big = dtype(BIG)
    off = tb.off.astype(bool)
    b = np.maximum(blo - q, q - bhi)
    b[:, off] = -big
    out = np.where((np.sqrt(np.sum(np.maximum(b, 0) ** 2, axis=1)) + np.minimum(b.max(axis=1), 0)) > 0, -2, -1)
    for i in range(len(w)):
        if w[i] < lodcut:
            break
        if isinstance(tb.m, Mask):
            gone = _mask_term(q, lo[i], w[i], tb.m, dtype)[0] > dtype(-1e29)
        else:
            a = _wall_dist(q, lo[i], hi[i], w[i], off, dtype)
            gone = np.sort(a, axis=1)[:, tb.m - 1] < 0
        out = np.where((out == -1) & gone, i, out)
    return out


def march(tb: Table, dirs, pix_angle: float, far: float, max_steps: int = 200, lod: float = 1.0,
          hit: float = 0.5, t0: float = 0.0):
    """Sphere tracing from the camera along unit 4-vectors dirs (N, 4).  At distance t, rows
    narrower than lod * t * pix_angle are skipped.  Returns t (N,), the hit mask and step counts."""
    dirs = np.asarray(dirs, dtype=np.float32)
    N = dirs.shape[0]
    t = np.full(N, t0, dtype=np.float32)
    done = np.zeros(N, dtype=bool)
    hitm = np.zeros(N, dtype=bool)
    steps = np.zeros(N, dtype=np.int32)
    for _ in range(max_steps):
        idx = np.nonzero(~done)[0]
        if idx.size == 0:
            break
        ti = t[idx]
        foot = ti * np.float32(pix_angle)
        d = de_table(dirs[idx] * ti[:, None], tb, lodcut=np.float32(lod) * foot)
        h = d < np.float32(hit) * foot
        hitm[idx[h]] = True
        done[idx[h]] = True
        ti = ti + np.maximum(d, 0)
        out = (ti > far) & ~h
        done[idx[out]] = True
        t[idx[~h]] = ti[~h]
        steps[idx] += 1
    hitm |= ~done                                    # running out of steps counts as a hit
    return t, hitm, steps


# ------------------------------------------------------------------------------------------
# scalar versions (pure Python floats): one point or one ray, for the camera
# ------------------------------------------------------------------------------------------
def table_rows(tb: Table):
    """Plain-Python copy of a table for the scalar functions."""
    n = int(4 - tb.off.sum())
    return (n, tb.m, [(float(w), [float(v) for v in lo[:n]], [float(v) for v in hi[:n]])
                      for w, lo, hi in zip(tb.w, tb.lo, tb.hi)],
            [float(v) for v in tb.box_lo[:n]], [float(v) for v in tb.box_hi[:n]])


def de_scalar(q, rows, lodcut: float = 0.0) -> float:
    n, m, levels, blo, bhi = rows
    s = 0.0
    bm = -BIG
    for i in range(n):
        b = blo[i] - q[i]
        b2 = q[i] - bhi[i]
        if b2 > b:
            b = b2
        if b > bm:
            bm = b
        if b > 0.0:
            s += b * b
    d = s ** 0.5 + (bm if bm < 0.0 else 0.0)
    if isinstance(m, Mask):
        return _de_scalar_mask(q, n, m, levels, d, lodcut)
    a = [0.0] * n
    for w, lo, hi in levels:
        if w < lodcut:
            break
        for i in range(n):
            x = q[i]
            u = x - lo[i]
            if -w <= u <= 2.0 * w:
                v1 = lo[i] - x
                v2 = x - hi[i]
            else:
                v = (u + w) % (3.0 * w) - w
                v1 = -v
                v2 = v - w
            a[i] = v1 if v1 > v2 else v2
        am = sorted(a)[m - 1]
        if -am > d:
            d = -am
    return d


def _de_scalar_mask(q, n, mask, levels, d, lodcut):
    boxes, nb = mask.boxes, mask.boxes.shape[1]
    x = [0.0] * n
    for w, lo, hi in levels:
        if w < lodcut:
            break
        if w > 0.5 * BIG:
            continue
        i = 0
        for a in range(n):
            u = q[a] - lo[a]
            xa = u if -w <= u <= 2.0 * w else (u + w) % (3.0 * w) - w
            da = int(xa >= 0.0) + int(xa >= w)
            x[a] = xa
            i += da * 3 ** a
        for b in range(nb):
            blo, bhi = boxes[i, b, 0], boxes[i, b, 1]
            if blo[0] > bhi[0]:
                break
            v = BIG
            for a in range(n):
                f = x[a] - blo[a] * w
                g = bhi[a] * w - x[a]
                if g < f:
                    f = g
                if f < v:
                    v = f
            if v > d:
                d = v
    return d


def free_distance(rows, direction, pix_angle: float, far: float, max_steps: int = 400,
                  hit: float = 0.5, lod: float = 1.0):
    """Distance from the camera to the first surface along a unit direction, with the picture's
    level of detail.  Returns (t, hit); a miss returns (far, False), running out of steps a hit."""
    n = rows[0]
    t = 0.0
    for _ in range(max_steps):
        foot = t * pix_angle
        d = de_scalar([direction[i] * t for i in range(n)], rows, lod * foot)
        if d < hit * foot:
            return t, True
        t += d
        if t > far:
            return far, False
    return t, True
