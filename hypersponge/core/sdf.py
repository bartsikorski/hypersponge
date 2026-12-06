"""Exact ground truth and the numpy twins of the shader's estimator (design sections 3.1, 13.4).

de_table, removal_row and march are float32 copies of common.glsl and march.frag, operation for
operation.  They are the references in the shader tests and must change together with the GLSL.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from .levels import BIG, Table
from .mask import Mask, depth_np


# ------------------------------------------------------------------------------------------
# exact ground truth (Fractions)
# ------------------------------------------------------------------------------------------
def removal_level(x, m, max_level: int, b: int = 3) -> int:
    """First level that removes the point, 0 = never up to max_level.  x: Fractions in [0, 1).
    m: the rule's m or a Mask; b the base (digit 1 is the slab in both bases)."""
    for k in range(1, max_level + 1):
        dig = [int(xi * b ** k) % b for xi in x]
        if isinstance(m, Mask):
            if not m.is_kept(dig):
                return k
        elif sum(1 for v in dig if v == 1) >= m:
            return k
    return 0


def de_exact(x, m, max_level: int, b: int = 3) -> Fraction:
    """The estimator in world units, exact.  At most 0 on the solid S_L, positive outside."""
    d = max(max(-xi, xi - 1) for xi in x)            # inside the cube: negative
    merge = _MergeExact(x, m) if b == 2 and not isinstance(m, Mask) else None
    for k in range(1, max_level + 1):
        s = b ** k
        if isinstance(m, Mask):
            # coordinates within the level-k period, cell j at [j - 1, j) in cell units
            v = [(xi * s) % 3 - 1 for xi in x]
            dig = [int(vi // 1) + 1 for vi in v]
            i = sum(dj * 3 ** a for a, dj in enumerate(dig))
            for j in range(m.boxes.shape[1]):
                lo, hi = m.boxes[i, j, 0], m.boxes[i, j, 1]
                if lo[0] > hi[0]:
                    break
                dd = min(min(v[a] - Fraction(int(lo[a])) if abs(lo[a]) < 1e8 else Fraction(10 ** 9),
                             Fraction(int(hi[a])) - v[a] if abs(hi[a]) < 1e8 else Fraction(10 ** 9))
                         for a in range(len(x)))
                d = max(d, dd / s)
        elif b == 2:
            d = max(d, merge.level(k))
        else:
            # y: the place in the period whose middle is the slab [1, 2), in cell units
            a = sorted(abs((xi * s) % 3 - Fraction(3, 2)) - Fraction(1, 2) for xi in x)
            d = max(d, -a[m - 1] / s)
    return d


class _MergeExact:
    """Base 2 in exact arithmetic (design 27.5, 27.6): each level's term, and the term of the box
    that joins the level's slab to the coarser slab across the wall it shares (see merge_terms)."""

    def __init__(self, x, m):
        self.x = [min(xi, Fraction(1)) for xi in x]  # past the upper face: as on it
        self.m = m
        n = len(x)
        self.out = [None] * n                        # last level with the point out of its slab:
        self.ins = [None] * n                        # (wall, width, B); last level with it inside

    def level(self, k):
        s = Fraction(1, 2 ** k)                      # slab width, world units
        m, n = self.m, len(self.x)
        pl, a = [], []
        for xi in self.x:
            v = (xi / s - Fraction(1, 2)) % 2 - Fraction(1, 2)   # in [-1/2, 3/2): slab at [0, 1]
            lo = xi - v * s
            pl.append(lo)
            a.append(lo - xi if lo + s == 1 else max(lo - xi, xi - lo - s))   # top slab goes on
        srt = sorted(a)
        term = -srt[m - 1]
        A = [srt[m - 1] if a[i] <= srt[m - 2] else srt[m - 2] for i in range(n)]
        for i, xi in enumerate(self.x):
            lo = pl[i]
            if a[i] < 0 and self.out[i] is not None:
                wall, wr, B = self.out[i]
                if wall == lo + s:                   # the coarser slab starts where this one ends
                    term = max(term, -max(max(lo - xi, xi - wall - wr), A[i], B))
            elif a[i] >= 0 and self.ins[i] is not None:
                wall, wr, B = self.ins[i]
                below = lo - s if xi < lo else lo + s
                if below == wall:                    # this level's slab below ends where it starts
                    term = max(term, -max(max(wall - s - xi, xi - wall - wr), A[i], B))
        for i, xi in enumerate(self.x):
            if a[i] < 0:
                self.ins[i] = (pl[i], s, A[i])
            else:
                self.out[i] = (pl[i] if xi < pl[i] else pl[i] + 2 * s, s, A[i])
        return term


# ------------------------------------------------------------------------------------------
# the shader's estimator, float32, vectorised over points
# ------------------------------------------------------------------------------------------
def _wall_dist(q, lo_i, hi_i, wi, off, dtype, b=3, bhi=None):
    if b == 2:
        # base 2 (design 27.5): past the upper face counts as on it, and the top slab, which ends
        # on that face, goes on: the face is deep inside it, not a wall of it
        return _wall_dist2(np.minimum(q, bhi), lo_i, hi_i, wi, off, dtype, bhi)[0]
    u = q - lo_i
    a = np.maximum(lo_i - q, q - hi_i)
    farm = np.abs(u - dtype(0.5) * wi) > dtype(1.5) * wi
    if farm.any():
        v = np.mod(u + wi, dtype(3.0) * wi) - wi
        a = np.where(farm, np.maximum(-v, v - wi), a)
    a[:, off] = dtype(BIG)
    return a


def _wall_dist2(q, lo_i, hi_i, wi, off, dtype, bhi):
    """Base 2: wallDist (q already clamped to the upper faces) and the walls of the slab of the
    period the point is in: lower pl and upper ph (design 27.5)."""
    u = q - lo_i
    a = np.maximum(lo_i - q, q - hi_i)
    farm = np.abs(u - dtype(0.5) * wi) > wi
    c = dtype(0.5) * wi
    v = np.mod(u + c, dtype(2.0) * wi) - c
    a = np.where(farm, np.maximum(-v, v - wi), a)
    pl = np.where(farm, q - v, lo_i)
    ph = np.where(farm, q + (wi - v), hi_i)
    a = np.where(np.abs(ph - bhi) < dtype(0.25) * wi, pl - q, a)   # the top slab goes on
    a[:, off] = dtype(BIG)
    return a, pl, ph


class MergeState:
    """Base 2 (design 27.6): walls of different levels meet, so a hole of level k can touch a
    coarser hole face to face.  Each level's term alone is 0 on that face, which would draw a
    paper-thin wall.  Per axis this keeps the last row with the point out of its slab (the
    coarser slab just above, when every level between had the point inside) and the last row
    with it inside (the coarser slab it is in, when every level between had it outside), and
    merge_terms adds the depth of the box that joins the two slabs.  float32, as the shader."""

    def __init__(self, N, dtype):
        z = np.zeros((N, 4), dtype=dtype)
        self.o_wall, self.o_w, self.o_b = z.copy(), z.copy(), z.copy()
        self.i_wall, self.i_w, self.i_b = z.copy(), z.copy(), z.copy()
        self.o_ax = np.zeros((N, 4), dtype=int)
        self.i_ax = np.zeros((N, 4), dtype=int)


def _first_other(a, val):
    """For each axis x: the first axis j != x with a[j] == val[x]."""
    out = np.zeros(a.shape, dtype=int)
    for x in range(4):
        hit = a == val[:, x:x + 1]
        hit[:, x] = False
        out[:, x] = np.argmax(hit, axis=1)
    return out


def merge_terms(st, q, a, srt, pl, ph, wi, m, off, used, dtype):
    """Base 2: per point the joined boxes' best term (-BIG for none) and the axis of its face;
    then the state moves on to this row (for the points that use it)."""
    big = dtype(BIG)
    sm2, sm1 = srt[:, m - 2:m - 1], srt[:, m - 1:m]
    A = np.where(a <= sm2, sm1, sm2)                 # (m-1)-th smallest of the other axes
    a_ax = _first_other(a, A)
    inside = a < 0
    tol = dtype(0.25) * wi
    va = inside & (st.o_w > 0) & (np.abs(st.o_wall - ph) < tol)
    xa = np.maximum(pl - q, q - (st.o_wall + st.o_w))
    below = np.where(q < pl, pl - wi, ph)
    vb = ~inside & (st.i_w > 0) & (np.abs(below - st.i_wall) < tol)
    xb = np.maximum(st.i_wall - wi - q, q - (st.i_wall + st.i_w))
    xm = np.where(inside, xa, xb)
    B = np.where(inside, st.o_b, st.i_b)
    b_ax = np.where(inside, st.o_ax, st.i_ax)
    e = np.maximum(np.maximum(xm, A), B)
    e = np.where((np.where(inside, va, vb)) & ~off[None, :], e, big)
    x = np.argmin(e, axis=1)
    r = np.arange(len(x))
    emin = e[r, x]
    own = (xm[r, x] >= A[r, x]) & (xm[r, x] >= B[r, x])
    ax = np.where(own, x, np.where(A[r, x] >= B[r, x], a_ax[r, x], b_ax[r, x]))
    # move on
    u = used[:, None] & ~off[None, :]
    ins, outs = u & inside, u & ~inside
    st.i_wall = np.where(ins, pl, st.i_wall)
    st.i_w = np.where(ins, wi, st.i_w)
    st.i_b = np.where(ins, A, st.i_b)
    st.i_ax = np.where(ins, a_ax, st.i_ax)
    st.o_wall = np.where(outs, np.where(q < pl, pl, pl + dtype(2.0) * wi), st.o_wall)
    st.o_w = np.where(outs, wi, st.o_w)
    st.o_b = np.where(outs, A, st.o_b)
    st.o_ax = np.where(outs, a_ax, st.o_ax)
    return -emin, ax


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
    st = MergeState(N, dtype) if tb.b == 2 and mask is None else None
    qc = np.minimum(q, bhi) if st is not None else q   # base 2: past the upper face, as on it
    for i in range(len(w)):
        used = np.full(N, True) if lodcut is None else w[i] >= lodcut
        if mask is not None:
            term, ax = _mask_term(q, lo[i], w[i], mask, dtype)
            am = None
        elif st is not None:
            a, pl, ph = _wall_dist2(qc, lo[i], hi[i], w[i], off, dtype, bhi)
            srt = np.sort(a, axis=1)
            am = srt[:, tb.m - 1]
            term = -am
            ext, ext_ax = merge_terms(st, qc, a, srt, pl, ph, w[i], tb.m, off, used, dtype)
        else:
            a = _wall_dist(q, lo[i], hi[i], w[i], off, dtype, tb.b, bhi)
            am = np.sort(a, axis=1)[:, tb.m - 1]
            term = -am
        term = np.where(used, term, -big)
        better = term > d
        d = np.where(better, term, d)
        if want_info:
            row = np.where(better, i, row)
            # the first axis holding the m-th smallest value, as the shader picks it
            pick = ax if am is None else np.argmax(a == am[:, None], axis=1)
            axis = np.where(better, pick, axis)
        if st is not None:
            ext = np.where(used, ext, -big)
            better = ext > d
            d = np.where(better, ext, d)
            if want_info:
                row = np.where(better, i, row)
                axis = np.where(better, ext_ax, axis)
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
    lodcut = np.asarray(lodcut, dtype=dtype)                # a scalar or one cut per point
    for i in range(len(w)):
        used = w[i] >= lodcut
        if not np.any(used):
            break
        if isinstance(tb.m, Mask):
            gone = _mask_term(q, lo[i], w[i], tb.m, dtype)[0] > dtype(-1e29)
        else:
            a = _wall_dist(q, lo[i], hi[i], w[i], off, dtype, tb.b, bhi)
            gone = np.sort(a, axis=1)[:, tb.m - 1] < 0
        out = np.where((out == -1) & gone & used, i, out)
    return out


def false_hit(p, D, tb: Table, lodcut, r, dtype=np.float32):
    """The shader's falseHit (design 27.7) for points p (N, 4) on rays D (N, 4), per-point lodcut
    and r: 0 when a cell of the finest row in use within r of p is kept, else the distance along D
    to just past where the ray leaves the box of those (removed) cells, at least r."""
    p = np.asarray(p, dtype=dtype)
    D = np.asarray(D, dtype=dtype)
    N = p.shape[0]
    lo, hi, w, blo, bhi = tb.arrays(dtype)
    off = tb.off.astype(bool)
    lodcut = np.broadcast_to(np.asarray(lodcut, dtype=dtype), (N,))
    r = np.broadcast_to(np.asarray(r, dtype=dtype), (N,))
    f = np.cumprod(w[None, :] >= lodcut[:, None], axis=1).sum(axis=1) - 1
    fi = np.maximum(f, 0)
    wf = w[fi]
    ok = (f >= 0) & (wf <= dtype(0.5 * BIG))
    wf = np.where(ok, wf, dtype(1.0))
    W = wf[:, None]
    lof = np.where(ok[:, None], lo[fi], dtype(0.0))
    r = np.minimum(r, dtype(0.5) * wf)
    c0 = lof + np.floor((p - lof) / W) * W
    e = p - c0
    nb = (e > (wf - r)[:, None]).astype(dtype) - (e < r[:, None]).astype(dtype)
    nb[:, off] = 0
    kept = ~ok
    for s in range(16):
        sb = np.array([(s >> k) & 1 for k in range(4)], dtype=dtype)
        valid = ~np.any(sb[None, :] > np.abs(nb), axis=1) & ~kept
        if not np.any(valid):
            continue
        q = c0[valid] + (dtype(0.5) + sb * nb[valid]) * W[valid]
        q[:, off] = p[valid][:, off]
        kept[np.nonzero(valid)[0][removal_row(q, tb, lodcut[valid], dtype) == -1]] = True
    flat = (np.abs(D) < dtype(1e-20)) | off[None, :]
    Ds = np.where(flat, dtype(1.0), D)
    b0 = c0 + np.minimum(nb, 0) * W
    b1 = c0 + (dtype(1.0) + np.maximum(nb, 0)) * W
    tx = np.where(Ds > 0, (b1 - p) / Ds, (b0 - p) / Ds)
    tx = np.where(flat, dtype(BIG), tx)
    step = np.maximum(tx.min(axis=1), r) + dtype(0.01) * wf
    return np.where(kept, dtype(0.0), step).astype(dtype)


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
        p = dirs[idx] * ti[:, None]
        d = de_table(p, tb, lodcut=np.float32(lod) * foot)
        h = d < np.float32(hit) * foot
        if tb.b == 2 and not isinstance(tb.m, Mask) and np.any(h):
            hi_ = np.nonzero(h)[0]
            skip = false_hit(p[hi_], dirs[idx][hi_], tb, np.float32(lod) * foot[hi_], np.float32(0.5) * foot[hi_])
            d[hi_] = np.maximum(d[hi_], skip)                   # a false hit (design 27.7): step on
            h[hi_[skip > 0]] = False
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
            [float(v) for v in tb.box_lo[:n]], [float(v) for v in tb.box_hi[:n]], tb.b)


def de_scalar(q, rows, lodcut: float = 0.0) -> float:
    n, m, levels, blo, bhi, base = rows
    bb = float(base)
    cb = 0.5 * (base - 1)                            # the shader's c / w
    lo_ex, hi_ex = 0.5 - 0.5 * base, 0.5 + 0.5 * base   # exact branch: |u - w/2| <= b w / 2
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
    if base == 2:
        return _de_scalar_b2(q, n, m, levels, bhi, d, lodcut)
    a = [0.0] * n
    for w, lo, hi in levels:
        if w < lodcut:
            break
        for i in range(n):
            x = q[i]
            u = x - lo[i]
            if lo_ex * w <= u <= hi_ex * w:
                v1 = lo[i] - x
                v2 = x - hi[i]
            else:
                c = cb * w
                v = (u + c) % (bb * w) - c
                v1 = -v
                v2 = v - w
            a[i] = v1 if v1 > v2 else v2
        am = sorted(a)[m - 1]
        if -am > d:
            d = -am
    return d


def _de_scalar_b2(q, n, m, levels, bhi, d, lodcut):
    """Base 2 (design 27.5, 27.6): the top slab goes on past the face, and holes that meet a
    coarser hole face to face are joined to it, as in merge_terms."""
    x = [min(q[i], bhi[i]) for i in range(n)]
    o_wall, o_w, o_b = [0.0] * n, [0.0] * n, [0.0] * n
    i_wall, i_w, i_b = [0.0] * n, [0.0] * n, [0.0] * n
    a, pl, ph = [0.0] * n, [0.0] * n, [0.0] * n
    for w, lo, hi in levels:
        if w < lodcut:
            break
        for i in range(n):
            u = x[i] - lo[i]
            if -0.5 * w <= u <= 1.5 * w:
                pl[i], ph[i] = lo[i], hi[i]
                ai = max(lo[i] - x[i], x[i] - hi[i])
            else:
                v = (u + 0.5 * w) % (2.0 * w) - 0.5 * w
                pl[i], ph[i] = x[i] - v, x[i] + (w - v)
                ai = max(-v, v - w)
            if abs(ph[i] - bhi[i]) < 0.25 * w:
                ai = pl[i] - x[i]
            a[i] = ai
        srt = sorted(a)
        if -srt[m - 1] > d:
            d = -srt[m - 1]
        A = [srt[m - 1] if a[i] <= srt[m - 2] else srt[m - 2] for i in range(n)]
        for i in range(n):
            if a[i] < 0.0:
                if o_w[i] > 0.0 and abs(o_wall[i] - ph[i]) < 0.25 * w:
                    e = max(pl[i] - x[i], x[i] - (o_wall[i] + o_w[i]), A[i], o_b[i])
                    if -e > d:
                        d = -e
            elif i_w[i] > 0.0:
                below = pl[i] - w if x[i] < pl[i] else ph[i]
                if abs(below - i_wall[i]) < 0.25 * w:
                    e = max(i_wall[i] - w - x[i], x[i] - (i_wall[i] + i_w[i]), A[i], i_b[i])
                    if -e > d:
                        d = -e
        for i in range(n):
            if a[i] < 0.0:
                i_wall[i], i_w[i], i_b[i] = pl[i], w, A[i]
            else:
                o_wall[i], o_w[i], o_b[i] = (pl[i] if x[i] < pl[i] else pl[i] + 2.0 * w), w, A[i]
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
    check = rows[5] == 2 and not isinstance(rows[1], Mask)
    t = 0.0
    for _ in range(max_steps):
        foot = t * pix_angle
        p = [direction[i] * t for i in range(n)]
        d = de_scalar(p, rows, lod * foot)
        if d < hit * foot:
            skip = _false_hit_scalar(p, direction, rows, lod * foot, 0.5 * foot) if check else 0.0
            if skip == 0.0:
                return t, True
            d = max(d, skip)                         # a false hit (design 27.7): step on
        t += d
        if t > far:
            return far, False
    return t, True


def _removed_b2(q, rows, lodcut) -> bool:
    """Base 2, one point: outside the cube or in a hole of a row at least lodcut wide."""
    n, m, levels, blo, bhi, _ = rows
    if any(q[i] < blo[i] or q[i] > bhi[i] for i in range(n)):
        return True
    for w, lo, hi in levels:
        if w < lodcut:
            break
        count = 0
        for i in range(n):
            x = q[i]
            u = x - lo[i]
            if -0.5 * w <= u <= 1.5 * w:
                pl, ph = lo[i], hi[i]
                a = max(lo[i] - x, x - hi[i])
            else:
                v = (u + 0.5 * w) % (2.0 * w) - 0.5 * w
                pl, ph = x - v, x + (w - v)
                a = max(-v, v - w)
            if abs(ph - bhi[i]) < 0.25 * w:
                a = pl - x
            count += a < 0.0
        if count >= m:
            return True
    return False


def _false_hit_scalar(p, D, rows, lodcut, r) -> float:
    """falseHit for one point p on a ray D (design 27.7): 0 when a finest cell within r of p is
    kept, else the distance to just past where the ray leaves the box of those cells, at least r."""
    n, levels = rows[0], rows[2]
    f = None
    for lev in levels:
        if lev[0] < lodcut:
            break
        f = lev
    if f is None or f[0] > 0.5 * BIG:
        return 0.0
    w, lo = f[0], f[1]
    r = min(r, 0.5 * w)
    c0, opts = [], []
    for i in range(n):
        ci = lo[i] + math.floor((p[i] - lo[i]) / w) * w
        e = p[i] - ci
        c0.append(ci)
        opts.append((0, -1) if e < r else (0, 1) if e > w - r else (0,))
    for steps in itertools.product(*opts):
        if not _removed_b2([c0[i] + (0.5 + steps[i]) * w for i in range(n)], rows, lodcut):
            return 0.0
    te = BIG
    for i in range(n):
        if abs(D[i]) >= 1e-20:
            b0 = c0[i] + min(opts[i]) * w
            b1 = c0[i] + (1 + max(opts[i])) * w
            te = min(te, ((b1 if D[i] > 0 else b0) - p[i]) / D[i])
    return max(te, r) + 0.01 * w
