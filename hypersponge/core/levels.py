"""The camera-relative level table and the unit rules (design sections 3.3, 3.4, 13.3).

The shader never sees absolute coordinates.  For every level that can matter the table holds,
per axis, the two walls of the middle third that surrounds the camera, measured from the camera
in local units.  Walls of coarse levels are computed with exact integers, so a wall next to the
camera is exact however deep the camera is.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, log

import numpy as np

from .mask import Mask, depth_np
from .position import Pos

BIG = 1.0e30          # "infinitely far" in local units (float32 safe)
MAXLEV = 64           # size of the shader's row arrays
T_EXACT = 36          # levels within 3^36 local units of the unit are always computed
FINE_DEPTH = 26       # fine levels below the unit that are ever looked at
# the same reach in base 2 (the simplex family, section 27): 2^57 ~ 3^36, 2^41 ~ 3^26
T_EXACT_B = {3: T_EXACT, 2: 57}
FINE_DEPTH_B = {3: FINE_DEPTH, 2: 41}


def _f(v: int) -> float:
    """Python int to float, clamped to +-BIG."""
    if v > 10 ** 30:
        return BIG
    if v < -10 ** 30:
        return -BIG
    return float(v)


@dataclass
class Table:
    lo: np.ndarray            # (rows, 4) float64 camera-relative lower wall of the middle third
    hi: np.ndarray            # (rows, 4) upper wall
    w: np.ndarray             # (rows,)   slab width in local units, widest first
    level: np.ndarray         # (rows,)   level number k of each row
    box_lo: np.ndarray        # (4,)      camera-relative faces of the outer cube
    box_hi: np.ndarray        # (4,)
    off: np.ndarray           # (4,)      1.0 for a switched-off axis
    m: int | Mask = 2         # the rule's m, or the mask of kept pieces (design 26)
    de_cam: float = 0.0       # distance estimate at the camera over all levels (local units)
    dropped: int = 0          # rows dropped by the 64-row cap
    covered: int = 0          # 2D: level of the hole that contains the whole view (0 = none)
    b: int = 3                # base: 3 (sponge family) or 2 (simplex family, design 27)

    def arrays(self, dtype=np.float32):
        """lo, hi, w, box_lo, box_hi clipped to +-BIG and cast."""
        c = lambda a: np.clip(a, -BIG, BIG).astype(dtype)   # noqa: E731
        return c(self.lo), c(self.hi), c(self.w), c(self.box_lo), c(self.box_hi)

    def key(self):
        """Hashable summary: equal keys mean equal shader uniforms."""
        return (self.lo.tobytes(), self.hi.tobytes(), self.w.tobytes(), self.level.tobytes(),
                self.box_lo.tobytes(), self.box_hi.tobytes(), self.off.tobytes(), self.m, self.b)


def _digits(v: int, count: int, b: int = 3) -> np.ndarray:
    """Base-b digits of 0 <= v < b^count, most significant first."""
    if count <= 0:
        return np.zeros(0, dtype=np.int8)
    chunk = 20 if b == 3 else 40
    base = b ** chunk
    parts = []
    for _ in range(0, count, chunk):
        v, c = divmod(v, base)
        parts.append(c)
    c = np.array(parts[::-1], dtype=np.int64)
    pw = b ** np.arange(chunk - 1, -1, -1, dtype=np.int64)
    return ((c[:, None] // pw[None, :]) % b).reshape(-1)[-count:].astype(np.int8)


def level_table(pos: Pos, n: int, m: int, max_level: int | None = None, far: float = BIG,
                fine_min: float | None = None, fine_depth: int | None = None, cover: bool = False) -> Table:
    """Walls of every level that can matter, relative to the camera, in local units.

    Level k <= E (coarse): exact integer arithmetic on the digits.
    Level k >  E (fine)  : float64 arithmetic on the fraction f.
    A coarse level is kept only if R_k comes within `far` of the camera (far < 3^35).
    Rows narrower than fine_min are skipped; levels stop at max_level.
    cover (2D only): rows stop after the first level whose removed region contains every
    point within `far` of the camera, because that row removes the whole view.

    Levels more than T_EXACT above the unit are examined only as digits (numpy), and get integer
    arithmetic only if the camera is inside their removed region or beside one of their walls
    (the digits after that level are all 0 or all 2).  The cost is about the same at every depth.
    """
    E = pos.E
    f = pos.f
    b = pos.b
    if isinstance(m, Mask) and b != 3:
        raise ValueError("masks of kept pieces are base 3")
    if fine_depth is None:
        fine_depth = FINE_DEPTH_B[b]
    last = E + fine_depth if max_level is None else min(max_level, E + fine_depth)
    full = b ** E
    rest = [pos.O[i] % full for i in range(n)]            # walls repeat with the unit cube's grid
    T = min(E, T_EXACT_B[b])
    lowm = b ** T
    low = [r % lowm for r in rest]

    # levels 1 .. E-T: candidates from the digits alone
    ncoarse = min(E - T, last)
    cand = []
    if ncoarse > 0:
        dig = np.stack([_digits(rest[i] // lowm, E - T, b) for i in range(n)])
        near = np.zeros((n, E - T), dtype=bool)           # a wall of this level may be close:
        for i in range(n):                                # every digit after it is 0, or every one is b - 1
            nz = np.flatnonzero(dig[i] != 0)
            n2 = np.flatnonzero(dig[i] != b - 1)
            if nz.size:
                near[i, nz[-1]] = True                    # just above a wall of this level
            if n2.size:
                near[i, n2[-1]] = True                    # just below one
        if isinstance(m, Mask):
            cand = _mask_candidates(m, dig, ncoarse)
        elif b == 2:
            cand = _b2_candidates(dig, m, ncoarse)
        else:
            count = ((dig == 1) | near).sum(axis=0)
            cand = [int(j) + 1 for j in np.flatnonzero(count[:ncoarse] >= m)]

    def coarse_row(k, src, i_lo, i_hi):
        p = b ** (E - k)                                  # slab width in local units, an integer
        w = float(p) if p < 10 ** 30 else BIG
        for i in range(n):
            r = src[i] % (b * p)
            lo_int = p - r
            # base 2: the slab is the upper half of the period, so in the first quarter the
            # previous period's slab is the nearer one (the shader's exact branch needs the nearest)
            if b == 2 and (p - 2 * r >= 2 or (p - 2 * r == 1 and 2.0 * f[i] < 1.0)):
                lo_int -= b * p
            i_lo[i] = _f(lo_int) - f[i]
            i_hi[i] = _f(lo_int + p) - f[i]
        return w

    def levels():
        for k in cand:
            lo = np.full(4, BIG)
            hi = np.full(4, BIG)
            yield k, coarse_row(k, rest, lo, hi), lo, hi
        for k in range(max(1, E - T + 1), min(E, last) + 1):
            lo = np.full(4, BIG)
            hi = np.full(4, BIG)
            yield k, coarse_row(k, low, lo, hi), lo, hi
        for k in range(E + 1, last + 1):
            lo = np.full(4, BIG)
            hi = np.full(4, BIG)
            s = float(b) ** (k - 1 - E)
            w = 1.0 / (b * s)
            for i in range(n):
                P = np.floor(f[i] * s)
                if b == 2 and f[i] * s - P < 0.25:       # first quarter: the previous slab is nearer
                    P -= 1.0
                lo[i] = (b * P + 1.0) * w - f[i]
                hi[i] = (b * P + 2.0) * w - f[i]
            yield k, w, lo, hi

    # outer cube and the distance estimate at the camera (q = 0)
    box_lo = np.full(4, -BIG)
    box_hi = np.full(4, BIG)
    for i in range(n):
        box_lo[i] = _f(-pos.O[i]) - f[i]
        box_hi[i] = _f(full - pos.O[i]) - f[i]
    bx = np.maximum(box_lo, -box_hi)[:n]
    de_cam = float(np.sqrt(np.sum(np.maximum(bx, 0.0) ** 2)) + min(float(bx.max()), 0.0))
    if fine_min is None:
        fine_min = 0.0
    keep = []
    covered = 0
    for (k, w, lo, hi) in levels():
        if isinstance(m, Mask):
            inside, to_r = _mask_camera(m, lo, hi, w)
        else:
            ax = np.maximum(lo, -hi)
            if b == 2:                                     # the top slab goes on past the face (27.5)
                ax = np.where(np.abs(hi - box_hi) < 0.25 * w, lo, ax)
            a = np.sort(ax[:n])
            inside = -a[m - 1]                             # distance camera -> out of R_k
            to_r = float(np.sqrt(np.sum(np.maximum(a[:m], 0.0) ** 2)))     # distance camera -> R_k
        de_cam = max(de_cam, inside)
        if w < fine_min:
            continue
        if to_r < far:
            keep.append((k, w, lo, hi))
        if cover and inside >= far:
            covered = k
            break
    if b == 2:
        keep = _b2_prune(keep, n, far)
    dropped = max(0, len(keep) - MAXLEV)
    keep = keep[dropped:]                                  # drop the coarsest if the arrays overflow
    off = np.zeros(4)
    off[n:] = 1.0
    if not keep:                                           # a dummy row that removes nothing
        keep = [(0, BIG, np.full(4, BIG), np.full(4, BIG))]
    return Table(np.array([r[2] for r in keep]), np.array([r[3] for r in keep]),
                 np.array([r[1] for r in keep]), np.array([r[0] for r in keep]),
                 box_lo, box_hi, off, m, de_cam, dropped, covered, b)


# ---- base 2: walls of many levels meet (design 27.3) ---------------------------------------------
# In base 3 a point is a wall of at most one level per axis.  In base 2 the walls of level k are the
# multiples of 2^-k, so x = 1/2 is a wall of every level, and next to such a point every level has a
# removed piece within reach.  Those pieces are nested (dyadic intervals), so near the camera most of
# them lie inside a coarser one.  The candidates are cut by digit classes, the rows by intervals.
EMPTY, FULL, RUN = 0, 1, 2


def _b2_classes(dig: np.ndarray) -> np.ndarray:
    """Per axis and level (levels 1 .. E-T, all wider than 2^57 local units > 2 far): what the slab
    of that level looks like within `far` of the camera, from the digits alone.
      EMPTY  digit 0, every slab of the level out of reach
      FULL   digit 1, both walls out of reach: the slab covers the window on this axis
      RUN    in the run of equal digits that ends the row (all 0: just above the upper wall of the
             slab below; all 1: inside, below the same upper wall).  Equal for every level of the run.
      3 + c  the level c where the run starts (the camera is next to a wall of that level only)"""
    n, L = dig.shape
    cls = np.where(dig == 1, FULL, EMPTY).astype(np.int64)
    for i in range(n):
        nz = np.flatnonzero(dig[i] != 0)
        n1 = np.flatnonzero(dig[i] != 1)
        a = int(nz[-1]) if nz.size else -1            # after a every digit is 0
        o = int(n1[-1]) if n1.size else -1            # after o every digit is 1
        cls[i, min(a, o) + 1:] = RUN                 # one of a, o is the last level: its own class
        for c in (a, o):
            if c >= 0:
                cls[i, c] = 3 + c
    return cls


def _b2_dominated(c_new: np.ndarray, c_old: np.ndarray) -> bool:
    """Is the window part of the new level's removed region inside the old level's, axis by axis?"""
    return bool(np.all((c_new == EMPTY) | (c_old == FULL) | ((c_new == RUN) & (c_old == RUN))))


def _b2_candidates(dig: np.ndarray, m: int, ncoarse: int) -> list:
    """Base 2, coarse levels 1 .. E-T: those whose removed region may come within `far` of the
    camera (m axes not EMPTY) and is not inside a coarser candidate's.  At most 3^n + 2n levels are
    looked at one by one, however deep the camera is."""
    cls = _b2_classes(dig)[:, :ncoarse]
    ok = np.flatnonzero((cls != EMPTY).sum(axis=0) >= m)
    if not ok.size:
        return []
    _, first = np.unique(cls[:, ok].T, axis=0, return_index=True)   # equal columns: the first is enough
    kept = []
    for c in ok[np.sort(first)]:
        if not any(_b2_dominated(cls[:, c], cls[:, k]) for k in kept):
            kept.append(int(c))
    return [c + 1 for c in kept]


def _b2_prune(keep: list, n: int, far: float) -> list:
    """Base 2: drop a row wider than 2 far (one slab per axis within reach) whose removed region
    within `far` of the camera lies inside an earlier (coarser) row's, axis by axis.  The pictures
    do not change: the removed set within reach is the same, and the coarsest level still shows."""
    if far >= 0.5 * BIG or len(keep) < 2:
        return keep
    out, boxes = [], []
    for row in keep:
        k, w, lo, hi = row
        if w <= 2.0 * far:
            out.append(row)
            continue
        clo = np.maximum(lo[:n], -far)
        chi = np.minimum(hi[:n], far)
        empty = clo > chi
        if any(np.all(empty | ((blo <= clo) & (chi <= bhi))) for blo, bhi in boxes):
            continue
        boxes.append((np.where(empty, far, clo), np.where(empty, -far, chi)))
        out.append(row)
    return out


def _mask_candidates(mask: Mask, dig: np.ndarray, ncoarse: int) -> list:
    """Coarse levels (from the digits alone) whose removed cells may be near the camera: its own
    cell at that level, or a neighbour across a wall it may be close to (every later digit 0 on
    that axis: the lower wall; every later digit 2: the upper wall)."""
    n, L = dig.shape
    opt = np.zeros((n, L, 3), dtype=bool)
    cols = np.arange(L)
    for i in range(n):
        opt[i, cols, dig[i]] = True
        nz = np.flatnonzero(dig[i] != 0)
        n2 = np.flatnonzero(dig[i] != 2)
        first_lo = nz[-1] if nz.size else 0              # from here on every later digit is 0
        first_hi = n2[-1] if n2.size else 0
        lo_cols = cols[cols >= first_lo]
        hi_cols = cols[cols >= first_hi]
        opt[i, lo_cols, (dig[i, lo_cols] + 2) % 3] = True
        opt[i, hi_cols, (dig[i, hi_cols] + 1) % 3] = True
    combos = mask.combos                                   # (3^n, n) digit vectors
    removed = ~np.array(mask.kept, dtype=bool)
    ok = np.ones((L, len(combos)), dtype=bool)
    for i in range(n):
        ok &= opt[i][:, combos[:, i]]
    hit = (ok & removed[None, :]).any(axis=1)
    return [int(j) + 1 for j in np.flatnonzero(hit[:ncoarse])]


def _mask_camera(mask: Mask, lo, hi, w: float):
    """Mask rule at the camera (q = 0) for one row: (depth inside R_k, or -BIG in a kept cell;
    a lower bound of the distance from the camera to R_k)."""
    n = mask.n
    if w > 0.5 * BIG:
        return -BIG, BIG
    x = -np.asarray(lo[:n], dtype=np.float64)             # camera within its period, the middle third at [0, w)
    d = (x >= 0).astype(int) + (x >= w)
    inside = float(depth_np(mask, d[None, :], x[None, :], w)[0])
    if inside > 0.0:
        return inside, 0.0
    # neighbours: offset -1, 0, +1 cells per axis; distance to such a cell per axis
    off = mask.offsets                                     # (3^n, n)
    nd = (d[None, :] + off) % 3
    gap = np.where(off < 0, x - (d - 1) * w, np.where(off > 0, d * w - x, 0.0))
    dist = np.sqrt(np.sum(np.maximum(gap, 0.0) ** 2, axis=1))
    removed = ~np.array(mask.kept, dtype=bool)[(nd * mask.powers).sum(axis=1)]
    # removed cells further out are at least w away (the camera's cell is the middle of the 3)
    to_r = min(float(dist[removed].min()), w) if removed.any() else w
    return inside, to_r


def normalize(pos: Pos, n: int, m: int, max_level: int | None = None) -> float:
    """3D and 4D unit rule: choose E so that the camera's own distance estimate is in [1, b)
    local units (E never below 0).  Returns that estimate.  Raises ValueError in solid."""
    b = pos.b
    for _ in range(100000):
        de = level_table(pos, n, m, max_level, far=0.0).de_cam
        if de <= 0.0:
            raise ValueError("camera inside solid")
        if de >= 1e29:
            step = -40
        else:
            step = -int(floor(log(de) / log(b) + 1e-12))
        step = max(step, -pos.E)
        if step == 0 or (1.0 <= de < b):
            return de
        pos.rescale(step)
    raise RuntimeError("normalize did not settle")


def normalize_2d(pos: Pos, height: float) -> float:
    """2D unit rule: keep the view height in [1, b) local units (E never below 0).  Returns the
    height in the new unit."""
    b = float(pos.b)
    while height < 1.0:
        pos.rescale(+1)
        height *= b
    while height >= b and pos.E > 0:
        pos.rescale(-1)
        height /= b
    return height
