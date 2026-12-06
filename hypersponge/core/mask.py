"""Shapes from a grid of kept pieces (design section 26).

A mask says, for each of the 3^n sub-cubes of a cell, whether it is kept.  Cell digit vectors
d = (d_0, .., d_{n-1}) with d_i in {0, 1, 2} are numbered index(d) = sum d_i 3^i.  The m rule
of section 2 is the mask "fewer than m digits are 1"; a mask that equals an m rule is turned
into that rule (rule.py), so the m rules keep their own, sharper estimator.

The estimator of a mask (design 26.2): at level k a point lies in one cell of the level-k
grid, and the removed cells form the periodic set R_k (period 3 cells on every axis).  For a
point in a removed cell, the depth inside R_k is at least its distance to the boundary of any
axis-aligned box of removed cells that contains its cell.  Each removed cell carries up to
BOXES such boxes, picked once per mask, and the depth is the largest of their inner distances.
A box that spans a whole period on an axis is removed for all repeats of the period there, so it
is infinite on that axis.  Kept cells give no term.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

BOXES = 2                 # boxes per removed cell
INF = 1.0e9               # an infinite box face, in cell units (the shader clamps to BIG)


def index(d) -> int:
    return sum(int(v) * 3 ** i for i, v in enumerate(d))


def digits(i: int, n: int) -> tuple:
    return tuple((i // 3 ** a) % 3 for a in range(n))


def from_m(n: int, m: int) -> tuple:
    return tuple(int(sum(1 for v in digits(i, n) if v == 1) < m) for i in range(3 ** n))


def from_predicate(n: int, keep) -> tuple:
    return tuple(int(bool(keep(digits(i, n)))) for i in range(3 ** n))


def _vicsek(d):
    return sum(1 for v in d if v != 1) <= 1                      # the centre and its face neighbours


def _saltire(d):
    return all(v == 1 for v in d) or all(v != 1 for v in d)      # the centre and the corners


def _corners_removed(d):
    return not all(v != 1 for v in d)


def _snowflake(d):
    return not all(v != 1 for v in d) and not all(v == 1 for v in d)


SHAPES = {                # preset name: keep(d)
    "Vicsek cross": _vicsek,
    "Vicsek saltire": _saltire,
    "Corners removed": _corners_removed,
    "Mosely snowflake": _snowflake,
}
NAMES_2D = {"Corners removed": "Corners removed", "Mosely snowflake": "Corners and centre removed"}


def preset(name: str, n: int) -> tuple:
    return from_predicate(n, SHAPES[name])


def known_name(n: int, kept: tuple) -> str | None:
    for name, keep in SHAPES.items():
        if from_predicate(n, keep) == tuple(kept):
            return NAMES_2D.get(name, name) if n == 2 else name
    return None


def _removed_grid(n: int, kept: tuple) -> np.ndarray:
    """removed[d_0, .., d_{n-1}] as an n-dimensional boolean array."""
    r = np.zeros((3,) * n, dtype=bool)
    for i, k in enumerate(kept):
        r[digits(i, n)] = not k
    return r


@functools.lru_cache(maxsize=64)
def _boxes(n: int, kept: tuple) -> np.ndarray:
    """(3^n, BOXES, 2, n) float array: per cell, box faces in cell units relative to the period
    (cell j spans [j - 1, j)), lower and upper; a kept cell, or an unused slot, has lo > hi."""
    removed = _removed_grid(n, kept)
    out = np.zeros((3 ** n, BOXES, 2, n))
    out[:, :, 0, :] = INF
    out[:, :, 1, :] = -INF
    for i in range(3 ** n):
        d = digits(i, n)
        if not removed[d]:
            continue
        # per axis: (first cell, last cell) containing d, or None for a whole period (infinite)
        opts = [[(d[a], d[a]), (d[a] - 1, d[a]), (d[a], d[a] + 1), None] for a in range(n)]
        found = []
        for choice in itertools.product(*opts):
            idx = [np.arange(3) if c is None else np.arange(c[0], c[1] + 1) % 3 for c in choice]
            if not removed[np.ix_(*idx)].all():
                continue
            lo = np.array([-INF if c is None else c[0] - 1.0 for c in choice])
            hi = np.array([INF if c is None else c[1] + 0.0 for c in choice])
            found.append((lo, hi))
        # keep the boxes that no other box contains; prefer the thickest, then the biggest
        maximal = [b for b in found if not any(o is not b and (o[0] <= b[0]).all() and (o[1] >= b[1]).all()
                                               and ((o[0] < b[0]).any() or (o[1] > b[1]).any()) for o in found)]

        def score(b):
            ext = np.minimum(b[1] - b[0], 10.0)
            return (float(ext.min()), float(np.log(ext).sum()))
        maximal.sort(key=score, reverse=True)
        for s, (lo, hi) in enumerate(maximal[:BOXES]):
            out[i, s, 0], out[i, s, 1] = lo, hi
    return out


@dataclass(frozen=True)
class Mask:
    """Kept pieces of one cell: kept[index(d)] is 1 for a kept sub-cube."""
    n: int
    kept: tuple
    boxes: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    combos: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    offsets: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    powers: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    kept_arr: np.ndarray = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        if len(self.kept) != 3 ** self.n:
            raise ValueError(f"a {self.n}D mask has {3 ** self.n} pieces, not {len(self.kept)}")
        if not any(self.kept):
            raise ValueError("keep at least one piece")
        if all(self.kept):
            raise ValueError("remove at least one piece")
        object.__setattr__(self, "kept", tuple(int(bool(k)) for k in self.kept))
        b = _boxes(self.n, self.kept)
        b.flags.writeable = False
        object.__setattr__(self, "boxes", b)
        combos = np.array([digits(i, self.n) for i in range(3 ** self.n)], dtype=np.int64)
        object.__setattr__(self, "combos", combos)
        object.__setattr__(self, "offsets", combos - 1)
        object.__setattr__(self, "powers", 3 ** np.arange(self.n, dtype=np.int64))
        object.__setattr__(self, "kept_arr", np.array(self.kept, dtype=bool))

    def count(self) -> int:
        return sum(self.kept)

    def dimension(self) -> float:
        return math.log(self.count()) / math.log(3.0)

    def is_kept(self, d) -> bool:
        return bool(self.kept[index(d)])

    def box_codes(self) -> np.ndarray:
        """(81, BOXES) int32 for the shader's uMaskBox: 0 = no box (a kept cell, or an unused
        slot); otherwise bit 0 set and, for axis a, the lower face at bits 1 + 6a (0 = minus
        infinity, else face + 3) and the upper face at bits 4 + 6a (7 = infinity, else face + 1).
        Axes beyond n are open on both sides."""
        out = np.zeros((81, BOXES), dtype=np.int32)
        for i in range(3 ** self.n):
            for s in range(BOXES):
                lo, hi = self.boxes[i, s, 0], self.boxes[i, s, 1]
                if lo[0] > hi[0]:
                    break
                code = 1
                for a in range(4):
                    lc = 0 if a >= self.n or lo[a] < -1e8 else int(lo[a]) + 3
                    hc = 7 if a >= self.n or hi[a] > 1e8 else int(hi[a]) + 1
                    assert 0 <= lc <= 6 and 1 <= hc <= 7
                    code |= lc << (1 + 6 * a) | hc << (4 + 6 * a)
                out[i, s] = code
        return out


@functools.lru_cache(maxsize=64)
def make(n: int, kept: tuple) -> Mask:
    return Mask(n, tuple(kept))


def depth(mask: Mask, d, x, w: float) -> float:
    """Depth of a point inside R_k (local units, > 0), or -BIG when its cell is kept.  d: its
    cell's digits, x: its coordinates within the period, in [-w, 2w) (cell j spans
    [(j - 1) w, j w))."""
    i = index(d)
    best = -1.0e30
    for s in range(BOXES):
        lo, hi = mask.boxes[i, s, 0], mask.boxes[i, s, 1]
        if lo[0] > hi[0]:
            break
        v = min(min(x[a] - lo[a] * w, hi[a] * w - x[a]) for a in range(mask.n))
        best = max(best, v)
    return best


def depth_np(mask: Mask, d, x, w, dtype=np.float64, want_axis: bool = False):
    """depth() for many points: d (N, n) cell digits, x (N, n) coordinates within the period,
    w the cell width (scalar or (N,)).  Kept cells give -BIG.  With want_axis also the axis of
    the nearest face of the best box."""
    big = dtype(1.0e30)
    d = np.asarray(d)
    x = np.asarray(x, dtype=dtype)
    w = np.asarray(w, dtype=dtype)
    if w.ndim == 1:
        w = w[:, None]
    idx = (d * mask.powers).sum(axis=1)
    best = np.full(len(idx), -big, dtype=dtype)
    axis = np.zeros(len(idx), dtype=np.int64)
    for s in range(BOXES):
        lo = np.clip(mask.boxes[idx, s, 0], -1e9, 1e9).astype(dtype)
        hi = np.clip(mask.boxes[idx, s, 1], -1e9, 1e9).astype(dtype)
        used = lo[:, 0] <= hi[:, 0]
        f = np.minimum(x - lo * w, hi * w - x)
        v = np.where(used, f.min(axis=1), -big)
        better = v > best
        best = np.where(better, v, best)
        axis = np.where(better, f.argmin(axis=1), axis)
    if want_axis:
        return best, axis
    return best
