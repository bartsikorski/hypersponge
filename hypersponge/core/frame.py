"""Frames for the 3D and 4D cameras (design section 13.5), from prototype/camera_ref.py.

Camera space is (right, up, forward); a frame F is a 4x4 orthonormal matrix whose columns are
those three object-space vectors and ana, the normal of the 3D slice.  In 3D mode ana = w and
the fourth axis is switched off.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

START = np.array([1.45, 1.05, -1.75])          # overview eye, in slice coordinates from the target
LEASH = 30.0                                   # the eye never moves further than this from the centre
PRESETS = {                                    # 4D slices, name: (ana, slice offset h) (design 5.4)
    "menger": ((0, 0, 0, 1), -0.25),           # w = 1/4: exactly the Menger sponge
    "dust": ((0, 0, 0, 1), 0.0),               # w = 1/2: exactly Cantor dust
    "diagonal": ((1, 1, 1, 1), 0.0),
    "face diagonal": ((0, 0, 1, 1), 0.0),
    "cell diagonal": ((0, 1, 1, 1), 0.0),
    "generic": ((1, 2, 3, 4), 0.0),
}
START_PRESET = "diagonal"                      # the 4D view at start-up

# the corner simplices, base 2 with m = 2 (design 27.9).  From START a corner tetrahedron is seen along the
# line through two opposite edge midpoints, where it looks like a flat square, and the cube's
# centre is outside it.  So the camera looks at the simplex's centroid, from another side, and the
# 4D slices are placed where they cut the pentatope (h from the centroid, which is 1/5 on each axis).
# A third entry is the preset's own start eye, in slice coordinates
START_2 = np.array([-1.6, 0.6, -1.5])
START_R = np.array([-1.6, 0.6, -1.5])       # the regular simplices (design 28), from their centroid
FACET_EYE = (-1.75, 1.05, 1.45)             # ... and the regular pentatope's facet and dust slices
PRESETS_2 = {
    "corner": ((0, 0, 0, 1), 1 / 64 - 0.2),    # w = 1/64: nearly the corner tetrahedron, a facet
    "dust": ((0, 0, 0, 1), 1 / 3 - 0.2),       # w = 1/3: a tetrahedral dust of dimension 1
    "diagonal": ((1, 1, 1, 1), -0.15, (-1.64, 0.82, 0.49)),   # x + y + z + w = 1/2: exactly the
                                                              # regular Sierpinski tetrahedron
    "face diagonal": ((0, 0, 1, 1), (1 / 3 - 0.4) / math.sqrt(2)),        # z + w = 1/3
    "cell diagonal": ((0, 1, 1, 1), (1 / 3 - 0.6) / math.sqrt(3)),        # y + z + w = 1/3
    "generic": ((1, 2, 3, 4), 0.0),
}


def shape_map(n: int, regular: bool = False) -> tuple:
    """The regular form of the simplices (design 28): world point y = M x + T of the corner
    coordinates x, in which positions, level tables and estimators stay.  M = R A with
    A = I + c J (J all ones, c = (sqrt(n + 1) - 1) / n), which keeps the directions across the
    diagonal and stretches the diagonal by sqrt(n + 1): the corner simplex becomes regular with
    edge sqrt(2).  A's smallest singular value is 1, so a distance in x is never more than the same
    distance in y and the estimators stay lower bounds.  R stands the triangle on its base (2D) and
    the tetrahedron on a face, apex up (3D); T puts the shape at the positive corner.  The cube and
    the corner form: M = I, T = 0."""
    M, T = np.eye(4), np.zeros(4)
    if not regular:
        return M, T
    c = (math.sqrt(n + 1.0) - 1.0) / n
    A = np.eye(4)
    A[:n, :n] += c
    R = np.eye(4)
    if n == 2:                                    # the edge from (0, 0) to A e1 lies on the x-axis
        a = -math.atan2(c, 1.0 + c)
        R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    elif n == 3:                                  # the corner at the origin on top, -(1, 1, 1) -> +y
        u = -np.ones(3) / math.sqrt(3.0)
        r0 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        R[:3, :3] = np.vstack([r0, u, np.cross(r0, u)])
    M = R @ A
    V = np.vstack([np.zeros(n), np.eye(n)])
    T[:n] = -(V @ M[:n, :n].T).min(axis=0)
    return M, T


def _to_world(p, M, T) -> np.ndarray:
    return np.asarray(p, float) @ M.T + T


def _regular_presets() -> dict:
    """PRESETS_2 seen in the regular form (4D, T = 0): the hyperplane (x - c) . a = h becomes
    (y - M c) . a' = h' with a' = M^-T a / |M^-T a| and h' = h / |M^-T a|.  "corner" lies next to a
    facet, a regular tetrahedron, so it is called "facet" here."""
    M, _ = shape_map(4, True)
    Mit = np.linalg.inv(M).T
    out = {}
    for name, (ana, h, *eye) in PRESETS_2.items():
        a = np.asarray(ana, float)
        a = Mit @ (a / np.linalg.norm(a))
        k = float(np.linalg.norm(a))
        if name in ("corner", "dust"):            # the facet-like slices: two faces, apex up
            eye = [FACET_EYE]
        out["facet" if name == "corner" else name] = (tuple(float(v) for v in a / k), h / k, *eye)
    return out


PRESETS_R = _regular_presets()


def presets(simplex: bool = False, regular: bool = False) -> dict:
    """The 4D preset slices of the cube's shapes, or of the simplex in corner or regular form."""
    return (PRESETS_R if regular else PRESETS_2) if simplex else PRESETS


def shape_centre(n: int, simplex: bool = False, regular: bool = False) -> np.ndarray:
    """The point the overview looks at: the cube's centre, or the simplex's centroid."""
    c = np.zeros(4)
    c[:n] = 1.0 / (n + 1) if simplex else 0.5
    return _to_world(c, *shape_map(n, regular)) if simplex and regular else c


def shape_vertices(n: int, simplex: bool = False, regular: bool = False) -> np.ndarray:
    """Corners of the cube, or of the simplex (corner form: the origin and the unit vectors), (k, 4)."""
    if simplex:
        v = np.vstack([np.zeros(n), np.eye(n)])
    else:
        v = np.array([[(i >> a) & 1 for a in range(n)] for i in range(2 ** n)], dtype=float)
    v = np.hstack([v, np.zeros((len(v), 4 - n))])
    return _to_world(v, *shape_map(n, regular)) if simplex and regular else v


def givens(i: int, j: int, angle: float) -> np.ndarray:
    """F @ givens(i, j, a): column i turns towards column j by angle a."""
    G = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    G[i, i] = c
    G[j, j] = c
    G[i, j] = -s
    G[j, i] = s
    return G


def orthonormalize(F: np.ndarray) -> np.ndarray:
    """Closest orthonormal matrix (polar decomposition: U @ Vt of the SVD)."""
    U, _, Vt = np.linalg.svd(F)
    return U @ Vt


def slice_basis(ana) -> np.ndarray:
    """4x4 frame (b1, b2, b3, ana): Gram-Schmidt of the object axes, skipping the one most
    parallel to ana, with determinant +1.  ana = w gives the identity."""
    a = np.asarray(ana, dtype=np.float64)
    a = a / np.linalg.norm(a)
    drop = int(np.argmax(np.abs(a)))
    cols = []
    for i in range(4):
        if i == drop:
            continue
        v = np.eye(4)[i] - a[i] * a
        for b in cols:
            v = v - (v @ b) * b
        cols.append(v / np.linalg.norm(v))
    M = np.column_stack(cols + [a])
    if np.linalg.det(M) < 0:
        M[:, 2] = -M[:, 2]
    return M


def look_frame(B: np.ndarray, eye_s, target_s=(0.0, 0.0, 0.0), up_s=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Frame looking from eye_s to target_s (slice coordinates of basis B)."""
    fwd = np.asarray(target_s, float) - np.asarray(eye_s, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up_s, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    F = B.copy()
    F[:, :3] = B[:, :3] @ np.column_stack([right, up, fwd])
    return F


def _cut_polygon(corners, a, c, h) -> list:
    """The segment where the hyperplane (p - c) . a = h crosses a flat polygon, or none."""
    s = [float((p - c) @ a - h) for p in corners]
    s = [v if v != 0.0 else 1e-12 for v in s]
    pts = []
    k = len(corners)
    for e in range(k):
        p0, p1, s0, s1 = corners[e], corners[(e + 1) % k], s[e], s[(e + 1) % k]
        if (s0 < 0) != (s1 < 0):
            pts.append(p0 + (p1 - p0) * (s0 / (s0 - s1)))
    if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 1e-9:    # skip corner touches
        return [(pts[0], pts[1])]
    return []


def shape_edges(n: int, simplex: bool = False, regular: bool = False) -> list:
    """Edges of the unit cube or tesseract, or of the simplex, as 4-vector pairs."""
    V = shape_vertices(n, simplex, regular)
    if simplex:
        return [(V[i], V[j]) for i in range(len(V)) for j in range(i + 1, len(V))]
    return [(V[i], V[i | 1 << k]) for i in range(len(V)) for k in range(n) if not (i >> k) & 1]


def slice_segments(ana, h: float, n: int = 4, simplex: bool = False, regular: bool = False) -> list:
    """Line segments where the hyperplane (p - c) . ana = h cuts the square faces of the unit
    n-cube (n = 4: 24 faces), or the triangles of the simplex (n = 4: 10), with c the shape's
    centre.  Together they are the edges of the cross-section polyhedron."""
    a = np.asarray(ana, float)
    c = shape_centre(n, simplex, regular)
    if simplex:
        V = shape_vertices(n, simplex, regular)
        return [seg for tri in itertools.combinations(range(n + 1), 3)
                for seg in _cut_polygon([V[i] for i in tri], a, c, h)]
    segs = []
    for i in range(n):
        for j in range(i + 1, n):
            others = [k for k in range(n) if k not in (i, j)]
            for bits in range(1 << len(others)):
                base = np.zeros(4)
                for b, k in enumerate(others):
                    base[k] = (bits >> b) & 1
                corners = []
                for (ui, uj) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = base.copy()
                    p[i] = ui
                    p[j] = uj
                    corners.append(p)
                segs += _cut_polygon(corners, a, c, h)
    return segs
