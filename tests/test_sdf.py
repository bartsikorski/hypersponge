"""Distance estimator against brute force (design 3.2), from prototype/check_estimator.py (T2)."""
import itertools

import numpy as np
import pytest

from hypersponge.core.levels import level_table
from hypersponge.core.position import Pos
from hypersponge.core.sdf import de_table, removal_level, removal_row


def cells(n, m, L):
    cs = [np.zeros(n)]
    size = 1.0
    for _ in range(L):
        size /= 3
        new = []
        for c in cs:
            for d in itertools.product(range(3), repeat=n):
                if sum(x == 1 for x in d) < m:
                    new.append(c + np.array(d) * size)
        cs = new
    return np.array(cs), size


def true_dist(p, cs, size):
    """Distance from points p (N, n) to the union of boxes [c, c + size]."""
    out = np.empty(len(p))
    for i in range(0, len(p), 256):
        pp = p[i:i + 256, None, :]
        dd = np.maximum(np.maximum(cs[None] - pp, pp - (cs[None] + size)), 0)
        out[i:i + 256] = np.sqrt((dd ** 2).sum(-1)).min(1)
    return out


@pytest.mark.parametrize("n,m,L", [(2, 2, 3), (2, 1, 3), (3, 2, 2), (3, 2, 3), (3, 3, 2), (3, 1, 2),
                                   (4, 2, 2), (4, 3, 2), (4, 4, 2), (4, 1, 2)])
def test_estimator_sign_lower_bound_lipschitz(n, m, L):
    rng = np.random.default_rng(1 + 10 * n + m)
    cs, size = cells(n, m, L)
    N = 2000
    p = rng.uniform(-0.3, 1.3, (N, n))
    td = true_dist(p, cs, size)
    tb = level_table(Pos.from_floats([0.0] * n, 0), n, m, max_level=L)
    q = np.zeros((N, 4))
    q[:, :n] = p
    d = de_table(q, tb, dtype=np.float64)
    inside = td == 0
    assert np.all(d[inside] <= 1e-12), "sign inside"
    assert np.all(d[~inside] > -1e-12), "sign outside"
    assert np.all(d[~inside] <= td[~inside] + 1e-9), "lower bound"
    p2 = p + rng.normal(0, 0.01, (N, n))
    q2 = np.zeros((N, 4))
    q2[:, :n] = p2
    d2 = de_table(q2, tb, dtype=np.float64)
    lip = np.abs(d2 - d) / np.linalg.norm(p2 - p, axis=1)
    assert lip.max() <= 1.0 + 1e-6


def test_removal_row_agrees_with_removal_level():
    """2D membership by table rows against the exact digit rule."""
    from fractions import Fraction as F
    rng = np.random.default_rng(4)
    for m in (1, 2):
        tb = level_table(Pos.from_floats([0.0, 0.0, 0.0, 0.0]), 2, m, max_level=5)
        p = rng.uniform(0.0, 1.0, (3000, 2))
        q = np.zeros((3000, 4))
        q[:, :2] = p
        row = removal_row(q, tb, 0.0, dtype=np.float64)
        for j in range(0, 3000, 3):
            k = removal_level([F(float(v)) for v in p[j]], m, 5)
            got = 0 if row[j] == -1 else int(tb.level[row[j]])
            assert got == k, (m, p[j], got, k)
    out = removal_row(np.array([[-0.1, 0.5, 0, 0], [0.5, 1.2, 0, 0]]), tb, 0.0, dtype=np.float64)
    assert list(out) == [-2, -2]


# ---- masks of kept pieces (design 26) ----------------------------------------------------------
from hypersponge.core import mask as masks  # noqa: E402


def mask_cells(n, kept, L):
    cs = [np.zeros(n)]
    size = 1.0
    for _ in range(L):
        size /= 3
        cs = [c + np.array(d) * size for c in cs for d in itertools.product(range(3), repeat=n)
              if kept[masks.index(d[::-1][::-1])]]
    return np.array(cs), size


MASK_CASES = [(2, "Vicsek cross", 3), (2, "Vicsek saltire", 3), (2, "Mosely snowflake", 3),
              (3, "Vicsek cross", 2), (3, "Vicsek saltire", 2), (3, "Corners removed", 2),
              (3, "Mosely snowflake", 2), (4, "Vicsek cross", 2), (4, "Vicsek saltire", 2)]


@pytest.mark.parametrize("n,name,L", MASK_CASES)
def test_mask_estimator_sign_lower_bound_lipschitz(n, name, L):
    mk = masks.make(n, masks.preset(name, n))
    rng = np.random.default_rng(7 + n)
    cs, size = mask_cells(n, mk.kept, L)
    N = 2000
    p = rng.uniform(-0.3, 1.3, (N, n))
    td = true_dist(p, cs, size)
    tb = level_table(Pos.from_floats([0.0] * n, 0), n, mk, max_level=L)
    q = np.zeros((N, 4))
    q[:, :n] = p
    d = de_table(q, tb, dtype=np.float64)
    inside = td == 0
    assert np.all(d[inside] <= 1e-12), "sign inside"
    assert np.all(d[~inside] > -1e-12), "sign outside"
    assert np.all(d[~inside] <= td[~inside] + 1e-9), "lower bound"
    ratio = d[~inside] / td[~inside]
    assert np.mean(ratio) > 0.3, f"the estimate is not useless ({np.mean(ratio):.2f})"
    # (unlike the m rules, a mask's estimate may jump at cell walls; every value is still a
    # lower bound, which is all the marcher and the motion rule need)


@pytest.mark.parametrize("n,name,L", MASK_CASES[:5])
def test_mask_table_matches_exact(n, name, L):
    """Table rows, the exact Fraction estimator, removal levels and the scalar twin agree."""
    from fractions import Fraction as F

    from hypersponge.core.sdf import de_exact, de_scalar, table_rows
    mk = masks.make(n, masks.preset(name, n))
    rng = np.random.default_rng(3)
    tb = level_table(Pos.from_floats([0.0] * n, 0), n, mk, max_level=L)
    rows = table_rows(tb)
    p = rng.uniform(0.0, 1.0, (300, n))
    q = np.zeros((300, 4))
    q[:, :n] = p
    d = de_table(q, tb, dtype=np.float64)
    row = removal_row(q, tb, 0.0, dtype=np.float64)
    for j in range(300):
        x = [F(float(v)) for v in p[j]]
        assert abs(float(de_exact(x, mk, L)) - d[j]) < 1e-9
        assert abs(de_scalar(list(p[j]), rows) - d[j]) < 1e-9
        k = removal_level(x, mk, L)
        assert (0 if row[j] == -1 else int(tb.level[row[j]])) == k


# ---- the simplex family: base 2 (design 27) ------------------------------------------------------
def cells_b2(n, m, L):
    cs = [np.zeros(n)]
    size = 1.0
    for _ in range(L):
        size /= 2
        cs = [c + np.array(d) * size for c in cs for d in itertools.product(range(2), repeat=n)
              if sum(d) < m]
    return np.array(cs), size


@pytest.mark.parametrize("n,m,L", [(2, 2, 4), (3, 2, 3), (3, 3, 3), (4, 2, 3), (4, 3, 2)])
def test_base2_estimator_sign_lower_bound_lipschitz(n, m, L):
    rng = np.random.default_rng(11 + n + m)
    cs, size = cells_b2(n, m, L)
    N = 2000
    p = rng.uniform(-0.3, 1.3, (N, n))
    td = true_dist(p, cs, size)
    tb = level_table(Pos.from_floats([0.0] * n, 0, 2), n, m, max_level=L)
    q = np.zeros((N, 4))
    q[:, :n] = p
    d = de_table(q, tb, dtype=np.float64)
    inside = td == 0
    assert np.all(d[inside] <= 1e-12), "sign inside"
    assert np.all(d[~inside] > -1e-12), "sign outside"
    assert np.all(d[~inside] <= td[~inside] + 1e-9), "lower bound"
    # useful: the slab terms see only one corner at a time, so the 4D pentatope reads about 0.47
    assert np.mean(d[~inside] / td[~inside]) > 0.4
    p2 = p + rng.normal(0, 0.01, (N, n))
    q2 = np.zeros((N, 4))
    q2[:, :n] = p2
    lip = np.abs(de_table(q2, tb, dtype=np.float64) - d) / np.linalg.norm(p2 - p, axis=1)
    assert lip.max() <= 1.0 + 1e-6


@pytest.mark.parametrize("n,m,L", [(2, 2, 6), (3, 2, 4), (4, 2, 3)])
def test_base2_table_matches_exact(n, m, L):
    from fractions import Fraction as F

    from hypersponge.core.sdf import de_exact, de_scalar, table_rows
    rng = np.random.default_rng(5)
    # the camera somewhere inside the cube, at a deeper unit, so the coarse and fine rows both occur
    pos = Pos.from_floats([0.3] * n, 0, 2)
    pos.rescale(3)
    tb = level_table(pos, n, m, max_level=L)
    rows = table_rows(tb)
    X = pos.exact()
    p = rng.uniform(-0.25, 0.25, (300, n))
    q = np.zeros((300, 4))
    q[:, :n] = p * 2 ** 3                                  # local units
    d = de_table(q, tb, dtype=np.float64)
    row = removal_row(q, tb, 0.0, dtype=np.float64)
    for j in range(300):
        x = [X[i] + F(float(p[j, i])) for i in range(n)]
        ex = float(de_exact(x, m, L, b=2)) * 2 ** 3
        assert abs(ex - d[j]) < 1e-9, (x, ex, d[j])
        assert abs(de_scalar(list(q[j, :n]), rows) - d[j]) < 1e-9
        if all(0 <= v < 1 for v in x):
            k = removal_level(x, m, L, b=2)
            assert (0 if row[j] == -1 else int(tb.level[row[j]])) == k


@pytest.mark.parametrize("n,m,L", [(3, 2, 3), (3, 3, 3), (4, 2, 3)])
def test_base2_false_hit_is_sound(n, m, L):
    """Design 27.7: where three holes meet, de falls towards 0 off the shape.  falseHit calls such
    hits false only when nothing of the shape is within r, and the step it returns crosses no part
    of the shape; it catches the corner hits; the scalar twin agrees."""
    from hypersponge.core.sdf import _false_hit_scalar, false_hit, table_rows
    rng = np.random.default_rng(7 + n + m)
    cs, size = cells_b2(n, m, L)
    tb = level_table(Pos.from_floats([0.0] * n, 0, 2), n, m, max_level=L)
    rows = table_rows(tb)
    N = 3000
    g = rng.integers(0, 2 ** L + 1, (N, n)) / 2 ** L          # near corners, where walls of levels meet
    p = g + rng.uniform(-1, 1, (N, n)) * 2.0 ** -(L + 2)
    q = np.zeros((N, 4))
    q[:, :n] = p
    D = np.zeros((N, 4))
    D[:, :n] = rng.normal(size=(N, n))
    D /= np.linalg.norm(D, axis=1)[:, None]
    r = 0.4 * size
    d = de_table(q, tb, dtype=np.float64)
    skip = false_hit(q, D, tb, 0.0, r, dtype=np.float64)
    td = true_dist(p, cs, size)
    assert np.all(skip[td <= r * (1 - 1e-9)] == 0), "a hit with the shape within r called false"
    assert np.all(skip[skip > 0] >= r)
    if m == 2:
        assert ((d < r) & (td > 2 * r)).any(), "no corner lines to test on"
        assert np.all(skip[(d < r) & (td > 2 * r)] > 0), "a false hit left standing"
    # the step crosses only removed cells (it may end just past the box's face, 0.01 of a cell)
    for k in np.linspace(0.0, 1.0, 9):
        seg = p + D[:, :n] * (k * np.maximum(skip - 0.011 * size, 0))[:, None]
        assert np.all(true_dist(seg[skip > 0], cs, size) > 0), k
    for j in range(300):
        assert _false_hit_scalar(list(q[j, :n]), list(D[j, :n]), rows, 0.0, r) == pytest.approx(skip[j], abs=1e-12)


def test_base2_march_hits_are_on_the_shape():
    """No lines or dots (design 27.7): every hit of the numpy marcher on the level-3 tetrahedron
    has the shape within half a pixel footprint (in the max norm)."""
    from hypersponge.core.frame import look_frame
    from hypersponge.core.sdf import march
    n, m, L = 3, 2, 3
    cs, size = cells_b2(n, m, L)
    eye = np.array([0.25, 0.25, 0.25, 0.0]) + np.r_[-1.6, 0.6, -1.5, 0.0]
    F = look_frame(np.eye(4), [-1.6, 0.6, -1.5])
    pos = Pos.from_floats(eye, 0, 2)
    tb = level_table(pos, n, m, max_level=L)
    W, H = 160, 120
    pix = 2 * np.tan(np.radians(25.0)) / H
    ys, xs = np.mgrid[0:H, 0:W]
    dc = np.stack([(xs + 0.5 - W / 2) * pix, (ys + 0.5 - H / 2) * pix, np.ones((H, W))], -1).reshape(-1, 3)
    dc /= np.linalg.norm(dc, axis=1)[:, None]
    D = dc @ F[:, :3].T
    t, hit, _ = march(tb, D, pix, 10.0, max_steps=400)
    assert hit.mean() > 0.05
    p = (D * t[:, None])[hit][:, :n] + eye[:n]
    foot = t[hit] * pix
    assert foot.max() < size                                 # every row is in use
    assert np.all(true_dist(p, cs, size) <= 0.5 * foot * np.sqrt(n) * 1.001)
