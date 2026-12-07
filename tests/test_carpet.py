"""The 2D shader against numpy and exact membership (design 14.4, 17.3), from the carpet half of
prototype/check_shaders.py.  Needs an OpenGL 3.3 context."""
from fractions import Fraction as F

import numpy as np
import pytest

from hypersponge.core import mask as masks
from hypersponge.core.camera import Camera2D
from hypersponge.core.position import Pos
from hypersponge.core.rule import Rule
from hypersponge.core.sdf import removal_level, removal_row

pytestmark = pytest.mark.gpu
W, H = 320, 240


def place(xy, E=0, move=None, b=3):
    p = Pos.from_floats([xy[0], xy[1], 0, 0], 0, b)
    if E:
        p.rescale(E)
    if move:
        p.move([move[0], move[1], 0, 0])
    return p


CASES = [
    ("carpet, whole square", place((0.5, 0.5)), 1.3, 2, None),
    ("carpet, corner outside view", place((0.02, 0.97)), 0.4, 2, None),
    ("carpet, level cap 3", place((0.5, 0.5)), 1.1, 2, 3),
    ("Cantor dust (m=1)", place((0.25, 0.25)), 0.6, 1, None),
    ("carpet at (1/4,1/4), depth 3^-40", place((0.25, 0.25), 40), 2.2, 2, None),
    ("carpet at (1/4,3/4), depth 3^-150", place((0.25, 0.75), 150), 1.4, 2, None),
    ("carpet, depth 3^-300, off centre", place((0.25, 0.25), 300, (0.37, -0.21)), 2.9, 2, None),
    ("carpet, on the edge of a big hole", place((1 / 3, 0.25), 80, (0.2, 0.1)), 1.2, 2, None),
    ("Vicsek cross, whole square", place((0.5, 0.5)), 1.3, masks.preset("Vicsek cross", 2), None),
    ("Vicsek saltire, depth 3^-60", place((0.5, 0.5), 60, (0.31, -0.17)), 1.7,
     masks.preset("Vicsek saltire", 2), None),
    ("snowflake, level cap 4", place((0.4, 0.6)), 0.8, masks.preset("Mosely snowflake", 2), 4),
    # the simplex family, base 2 (design 27): m = 2 is the corner Sierpinski triangle
    ("triangle, whole square", place((0.5, 0.5), b=2), 1.3, "b2", None),
    ("triangle, level cap 3", place((0.3, 0.3), b=2), 0.9, "b2", 3),
    ("triangle at (1/3,1/3), depth 2^-60", place((1 / 3, 1 / 3), 60, (0.21, -0.13), b=2), 1.6, "b2", None),
    ("triangle, depth 2^-400, off centre", place((0.2, 0.4), 400, (0.37, -0.21), b=2), 2.9, "b2", None),
    ("triangle on the edge of the big hole", place((0.5, 0.75), 70, (0.1, 0.2), b=2), 1.2, "b2", None),
    # the regular form (design 28): screen offsets go through M^-1 to the corner coordinates
    ("regular triangle, whole", place((0.25, 0.5), b=2), 1.6, "b2r", None),
    ("regular triangle, depth 2^-90, off centre", place((0.3, 0.2), 90, (0.27, -0.11), b=2), 1.5, "b2r", None),
    ("regular triangle, level cap 4", place((0.2, 0.3), b=2), 0.7, "b2r", 4),
]


@pytest.mark.parametrize("name,pos,height,m,max_level", CASES, ids=[c[0] for c in CASES])
def test_carpet_shader(renderer, name, pos, height, m, max_level):
    if m in ("b2", "b2r"):
        rule = Rule(2, 2, max_level, base=2, regular=m == "b2r")
    else:
        rule = Rule(2, m, max_level) if isinstance(m, int) else Rule(2, 2, max_level, mask=m)
    m = rule.cut
    cam = Camera2D(rule, W, H)
    cam.pos = pos.copy()
    cam.height = height
    cam.refresh()
    g = renderer.data_2d(cam).reshape(-1)
    pixel = cam.pixel
    ys, xs = np.mgrid[0:H, 0:W]
    q = np.zeros((H * W, 4), np.float32)
    q[:, 0] = ((xs + 0.5 - W / 2).astype(np.float32) * np.float32(pixel)).reshape(-1)
    q[:, 1] = ((ys + 0.5 - H / 2).astype(np.float32) * np.float32(pixel)).reshape(-1)
    if rule.regular:
        q[:, :2] = q[:, :2] @ cam.Mi[:2, :2].T.astype(np.float32)
    tb = cam.table
    r = removal_row(q, tb, np.float32(pixel / 3))
    assert (g == r).mean() > 0.999, (g == r).mean()
    # exact membership on every 7th pixel, up to the finest row the shader may use
    used = [int(k) for k, w in zip(tb.level, tb.arrays(np.float32)[2]) if w >= np.float32(pixel / 3)]
    X = cam.pos.exact()
    s = F(rule.base) ** cam.pos.E
    bad = tot = 0
    for j in range(0, H * W, 7):
        x = [X[i] + F(float(q[j, i])) / s for i in range(2)]
        if any(v < 0 or v > 1 for v in x):
            want = -2
        else:
            k = removal_level([min(v, F(1) - F(1, 10 ** 400)) for v in x], m, max(used) if used else 0,
                              b=rule.base)
            want = -1 if k == 0 else k
        got = g[j] if g[j] < 0 else int(tb.level[g[j]])
        tot += 1
        bad += want != got
    assert bad / tot < 0.005, (bad, tot)


def test_info_shader_check(ctx):
    from hypersponge.cli import shader_check
    for name, ok, detail in shader_check(ctx):
        assert ok, (name, detail)


def test_triangle_colours_holes_by_their_triangle_and_hides_the_outside(renderer):
    """design 28.6: outside the big triangle is background, and a middle triangle is one colour"""
    from hypersponge.render.renderer import render_still
    from hypersponge.render.styles import StyleSettings
    for regular in (True, False):
        cam = Camera2D(Rule(2, 2, base=2, regular=regular), W, H)
        img = render_still(cam, StyleSettings(), samples=1, renderer=renderer).astype(float)
        c = cam.center_world()
        r3 = np.sqrt(3.0)

        def at(x, y):                                            # corner coordinates -> pixel colour
            wx, wy = (cam.M[:2, :2] @ np.array([x, y]) + cam.T[:2] - c) / (cam.world_height() / H)
            return img[int(H / 2 - wy), int(W / 2 + wx)]
        bg = img[1, 1]
        assert np.abs(at(0.6, 0.6) - bg).max() <= 2                  # outside the big triangle
        mid = at(0.3, 0.3)                                            # the big middle triangle ...
        assert np.abs(mid - bg).max() > 20
        for p in ((0.45, 0.1), (0.1, 0.45), (0.26, 0.26), (0.3, 0.45)):  # ... is one colour
            assert np.abs(at(*p) - mid).max() <= 3, (regular, p, at(*p), mid)
        assert r3 > 1
