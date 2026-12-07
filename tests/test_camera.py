"""The 3D camera (design 15.2, 15.3), from the 3D parts of prototype/check_camera_rules.py and
prototype/check_camera.py.  Every rule keeps the eye in empty space."""
import math
import random

import numpy as np
import pytest

from hypersponge.core.camera import CameraND
from hypersponge.core.frame import LEASH, START
from hypersponge.core.levels import level_table, normalize
from hypersponge.core.rule import Rule
from hypersponge.core.sdf import de_scalar, de_table, free_distance, table_rows


def cam3(m=2, max_level=None, H=720):
    return CameraND(Rule(3, m, max_level), H * 16 // 9, H)


def screen_xy(cam, P):
    v = cam.F[:, :3].T @ (P - cam.eye_world())
    return v[0] / v[2], v[1] / v[2]


def test_start_and_reset():
    cam = cam3()
    assert cam.overview() and cam.depth == 0 and abs(cam.rho() - np.linalg.norm(START)) < 1e-12
    assert np.allclose(cam.eye_world()[:3], 0.5 + START) and cam.eye_world()[3] == 0.0
    to_c = cam.c - cam.eye_world()
    assert np.allclose(cam.F[:, 2], to_c / np.linalg.norm(to_c), atol=1e-12)
    k = cam.key()
    for _ in range(20):
        cam.wheel(1)
    cam.drag_rotate(30, -10)
    assert cam.key() != k
    cam.reset()
    assert cam.key() == k


def test_overview_rotations_keep_rho_and_the_frame():
    rnd = random.Random(11)
    cam = cam3()
    rho0 = cam.rho()
    for _ in range(3000):
        i, j = rnd.sample(range(3), 2)
        cam.rotate(i, j, rnd.uniform(-0.2, 0.2))
    assert abs(cam.rho() - rho0) < 1e-9 and cam.overview()
    assert np.allclose(cam.F.T @ cam.F, np.eye(4), atol=1e-12)
    assert np.allclose(cam.F[:, 3], [0, 0, 0, 1])                       # 3D: ana stays w


def test_drag_follows_the_mouse_in_both_regimes():
    cam = cam3()
    near = cam.eye_world() + cam.F[:, 2] * (cam.rho() - 0.6)           # on the near side of the cube
    x0, y0 = screen_xy(cam, near)
    cam.drag_rotate(40, 0)
    x1, _ = screen_xy(cam, near)
    cam.drag_rotate(0, 40)
    _, y1 = screen_xy(cam, near)
    assert x1 > x0 + 0.01 and y1 > y0 + 0.01 and cam.overview()
    for _ in range(14):
        cam.wheel(1)
    assert not cam.overview()
    ahead = cam.eye_world() + cam.F[:, 2] * 0.01
    x0, y0 = screen_xy(cam, ahead)
    e0 = cam.eye_world().copy()
    cam.drag_rotate(40, 0)
    x1, _ = screen_xy(cam, ahead)
    cam.drag_rotate(0, 40)
    _, y1 = screen_xy(cam, ahead)
    assert x1 > x0 + 0.01 and y1 > y0 + 0.01 and np.allclose(cam.eye_world(), e0)


def test_wheel_in_and_out_returns():
    cam = cam3()
    e0 = cam.eye_world().copy()
    cam.wheel(1)
    cam.wheel(-1)
    assert np.linalg.norm(cam.eye_world() - e0) < 0.01 * np.linalg.norm(e0 - cam.c)


def test_the_wheel_alone_reaches_depth_100_without_entering_solid():
    cam = cam3(H=1080)
    notches = 0
    while cam.depth < 100:
        cam.wheel(1, cam.cursor_dir((0.0, 0.0)))
        notches += 1
        assert cam.de > 0 and notches < 800
    assert not cam.overview()
    # the eye is in empty space: the exact distance estimate at the eye is positive
    tb = level_table(cam.pos, 3, 2, far=0.0)
    assert tb.de_cam > 0


def test_wheel_on_a_miss_stops_beside_the_object_and_the_leash_holds():
    cam = cam3()
    d_cam = np.array([0.45, 0.30, 1.0])
    for _ in range(200):
        cam.wheel(1, d_cam)                                            # a corner of the picture: a miss
    d = cam.eye_world() - cam.c
    D = cam.F[:, :3] @ (d_cam / np.linalg.norm(d_cam))
    assert abs(d @ D) < 0.2 and np.linalg.norm(d) < 3.0
    for _ in range(400):
        cam.wheel(-3)
    assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH
    for _ in range(400):
        cam.fly((0.0, 0.0, -1.0), 0.1, True)
    assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH


@pytest.mark.parametrize("dive", [0, 30, 150])
def test_fuzz_every_control_never_enters_solid(dive):
    rnd = random.Random(dive + 1)
    rng = np.random.default_rng(dive + 2)
    cam = cam3()
    for _ in range(dive):
        cam.wheel(1, (rnd.uniform(-0.3, 0.3), rnd.uniform(-0.2, 0.2), 1.0))
    for _ in range(1200):
        r = rnd.random()
        d = (rnd.uniform(-0.45, 0.45), rnd.uniform(-0.3, 0.3), 1.0)
        if r < 0.30:
            cam.wheel(rnd.choice((1, 1, 2, -1) if dive else (1, -1)), d)
        elif r < 0.50:
            cam.drag_rotate(rnd.uniform(-60, 60), rnd.uniform(-60, 60))
        elif r < 0.70:
            cam.fly(rng.normal(0, 1, 3), rnd.uniform(0.005, 0.05), rnd.random() < 0.3)
        elif r < 0.82:
            cam.pan(rnd.uniform(-80, 80), rnd.uniform(-80, 80), cam.grab(d[:2]))
        elif r < 0.90:
            cam.roll(rnd.uniform(-0.5, 0.5))
        else:
            cam.update_sigma(0.05)
        assert cam.de > 0 and np.allclose(cam.F.T @ cam.F, np.eye(4), atol=1e-9)
        assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH + 1e-9
        assert cam.table.dropped == 0


def test_drunk_fly_in_any_direction_never_ends_in_solid():
    """Raw rule of the core: random moves of at most half the free distance."""
    rnd = random.Random(3)
    rng = np.random.default_rng(5)
    cam = cam3(H=1080)
    for _ in range(60):
        cam.wheel(1)
    p = cam.pos.copy()
    pix = cam.pix
    for _ in range(800):
        de = normalize(p, 3, 2)
        assert de > 0
        tb = level_table(p, 3, 2, far=1000.0, fine_min=0.3 * de * pix)
        rows = table_rows(tb)
        u = np.zeros(4)
        u[:3] = rng.normal(0, 1, 3)
        u /= np.linalg.norm(u)
        fd, _ = free_distance(rows, list(u), pix, 1000.0)
        p.move(u * min(rnd.choice((0.3, 1.0, 3.0, 30.0)) * de, 0.5 * fd))


def test_scalar_estimate_equals_vector_estimate():
    cam = cam3()
    for _ in range(60):
        cam.wheel(1)
    rng = np.random.default_rng(7)
    q = np.zeros((500, 4))
    q[:, :3] = rng.normal(0, 1, (500, 3)) * (10.0 ** rng.uniform(-3, 2.5, 500))[:, None]
    dv = de_table(q, cam.table, dtype=np.float64)
    ds = np.array([de_scalar(list(r), cam.rows) for r in q])
    assert np.abs(dv - ds).max() < 1e-9 * np.abs(dv).max()


def test_rule_change_inside_solid_resets():
    cam = cam3()
    for _ in range(40):
        cam.wheel(1, (0.1, 0.05, 1.0))
    assert not cam.overview()
    cam.set_rule(Rule(3, 3))              # fewer holes: the eye may now be inside solid
    assert cam.de > 0
    cam.set_rule(Rule(3, 2, 1))           # level 1 only: deep inside, the eye is in solid
    assert cam.de > 0 and cam.rule == Rule(3, 2, 1)
    with pytest.raises(ValueError):
        cam.set_rule(Rule(2, 2))


def test_fov_and_view_distance():
    cam = cam3()
    pix0, far0 = cam.pix, cam.far
    cam.set_fov(70.0)
    assert cam.pix == pytest.approx(2 * math.tan(math.radians(35.0)) / cam.H) and cam.pix > pix0
    cam.set_view_range(80.0)
    assert cam.far == pytest.approx(2 * far0)
    cam.resize(640, 360)
    assert cam.pix == pytest.approx(2 * math.tan(math.radians(35.0)) / 360)


def test_update_sigma_settles():
    cam = cam3()
    for _ in range(30):
        cam.wheel(1)
    moving = [cam.update_sigma(1 / 60) for _ in range(600)]
    assert not moving[-1]


# ---- orbit about the point under the cursor (design 25.1) ------------------------------------------
def _immersed(n=3, notches=12, cursor=(40.0, 25.0)):
    rule = Rule(n, 2, max_level=None) if n == 3 else Rule(4, 2)
    cam = CameraND(rule, 640, 400)
    for _ in range(notches):
        cam.wheel(1, cam.cursor_dir(cursor))
        cam.update_sigma()
    assert not cam.overview()
    return cam


def _pivot_world(cam, pivot):
    v, E0 = pivot
    return cam.eye_world() + cam.F @ v * 3.0 ** -E0


def test_orbit_pivot_none_in_overview():
    cam = CameraND(Rule(3, 2), 640, 400)
    assert cam.orbit_pivot((0.0, 0.0)) is None


@pytest.mark.parametrize("n", [3, 4])
def test_orbit_keeps_the_pivot_in_place(n):
    cam = _immersed(n)
    pivot = cam.orbit_pivot((0.0, 0.0))
    assert pivot is not None
    p0 = _pivot_world(cam, pivot)
    eye0, ana0 = cam.eye_world(), cam.ana()
    done = cam.orbit(3.0, 2.0, pivot)
    assert done > 0.0
    assert np.linalg.norm(cam.eye_world() - eye0) > 0.0
    scale = np.linalg.norm(pivot[0]) * 3.0 ** -pivot[1]
    assert np.linalg.norm(_pivot_world(cam, pivot) - p0) < 1e-9 * scale
    assert np.allclose(cam.F.T @ cam.F, np.eye(4), atol=1e-12)
    if n == 4:
        assert np.allclose(cam.ana(), ana0, atol=1e-12)        # orbits stay inside the slice


def test_orbit_without_pivot_is_look_around():
    a, b = _immersed(), _immersed()
    a.orbit(5.0, -3.0, None)
    b.drag_rotate(5.0, -3.0)
    assert np.allclose(a.F, b.F) and np.allclose(a.eye_world(), b.eye_world())


def test_orbit_fuzz_never_enters_solid():
    rnd = random.Random(7)
    for trial in range(6):
        cam = _immersed(notches=8 + 4 * trial, cursor=(rnd.uniform(-60, 60), rnd.uniform(-40, 40)))
        for _ in range(25):
            pivot = cam.orbit_pivot((rnd.uniform(-200, 200), rnd.uniform(-150, 150)))
            for _ in range(4):
                cam.orbit(rnd.uniform(-80, 80), rnd.uniform(-80, 80), pivot)
                assert cam.de > 0.0
                assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH + 1e-9
            cam.update_sigma()


# ---- shapes from a grid of kept pieces (design 26) ----------------------------------------------
@pytest.mark.parametrize("n,name,dive", [(3, "Vicsek cross", 40), (3, "Mosely snowflake", 60),
                                         (3, "Vicsek saltire", 20), (4, "Corners removed", 40),
                                         (4, "Vicsek cross", 10)])
def test_mask_fuzz_never_enters_solid(n, name, dive):
    """Every control on mask shapes; the eye is checked against the exact digit rule."""
    from fractions import Fraction

    from hypersponge.core import mask as masks
    from hypersponge.core.sdf import removal_level
    rule = Rule(n, 2, mask=masks.preset(name, n))
    mk = rule.cut
    rnd = random.Random(n * 100 + dive)
    rng = np.random.default_rng(dive)
    cam = CameraND(rule, 640, 400)
    for _ in range(dive):
        cam.wheel(1, (rnd.uniform(-0.3, 0.3), rnd.uniform(-0.2, 0.2), 1.0))
    for step in range(500):
        r = rnd.random()
        d = (rnd.uniform(-0.45, 0.45), rnd.uniform(-0.3, 0.3), 1.0)
        if r < 0.30:
            cam.wheel(rnd.choice((1, 1, 2, -1)), d)
        elif r < 0.45:
            cam.drag_rotate(rnd.uniform(-60, 60), rnd.uniform(-60, 60))
        elif r < 0.65:
            cam.fly(rng.normal(0, 1, 3), rnd.uniform(0.005, 0.05), rnd.random() < 0.3)
        elif r < 0.75:
            cam.pan(rnd.uniform(-80, 80), rnd.uniform(-80, 80), cam.grab(d[:2]))
        elif r < 0.85:
            cam.orbit(rnd.uniform(-60, 60), rnd.uniform(-60, 60), cam.orbit_pivot((d[0] * 300, d[1] * 300)))
        elif r < 0.92 and n == 4:
            cam.slide(rnd.choice((-2, -1, 1, 2)))
        else:
            cam.update_sigma(0.05)
        assert cam.de > 0
        assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH + 1e-9
        if step % 25 == 0:
            x = cam.pos.exact()[:n]
            if all(0 <= v < 1 for v in x):
                assert removal_level(x, mk, cam.depth + 30) > 0, "eye inside the solid"
            assert all(isinstance(v, Fraction) for v in x)


# ---- the simplex family, base 2 (design 27) ---------------------------------------------------------
@pytest.mark.parametrize("n,m,dive,regular", [(3, 2, 60, False), (3, 3, 40, False), (4, 2, 40, False),
                                               (4, 3, 30, False), (3, 2, 60, True), (4, 2, 40, True)])
def test_base2_fuzz_never_enters_solid(n, m, dive, regular):
    """Every control on the tetrahedron, the pentatope and the halving rules, in corner and in
    regular form (design 28); the eye is checked against the exact digit rule in base 2."""
    from fractions import Fraction

    from hypersponge.core.sdf import removal_level
    rule = Rule(n, m, base=2, regular=regular)
    rnd = random.Random(n * 100 + m + dive + regular)
    rng = np.random.default_rng(dive + m)
    cam = CameraND(rule, 640, 400)
    for _ in range(dive):
        cam.wheel(1, (rnd.uniform(-0.3, 0.3), rnd.uniform(-0.2, 0.2), 1.0))
    deepest = 0
    for step in range(500):
        r = rnd.random()
        d = (rnd.uniform(-0.45, 0.45), rnd.uniform(-0.3, 0.3), 1.0)
        if r < 0.30:
            cam.wheel(rnd.choice((1, 1, 2, -1)), d)
        elif r < 0.45:
            cam.drag_rotate(rnd.uniform(-60, 60), rnd.uniform(-60, 60))
        elif r < 0.65:
            cam.fly(rng.normal(0, 1, 3), rnd.uniform(0.005, 0.05), rnd.random() < 0.3)
        elif r < 0.75:
            cam.pan(rnd.uniform(-80, 80), rnd.uniform(-80, 80), cam.grab(d[:2]))
        elif r < 0.85:
            cam.orbit(rnd.uniform(-60, 60), rnd.uniform(-60, 60), cam.orbit_pivot((d[0] * 300, d[1] * 300)))
        elif r < 0.92 and n == 4:
            cam.slide(rnd.choice((-2, -1, 1, 2)))
        else:
            cam.update_sigma(0.05)
        assert cam.de > 0
        assert cam.table.dropped == 0
        assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH + 1e-9
        deepest = max(deepest, cam.depth)
        if step % 25 == 0:
            x = cam.pos.exact()[:n]
            if all(0 <= v < 1 for v in x):
                assert removal_level(x, m, cam.depth + 30, b=2) > 0, "eye inside the solid"
            assert all(isinstance(v, Fraction) for v in x)
    assert deepest >= 5                       # thin shapes: most random rays miss


def test_base2_wheel_reaches_depth_without_entering_solid():
    """The wheel alone, aimed at a corner of a small copy, dives into the tetrahedron."""
    from fractions import Fraction
    cam = CameraND(Rule(3, 2, base=2), 640, 400)
    target = [Fraction(1, 8), Fraction(1, 4), Fraction(1, 2)]
    for _ in range(300):
        X = cam.pos.exact()
        v = np.array([float((target[i] - X[i]) * 2 ** cam.depth) for i in range(3)] + [0.0])
        c = cam.F[:, :3].T @ v
        cam.wheel(1, (c[0] / c[2], c[1] / c[2], 1.0))
        assert cam.de > 0
    assert cam.depth > 40 and cam.pos.b == 2


def test_base_change_resets_the_view():
    cam = cam3()
    for _ in range(40):
        cam.wheel(1, (0.0, 0.0, 1.0))
    assert cam.depth > 0
    cam.set_rule(Rule(3, 2, base=2))
    assert cam.depth == 0 and cam.pos.b == 2 and cam.de > 0
    cam.set_rule(Rule(3, 3, base=2))                     # same base: the view stays
    cam.set_rule(Rule(3, 2))
    assert cam.pos.b == 3 and cam.depth == 0


# ---- the regular form of the simplices (design 28) ------------------------------------------------
def test_regular_form_moves_in_the_world_and_keeps_positions_in_corner_coordinates():
    from hypersponge.core.frame import shape_map
    from hypersponge.core.sdf import removal_row
    cam = CameraND(Rule(3, 2, base=2, regular=True), 640, 400)
    M, T = shape_map(3, True)
    assert np.allclose(cam.M, M) and np.allclose(cam.eye_world(), M @ cam.pos.to_floats() + T)
    to_c = cam.c - cam.eye_world()                                     # Reset looks at the centroid
    assert np.allclose(cam.F[:, 2], to_c / np.linalg.norm(to_c)) and cam.overview()
    assert np.allclose(cam.Fx, np.linalg.inv(M) @ cam.F)
    e0 = cam.eye_world()
    u = np.array([0.6, -0.48, 0.64, 0.0])
    step = cam.translate(u, 0.05)
    assert step == pytest.approx(0.05) and np.allclose(cam.eye_world() - e0, u * 0.05, atol=1e-12)
    # the free distance is a world distance: no kept point on the ray before it
    rng = np.random.default_rng(4)
    hits = 0
    for _ in range(40):
        d = cam.F[:, :3] @ cam.cursor_dir(rng.uniform(-90, 90, 2))
        t, hit = cam.free(d)
        hits += hit
        s = np.linspace(0.0, 0.98 * t, 400)
        q = (s[:, None] * (cam.Mi @ d)[None, :])
        assert (removal_row(q, cam.table, 1e-3, np.float64) != -1).all()
    assert hits >= 5


def test_regular_form_switch_resets_and_has_its_own_presets():
    cam = CameraND(Rule(4, 2, base=2), 640, 400)
    for _ in range(30):
        cam.wheel(1, (0.0, 0.0, 1.0))
    assert cam.depth > 0 and "corner" in cam.presets
    cam.set_rule(Rule(4, 2, base=2, regular=True))
    assert cam.depth == 0 and cam.regular and "facet" in cam.presets and cam.preset_name == "diagonal"
    cam.preset("facet")
    assert cam.overview() and cam.de > 0 and abs(cam.h()) <= cam.offset_range()
    cam.set_rule(Rule(4, 3, base=2, regular=True))                     # m = 3 has no regular form
    assert not cam.regular and not cam.rule.regular and cam.preset_name in cam.presets
    assert np.array_equal(cam.Fx, cam.F)
