"""Cameras (design section 15).  Pure Python and numpy: no OpenGL, so every rule is unit-tested.

Camera2D: a centre position and a view height.  CameraND (3D and 4D): an eye, a frame and a
scene scale, from prototype/camera_ref.py.  Cursor positions and drags are given in framebuffer
pixels measured from the window centre, with y up.
"""
from __future__ import annotations

import math

import numpy as np

from .frame import (LEASH, START, START_2, START_PRESET, START_R, givens, look_frame, orthonormalize, presets,
                    shape_centre, shape_map, shape_vertices, slice_basis)
from .levels import BIG, Pos, _f, level_table, normalize, normalize_2d
from .rule import Rule
from .sdf import free_distance, removal_row, table_rows

MAX_HEIGHT = 4.0          # widest 2D view, in world units (the square's edge is 1)
START_HEIGHT = 1.25       # 2D view height at start and after Reset, world units
CUT = 1.0 / 3.0           # 2D detail cut in pixels: rows narrower than this are not drawn
DUST_CUT = 2.0            # ... for rule m = 1, whose grains would otherwise be a faint haze


def safe_fraction(u: float) -> float:
    """A point near u in [0, 1) whose base-3 digits contain no 1.  At the first digit 1 the rest
    becomes 0202... (lower half of that middle third) or 2020... (upper half), which moves the
    point by at most a quarter of the cell."""
    base, scale = 0.0, 1.0
    for _ in range(34):
        u3 = u * 3.0
        d = min(int(u3), 2)
        if d == 1:
            return base + scale * (0.25 if u3 - 1.0 < 0.5 else 0.75)
        base += scale * d / 3.0
        scale /= 3.0
        u = u3 - d
    return base


class Camera2D:
    """The 2D view: pos is the view centre, height the view height in local units."""

    mode = "2d"

    def __init__(self, rule: Rule | None = None, width: int = 1280, height: int = 720):
        self.rule = rule or Rule(2, 2)
        self.W, self.H = int(width), int(height)
        self._shape()
        self.reset()

    # ---- state -------------------------------------------------------------------------------
    @property
    def B(self) -> float:
        """The base as a float: 3 for the sponge family, 2 for the simplex family."""
        return float(self.rule.base)

    def _shape(self) -> None:
        """The map from the corner coordinates of pos to the world (design 28): the regular
        triangle, or the identity."""
        self.regular = self.rule.regular
        self.M, self.T = shape_map(2, self.regular)
        self.Mi = np.linalg.inv(self.M)
        self.stretch = float(np.linalg.norm(self.M[:2, :2], 2))        # sqrt(3) for the regular triangle
        V = shape_vertices(2, self.rule.simplex, self.regular)[:, :2]
        self.home = 0.5 * (V.min(axis=0) + V.max(axis=0))           # Reset: the shape's box, centred
        self.home_height = START_HEIGHT * float(np.ptp(V[:, 1]))

    def _local(self, q) -> np.ndarray:
        """A world offset (4-vector, local units) in the corner coordinates of pos."""
        q = np.asarray(q, dtype=np.float64)
        return self.Mi @ q if self.regular else q

    def reset(self) -> None:
        self.set_view(self.home, self.home_height)

    def set_view(self, center, height: float) -> None:
        """Centre in world coordinates and view height in world units.  The centre's floats are
        kept exactly, at any depth."""
        x = np.array([center[0], center[1], 0.0, 0.0], dtype=np.float64)
        if self.regular:
            x = self.Mi @ (x - self.T)
        self.pos = Pos.from_floats(x, 0, self.rule.base)
        self.height = float(height)
        self.refresh()

    def set_rule(self, rule: Rule) -> None:
        if rule.n != 2:
            raise ValueError("Camera2D needs a 2D rule")
        old = self.rule
        self.rule = rule
        if rule.base != old.base or rule.regular != old.regular:     # another base or map: start over
            self._shape()
            self.reset()
            return
        self.refresh()

    def resize(self, width: int, height: int) -> None:
        if (int(width), int(height)) != (self.W, self.H):
            self.W, self.H = int(width), int(height)
            self.refresh()

    @property
    def pixel(self) -> float:
        """Size of one framebuffer pixel in local units."""
        return self.height / self.H

    @property
    def cut(self) -> float:
        """Detail cut in pixels: rows narrower than cut * pixel are not drawn."""
        return DUST_CUT if self.rule.m == 1 and self.rule.mask is None else CUT

    @property
    def depth(self) -> int:
        return self.pos.E

    def world_height(self) -> float:
        return self.height * self.B ** -self.pos.E

    def center_world(self) -> np.ndarray:
        x = self.pos.to_floats()
        return (self.M @ x + self.T)[:2] if self.regular else x[:2]

    def edge(self) -> float:
        """The triangle's long side x + y = 1 (corner coordinates) as q_x + q_y = edge, local units
        from the centre, exact near the side (design 28.6)."""
        k = self.rule.base ** self.pos.E - self.pos.O[0] - self.pos.O[1]
        return min(max(_f(k), -BIG), BIG) - float(self.pos.f[0]) - float(self.pos.f[1])

    def refresh(self) -> None:
        """Clamp the centre to the unit square, choose the unit, build the table."""
        full = self.rule.base ** self.pos.E
        for i in range(2):
            if self.pos.O[i] < 0:
                self.pos.O[i] = 0
                self.pos.f[i] = 0.0
            elif self.pos.O[i] >= full:
                self.pos.O[i] = full - 1
                self.pos.f[i] = float(np.nextafter(1.0, 0.0))
        self.height = normalize_2d(self.pos, self.height)
        self.build_table()

    def build_table(self) -> None:
        """The level table for the current unit, without choosing the unit again."""
        diag = float(np.hypot(self.W, self.H)) * self.pixel
        self.table = level_table(self.pos, 2, self.rule.cut, self.rule.max_level, far=0.55 * diag,
                                 fine_min=min(self.cut, CUT) * self.pixel / self.stretch, cover=True)

    def key(self):
        """Everything that changes the picture."""
        return ("2d", tuple(self.pos.O), self.pos.f.tobytes(), self.pos.E, self.height, self.W, self.H,
                self.rule)

    # ---- motion ------------------------------------------------------------------------------
    def zoom(self, notches: float, cursor=(0.0, 0.0)) -> None:
        """Wheel: 1.25 times per notch; the point under the cursor stays under the cursor."""
        if notches == 0:
            return
        k = 0.8 ** notches
        if self.pos.E == 0:
            k = min(k, MAX_HEIGHT / self.height)          # zoom-out limit
        q = self.cursor_local(cursor)
        if notches > 0:
            self.pos.move(self.anchor_shift(q))
        self.pos.move(q * (1.0 - k))
        self.height *= k
        self.refresh()

    def anchor_shift(self, q) -> np.ndarray:
        """Zoom anchor rule (design 15.1): a shift of at most a quarter of the finest drawn cell
        after which the point at q (local units from the centre, corner coordinates) has no digit 1
        below the finest drawn level.  Zooming in on material that is visible therefore never ends in a hole that
        was too small to see."""
        # finest drawn slab width s, local units; in the regular form (design 28) a cell is up to
        # `stretch` times wider on screen, so the anchor works one level finer where that matters
        j = math.floor(math.log(self.stretch / (self.cut * self.pixel), self.B) + 1e-9)
        s = self.B ** -j
        d = np.zeros(4)
        if self.rule.base == 2:
            # the triangle (design 27.4): the cell's diagonal u + v = 1 is kept at every level below,
            # because the two fractions have complementary digits.  Unlike the cell's lower edges it
            # stays kept when float rounding nudges the point.  At most 0.71 of the cell away.
            u = [(self.pos.f[i] + q[i]) / s for i in range(2)]
            c = [math.floor(v) for v in u]
            if self._cell_kept(c, s):
                t = 0.5 * (1.0 - (u[0] - c[0]) - (u[1] - c[1]))
                d[:2] = t * s
                return d
            # on the edge of a hole (dyadic floats land there often): the point is kept, but the
            # cell that holds it is not.  Go to the diagonal of the nearest kept neighbour instead
            best = None
            for dx, dy in ((-1, 0), (0, -1), (-1, -1), (1, 0), (0, 1), (1, 1), (-1, 1), (1, -1)):
                cx, cy = c[0] + dx, c[1] + dy
                a = min(max(0.5 * ((u[0] - cx) - (u[1] - cy) + 1.0), 0.25), 0.75)
                e = (cx + a - u[0], cy + 1.0 - a - u[1])
                if (best is None or math.hypot(*e) < math.hypot(*best)) and self._cell_kept((cx, cy), s):
                    best = e
            if best is not None:
                d[:2] = np.array(best) * s
            return d
        for i in range(2):
            x = (self.pos.f[i] + q[i]) / s
            cell = math.floor(x)
            d[i] = (cell + safe_fraction(x - cell)) * s - (self.pos.f[i] + q[i])
        return d

    def _cell_kept(self, c, s: float) -> bool:
        """Is the drawn cell c (index at width s, from the camera's level-E cell) kept?"""
        q = np.array([[(c[0] + 0.5) * s - self.pos.f[0], (c[1] + 0.5) * s - self.pos.f[1], 0.0, 0.0]])
        return int(removal_row(q, self.table, min(self.cut * self.pixel, s), dtype=np.float64)[0]) == -1

    def pan(self, dx: float, dy_up: float) -> None:
        """Drag: the picture follows the mouse."""
        self.pos.move(self._local(np.array([-dx, -dy_up, 0.0, 0.0]) * self.pixel))
        self.refresh()

    def fly(self, vx: float, vy: float, dt: float, fast: bool = False) -> None:
        """Keys: one view height per second, 4 times faster with Shift."""
        s = self.height * dt * (4.0 if fast else 1.0)
        self.pos.move(self._local(np.array([vx, vy, 0.0, 0.0]) * s))
        self.refresh()

    def cursor_local(self, cursor) -> np.ndarray:
        """Camera-relative point under a cursor offset, local units, corner coordinates (4-vector)."""
        return self._local(np.array([cursor[0], cursor[1], 0.0, 0.0]) * self.pixel)


FOV = 50.0                # default vertical field of view, degrees (panel: 30 to 90)
VIEW_RANGE = 40.0         # default view distance in units of sigma (panel: 10 to 300)
DRAG_K = math.radians(0.3)          # drag rotation per pixel
ORBIT_STEP = math.radians(2.0)      # orbit: largest piece of arc checked against the motion rule
SIGMA_SETTLE = 1e-3                 # update_sigma stops moving sigma below this change (log base b)
SIGMA_SPAN = 3.0 ** 8               # sigma stays between the clearance and this many times it
SLIDE_NOTCH = 0.08                  # 4D: one slide notch moves the slice by this many sigma
AUTO_SLIDE_SECONDS = 8.0            # 4D overview: auto slide crosses the cube in this time, each way
AUTO_SLIDE_EDGE = 0.98              # ... between -0.98 H and +0.98 H
AUTO_SLIDE_SPEED = 0.25             # 4D immersed: auto slide speed, sigma per second; it reverses
                                    # as soon as a step is cut below 10% of the step asked
AUTO_TURN_SPEED = math.radians(10.0)    # 4D: auto turn, per second


class CameraND:
    """The 3D and 4D camera (design 15.2, 15.3): pos is the eye, F the frame (right, up,
    forward, ana), log_sigma the scene scale.  Every motion keeps the eye in empty space."""

    def __init__(self, rule: Rule | None = None, width: int = 1280, height: int = 720, fov: float = FOV,
                 view_range: float = VIEW_RANGE):
        self.rule = rule or Rule(3, 2)
        if self.rule.n not in (3, 4):
            raise ValueError("CameraND needs a 3D or 4D rule")
        self.n = self.rule.n
        self.mode = f"{self.n}d"
        self.W, self.H = int(width), int(height)
        self.fov = float(fov)
        self.view_range = float(view_range)
        self.pix = 2.0 * math.tan(math.radians(self.fov) / 2.0) / self.H
        self.preset_name = START_PRESET if self.n == 4 else None
        self._shape()
        self.auto_slide = False          # 4D automatic motion (design 15.3), driven by step_auto()
        self.auto_turn = False
        self.auto_plane = 0              # auto turn: 0 right, 1 up, 2 forward into ana
        self._slide_dir = 1.0
        self._good = None
        self.reset()

    # ---- state -------------------------------------------------------------------------------
    def _shape(self) -> None:
        """Map, centre, radius and start slice of the rule's shape: the cube, or the simplex in
        corner or regular form.  pos stays in corner coordinates x; the frame, the eye, the
        centre and every direction are in the world, y = M x + T (design 28)."""
        self.regular = self.rule.regular
        self.M, self.T = shape_map(self.n, self.regular)
        self.Mi = np.linalg.inv(self.M)
        self.cx = shape_centre(self.n, self.simplex)                       # corner coordinates
        self.c = shape_centre(self.n, self.simplex, self.regular)
        self.V = shape_vertices(self.n, self.simplex, self.regular)
        self.R = float(np.linalg.norm(self.V - self.c, axis=1).max())     # sqrt(n) / 2 for the cube
        if self.n == 4:
            if self.preset_name not in self.presets:
                self.preset_name = START_PRESET
            self.start = self.presets[self.preset_name]
        else:
            self.start = ((0.0, 0.0, 0.0, 1.0), 0.0)                       # (ana, h) of Reset

    @property
    def simplex(self) -> bool:
        """The simplices (base 2, m = 2, design 27.9) have their own centre, start view and 4D
        slices; the halving rules (m > 2) fill most of the cube and keep the cube's."""
        return self.rule.simplex

    @property
    def presets(self) -> dict:
        """The 4D preset slices of this rule's shape."""
        return presets(self.simplex, self.regular)

    @property
    def Fx(self) -> np.ndarray:
        """The frame in corner coordinates, M^-1 F: camera rays for the level table.  Its columns
        are not unit vectors in the regular form; a ray's parameter is still the world distance."""
        return self.Mi @ self.F if self.regular else self.F

    def _move(self, d) -> None:
        """Move the eye by a world offset d (local units)."""
        d = np.asarray(d, dtype=np.float64)
        self.pos.move(self.Mi @ d if self.regular else d)

    def reset(self) -> None:
        """Overview start: the eye at START (slice coordinates) from the slice's centre point,
        looking at it.  In 3D the slice basis is the identity; in 4D it is the last preset."""
        ana, h = self.start[:2]
        B = slice_basis(ana)
        eye0 = np.asarray(self.start[2] if len(self.start) > 2 else
                          (START_R if self.regular else START_2) if self.simplex else START)
        self.F = look_frame(B, eye0)
        eye = self.c + h * B[:, 3] + B[:, :3] @ eye0
        if self.n == 3:
            eye[3] = 0.0
        if self.regular:
            eye = self.Mi @ (eye - self.T)
        self.pos = Pos.from_floats(eye, 0, self.rule.base)
        self.log_sigma = 0.0
        self._good = None
        self.refresh()
        self.update_sigma()

    @property
    def B(self) -> float:
        """The base as a float: 3 for the sponge family, 2 for the simplex family."""
        return float(self.rule.base)

    def preset(self, name: str) -> None:
        """4D: a preset slice (design 5.4).  It also becomes what Reset returns to."""
        if self.n != 4:
            raise ValueError("presets are for the 4D camera")
        self.preset_name = name
        self.start = self.presets[name]
        self._slide_dir = 1.0
        self.reset()

    def set_rule(self, rule: Rule) -> None:
        """Change m or the max level.  Fewer removed regions can put the eye inside solid; then
        the camera resets (design 15.5)."""
        if rule.n != self.n:
            raise ValueError(f"this camera needs a {self.n}D rule")
        old, was = self.rule, self.simplex
        self.rule = rule
        self._good = None
        if rule.base != old.base or rule.regular != old.regular:     # another base or map: start over
            self._shape()
            self.reset()
            return
        if self.simplex != was:                   # simplex <-> halving rule: another centre
            self._shape()
            if self.overview():
                self.reset()
                return
        try:
            self.refresh()
        except ValueError:
            self.reset()

    def resize(self, width: int, height: int) -> None:
        if (int(width), int(height)) != (self.W, self.H):
            self.W, self.H = int(width), int(height)
            self.set_fov(self.fov)

    def set_fov(self, fov: float) -> None:
        self.fov = float(fov)
        self.pix = 2.0 * math.tan(math.radians(self.fov) / 2.0) / self.H
        self.refresh()

    def set_view_range(self, view_range: float) -> None:
        self.view_range = float(view_range)
        self.refresh()

    @property
    def depth(self) -> int:
        return self.pos.E

    @property
    def sigma(self) -> float:
        """Scene scale in local units."""
        return self.B ** (self.log_sigma + self.pos.E)

    def eye_world(self) -> np.ndarray:
        x = self.pos.to_floats()
        return self.M @ x + self.T if self.regular else x

    def rel(self) -> np.ndarray:
        """Eye offset from the centre in camera-frame coordinates (world units)."""
        return self.F.T @ (self.eye_world() - self.c)

    def rho(self) -> float:
        return float(np.linalg.norm(self.rel()[:3]))

    def h(self) -> float:
        return float(self.rel()[3])

    def overview(self) -> bool:
        return self.rho() >= 1.05 * self.R

    def ana(self) -> np.ndarray:
        return self.F[:, 3].copy()

    def w_ref(self) -> tuple:
        """W-depth style (design 17.2): (neutral w offset, scale) in local units.  In overview
        the colours span the cube from w = 0 to w = 1; immersed they show w relative to the eye
        on the scale of sigma, with a smooth change between the two near the cube."""
        b = min(max((self.rho() - 0.8 * self.R) / (0.25 * self.R), 0.0), 1.0)
        if b == 0.0:
            return (0.0, self.sigma)
        unit = self.B ** self.pos.E              # the shader's w is that of the corner coordinates
        return (b * (self.cx[3] - self.pos.to_floats()[3]) * unit, (1.0 - b) * self.sigma + b * unit)

    def refresh(self) -> None:
        """Unit choice and level table after any change of position (design 15.2).  If the eye
        is inside solid, go back to the last good state."""
        try:
            self.de = normalize(self.pos, self.n, self.rule.cut, self.rule.max_level)
        except ValueError:
            if self._good is None:
                raise
            pos, F, log_sigma = self._good
            self.pos, self.F, self.log_sigma = pos.copy(), F.copy(), log_sigma
            self.de = normalize(self.pos, self.n, self.rule.cut, self.rule.max_level)
        s = min(max(self.sigma, self.de), SIGMA_SPAN * self.de)
        self.log_sigma = math.log(s, self.B) - self.pos.E
        self.far = self.view_range * s
        self.table = level_table(self.pos, self.n, self.rule.cut, self.rule.max_level, far=self.far,
                                 fine_min=0.3 * self.de * self.pix)
        self.rows = table_rows(self.table)
        self._good = (self.pos.copy(), self.F.copy(), self.log_sigma)

    def key(self):
        """Everything that changes the picture."""
        return (self.mode, self.F.tobytes(), self.far, self.pix, self.W, self.H, self.rule, self.table.key())

    def free(self, u):
        """Free distance along the world unit direction u (local units) and whether it hits."""
        u = np.asarray(u, dtype=np.float64)
        return free_distance(self.rows, [float(v) for v in (self.Mi @ u if self.regular else u)], self.pix,
                             self.far)

    def cursor_dir(self, cursor) -> np.ndarray:
        """Camera-space unit direction of the ray under a cursor offset (pixels, y up)."""
        d = np.array([cursor[0] * self.pix, cursor[1] * self.pix, 1.0])
        return d / np.linalg.norm(d)

    def grab(self, cursor) -> float:
        """Right-drag: the free distance under the cursor when the button goes down, or sigma."""
        t, hit = self.free(self.F[:, :3] @ self.cursor_dir(cursor))
        return t if hit else self.sigma

    def update_sigma(self, dt: float = 1e9) -> bool:
        """Move the scene scale towards the free distance ahead.  Returns True while it moves."""
        t, hit = self.free(self.F[:, 2])
        to_c = float(np.linalg.norm(self.eye_world() - self.c)) * self.B ** self.pos.E
        target = t if hit else min(2.0 * self.sigma, max(to_c, self.de))
        target = min(max(target, self.de), SIGMA_SPAN * self.de)
        k = 1.0 - math.exp(-dt / 0.25)
        step = (math.log(target, self.B) - self.pos.E - self.log_sigma) * k
        if abs(step) < SIGMA_SETTLE and dt < 1e8:
            return False
        self.log_sigma += step
        self.refresh()
        return True

    # ---- motion ------------------------------------------------------------------------------
    def translate(self, u, s: float) -> float:
        """The motion rule: never more than half the free distance, and never further than LEASH
        from the centre.  Returns the step taken (local units)."""
        u = np.asarray(u, dtype=np.float64)
        t, _ = self.free(u)
        step = min(float(s), 0.5 * t)
        d0 = self.eye_world() - self.c
        d1 = d0 + u * step * self.B ** -self.pos.E
        if np.linalg.norm(d1) > LEASH and np.linalg.norm(d1) > np.linalg.norm(d0):
            return 0.0
        if step > 0.0:
            self._move(u * step)
            self.refresh()
        return step

    def rotate(self, i: int, j: int, angle: float) -> None:
        """Rotation in the camera's own (i, j) plane.  Overview: about the centre (the eye keeps
        its camera-frame coordinates).  Immersed: about the eye."""
        Fn = self.F @ givens(i, j, angle)
        if self.overview():
            y = self.rel()
            self._move((Fn - self.F) @ y * self.B ** self.pos.E)
            self.F = orthonormalize(Fn)
            self.refresh()
            self.keep_slice_on_cube()
        else:
            self.F = orthonormalize(Fn)

    def offset_range(self) -> float:
        """Largest slice offset that still meets the shape: the cube, or the corner simplex."""
        if not self.simplex:
            return 0.5 * float(np.abs(self.F[:, 3]).sum())
        return float(np.abs((self.V - self.c) @ self.F[:, 3]).max())

    def keep_slice_on_cube(self) -> None:
        """Overview, 4D: after ana changed, pull the slice back so that it still meets the cube."""
        if self.n == 4 and abs(self.h()) > self.offset_range():
            self.set_offset(math.copysign(self.offset_range(), self.h()))

    def set_offset(self, h: float) -> None:
        """4D overview: move the eye along ana so that the slice offset becomes h, clamped to
        [-H, H].  Moving along ana keeps rho, so the eye stays in overview.  Immersed it does
        nothing: there the motion rule applies (slide)."""
        if self.n != 4 or not self.overview():
            return
        h = min(max(h, -self.offset_range()), self.offset_range())
        self._move(self.F[:, 3] * (h - self.h()) * self.B ** self.pos.E)
        self.refresh()

    def rotate_object(self, i: int, j: int, angle: float) -> None:
        """Plane jog: rotation in the object's own (i, j) plane, same pivot rule as rotate()."""
        G = givens(i, j, angle)
        if self.overview():
            d = self.eye_world() - self.c
            self._move((G @ d - d) * self.B ** self.pos.E)
            self.F = orthonormalize(G @ self.F)
            self.refresh()
            self.keep_slice_on_cube()
        else:
            self.F = orthonormalize(G @ self.F)

    def drag_turn(self, dx: float, dy_up: float, k: float = DRAG_K) -> None:
        """4D, Shift + left-drag: turn the slice, (right, ana) horizontally and (up, ana)
        vertically."""
        if self.n != 4:
            return
        self.rotate(0, 3, k * dx)
        self.rotate(1, 3, k * dy_up)

    def slide(self, notches: float) -> float:
        """4D, Shift + wheel: move the slice along ana by 8% of sigma per notch, never more than
        half the free distance; in overview the slice stays on the cube.  Returns the step."""
        if self.n != 4 or notches == 0:
            return 0.0
        s = math.copysign(SLIDE_NOTCH * self.sigma * abs(notches), notches)       # local units
        if self.overview():
            H, h = self.offset_range(), self.h()
            s = (min(max(h + s * self.B ** -self.pos.E, -H), H) - h) * self.B ** self.pos.E
            if s == 0.0:
                return 0.0
        return self.translate(math.copysign(1.0, s) * self.F[:, 3], abs(s))

    def step_auto(self, dt: float) -> bool:
        """4D automatic motion, once per frame (design 15.3).  Returns True when it moved."""
        if self.n != 4 or dt <= 0.0 or not (self.auto_slide or self.auto_turn):
            return False
        if self.auto_slide:
            if self.overview():                   # triangle wave of h, reflected at the ends
                edge = AUTO_SLIDE_EDGE * self.offset_range()
                h0 = self.h()
                if abs(h0) >= edge and h0 * self._slide_dir > 0:      # at an end, moving out
                    self._slide_dir = -self._slide_dir
                h = h0 + self._slide_dir * 2.0 * edge / AUTO_SLIDE_SECONDS * dt
                if abs(h) > edge and abs(h0) <= edge:                 # passed an end this frame
                    self._slide_dir = -math.copysign(1.0, h)
                    h = max(-edge, min(edge, 2.0 * math.copysign(edge, h) - h))
                self.set_offset(h)
            else:                                 # immersed: the motion rule, reverse when blocked
                want = AUTO_SLIDE_SPEED * self.sigma * dt
                got = self.translate(self._slide_dir * self.F[:, 3], want)
                if got < 0.1 * want:              # each blocked step halves the distance to the
                    self._slide_dir = -self._slide_dir      # wall: turn back at once
        if self.auto_turn:
            self.rotate(int(self.auto_plane), 3, AUTO_TURN_SPEED * dt)
        return True

    def roll(self, angle: float) -> None:
        self.rotate(0, 1, angle)

    def drag_rotate(self, dx: float, dy_up: float, k: float = DRAG_K) -> None:
        """Left-drag: the scene follows the mouse (orbit in overview, look around immersed)."""
        s = -1.0 if self.overview() else 1.0
        self.rotate(0, 2, s * k * dx)
        self.rotate(1, 2, s * k * dy_up)

    def orbit_pivot(self, cursor):
        """Ctrl + left-drag or middle-drag goes down: the point under the cursor as an offset from
        the eye in camera coordinates (local units at the current depth), or None when the ray
        misses or the camera is in overview (there the pivot is the centre already)."""
        if self.overview():
            return None
        d = self.cursor_dir(cursor)
        t, hit = self.free(self.F[:, :3] @ d)
        if not hit:
            return None
        return (np.append(d * t, 0.0), self.pos.E)

    def orbit(self, dx: float, dy_up: float, pivot, k: float = DRAG_K) -> float:
        """Turn about a pivot point (design 25.1): the eye moves on a sphere around it and keeps
        looking at it, so the point under the cursor stays put.  Each part of the arc obeys the
        motion rule; where a wall is in the way the turn stops there.  Without a pivot this is
        drag_rotate.  Returns the fraction of the turn made."""
        if pivot is None:
            self.drag_rotate(dx, dy_up, k)
            return 1.0
        v, E0 = pivot
        total = k * math.hypot(dx, dy_up)
        if total == 0.0:
            return 1.0
        n = max(1, math.ceil(total / ORBIT_STEP))
        for i in range(n):
            ok = (self._orbit_step(0, 2, -k * dx / n, v, E0) and self._orbit_step(1, 2, -k * dy_up / n, v, E0))
            if not ok:
                return i / n
        return 1.0

    def _orbit_step(self, i: int, j: int, angle: float, v, E0: int) -> bool:
        if angle == 0.0:
            return True
        y = -np.asarray(v, float) * self.B ** (self.pos.E - E0)          # eye - pivot, camera coords
        d = (self.F @ givens(i, j, angle) - self.F) @ y              # local units
        s = float(np.linalg.norm(d))
        f = 1.0
        if s > 0.0:
            t, _ = self.free(d / s)
            f = min(1.0, 0.5 * t / s)
            if f < 0.02:
                return False
            if f < 1.0:                   # a wall in the way: the part of the arc up to half way there
                d = (self.F @ givens(i, j, f * angle) - self.F) @ y
            d0 = self.eye_world() - self.c
            if np.linalg.norm(d0 + d * self.B ** -self.pos.E) > max(LEASH, np.linalg.norm(d0)):
                return False
            self._move(d)
        self.F = orthonormalize(self.F @ givens(i, j, f * angle))
        self.refresh()
        return f >= 1.0

    def wheel(self, notches: float, dir_cam=(0.0, 0.0, 1.0)) -> None:
        """Move 20% of the way to the surface under the cursor per notch; wheel back undoes it.
        With nothing under the cursor, aim at the point of the ray nearest the centre."""
        if notches == 0:
            return
        D = self.F[:, :3] @ (np.asarray(dir_cam, float) / np.linalg.norm(dir_cam))
        t, hit = self.free(D)
        to_c = (self.c - self.eye_world()) * self.B ** self.pos.E
        if notches > 0:
            if not hit:
                t = max(0.0, float(to_c @ D))
            self.translate(D, t * (1.0 - 0.8 ** notches))
        else:
            if not hit:
                t = float(np.linalg.norm(to_c))
            self.translate(-D, t * (1.25 ** (-notches) - 1.0))

    def pan(self, dx: float, dy_up: float, grab: float) -> None:
        """Right-drag: the point under the cursor (at distance grab) follows the mouse."""
        v = -(dx * self.F[:, 0] + dy_up * self.F[:, 1]) * grab * self.pix
        s = float(np.linalg.norm(v))
        if s > 0:
            self.translate(v / s, s)

    def fly(self, v_cam, dt: float, fast: bool = False) -> None:
        """Keys: one sigma per second, 4 times faster with Shift."""
        v = self.F[:, :3] @ np.asarray(v_cam, float)
        s = float(np.linalg.norm(v))
        if s > 0:
            self.translate(v / s, self.sigma * dt * (4.0 if fast else 1.0))
