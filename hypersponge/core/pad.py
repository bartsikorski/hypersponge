"""Game controller mapping (design section 24): a controller reading becomes camera input.

Pure Python, no GLFW and no window, so the tests drive it with made-up readings.  The layout
follows mandelscope where the two programs overlap: left stick moves, R2 / L2 zoom, right stick
turns.  Holding L1 in 4D turns the sticks into the 4D controls (Bart's choice, 5 December 2026).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# GLFW's standard gamepad layout (SDL names), with the PlayStation names used in the app
PAD_BUTTONS = ("cross", "circle", "square", "triangle", "l1", "r1", "create", "options", "ps",
               "l3", "r3", "up", "right", "down", "left")
PAD_XBOX = {"cross": "A", "circle": "B", "square": "X", "triangle": "Y", "l1": "LB", "r1": "RB",
            "create": "View", "options": "Menu", "ps": "Xbox", "l3": "LS", "r3": "RS",
            "l2": "LT", "r2": "RT"}

# (control, 2D carpet, 3D and 4D sponge) for the controls card and the Controller tab
PAD_ROWS = (
    ("Left stick", "Pan", "Fly forward, back and sideways"),
    ("Right stick", "Up and down: zoom", "Turn: the object in overview, look around inside"),
    ("R2 / L2", "Zoom in / out at the centre", "Fly towards / back from the surface at the centre"),
    ("D-pad up / down", "", "Rise / sink"),
    ("D-pad left / right", "", "Roll"),
    ("R1 (hold)", "Faster", "Faster"),
    ("L1 (hold), 4D", "", "Right stick turns the slice into w (right-w, up-w); left stick up and down "
                          "slides it, sideways turns forward-w"),
    ("Cross / A", "", "4D: auto slide on or off"),
    ("Circle / B", "", "4D: next preset slice"),
    ("Square / X", "Next style", "Next style"),
    ("Triangle / Y", "Next mode", "Next mode (2D, 3D, 4D)"),
    ("L3 (press)", "Reset the view", "Reset the view"),
    ("R3 (press)", "Inset map on or off", "Inset map on or off"),
    ("Options / Menu", "Hide or show the interface", "Hide or show the interface"),
    ("Create / View", "Save the picture", "Save the picture"),
    ("PS / Xbox", "Controls card", "Controls card"),
)

# speeds at full deflection, before the Speed setting
FLY_RATE = 1.0            # 3D, 4D: sigma per second (like the keys); 2D: view heights per second
TURN_RATE = math.radians(100.0)   # right stick, radians per second
ROLL_RATE = math.radians(90.0)    # D-pad left / right
WHEEL_RATE = 6.0          # R2 / L2: wheel notches per second (3D, 4D: 20% of the way per notch)
ZOOM_RATE = 6.0           # 2D: wheel notches (x1.25) per second
SLIDE_RATE = 4.0          # 4D: slide notches per second (like comma and period)
FAST = 4.0                # R1 held


@dataclass
class PadState:
    """One reading of a controller: GLFW axes (left x, left y, right x, right y, L2, R2; sticks
    -1..1 with y down, triggers -1 released .. 1 pressed) and the 15 buttons of PAD_BUTTONS."""
    axes: tuple = (0.0, 0.0, 0.0, 0.0, -1.0, -1.0)
    buttons: tuple = (False,) * 15

    @staticmethod
    def make(lx=0.0, ly=0.0, rx=0.0, ry=0.0, l2=0.0, r2=0.0, pressed=()) -> "PadState":
        """Test helper: triggers 0..1, buttons by name."""
        return PadState((lx, ly, rx, ry, 2 * l2 - 1, 2 * r2 - 1), tuple(n in pressed for n in PAD_BUTTONS))


@dataclass
class PadInput:
    """What the explorer takes from a controller in one frame (all -1..1 after the dead zone)."""
    move: tuple = (0.0, 0.0)        # left stick: x right, y up
    look: tuple = (0.0, 0.0)        # right stick: x right, y up (inverted when asked)
    zoom: float = 0.0               # R2 - L2: + = in
    rise: float = 0.0               # D-pad up - down
    roll: float = 0.0               # D-pad left - right (+ like Q)
    fast: bool = False              # R1 held
    layer4d: bool = False           # L1 held
    pressed: set = field(default_factory=set)
    active: bool = False            # any stick, trigger or button in use


def _stick(x: float, y: float, dead: float) -> tuple:
    """Radial dead zone, then a squared response (fine control near the centre)."""
    m = math.hypot(x, y)
    if m <= dead:
        return 0.0, 0.0
    u = min(1.0, (m - dead) / max(1e-6, 1.0 - dead))
    k = u * u / m
    return x * k, y * k


def _trigger(v: float, dead: float = 0.06) -> float:
    t = 0.5 * (v + 1.0)                    # GLFW: -1 released .. 1 pressed
    if t <= dead:
        return 0.0
    u = min(1.0, (t - dead) / (1.0 - dead))
    return u * u


def pad_controls(st: PadState | None, prev: tuple | None, dead: float = 0.15,
                 invert_look: bool = False, invert_zoom: bool = False) -> PadInput:
    """Map a controller reading to explorer input.  `prev` are the previous frame's buttons (for
    'pressed this frame')."""
    if st is None:
        return PadInput()
    ax = list(st.axes)[:6]
    ax += [0.0, 0.0, 0.0, 0.0, -1.0, -1.0][len(ax):]           # missing triggers read as released
    lx, ly = _stick(ax[0], ax[1], dead)
    rx, ry = _stick(ax[2], ax[3], dead)
    look_y = -ry if not invert_look else ry
    zoom = _trigger(ax[5]) - _trigger(ax[4])
    if invert_zoom:
        zoom = -zoom
    b = tuple(st.buttons) + (False,) * (15 - len(st.buttons))
    pb = tuple(prev) + (False,) * (15 - len(prev)) if prev is not None else (False,) * 15
    held = {PAD_BUTTONS[i] for i in range(15) if b[i]}
    pressed = {PAD_BUTTONS[i] for i in range(15) if b[i] and not pb[i]}
    rise = ("up" in held) - ("down" in held)
    roll = ("left" in held) - ("right" in held)
    move = (lx, -ly)
    active = bool(move != (0.0, 0.0) or (rx, ry) != (0.0, 0.0) or zoom or held)
    return PadInput(move=move, look=(rx, look_y), zoom=max(-1.0, min(1.0, zoom)), rise=float(rise),
                    roll=float(roll), fast="r1" in held, layer4d="l1" in held, pressed=pressed, active=active)


@dataclass
class PadMotion:
    """The camera calls one frame of controller input asks for (see `pad_motion`)."""
    fly: tuple = (0.0, 0.0, 0.0)    # camera frame (right, up, forward), each -1..1
    fly_scale: float = 0.0          # time factor for fly (dt * speed * magnitude)
    turn: tuple = (0.0, 0.0)        # radians: (right-forward, up-forward) as a mouse drag would
    roll: float = 0.0               # radians
    wheel: float = 0.0              # notches towards the centre (3D, 4D) or zoom notches (2D)
    slide: float = 0.0              # 4D: slide notches
    turn4d: tuple = (0.0, 0.0, 0.0)  # 4D: radians in (right, ana), (up, ana), (forward, ana)
    pan2d: tuple = (0.0, 0.0)       # 2D: view heights (x, y up)


def pad_motion(pi: PadInput, mode: str, dt: float, speed: float = 1.0) -> PadMotion:
    """How far one frame of controller input moves the camera (no camera here: the app applies
    it through the camera's own safe moves)."""
    k = speed * (FAST if pi.fast else 1.0) * dt
    m = PadMotion()
    if mode == "2d":
        m.pan2d = (pi.move[0] * FLY_RATE * k, pi.move[1] * FLY_RATE * k)
        m.wheel = (pi.zoom + pi.look[1]) * ZOOM_RATE * k
        return m
    m.wheel = pi.zoom * WHEEL_RATE * k
    if mode == "4d" and pi.layer4d:
        m.turn4d = (pi.look[0] * TURN_RATE * k, pi.look[1] * TURN_RATE * k, pi.move[0] * TURN_RATE * k)
        m.slide = pi.move[1] * SLIDE_RATE * k
        return m
    v = (pi.move[0], pi.rise, pi.move[1])
    mag = min(1.0, math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))
    if mag > 0:
        m.fly = v
        m.fly_scale = FLY_RATE * k * mag
    m.turn = (pi.look[0] * TURN_RATE * k, pi.look[1] * TURN_RATE * k)
    m.roll = pi.roll * ROLL_RATE * k
    return m
