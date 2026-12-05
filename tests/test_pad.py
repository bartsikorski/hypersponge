"""Game controller (design section 24): the mapping from readings to input, the motion each
mode takes from it, the buttons, and a fuzz over all three modes."""
import math
import random

import numpy as np
import pytest

from hypersponge import settings as S
from hypersponge.core.camera import LEASH
from hypersponge.core.pad import (FAST, PAD_BUTTONS, TURN_RATE, PadInput, PadState, pad_controls,
                                  pad_motion)
from hypersponge.ui.app import App


def test_dead_zone_and_squared_response():
    assert pad_controls(PadState.make(lx=0.1, ly=-0.1), None).move == (0.0, 0.0)
    pi = pad_controls(PadState.make(lx=1.0), None)
    assert pi.move == pytest.approx((1.0, 0.0)) and pi.active
    half = pad_controls(PadState.make(lx=0.575), None, dead=0.15).move[0]
    assert half == pytest.approx(0.25, abs=1e-3)                   # (0.5 of the range)^2
    assert pad_controls(PadState.make(ly=-1.0), None).move == pytest.approx((0.0, 1.0))  # stick up = forward


def test_triggers_and_missing_axes():
    assert pad_controls(PadState.make(r2=1.0), None).zoom == pytest.approx(1.0)
    assert pad_controls(PadState.make(l2=1.0), None).zoom == pytest.approx(-1.0)
    assert pad_controls(PadState.make(r2=1.0), None, invert_zoom=True).zoom == pytest.approx(-1.0)
    assert pad_controls(PadState.make(r2=0.03), None).zoom == 0.0
    st = PadState(axes=(0.0, 0.0, 0.0, 0.0), buttons=(False,) * 15)          # a pad without triggers
    assert pad_controls(st, None).zoom == 0.0 and not pad_controls(st, None).active
    assert pad_controls(None, None) == PadInput()


def test_invert_look():
    assert pad_controls(PadState.make(ry=-1.0), None).look[1] == pytest.approx(1.0)
    assert pad_controls(PadState.make(ry=-1.0), None, invert_look=True).look[1] == pytest.approx(-1.0)


def test_pressed_only_on_the_first_frame():
    a = PadState.make(pressed=("cross", "l1"))
    pi = pad_controls(a, None)
    assert pi.pressed == {"cross", "l1"} and pi.layer4d
    pi2 = pad_controls(a, a.buttons)
    assert pi2.pressed == set() and pi2.layer4d and pi2.active
    assert len(PAD_BUTTONS) == 15


def test_motion_per_mode():
    pi = pad_controls(PadState.make(lx=1.0, rx=1.0, r2=1.0, pressed=("up", "left")), None)
    m3 = pad_motion(pi, "3d", 0.1)
    assert m3.fly == (1.0, 1.0, 0.0) and m3.fly_scale == pytest.approx(0.1)
    assert m3.turn[0] == pytest.approx(TURN_RATE * 0.1) and m3.roll > 0 and m3.wheel > 0
    m2 = pad_motion(pi, "2d", 0.1)
    assert m2.pan2d[0] == pytest.approx(0.1) and m2.fly_scale == 0.0 and m2.turn == (0.0, 0.0)
    fast = pad_controls(PadState.make(lx=1.0, pressed=("r1",)), None)
    assert pad_motion(fast, "3d", 0.1).fly_scale == pytest.approx(0.1 * FAST)
    assert pad_motion(pi, "3d", 0.1, speed=2.0).fly_scale == pytest.approx(0.2)


def test_l1_layer_is_4d_only():
    pi = pad_controls(PadState.make(lx=1.0, ly=-1.0, rx=1.0, ry=-1.0, pressed=("l1",)), None)
    m4 = pad_motion(pi, "4d", 0.1)
    assert m4.fly_scale == 0.0 and m4.turn == (0.0, 0.0)
    assert all(t > 0 for t in m4.turn4d) and m4.slide > 0
    m3 = pad_motion(pi, "3d", 0.1)                                    # in 3D, L1 changes nothing
    assert m3.turn4d == (0.0, 0.0, 0.0) and m3.slide == 0.0 and m3.fly_scale > 0


def make_app(mode):
    app = App(mode, (800, 450), settings=S.Settings(welcome_seen=True))
    app.fb = (800, 450)
    for cam in app.cams.values():
        cam.resize(800, 450)
    return app


def press(app, *names, dt=1 / 60, prev=None, **axes):
    st = PadState.make(pressed=names, **axes)
    pi = pad_controls(st, prev)
    app.handle_pad(pi, dt)
    return st


def test_sticks_move_each_mode():
    app = make_app("3d")
    cam = app.camera
    rho0 = cam.rho()
    for _ in range(30):
        press(app, ly=-1.0)                                           # forward
    assert cam.rho() < rho0
    k = cam.key()
    press(app, rx=1.0)
    assert cam.key() != k
    app2 = make_app("2d")
    c0 = app2.camera.center_world().copy()
    h0 = app2.camera.world_height()
    press(app2, lx=1.0, r2=1.0, dt=0.1)
    assert app2.camera.center_world()[0] > c0[0] and app2.camera.world_height() < h0


def test_l1_turns_and_slides_the_slice():
    app = make_app("4d")
    cam = app.camera
    a0, h0 = cam.ana().copy(), cam.h()
    for _ in range(10):
        press(app, "l1", rx=1.0)
    assert not np.allclose(cam.ana(), a0)
    cam.preset("diagonal")
    h0 = cam.h()
    for _ in range(10):
        press(app, "l1", ly=-1.0)
    assert cam.h() != h0


def test_buttons():
    app = make_app("4d")
    cam = app.camera
    press(app, "cross")
    assert cam.auto_slide
    p0 = cam.preset_name
    press(app, "circle")
    assert cam.preset_name != p0
    s0 = app.style.style
    press(app, "square")
    assert app.style.style != s0
    press(app, "r3")
    assert not app.show_inset
    press(app, "options")
    assert not app.ui_visible
    press(app, "create")
    assert app.screenshot_request
    press(app, "ps")
    assert app.show_help
    press(app, "triangle")
    assert app.mode == "2d"
    press(app, "triangle")
    assert app.mode == "3d"
    cam = app.camera
    for _ in range(20):
        press(app, ly=-1.0)
    press(app, "l3")
    assert cam.overview() and cam.rho() == pytest.approx(make_app("3d").camera.rho())


def test_no_gamepad_means_no_pad_input():
    app = make_app("3d")
    assert app.read_pad() is None and not app.pad_active


class FakePad:
    def __init__(self):
        self.fake = None
        self.name = "Test pad"
        self.error = ""

    def poll(self):
        return self.fake


def test_read_pad_tells_about_connecting():
    app = make_app("3d")
    app.gamepad = FakePad()
    app.gamepad.fake = PadState.make(lx=1.0)
    pi = app.read_pad()
    assert pi is not None and app.pad_active and "Test pad" in app.notice[0]
    app.settings.pad_enabled = False
    assert app.read_pad() is None and not app.pad_active


@pytest.mark.parametrize("mode", ["3d", "4d"])
def test_fuzz_controller_never_enters_solid(mode):
    rnd = random.Random(11 if mode == "3d" else 12)
    app = make_app(mode)
    prev = None
    for i in range(3000):
        names = [b for b in ("r1", "l1", "up", "down", "left", "right") if rnd.random() < 0.15]
        if rnd.random() < 0.01:
            names.append(rnd.choice(("cross", "circle", "l3")))
        axes = {k: rnd.uniform(-1, 1) for k in ("lx", "ly", "rx", "ry")}
        axes["r2"] = rnd.random() if rnd.random() < 0.4 else 0.0
        axes["l2"] = rnd.random() if rnd.random() < 0.15 else 0.0
        prev = press(app, *names, dt=rnd.uniform(0.005, 0.05), prev=prev.buttons if prev else None, **axes)
        cam = app.camera
        if i % 7 == 0:
            cam.update_sigma(0.05)
        cam.step_auto(1 / 60)
        assert cam.de > 0 and np.allclose(cam.F.T @ cam.F, np.eye(4), atol=1e-9)
        assert np.linalg.norm(cam.eye_world() - cam.c) <= LEASH + 1e-9
        assert cam.table.dropped == 0
    assert app.mode == mode and math.isfinite(app.camera.sigma)
