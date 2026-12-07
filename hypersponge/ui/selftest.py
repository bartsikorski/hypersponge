"""Scripted GUI session (`gui --selftest REPORT.json`, used by tests/test_gui.py), design 18.3.

Each step is a generator that runs over frames (one `yield` per frame) with synthetic input and
returns a dict of findings; a step passes when it returns without an exception and without
`ok: False`.  Every step leaves a screenshot of the window (with the interface) next to the
report, in REPORT_shots/.  The report holds every step, the OpenGL renderer string, any OpenGL
error, every internal error of the app, and the longest frame.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from imgui_bundle import hello_imgui

from ..core import mask as masks
from ..core.sdf import march, removal_row
from ..render.context import describe
from ..render.styles import StyleSettings

STEP_TIMEOUT = 300.0          # seconds a step may take (llvmpipe is slow)
MAX_FRAMES = 40000


def diff(a, b) -> float:
    """Mean absolute difference of two uint8 pictures, in units of 1/255."""
    if a is None or b is None or a.shape != b.shape:
        return float("inf")
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


class SelfTest:
    def __init__(self, app, report: str):
        from .app import InputSnapshot
        self.Input = InputSnapshot
        self.app = app
        self.report_path = Path(report)
        self.shots = self.report_path.with_name(self.report_path.stem + "_shots")
        self.shots.mkdir(parents=True, exist_ok=True)
        app.screenshot_dir = self.shots
        self.snap = InputSnapshot()
        self.frame = 0
        self.pending_shot = None
        self.report = {"passed": False, "steps": [], "gl_errors": [], "errors": []}
        self.gen = None
        self.queue = None
        self.current = None
        self.t_step = time.perf_counter()
        self.finished = False

    # ---- hooks called by the app -------------------------------------------------------------
    def input(self):
        s = self.snap
        self.snap = self.Input(mouse=s.mouse, down=s.down, keys=set(s.keys), shift=s.shift)
        return s

    def before_swap(self):
        if self.pending_shot and self.app.ctx is not None:
            from PIL import Image
            W, H = self.app.fb
            ctx = self.app.ctx
            err = ctx.error                         # errors of this frame, before the read
            if err != "GL_NO_ERROR":
                self.report["gl_errors"].append((self.current, err))
            data = ctx.screen.read(viewport=(0, 0, W, H), components=3, alignment=1)
            # moderngl's read of the default framebuffer leaves GL_INVALID_OPERATION on Mesa
            # (it selects a colour attachment the window does not have) while the pixels are
            # right; the screenshot is only for people, so that one error is dropped here
            ctx.error
            img = np.frombuffer(data, dtype=np.uint8).reshape(H, W, 3)[::-1]
            Image.fromarray(img).save(self.shots / f"{self.pending_shot}.png")
            self.pending_shot = None

    def after_frame(self):
        if self.finished:
            return
        self.frame += 1
        err = self.app.ctx.error
        if err != "GL_NO_ERROR":
            self.report["gl_errors"].append((self.current, err))
        if self.queue is None:
            self.queue = list(self.steps())
            only = os.environ.get("HYPERSPONGE_SELFTEST_ONLY")      # comma-separated names, for quick checks
            if only:
                keep = set(only.split(","))
                self.queue = [s for s in self.queue if s[0] in keep]
        if self.gen is None:
            if not self.queue:
                self.finish()
                return
            self.current, fn = self.queue.pop(0)
            self.gen = fn()
            self.t_step = time.perf_counter()
            self.errors_before = len(self.app.errors)
        try:
            next(self.gen)
            if time.perf_counter() - self.t_step > STEP_TIMEOUT:
                raise TimeoutError(f"step {self.current} took over {STEP_TIMEOUT:.0f} s")
        except StopIteration as stop:
            self.end_step(stop.value or {}, None)
        except Exception:
            self.end_step({}, traceback.format_exc())
        if self.frame > MAX_FRAMES:
            self.report["errors"].append(("frames", f"over {MAX_FRAMES} frames"))
            self.finish()

    def end_step(self, info: dict, error):
        new_errors = self.app.errors[self.errors_before:]
        ok = error is None and info.get("ok", True) and not new_errors
        if new_errors and error is None:
            error = "; ".join(w for w, _ in new_errors)
        rec = dict(name=self.current, passed=bool(ok), t=round(time.perf_counter() - self.t_step, 2),
                   frame=self.frame, error=error, **{k: v for k, v in info.items() if k != "ok"})
        self.report["steps"].append(rec)
        print("[selftest]", {k: v for k, v in rec.items() if k != "error"}, flush=True)
        if error:
            print(error, flush=True)
        self.gen = None
        self.snap = self.Input()
        self.pending_shot = self.current

    def finish(self):
        a = self.app
        self.finished = True
        self.report["renderer"] = describe(a.ctx) if a.ctx is not None else None
        self.report["longest_frame_ms"] = round(a.longest_frame_ms, 1)
        self.report["errors"] += [(w, tb) for w, tb in a.errors]
        self.report["passed"] = bool(self.report["steps"]) and all(s["passed"] for s in self.report["steps"]) \
            and not self.report["gl_errors"] and not self.report["errors"]
        self.report_path.write_text(json.dumps(self.report, indent=1, default=str), encoding="utf-8")
        hello_imgui.get_runner_params().app_shall_exit = True

    # ---- helpers -----------------------------------------------------------------------------
    def settle(self, min_frames=2):
        """Frames until the picture is fully accumulated (at least min_frames)."""
        for _ in range(min_frames):
            yield
        while not self.app.renderer.complete or self.app.sigma_moving:
            yield

    def picture(self):
        return self.app.renderer.picture()

    def press(self, *keys):
        self.snap.pressed = set(keys)
        yield

    def drag_path(self, button, moves):
        """Press at the window centre, move by each (dx, dy) in turn (one per frame), release."""
        W, H = self.app.fb
        x, y = W / 2.0, H / 2.0
        down = tuple(i == button for i in range(3))
        self.snap.mouse, self.snap.down, self.snap.clicked = (x, y), down, down
        yield
        for dx, dy in moves:
            x, y = x + dx, y + dy
            self.snap.mouse, self.snap.down = (x, y), down
            yield
        self.snap.down = (False, False, False)
        yield

    def hold(self, keys, seconds):
        t0 = time.perf_counter()
        frames = 0
        while time.perf_counter() - t0 < seconds or frames < 3:
            self.snap.keys = set(keys)
            frames += 1
            yield
        self.snap.keys = set()
        yield

    def material_cursor(self, prefer=(0.18, 0.12)):
        """A cursor offset (pixels from the centre, y up) over drawn material."""
        cam = self.app.camera
        W, H = cam.W, cam.H
        xs = np.arange(-W // 2 + 8, W // 2 - 8, 4) + 0.5
        ys = np.arange(-H // 2 + 8, H // 2 - 8, 4) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        q = np.zeros((gx.size, 4))
        q[:, 0] = gx.ravel() * cam.pixel
        q[:, 1] = gy.ravel() * cam.pixel
        if cam.regular:                          # screen offsets in the corner coordinates (design 28)
            q = q @ cam.Mi.T

        def kept(dx, dy):
            return removal_row(q + cam.cursor_local((dx, dy)), cam.table, cam.cut * cam.pixel,
                               dtype=np.float64) == -1
        # a sample exactly on the wall between two holes reads as kept (in base 2 pixel centres can
        # land on dyadic walls): ask for material a twentieth of a pixel away on each axis too
        e = 0.05
        ok = kept(0, 0) & (kept(e, 0) | kept(-e, 0)) & (kept(0, e) | kept(0, -e))
        good = np.nonzero(ok)[0]
        if good.size == 0:
            raise AssertionError("no material in view")
        tx, ty = prefer[0] * W, prefer[1] * H
        i = good[np.argmin((gx.ravel()[good] - tx) ** 2 + (gy.ravel()[good] - ty) ** 2)]
        return float(gx.ravel()[i]), float(gy.ravel()[i])

    def hit_cursor(self, prefer=(0.06, 0.04)):
        """3D and 4D: a cursor offset (pixels from the centre, y up) whose ray hits the shape, near
        prefer (fractions of the window).  The simplices are thin, so most rays miss."""
        cam = self.app.camera
        W, H = cam.W, cam.H
        gx, gy = np.meshgrid(np.linspace(-0.42, 0.42, 25) * W, np.linspace(-0.42, 0.42, 15) * H)
        d = np.stack([gx.ravel() * cam.pix, gy.ravel() * cam.pix, np.ones(gx.size)], axis=1)
        d /= np.linalg.norm(d, axis=1)[:, None]
        _, hit, _ = march(cam.table, d @ cam.Fx[:, :3].T, cam.pix, cam.far)
        good = np.nonzero(hit)[0]
        if good.size == 0:
            return prefer[0] * W, prefer[1] * H
        tx, ty = prefer[0] * W, prefer[1] * H
        i = good[np.argmin((gx.ravel()[good] - tx) ** 2 + (gy.ravel()[good] - ty) ** 2)]
        return float(gx.ravel()[i]), float(gy.ravel()[i])

    def to_mouse(self, cursor):
        W, H = self.app.fb
        return (W / 2.0 + cursor[0], H / 2.0 - cursor[1])

    def changed_by(self, settings_fn):
        """Apply settings_fn, settle, and report how much the picture changed."""
        before = self.picture()
        settings_fn()
        yield from self.settle()
        after = self.picture()
        d = diff(before, after)
        return {"change": round(d, 2), "ok": d > 0.5}

    # ---- the steps ---------------------------------------------------------------------------
    def steps(self):
        a = self.app
        st = self
        start = {}

        def changed(fn, need=0.5):
            """Apply fn, settle, and check that the picture changed."""
            def f():
                before = st.picture()
                fn()
                yield from st.settle()
                d = diff(before, st.picture())
                return {"change": round(d, 2), "ok": d > need}
            return f

        def set_style(**kw):
            def fn():
                for k, v in kw.items():
                    setattr(a.style, k, v)
            return fn

        # ---- 3D ------------------------------------------------------------------------------
        def startup():
            yield from st.settle(3)
            pic = st.picture()
            start["pic"] = pic
            spread = float(pic.std())
            cam = a.camera
            return {"mode": a.mode, "style": a.style.style, "spread": round(spread, 1), "overview": cam.overview(),
                    "ok": a.mode == "3d" and cam.overview() and spread > 10 and cam.depth == 0}

        def drag_3d():
            before = st.picture()
            rho = a.camera.rho()
            yield from st.drag_path(0, [(20, 0)] * 10)
            yield from st.settle()
            d = diff(before, st.picture())
            drho = abs(a.camera.rho() - rho)
            return {"change": round(d, 2), "rho_change": drho, "ok": d > 0.5 and drho < 1e-9 and a.drag is None}

        def right_drag_3d():
            before = st.picture()
            yield from st.drag_path(1, [(-12, 8)] * 5)
            yield from st.settle()
            d = diff(before, st.picture())
            return {"change": round(d, 2), "overview": a.camera.overview(), "ok": d > 0.5}

        def wheel_30():
            yield from st.press("home")
            yield from st.settle()
            W, H = a.fb
            for _ in range(30):
                st.snap.mouse = (W / 2.0 + 0.06 * W, H / 2.0 + 0.04 * H)
                st.snap.wheel = 1.0
                yield
            yield from st.settle()
            cam = a.camera
            return {"depth": cam.depth, "overview": cam.overview(), "de": cam.de,
                    "ok": not cam.overview() and cam.depth >= 3 and cam.de > 0}

        def keys_then_home():
            before = st.picture()
            for k in ("w", "a", "q"):
                yield from st.hold({k}, 1.0)
            yield from st.settle()
            moved = diff(before, st.picture())
            yield from st.press("home")
            yield from st.settle()
            d = diff(start["pic"], st.picture())
            return {"moved": round(moved, 2), "diff_to_start": round(d, 3), "ok": moved > 0.5 and d < 2.0}

        def dive():
            W, H = a.fb
            frames = 0
            while a.camera.depth < 60 and frames < 400:
                st.snap.mouse = (W / 2.0 + 0.06 * W, H / 2.0 + 0.04 * H)
                st.snap.wheel = 2.0
                frames += 1
                yield
            yield from st.settle()
            cam = a.camera
            spread = float(st.picture().std())
            return {"depth": cam.depth, "frames": frames, "rows": len(cam.table.w), "spread": round(spread, 1),
                    "ok": cam.depth >= 60 and cam.de > 0 and not cam.overview() and spread > 5}

        def dive_simplex(min_depth):
            """The wheel, each frame under a cursor whose ray hits, down to min_depth (base 2 levels)."""
            def f():
                frames = 0
                cur = None
                while a.camera.depth < min_depth and frames < 400:
                    cam = a.camera
                    if cur is not None:                  # keep the cursor while its ray still hits
                        d = cam.F[:, :3] @ cam.cursor_dir(cur)
                        cur = cur if cam.free(d / np.linalg.norm(d))[1] else None
                    cur = cur or st.hit_cursor()
                    st.snap.mouse = st.to_mouse(cur)
                    st.snap.wheel = 2.0
                    frames += 1
                    yield
                yield from st.settle()
                cam = a.camera
                spread = float(st.picture().std())
                return {"rule": cam.rule.label(), "depth": cam.depth, "frames": frames, "rows": len(cam.table.w),
                        "spread": round(spread, 1),
                        "ok": cam.depth >= min_depth and cam.de > 0 and not cam.overview() and spread > 5
                              and cam.table.dropped == 0}
            return f

        def orbit_3d():
            """Middle-drag from the window centre while immersed: the eye circles the point under
            the centre, which stays the same distance ahead."""
            cam = a.camera
            t0, hit0 = cam.free(cam.F[:, 2])
            t0 *= 3.0 ** -cam.depth                                   # world units
            before = st.picture()
            W, H = a.fb
            pivots = []
            down = (False, False, True)
            st.snap.mouse, st.snap.down, st.snap.clicked = (W / 2.0, H / 2.0), down, down
            yield
            pivots.append(a.drag is not None and a.drag.get("pivot") is not None)
            x = W / 2.0
            for _ in range(12):
                x += 10
                st.snap.mouse, st.snap.down = (x, H / 2.0), down
                yield
            st.snap.down = (False, False, False)
            yield
            yield from st.settle()
            t1, hit1 = cam.free(cam.F[:, 2])
            t1 *= 3.0 ** -cam.depth
            d = diff(before, st.picture())
            ratio = t1 / t0 if t0 > 0 else 0.0
            return {"pivot": pivots[0], "change": round(d, 2), "ahead_ratio": round(ratio, 3),
                    "ok": pivots[0] and hit0 and hit1 and d > 0.5 and 0.8 < ratio < 1.25 and not cam.overview()}

        def piece_toggle(i):
            """The grid editor's toggle on piece i (as a click does), then the same toggle back."""
            def f():
                from . import panel
                before = st.picture()
                k0 = a.rule.kept_pieces()
                ok1 = panel.toggle_piece(a, i)
                yield from st.settle()
                d = diff(before, st.picture())
                k1 = a.rule.kept_pieces()
                ok2 = panel.toggle_piece(a, i)
                yield from st.settle()
                back = a.rule.kept_pieces() == k0
                safe = a.mode == "2d" or a.camera.de > 0
                return {"rule": a.rule.label(), "change": round(d, 2),
                        "ok": ok1 and ok2 and k1[i] != k0[i] and back and safe and d > 0.5}
            return f

        def rule_step(**kw):
            def f():
                a.set_rule(**kw)
                yield from st.settle()
                cam = a.camera
                return {"rule": cam.rule.label(), "depth": cam.depth, "overview": cam.overview(), "ok": cam.de > 0}
            return f

        def restore_3d():
            a.style = StyleSettings()
            a.set_rule(m=2, max_level=None, base=3)
            a.camera.set_fov(50.0)
            a.camera.set_view_range(40.0)
            yield from st.press("home")
            yield from st.settle()
            d = diff(start["pic"], st.picture())
            return {"diff_to_start": round(d, 3), "ok": d < 2.0}

        # ---- 2D ------------------------------------------------------------------------------
        def to_2d():
            a.set_mode("2d")
            yield from st.settle(3)
            start["pic2"] = st.picture()
            spread = float(start["pic2"].std())
            return {"mode": a.mode, "spread": round(spread, 1), "ok": a.mode == "2d" and spread > 10}

        def wheel_100():
            cur = st.material_cursor()
            for _ in range(100):
                st.snap.mouse = st.to_mouse(cur)
                st.snap.wheel = 1.0
                yield
            yield from st.settle()
            tb = a.camera.table
            spread = float(st.picture().std())
            return {"depth": a.camera.depth, "covered": int(tb.covered), "rows": len(tb.w), "spread": round(spread, 1),
                    "ok": a.camera.depth >= 20 and tb.covered == 0 and spread > 5}

        def drag_2d(button, moves):
            def f():
                before = st.picture()
                yield from st.drag_path(button, moves)
                yield from st.settle()
                d = diff(before, st.picture())
                return {"change": round(d, 2), "ok": d > 0.5 and a.drag is None}
            return f

        def keys_2d():
            before = st.picture()
            yield from st.hold({"d"}, 0.0)
            yield from st.hold({"w"}, 0.0)
            yield from st.settle()
            d = diff(before, st.picture())
            return {"change": round(d, 2), "ok": d > 0.5}

        def go_home():
            yield from st.press("home")
            yield from st.settle()
            return {"depth": a.camera.depth, "ok": a.camera.depth == 0}

        def quality():
            yield from st.changed_by(lambda: setattr(a.style, "quality", 0.0))
            return {"supersample": a.style.supersample}    # the converged picture hardly changes

        def restore_2d():
            a.style = StyleSettings()
            a.set_rule(m=2, max_level=None, base=3)
            yield from st.press("home")
            yield from st.settle()
            d = diff(start["pic2"], st.picture())
            return {"diff_to_start": round(d, 3), "ok": d < 2.0}

        def deep_2d(min_depth=300):
            t0 = time.perf_counter()
            frames = 0
            worst = 0.0
            while a.camera.depth < min_depth and frames < 400:
                cur = st.material_cursor()
                st.snap.mouse = st.to_mouse(cur)
                st.snap.wheel = 30.0
                yield
                frames += 1
                worst = max(worst, a.frame_ms)
            yield from st.settle()
            tb = a.camera.table
            spread = float(st.picture().std())
            return {"depth": a.camera.depth, "frames": frames, "seconds": round(time.perf_counter() - t0, 1),
                    "worst_frame_ms": round(worst, 1), "rows": len(tb.w), "covered": int(tb.covered),
                    "spread": round(spread, 1),
                    "ok": a.camera.depth >= min_depth and tb.covered == 0 and spread > 5 and tb.dropped == 0}

        # ---- 4D ------------------------------------------------------------------------------
        def on_cube():
            cam = a.camera
            return not cam.overview() or abs(cam.h()) <= cam.offset_range() + 1e-9

        def to_4d():
            a.style = StyleSettings()
            a.set_mode("4d")
            yield from st.settle(3)
            cam = a.camera
            spread = float(st.picture().std())
            return {"mode": a.mode, "preset": cam.preset_name, "spread": round(spread, 1),
                    "ok": a.mode == "4d" and cam.preset_name == "diagonal" and cam.overview() and spread > 10}

        def preset_step(name):
            def f():
                before = st.picture()
                a.camera.preset(name)
                a.sigma_moving = True
                yield from st.settle()
                pic = st.picture()
                d = diff(before, pic)
                info = {"change": round(d, 2), "spread": round(float(pic.std()), 1)}
                ok = d > 0.5 and pic.std() > 5
                if name == "menger":                       # w = 1/4 is exactly the 3D sponge
                    info["diff_to_3d"] = round(diff(start["pic"], pic), 3)
                    ok = ok and info["diff_to_3d"] < 2.0
                return dict(info, ok=ok)
            return f

        def moves_4d(fn, what):
            def f():
                before = st.picture()
                cam = a.camera
                a0, h0 = cam.ana(), cam.h()
                yield from fn()
                yield from st.settle()
                d = diff(before, st.picture())
                turned = float(np.degrees(np.arccos(np.clip(a0 @ cam.ana(), -1.0, 1.0))))
                info = {"change": round(d, 2), "turned_deg": round(turned, 1), "h": round(cam.h(), 4),
                        "on_cube": on_cube()}
                moved = turned > 1.0 if what == "turn" else abs(cam.h() - h0) > 1e-4
                return dict(info, ok=d > 0.5 and moved and on_cube())
            return f

        def shift_drag():
            st.snap.shift = True
            yield from st.drag_path(0, [(15, -6)] * 8)
            st.snap.shift = False

        def shift_wheel():
            W, H = a.fb
            for _ in range(6):
                st.snap.mouse, st.snap.shift, st.snap.wheel = (W / 2.0, H / 2.0), True, 1.0
                yield
            st.snap.shift = False

        def slide_keys():
            yield from st.hold({"comma"}, 1.0)            # back down: Shift + wheel went up

        def turn_keys():
            for k in ("2", "4", "6"):
                yield from st.hold({k}, 0.4)

        def jogs():
            for i, j in ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)):
                a.camera.rotate_object(i, j, np.radians(12.0))
                a.sigma_moving = True
                yield

        def offset_end_to_end():
            yield from st.press("home")
            yield from st.settle()
            cam = a.camera
            H = cam.offset_range()
            bad = 0
            for k in range(41):
                cam.set_offset(-H + 2.0 * H * k / 40)
                a.sigma_moving = True
                bad += not on_cube()
                yield
            yield from st.settle()
            return {"H": round(H, 3), "h": round(cam.h(), 4), "off_cube": bad,
                    "ok": bad == 0 and abs(cam.h() - H) < 1e-9 and cam.overview()}

        def auto_step(attr):
            def f():
                yield from st.press("home")
                yield from st.settle()
                cam = a.camera
                setattr(cam, attr, True)
                t0 = time.perf_counter()
                prev = st.picture()
                frames = same = bad = 0
                worst = 0.0
                while time.perf_counter() - t0 < 2.0 or frames < 5:
                    yield
                    pic = st.picture()
                    d = diff(prev, pic)
                    same += d == 0.0
                    worst = max(worst, d)
                    bad += not on_cube()
                    prev = pic
                    frames += 1
                setattr(cam, attr, False)
                yield from st.settle()
                return {"frames": frames, "unchanged_frames": same, "largest_frame_change": round(worst, 2),
                        "off_cube": bad, "ok": same == 0 and bad == 0}
            return f

        def dive_4d():
            a.camera.preset("generic")
            a.sigma_moving = True
            yield from st.settle()
            W, H = a.fb
            frames = 0
            while a.camera.depth < 40 and frames < 400:
                st.snap.mouse = (W / 2.0 + 0.06 * W, H / 2.0 + 0.04 * H)
                st.snap.wheel = 2.0
                frames += 1
                yield
            yield from st.settle()
            cam = a.camera
            before = st.picture()
            cam.auto_slide = True                          # immersed auto slide: the motion rule
            for _ in range(20):
                yield
                assert cam.de > 0 and not cam.overview()
            cam.auto_slide = False
            yield from st.settle()
            d = diff(before, st.picture())
            spread = float(st.picture().std())
            return {"depth": cam.depth, "frames": frames, "slide_change": round(d, 2), "spread": round(spread, 1),
                    "ok": cam.depth >= 40 and cam.de > 0 and not cam.overview() and spread > 5 and d > 0.5}

        def home_4d():
            a.style = StyleSettings()                      # so that the 3D picture matches the start
            yield from st.press("home")
            yield from st.settle()
            cam = a.camera
            return {"preset": cam.preset_name, "overview": cam.overview(), "depth": cam.depth,
                    "ok": cam.preset_name == "generic" and cam.overview() and cam.depth == 0}

        # ---- window --------------------------------------------------------------------------
        def to_3d():
            a.set_mode("3d")
            yield from st.settle()
            d = diff(start["pic"], st.picture())
            return {"mode": a.mode, "diff_to_start": round(d, 3), "ok": a.mode == "3d" and d < 2.0}

        def toggle(key, attr):
            def f():
                was = getattr(a, attr)
                yield from st.press(key)
                yield
                now = getattr(a, attr)
                st.pending_shot = f"{st.current}_on"
                yield
                yield
                yield from st.press(key)
                yield
                return {"before": was, "after": now, "ok": now != was and getattr(a, attr) == was}
            return f

        def full_screen():
            W0, H0 = a.fb
            yield from st.press("f11")
            for _ in range(240):
                yield
                if a.fb != (W0, H0):
                    break
            big = a.fb
            yield from st.settle()
            st.pending_shot = "f11_on"
            yield
            yield from st.press("f11")
            for _ in range(240):
                yield
                if a.fb == (W0, H0):
                    break
            yield from st.settle()
            return {"full": big, "back": a.fb, "ok": big[0] * big[1] > W0 * H0 and a.fb == (W0, H0)
                    and not a.full_screen}

        def screenshot():
            a.last_screenshot = None
            yield from st.press("f12")
            for _ in range(3):
                yield
            p = a.last_screenshot
            ok = p is not None and Path(p).exists() and Path(p).stat().st_size > 1000
            return {"file": str(p) if p else None, "ok": ok}

        def resize():
            W0, H0 = a.fb
            hello_imgui.change_window_size((800, 500))
            for _ in range(240):
                yield
                if a.fb != (W0, H0):
                    break
            yield from st.settle()
            changed_size = a.fb != (W0, H0)
            spread = float(st.picture().std())
            return {"before": (W0, H0), "after": a.fb, "spread": round(spread, 1), "ok": changed_size and spread > 5}

        def panel_tab(tab):
            def f():
                a.settings.panel_open = True
                a.settings.panel_tab = tab
                for _ in range(4):
                    yield
                from . import panel
                return {"tab": panel.current_tab(a), "ok": panel.current_tab(a) == tab}
            return f

        def accent(name):
            def f():
                a.settings.accent = name
                for _ in range(3):
                    yield
                from . import theme
                from ..settings import ACCENTS
                return {"accent": name, "ok": tuple(theme.ACCENT) == ACCENTS[name]}
            return f

        def panel_closed():
            a.settings.panel_open = False
            for _ in range(3):
                yield
            st.pending_shot = "panel_closed_on"
            yield
            a.settings.panel_open = True
            a.settings.panel_tab = "explore"
            for _ in range(2):
                yield
            return {}

        def welcome_card():
            from . import hud
            a.settings.welcome_seen = False
            for _ in range(4):
                yield
            shown = hud.welcome_open()
            st.pending_shot = "welcome_card_on"
            yield
            a.settings.welcome_seen = True
            for _ in range(3):
                yield
            return {"shown": shown, "ok": shown and not hud.welcome_open()}

        def pad(**kw):
            from ..core.pad import PadState
            if a.gamepad is None:                   # no GLFW library found: a stand-in that reads fakes
                class _Stub:
                    name, error, fake = "", "", None

                    def poll(self):
                        return self.fake
                a.gamepad = _Stub()
            a.gamepad.fake = PadState.make(**kw)

        def pad_fly_3d():
            k0, rho0 = a.camera.key(), a.camera.rho()
            for _ in range(40):
                pad(ly=-1.0, rx=0.4)
                yield
            pad()
            yield from st.settle()
            cam = a.camera
            return {"rho_before": round(rho0, 4), "rho_after": round(cam.rho(), 4),
                    "ok": cam.key() != k0 and cam.rho() < rho0 and cam.de > 0}

        def pad_4d_layer():
            pad(pressed=("triangle",))               # next mode: 3D -> 4D
            yield
            pad()
            yield
            yield
            in4d = a.mode == "4d"
            a0 = a.camera.ana().copy()
            for _ in range(30):
                pad(pressed=("l1",), rx=1.0, ly=-0.6)
                yield
            pad()
            yield
            turned = not np.allclose(a.camera.ana(), a0)
            pad(pressed=("cross",))
            yield
            pad()
            yield
            auto = a.camera.auto_slide
            a.camera.auto_slide = False
            for _ in range(2):                       # 4D -> 2D -> 3D
                pad(pressed=("triangle",))
                yield
                pad()
                yield
            a.camera.reset()
            yield from st.settle()
            return {"in4d": in4d, "turned": turned, "auto_slide": auto,
                    "ok": in4d and turned and auto and a.mode == "3d"}

        def pad_tab():
            a.settings.panel_tab = "controller"
            for _ in range(4):
                yield
            st.pending_shot = "pad_tab_on"
            yield
            a.settings.panel_tab = "explore"
            yield
            if a.gamepad is not None:
                a.gamepad.fake = None if type(a.gamepad).__name__ == "_Stub" else a.gamepad.fake
            return {}

        S = [("startup", startup), ("drag_3d", drag_3d), ("right_drag_3d", right_drag_3d), ("wheel_30", wheel_30)]
        for name in ("levels", "axes", "clay"):
            S.append((f"style_{name}_3d", changed(set_style(style=name))))
        S += [("palette_ember_3d", changed(set_style(style="levels", palette="ember"))),
              ("light_background_3d", changed(set_style(background="light"))),
              ("fog_off", changed(set_style(fog=False))),
              ("occlusion_0", changed(set_style(occlusion=0.0))),
              ("quality_low_3d", changed(set_style(quality=0.0), need=0.0)),
              ("fov_70", changed(lambda: a.camera.set_fov(70.0))),
              ("view_distance_100", changed(lambda: a.camera.set_view_range(100.0), need=0.0)),
              ("m_1_3d", rule_step(m=1)),
              ("m_3_3d", rule_step(m=3)),
              ("max_level_1_3d", rule_step(m=2, max_level=1)),
              ("max_level_3_3d", rule_step(max_level=3)),
              ("vicsek_cross_3d", changed(lambda: a.set_rule(max_level=None, mask=masks.preset("Vicsek cross", 3)))),
              ("snowflake_3d", changed(lambda: a.set_rule(mask=masks.preset("Mosely snowflake", 3)))),
              ("piece_toggle_3d", piece_toggle(0)),
              ("tetrahedron_3d", changed(lambda: a.set_rule(m=2, base=2))),
              ("dive_tetrahedron_3d", dive_simplex(40)),
              ("tetrahedron_corner_3d", changed(lambda: a.set_rule(regular=False))),
              ("halving_3d", changed(lambda: a.set_rule(m=3))),
              ("restore_3d", restore_3d),
              ("keys_then_home", keys_then_home),
              ("dive_3d", dive),
              ("orbit_3d", orbit_3d),
              ("home_3d", go_home),
              ("mode_2d", to_2d),
              ("wheel_100", wheel_100),
              ("drag_2d", drag_2d(0, [(12, 6)] * 10)),
              ("right_drag_2d", drag_2d(1, [(-15, 10)] * 5)),
              ("keys_2d", keys_2d)]
        for name in ("levels", "clay"):
            S.append((f"style_{name}_2d", changed(set_style(style=name))))
        S += [("palette_ember_2d", changed(set_style(style="levels", palette="ember"))),
              ("inverted", changed(set_style(inverted=True))),
              ("quality_low_2d", quality),
              ("home_2d", go_home),
              # (the background shows only outside the square, so this step runs in the whole view)
              ("light_background_2d", changed(set_style(background="light"))),
              ("default_style_2d", changed(lambda: setattr(a, "style", StyleSettings()))),
              ("m_1_2d", changed(lambda: a.set_rule(m=1))),
              ("m_2_2d", changed(lambda: a.set_rule(m=2))),
              ("max_level_3_2d", changed(lambda: a.set_rule(max_level=3))),
              ("max_level_1_2d", changed(lambda: a.set_rule(max_level=1))),
              ("vicsek_saltire_2d", changed(lambda: a.set_rule(max_level=None, mask=masks.preset("Vicsek saltire", 2)))),
              ("piece_toggle_2d", piece_toggle(4)),
              ("triangle_2d", changed(lambda: a.set_rule(m=2, base=2))),
              ("deep_triangle_2d", lambda: deep_2d(400)),
              ("triangle_corner_2d", changed(lambda: a.set_rule(regular=False))),
              ("restore_2d", restore_2d),
              ("deep_2d", deep_2d),
              ("home_again_2d", go_home),
              ("mode_4d", to_4d)]
        for name in ("menger", "dust", "face diagonal", "cell diagonal", "generic", "diagonal"):
            S.append((f"preset_{name.replace(' ', '_')}", preset_step(name)))
        S += [("shift_drag_4d", moves_4d(shift_drag, "turn")),
              ("shift_wheel_4d", moves_4d(shift_wheel, "slide")),
              ("slide_keys_4d", moves_4d(slide_keys, "slide")),
              ("turn_keys_4d", moves_4d(turn_keys, "turn")),
              ("plane_jogs_4d", moves_4d(jogs, "turn")),
              ("offset_end_to_end", offset_end_to_end),
              ("auto_slide_4d", auto_step("auto_slide")),
              ("auto_turn_4d", auto_step("auto_turn")),
              ("tab_slice_4d", panel_tab("slice")),
              ("tab_look_4d", panel_tab("look")),
              ("tab_settings", panel_tab("settings")),
              ("accent_ice", accent("ice")),
              ("accent_gold", accent("gold")),
              ("tab_explore", panel_tab("explore")),
              ("corners_removed_4d", changed(lambda: a.set_rule(mask=masks.preset("Corners removed", 4)))),
              ("m_2_4d", changed(lambda: a.set_rule(m=2))),
              ("pentatope_4d", changed(lambda: a.set_rule(base=2))),
              ("dive_pentatope_4d", dive_simplex(30)),
              ("tab_slice_pentatope", panel_tab("slice")),
              ("tab_explore_pentatope", panel_tab("explore")),
              ("pentatope_corner_4d", changed(lambda: a.set_rule(regular=False))),
              ("sponge_4d", changed(lambda: a.set_rule(base=3))),
              ("style_wdepth_4d", changed(set_style(style="wdepth"))),
              ("style_axes_4d", changed(set_style(style="axes"))),
              ("dive_4d", dive_4d),
              ("home_4d", home_4d),
              ("mode_3d", to_3d),
              ("panel_closed", panel_closed),
              ("welcome_card", welcome_card),
              ("pad_fly_3d", pad_fly_3d),
              ("pad_4d_layer", pad_4d_layer),
              ("pad_tab", pad_tab),
              ("tab", toggle("tab", "ui_visible")),
              ("f1", toggle("f1", "show_help")),
              ("m_key", toggle("m", "show_inset")),
              ("f11", full_screen),
              ("f12", screenshot),
              ("resize", resize)]
        return S
