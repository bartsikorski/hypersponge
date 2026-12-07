"""The window: hello_imgui runner, input to camera, frame loop (design sections 15.4, 16.4)."""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import moderngl
from imgui_bundle import hello_imgui, imgui

from .. import __version__
from .. import settings as settings_io
from ..core.camera import Camera2D, CameraND
from ..core.pad import PadInput, pad_controls, pad_motion
from ..core import rule as rule_io
from ..core.rule import Rule
from ..render.context import GL_REQUIRE, describe
from ..render.renderer import Renderer
from ..render.styles import STYLES, StyleSettings, styles_for

MODE_LABELS = {"2d": "2D carpet", "3d": "3D sponge", "4d": "4D sponge"}
AVAILABLE = ("2d", "3d", "4d")
ROLL_SPEED = math.radians(90.0)     # Q and E, per second
TURN_SPEED = math.radians(45.0)     # 4D: keys 1 to 6, per second
SLIDE_KEYS = 4.0                    # 4D: comma and period count as this many slide notches per second
TURN_KEYS = (("1", "2", 0), ("3", "4", 1), ("5", "6", 2))   # (minus, plus, camera axis turned into ana)


@dataclass
class InputSnapshot:
    """What the explorer needs from the input devices for one frame."""
    mouse: tuple = (0.0, 0.0)                    # framebuffer pixels, y down
    down: tuple = (False, False, False)
    clicked: tuple = (False, False, False)
    wheel: float = 0.0
    wheel_h: float = 0.0                         # some systems turn Shift + wheel into this
    keys: set = field(default_factory=set)       # held keys (names)
    pressed: set = field(default_factory=set)    # keys pressed this frame
    shift: bool = False
    ctrl: bool = False
    ui_mouse: bool = False                       # the mouse is over the interface
    typing: bool = False                         # a text field has the keyboard


KEYMAP = {"w": imgui.Key.w, "a": imgui.Key.a, "s": imgui.Key.s, "d": imgui.Key.d, "r": imgui.Key.r,
          "f": imgui.Key.f, "q": imgui.Key.q, "e": imgui.Key.e, "m": imgui.Key.m, "home": imgui.Key.home,
          "tab": imgui.Key.tab, "f1": imgui.Key.f1, "f11": imgui.Key.f11, "f12": imgui.Key.f12,
          "comma": imgui.Key.comma, "period": imgui.Key.period,
          "1": imgui.Key._1, "2": imgui.Key._2, "3": imgui.Key._3, "4": imgui.Key._4, "5": imgui.Key._5,
          "6": imgui.Key._6}


def read_input(fb_scale) -> InputSnapshot:
    io = imgui.get_io()
    sx, sy = fb_scale
    mp = io.mouse_pos
    snap = InputSnapshot()
    snap.mouse = (mp.x * sx, mp.y * sy)
    snap.down = tuple(bool(io.mouse_down[i]) for i in range(3))
    snap.clicked = tuple(bool(imgui.is_mouse_clicked(i)) for i in range(3))
    snap.wheel = float(io.mouse_wheel)
    snap.wheel_h = float(io.mouse_wheel_h)
    snap.keys = {n for n, k in KEYMAP.items() if imgui.is_key_down(k)}
    snap.pressed = {n for n, k in KEYMAP.items() if imgui.is_key_pressed(k, False)}
    snap.shift = bool(io.key_shift)
    snap.ctrl = bool(io.key_ctrl)
    snap.ui_mouse = bool(io.want_capture_mouse)
    snap.typing = bool(io.want_text_input)
    return snap


class App:
    def __init__(self, mode: str | None = "3d", size=(1600, 900), selftest: str | None = None,
                 settings: settings_io.Settings | None = None):
        # the scripted test runs with the defaults and leaves the user's settings file alone
        if settings is None:
            settings = settings_io.Settings(welcome_seen=True) if selftest else settings_io.load()
        self.settings = settings
        self.version = __version__
        self.gl_name = None
        self.mode = mode if mode is not None else settings.mode
        self.window_size = tuple(size)
        self.style = StyleSettings()
        self.cams = {"2d": Camera2D(Rule(2, 2), *size), "3d": CameraND(Rule(3, 2), *size),
                     "4d": CameraND(Rule(4, 2), *size)}
        self.moving = False              # the view changed this frame (the HUD's reticle)
        self.gamepad = None              # ui.gamepad.Gamepad, made in post_init (needs the window's GLFW)
        self.pad_prev = None             # the controller's buttons last frame
        self.pad_name = ""
        self.pad_active = False
        self.sigma_moving = False        # 3D and 4D: the scene scale is still settling after a move
        self.ui_visible = True
        self.show_help = False
        self.show_inset = settings.show_inset
        self.full_screen = False
        self.fb = (0, 0)
        self.fb_scale = (1.0, 1.0)
        self.fps = 60.0
        self.frame_ms = 0.0
        self.longest_frame_ms = 0.0
        self.last_time = time.perf_counter()
        self.drag = None                 # {"button": b, "last": (x, y), "grab": g} while a drag lasts
        self.hint = True                 # first-run hint until the first drag or wheel
        self.notice = ("", 0.0)          # (text, shown until)
        self.screenshot_dir = Path(os.environ.get("HYPERSPONGE_SHOTS") or Path.cwd())
        self.screenshot_request = False
        self.last_screenshot = None
        self.errors = []
        self.ctx = self.renderer = None
        self.selftest = None
        self.apply_settings()
        if selftest:
            from .selftest import SelfTest
            self.selftest = SelfTest(self, selftest)

    # ---- settings ----------------------------------------------------------------------------
    def apply_settings(self) -> None:
        """Take the saved settings into the explorer (startup and Reset all settings)."""
        s = self.settings
        self.show_inset = s.show_inset
        st = StyleSettings()
        for k, v in (s.style or {}).items():
            if hasattr(st, k) and isinstance(v, type(getattr(st, k))):
                setattr(st, k, v)
        if st.style not in STYLES:
            st.style = "sponge"
        st.occlusion = min(1.0, max(0.0, float(st.occlusion)))
        st.quality = min(1.0, max(0.0, float(st.quality)))
        if st.palette not in ("pastel", "ember", "ice"):
            st.palette = "pastel"
        if st.background not in ("dark", "light"):
            st.background = "dark"
        self.style = st
        self.set_fov(s.fov)
        self.set_view_range(s.view_range)
        for mode, cam in self.cams.items():
            saved = s.shapes.get(mode)
            r = rule_io.from_dict(cam.rule.n, saved) if saved else Rule(cam.rule.n, 2)
            if r != cam.rule:
                cam.set_rule(r)
        if self.style.style not in styles_for(self.mode):
            self.style.style = "sponge"

    def collect_settings(self) -> settings_io.Settings:
        """The settings as they stand now, for saving."""
        from dataclasses import asdict
        s = self.settings
        s.mode = self.mode
        s.show_inset = bool(self.show_inset)
        s.style = asdict(self.style)
        s.fov = float(self.cams["3d"].fov)
        s.view_range = float(self.cams["3d"].view_range)
        s.shapes = {mode: rule_io.to_dict(cam.rule) for mode, cam in self.cams.items()}
        return s.clean()

    def save_settings(self) -> bool:
        if self.selftest is not None:
            return False
        return settings_io.save(self.collect_settings())

    def reset_settings(self) -> None:
        keep_welcome = True
        self.settings = settings_io.Settings(welcome_seen=keep_welcome)
        self.apply_settings()
        self.notify("settings reset to the defaults")

    def set_fov(self, fov: float) -> None:
        """Field of view of the 3D and 4D cameras (they share it)."""
        for cam in (self.cams["3d"], self.cams["4d"]):
            cam.set_fov(float(fov))
        self.sigma_moving = self.mode != "2d"

    def set_view_range(self, view_range: float) -> None:
        for cam in (self.cams["3d"], self.cams["4d"]):
            cam.set_view_range(float(view_range))
        self.sigma_moving = self.mode != "2d"

    # ---- state -------------------------------------------------------------------------------
    @property
    def camera(self):
        return self.cams[self.mode]

    @property
    def rule(self) -> Rule:
        return self.camera.rule

    def set_rule(self, m: int | None = None, max_level="keep", mask="keep", base="keep", regular="keep") -> None:
        """Change the shape: m (back to the m rule), the max level, the kept pieces (a tuple of
        3^n 0/1 values, design 26), the family (base 3 sponges, base 2 simplices, design 27) or the
        simplex's form (regular or corner, design 28).  A simplex keeps its form; one that comes
        from another shape starts regular."""
        r = self.rule
        if m is not None and mask == "keep":
            mask = None
        if mask not in ("keep", None) and base == "keep":
            base = 3
        b = r.base if base == "keep" else int(base)
        mk = r.mask if mask == "keep" else mask
        if b == 2:
            mk = None
        m_new = r.m if m is None else int(m)
        if b == 2:
            m_new = max(m_new, 2)
        reg = (r.regular if r.simplex else True) if regular == "keep" else bool(regular)
        new = Rule(r.n, m_new, r.max_level if max_level == "keep" else max_level, mk, b, reg)
        if new != r:
            self.camera.set_rule(new)
            self.sigma_moving = self.camera.mode != "2d"

    def set_mode(self, mode: str) -> None:
        if mode in AVAILABLE and mode in self.cams:
            self.mode = mode
            self.sigma_moving = mode != "2d"
            if self.style.style not in styles_for(mode):
                self.style.style = "sponge"
            self.drag = None

    def notify(self, text: str, seconds: float = 4.0) -> None:
        self.notice = (text, time.perf_counter() + seconds)

    def internal_error(self, where: str) -> None:
        """Log an unexpected exception once, tell the user briefly, keep running."""
        tb = traceback.format_exc()
        self.errors.append((where, tb[-3000:]))
        print(f"[hypersponge] error in {where}:\n{tb}", flush=True)
        self.notify(f"internal error in {where} (details in the console)")

    # ---- hello_imgui callbacks ---------------------------------------------------------------
    def post_init(self):
        self.ctx = moderngl.create_context(require=GL_REQUIRE)
        self.renderer = Renderer(self.ctx)
        self.gl_name = describe(self.ctx)
        print(f"[hypersponge] OpenGL: {self.gl_name}", flush=True)
        try:
            from .gamepad import Gamepad
            self.gamepad = Gamepad(mappings=settings_io.config_dir() / "gamecontrollerdb.txt")
            if self.gamepad.lib is not None and not self.gamepad.same_instance_as(
                    hello_imgui.get_glfw_window_address()):
                print("[hypersponge] controller: the GLFW library found is not the window's", flush=True)
                self.gamepad.error = "the GLFW library found is not the window's"
        except Exception as e:
            print(f"[hypersponge] controller support off: {e}", flush=True)
            self.gamepad = None

    def before_exit(self):
        self.save_settings()

    def setup_imgui_config(self):
        io = imgui.get_io()
        io.config_flags &= ~imgui.ConfigFlags_.nav_enable_keyboard.value
        io.config_windows_move_from_title_bar_only = True
        io.config_error_recovery = True
        io.config_error_recovery_enable_assert = False
        io.config_error_recovery_enable_tooltip = False
        io.config_error_recovery_enable_debug_log = True

    def custom_background(self):
        try:
            self._frame()
        except Exception:
            self.internal_error("render")
        finally:
            if self.ctx is not None:
                self.ctx.screen.use()

    def show_gui(self):
        try:
            from . import hud
            hud.draw(self)
        except Exception:
            self.internal_error("interface")

    def before_swap(self):
        if self.selftest is not None:
            self.selftest.before_swap()

    # ---- frame -------------------------------------------------------------------------------
    def _frame(self):
        io = imgui.get_io()
        sc = io.display_framebuffer_scale
        self.fb_scale = (sc.x or 1.0, sc.y or 1.0)
        W = int(io.display_size.x * self.fb_scale[0])
        H = int(io.display_size.y * self.fb_scale[1])
        if W < 16 or H < 16:
            return
        self.fb = (W, H)
        for cam in self.cams.values():
            cam.resize(W, H)
        now = time.perf_counter()
        dt = min(0.1, now - self.last_time)
        self.last_time = now
        self.fps = 0.9 * self.fps + 0.1 / max(dt, 1e-4)
        inp = self.selftest.input() if self.selftest else read_input(self.fb_scale)
        self.handle_input(inp, dt)
        if self.camera.mode == "4d" and self.camera.step_auto(dt):
            self.sigma_moving = True
        if self.sigma_moving and self.camera.mode != "2d":
            self.sigma_moving = self.camera.update_sigma(dt)
        self.renderer.frame(self.camera, self.style)
        self.renderer.present(self.ctx.screen, (0, 0, W, H))
        if self.screenshot_request:
            self.screenshot_request = False
            self.save_screenshot()
        self.frame_ms = (time.perf_counter() - now) * 1000.0
        self.longest_frame_ms = max(self.longest_frame_ms, self.frame_ms)
        if self.selftest is not None:
            self.selftest.after_frame()
        else:
            # nothing left to draw and no key held: let hello_imgui wait for input
            auto = self.camera.mode == "4d" and (self.camera.auto_slide or self.camera.auto_turn)
            quiet = (self.renderer.complete and not inp.keys and self.drag is None and not self.sigma_moving
                     and not auto and not self.pad_active)
            try:
                hello_imgui.get_runner_params().fps_idling.enable_idling = quiet
            except Exception:
                pass

    def handle_input(self, inp: InputSnapshot, dt: float) -> None:
        cam = self.camera
        W, H = self.fb
        key0 = cam.key()
        if not inp.typing:
            p = inp.pressed
            if "tab" in p:
                self.ui_visible = not self.ui_visible
            if "f1" in p:
                self.show_help = not self.show_help
            if "m" in p:
                self.show_inset = not self.show_inset
            if "f11" in p:
                self.toggle_full_screen()
            if "f12" in p:
                self.screenshot_request = True
            if "home" in p:
                cam.reset()
        mx, my = inp.mouse
        cursor = (mx - W / 2.0, H / 2.0 - my)
        if self.drag is None and not inp.ui_mouse:
            for b in (0, 1, 2):
                if inp.clicked[b]:
                    self.drag = {"button": b, "last": (mx, my), "grab": None, "pivot": None,
                                 "orbit": b == 2 or (b == 0 and inp.ctrl and not inp.shift)}
                    if b == 1 and cam.mode != "2d":
                        self.drag["grab"] = cam.grab(cursor)
                    if self.drag["orbit"] and cam.mode != "2d":
                        self.drag["pivot"] = cam.orbit_pivot(cursor)
                        self.drag["at"] = (mx, my)
                    break
        if self.drag is not None:
            b = self.drag["button"]
            if inp.down[b]:
                lx, ly = self.drag["last"]
                dx, dy = mx - lx, my - ly
                if dx or dy:
                    if cam.mode == "2d":
                        cam.pan(dx, -dy)
                    elif self.drag["orbit"]:
                        cam.orbit(dx, -dy, self.drag["pivot"])
                    elif b == 0 and inp.shift and cam.mode == "4d":
                        cam.drag_turn(dx, -dy)
                    elif b == 0:
                        cam.drag_rotate(dx, -dy)
                    else:
                        cam.pan(dx, -dy, self.drag["grab"])
                    self.hint = False
                self.drag["last"] = (mx, my)
            else:
                self.drag = None
        slide = cam.mode == "4d" and inp.shift
        wheel = inp.wheel or (inp.wheel_h if slide else 0.0)
        if wheel and not inp.ui_mouse:
            if cam.mode == "2d":
                cam.zoom(wheel, cursor)
            elif slide:
                cam.slide(wheel)
            else:
                cam.wheel(wheel, cam.cursor_dir(cursor))
            self.hint = False
        if not inp.typing:
            k = inp.keys
            vx = ("d" in k) - ("a" in k)
            vy = ("w" in k) - ("s" in k)
            if cam.mode == "2d":
                if vx or vy:
                    cam.fly(vx, vy, dt, inp.shift)
            else:
                vz = vy
                vy = ("r" in k) - ("f" in k)
                if vx or vy or vz:
                    cam.fly((vx, vy, vz), dt, inp.shift)
                roll = ("q" in k) - ("e" in k)
                if roll:
                    cam.roll(roll * ROLL_SPEED * dt)
                if cam.mode == "4d":
                    notches = ("period" in k) - ("comma" in k)
                    if notches:
                        cam.slide(notches * SLIDE_KEYS * dt)
                    for minus, plus, axis in TURN_KEYS:
                        turn = (plus in k) - (minus in k)
                        if turn:
                            cam.rotate(axis, 3, turn * TURN_SPEED * dt)
        pad = self.read_pad()
        if pad is not None:
            self.handle_pad(pad, dt)
        if self.camera is not cam:                # a controller button changed the mode
            cam = self.camera
            self.moving = True
        else:
            self.moving = cam.key() != key0
        if cam.mode != "2d" and self.moving:
            self.sigma_moving = True

    # ---- game controller -----------------------------------------------------------------------
    def read_pad(self) -> PadInput | None:
        g, s = self.gamepad, self.settings
        if g is None or not s.pad_enabled:
            self.pad_active = False
            return None
        st = g.poll()
        if g.name != self.pad_name:
            if g.name:
                self.notify(f"controller connected: {g.name} (F1 lists the buttons)")
            elif self.pad_name:
                self.notify("controller disconnected")
            self.pad_name = g.name
        pi = pad_controls(st, self.pad_prev, s.pad_deadzone, s.pad_invert_look, s.pad_invert_zoom)
        self.pad_prev = st.buttons if st is not None else None
        self.pad_active = pi.active
        return pi if st is not None else None

    def handle_pad(self, pi: PadInput, dt: float) -> None:
        """Sticks and triggers move the camera through its own safe moves; buttons do the common
        actions (design section 24)."""
        cam = self.camera
        m = pad_motion(pi, cam.mode, dt, self.settings.pad_speed)
        if cam.mode == "2d":
            if m.pan2d != (0.0, 0.0):
                cam.fly(m.pan2d[0], m.pan2d[1], 1.0)
            if m.wheel:
                cam.zoom(m.wheel, (0.0, 0.0))
        else:
            if m.fly_scale > 0:
                cam.fly(m.fly, m.fly_scale)
            if m.turn != (0.0, 0.0):
                # overview: the object turns the way the stick points, like a drag; inside: look that way
                s = 1.0 if cam.overview() else -1.0
                cam.drag_rotate(s * m.turn[0], s * m.turn[1], 1.0)
            if m.roll:
                cam.roll(m.roll)
            if m.wheel:
                cam.wheel(m.wheel, (0.0, 0.0, 1.0))
            if cam.mode == "4d":
                if m.slide:
                    cam.slide(m.slide)
                for axis, a in enumerate(m.turn4d):
                    if a:
                        cam.rotate(axis, 3, a)
        if pi.active:
            self.hint = False
        p = pi.pressed
        if "cross" in p and cam.mode == "4d":
            cam.auto_slide = not cam.auto_slide
            self.notify("auto slide " + ("on" if cam.auto_slide else "off"))
        if "circle" in p and cam.mode == "4d":
            names = list(cam.presets)
            i = names.index(cam.preset_name) if cam.preset_name in names else -1
            cam.preset(names[(i + 1) % len(names)])
            self.notify(f"{cam.preset_name} slice")
        if "square" in p:
            names = styles_for(self.mode)
            i = names.index(self.style.style) if self.style.style in names else -1
            self.style.style = names[(i + 1) % len(names)]
            self.notify(f"style: {self.style.style}")
        if "l3" in p:
            cam.reset()
        if "r3" in p:
            self.show_inset = not self.show_inset
        if "options" in p:
            self.ui_visible = not self.ui_visible
        if "create" in p:
            self.screenshot_request = True
        if "ps" in p:
            self.show_help = not self.show_help
        if "triangle" in p:
            order = ("2d", "3d", "4d")
            self.set_mode(order[(order.index(self.mode) + 1) % 3])
            self.notify(MODE_LABELS[self.mode])

    def toggle_full_screen(self) -> None:
        if not self.full_screen:
            self.window_size = tuple(int(v) for v in imgui.get_io().display_size)
            hello_imgui.use_window_full_monitor_work_area()
        else:
            hello_imgui.change_window_size(self.window_size)
        self.full_screen = not self.full_screen

    def save_screenshot(self) -> Path | None:
        from PIL import Image
        name = datetime.now().strftime("hypersponge_%Y%m%d_%H%M%S.png")
        path = Path(self.screenshot_dir) / name
        try:
            Image.fromarray(self.renderer.picture()).save(path)
        except Exception as e:
            self.notify(f"could not save the picture: {e}")
            return None
        self.last_screenshot = path
        self.notify(f"saved {path}")
        return path


def run_app(mode: str | None = None, size=(1600, 900), selftest: str | None = None) -> int:
    from . import theme
    app = App(mode, size, selftest)
    if theme.ASSETS.exists():
        hello_imgui.set_assets_folder(str(theme.ASSETS))
    rp = hello_imgui.RunnerParams()
    if app.settings.ui_scale > 0 and not selftest:
        rp.dpi_aware_params.dpi_window_size_factor = app.settings.ui_scale
    rp.app_window_params.window_title = "Hypersponge"
    rp.app_window_params.window_geometry.size = tuple(size)
    rp.app_window_params.restore_previous_geometry = not selftest
    rp.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
    gl = hello_imgui.OpenGlOptions()
    gl.major_version = 3
    gl.minor_version = 3
    gl.use_core_profile = True
    gl.glsl_version = "#version 330"
    rp.renderer_backend_options.open_gl_options = gl
    rp.fps_idling.enable_idling = False
    rp.ini_folder_type = hello_imgui.IniFolderType.app_user_config_folder
    rp.ini_filename = "hypersponge/imgui.ini"
    if selftest:
        rp.ini_disable = True
    rp.callbacks.post_init = app.post_init
    rp.callbacks.custom_background = app.custom_background
    rp.callbacks.show_gui = app.show_gui
    rp.callbacks.before_swap = app.before_swap
    rp.callbacks.setup_imgui_config = app.setup_imgui_config
    rp.callbacks.before_exit = app.before_exit
    rp.callbacks.setup_imgui_style = lambda: theme.setup_style(settings_io.ACCENTS[app.settings.accent])
    rp.callbacks.default_icon_font = hello_imgui.DefaultIconFont.font_awesome6
    rp.callbacks.load_additional_fonts = theme.load_fonts
    hello_imgui.run(rp)
    if selftest:
        try:
            rep = json.loads(Path(selftest).read_text(encoding="utf-8"))
        except Exception:
            return 1
        return 0 if rep.get("passed") else 1
    return 0
