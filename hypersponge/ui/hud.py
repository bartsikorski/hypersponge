"""The heads-up display (design section 23), after mandelscope's Cinematic HUD: the picture fills
the window; the wordmark and picture status sit top left, an icon row top right, the side panel
on the right, the depth readout bottom left, the inset map and frame figures bottom right, and
short messages top centre."""
from __future__ import annotations

import math
import time

from imgui_bundle import icons_fontawesome_6 as fa
from imgui_bundle import imgui

from . import help as help_window
from . import inset, panel, theme
from .theme import V2, V4, c32, put, white

FIXED = (imgui.WindowFlags_.no_title_bar | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_move
         | imgui.WindowFlags_.no_collapse | imgui.WindowFlags_.no_saved_settings
         | imgui.WindowFlags_.no_bring_to_front_on_focus)
PANEL_W = 340.0                   # side panel width, interface pixels at scale 1
EDGE = 40.0                       # readouts' distance from the window's edges
_state = {"welcome_open": False}


def draw(app) -> None:
    S = theme.update_scale()
    theme.apply_accent(app.settings.accent)
    io = imgui.get_io()
    W, H = io.display_size.x, io.display_size.y
    f = theme.font("ui")
    if f is not None:
        imgui.push_font(f, 14.5 * S)
    try:
        if app.ui_visible:
            overlay(app, W, H)
            icon_row(app, W)
            if app.settings.panel_open and not app.show_help:
                side_panel(app, W, H)
        if app.show_inset:
            inset.draw_inset(app)
        toasts(app, W)
        if app.show_help:
            help_window.draw_help(app)
        welcome(app, W, H)
    finally:
        if f is not None:
            imgui.pop_font()
    return S


# ---- readouts ------------------------------------------------------------------------------------
def place_text(app) -> str:
    """'4D MENGER SPONGE · DIAGONAL SLICE': the shape, and in 4D the last preset slice."""
    r = app.rule
    name = r.name().upper()
    if app.mode != "4d" and name.startswith("4D "):
        name = name[3:]
    if app.mode == "4d" and not name.startswith("4D"):
        name = "4D " + name
    elif app.mode == "3d" and r.n == 3:
        name = "3D " + name if not name.startswith("3D") else name
    if r.max_level is not None:
        name += f" · LEVEL {r.max_level}"
    cam = app.camera
    if app.mode == "4d" and cam.preset_name:
        name += f" · {panel.PRESET_LABELS.get(cam.preset_name, cam.preset_name).upper().rstrip('.')} SLICE"
    return name


def picture_status(app) -> tuple:
    """(text, progress 0..1, busy)."""
    r = app.renderer
    if r is None:
        return "STARTING", 0.0, True
    if r.bands > 1:
        return f"SLOW FRAMES · {r.bands} BANDS", r.samples / max(1, r.max_samples), True
    if not r.complete:
        return f"SAMPLE {r.samples}/{r.max_samples}", r.samples / max(1, r.max_samples), True
    return "READY", 1.0, False


def ruler_max(depth: float) -> float:
    for m in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        if depth <= m:
            return float(m)
    return float(10 ** math.ceil(math.log10(depth)))


def chips(app) -> list:
    cam = app.camera
    out = []
    if cam.mode != "2d":
        out.append("OVERVIEW" if cam.overview() else "INSIDE")
    r = app.rule
    out.append(f"RULE m = {r.m}" + (" · HALVES" if r.base == 2 else "") if r.mask is None
               else f"GRID {r.kept_cells()}/{3 ** r.n}")
    out.append(f"{app.fps:.0f} FPS")
    if app.pad_name:
        out.append("CONTROLLER")
    return out


def perf_lines(app) -> list:
    r = app.renderer
    lines = []
    if r is not None:
        lines.append(f"FRAME {app.frame_ms:.1f} MS · SCALE {r.scale:.2f} · ROWS {len(app.camera.table.w)}")
    lines.append(gpu_short(app.gl_name))
    return lines


def gpu_short(name: str | None) -> str:
    n = (name or "?").split("|")[0].strip()
    if "llvmpipe" in n.lower():
        return "SOFTWARE OPENGL (LLVMPIPE)"
    n = n.split("/")[0]
    for p in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "Intel(R) "):
        if n.startswith(p):
            n = n[len(p):]
    return n.upper()


def hint_text(app) -> str:
    if app.mode == "2d":
        return "DRAG TO PAN · WHEEL TO ZOOM · F1 FOR HELP"
    if app.mode == "4d":
        return "DRAG TO TURN · WHEEL TO ZOOM · SHIFT TURNS AND SLIDES THE SLICE · F1 FOR HELP"
    return "DRAG TO TURN · WHEEL TO ZOOM · F1 FOR HELP"


def overlay(app, W, H) -> None:
    S = theme.S
    dl = imgui.get_background_draw_list()
    A = theme.acc32()
    sb = theme.font("semibold")
    mono, light = theme.font("mono"), theme.font("mono_light")
    medium = theme.font("mono_medium") or mono
    # scrims keep the readouts legible over the bright sponge
    dl.add_rect_filled_multi_color(V2(0, 0), V2(W, 130 * S), c32(0, 0, 0, 0.55), c32(0, 0, 0, 0.55),
                                   c32(0, 0, 0, 0.0), c32(0, 0, 0, 0.0))
    dl.add_rect_filled_multi_color(V2(0, H - 210 * S), V2(W, H), c32(0, 0, 0, 0.0), c32(0, 0, 0, 0.0),
                                   c32(0, 0, 0, 0.6), c32(0, 0, 0, 0.6))
    # wordmark, place, picture status (top left)
    x, y = EDGE * S, 30 * S
    dl.add_circle_filled(V2(x + 3 * S, y + 6.5 * S), 3 * S, A)
    x += 20 * S
    x += put(dl, sb, 12, V2(x, y), white(0.96), "HYPERSPONGE", 0.32) + 14 * S
    dl.add_line(V2(x, y + 1 * S), V2(x, y + 14 * S), white(0.35), 1.0)
    x += 14 * S
    put(dl, mono, 12, V2(x, y), white(0.82), place_text(app), 0.08)
    text, prog, busy = picture_status(app)
    y2 = 56 * S
    put(dl, medium, 10, V2(60 * S, y2), A if busy else white(0.6), text, 0.16)
    bw = 120 * S
    dl.add_rect_filled(V2(60 * S, y2 + 17 * S), V2(60 * S + bw, y2 + 19 * S), white(0.18))
    dl.add_rect_filled(V2(60 * S, y2 + 17 * S), V2(60 * S + bw * max(0.0, min(1.0, prog)), y2 + 19 * S),
                       A if busy else white(0.5))
    # depth, ruler and chips (bottom left)
    E = app.camera.depth
    x0, y0 = EDGE * S, H - 150 * S
    if app.hint and app.settings.show_hints:
        put(dl, medium, 10, V2(x0, y0 - 26 * S), A, hint_text(app), 0.14)
    put(dl, sb, 10, V2(x0, y0), white(0.78), "DEPTH", 0.32)
    base = app.rule.base
    w3 = put(dl, light, 46, V2(x0, y0 + 18 * S), white(0.97), str(base))
    we = put(dl, light, 22, V2(x0 + w3 + 3 * S, y0 + 18 * S), white(0.97), f"-{E}" if E else "0")
    ten = f"≈ 10^-{E * math.log10(base):.1f}" if E else "WHOLE SHAPE"
    put(dl, mono, 12, V2(x0 + w3 + we + 16 * S, y0 + 46 * S), white(0.7), ten, 0.06)
    rw, ry = min(420 * S, W * 0.4), y0 + 84 * S
    m = ruler_max(max(1.0, E))
    frac = min(1.0, E / m)
    dl.add_line(V2(x0, ry), V2(x0 + rw, ry), white(0.3), 1.0)
    dl.add_line(V2(x0, ry), V2(x0 + rw * frac, ry), A, 1.0)
    for k in range(11):
        tx = x0 + rw * k / 10
        major = k in (0, 5, 10)
        dl.add_line(V2(tx, ry - (4 if major else 2) * S), V2(tx, ry + (5 if major else 3) * S),
                    white(0.55 if major else 0.4), 1.0)
    dl.add_circle_filled(V2(x0 + rw * frac, ry), 3.5 * S, A)
    put(dl, mono, 9, V2(x0, ry + 9 * S), white(0.55), "0", 0.12)
    lbl = f"DEPTH · POWERS OF {base}"
    put(dl, mono, 9, V2(x0 + rw / 2 - theme.spaced_w(mono, 9, lbl, 0.12) / 2, ry + 9 * S), white(0.55), lbl, 0.12)
    ms = f"{m:g}"
    put(dl, mono, 9, V2(x0 + rw - theme.spaced_w(mono, 9, ms, 0.12), ry + 9 * S), white(0.55), ms, 0.12)
    cx = x0
    for t in chips(app):
        cx += put(dl, mono, 12, V2(cx, ry + 28 * S), white(0.86), t, 0.04) + 22 * S
    for t in panel.warnings(app):
        cx += put(dl, mono, 12, V2(cx, ry + 28 * S), c32(*panel.ORANGE), t, 0.04) + 22 * S
    # frame figures, left of the inset map (bottom right)
    right = W - EDGE * S - ((inset.BOX + 16) * S if app.show_inset else 0)
    lines = perf_lines(app)
    yy = H - 32 * S - 18 * S * len(lines)
    for t in lines:
        w = theme.spaced_w(mono, 10, t, 0.14)
        put(dl, mono, 10, V2(right - w, yy), white(0.72), t, 0.14)
        yy += 18 * S
    # a small reticle at the centre while the view moves
    if app.moving:
        cx, cy, g, L, col = W / 2, H / 2, 6 * S, 7 * S, white(0.55)
        dl.add_line(V2(cx - g - L, cy), V2(cx - g, cy), col, 1.0)
        dl.add_line(V2(cx + g, cy), V2(cx + g + L, cy), col, 1.0)
        dl.add_line(V2(cx, cy - g - L), V2(cx, cy - g), col, 1.0)
        dl.add_line(V2(cx, cy + g), V2(cx, cy + g + L), col, 1.0)
    # orbit about a point (Ctrl + drag or middle-drag, immersed): a small ring marks the pivot
    d = app.drag
    if d is not None and d.get("pivot") is not None and d.get("at") is not None:
        sx, sy = app.fb_scale
        px, py = d["at"][0] / sx, d["at"][1] / sy
        dl.add_circle(V2(px, py), 9 * S, A, 24, 1.5)
        dl.add_circle_filled(V2(px, py), 2 * S, A, 12)
    # picture progress along the bottom edge
    dl.add_rect_filled(V2(0, H - 2 * S), V2(W, H), white(0.12))
    dl.add_rect_filled(V2(0, H - 2 * S), V2(W * max(0.0, min(1.0, prog)), H), A if busy else theme.acc32(0.45))


# ---- icon row (top right) ------------------------------------------------------------------------
def icon_row(app, W) -> None:
    S = theme.S
    from .app import MODE_LABELS
    imgui.set_next_window_pos(V2(W - 30 * S, 18 * S), imgui.Cond_.always, V2(1.0, 0.0))
    imgui.push_style_var(imgui.StyleVar_.window_padding, V2(4 * S, 2 * S))
    imgui.push_style_var(imgui.StyleVar_.item_spacing, V2(0, 0))
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
    imgui.begin("##iconrow", None, FIXED | imgui.WindowFlags_.no_background | imgui.WindowFlags_.no_scrollbar
                | imgui.WindowFlags_.always_auto_resize)
    for i, mode in enumerate(panel.MODE_ORDER):
        if i:
            imgui.same_line()
        if theme.ghost(panel.MODE_SHORT[mode], MODE_LABELS[mode], app.mode == mode):
            app.set_mode(mode)
    theme.bar_sep()
    if theme.ghost(fa.ICON_FA_HOUSE, "Reset the view (Home)"):
        app.camera.reset()
    imgui.same_line()
    if theme.ghost(fa.ICON_FA_CAMERA, "Save the picture (F12)"):
        app.screenshot_request = True
    imgui.same_line()
    if theme.ghost(fa.ICON_FA_COMPRESS if app.full_screen else fa.ICON_FA_EXPAND,
                   "Leave full screen (F11)" if app.full_screen else "Full screen (F11)", app.full_screen):
        app.toggle_full_screen()
    imgui.same_line()
    if theme.ghost(fa.ICON_FA_MAP, "Inset map (M)", app.show_inset):
        app.show_inset = not app.show_inset
    theme.bar_sep()
    if theme.ghost(fa.ICON_FA_TABLE_COLUMNS, "Side panel (Tab hides everything)", app.settings.panel_open):
        app.settings.panel_open = not app.settings.panel_open
    imgui.same_line()
    if theme.ghost(fa.ICON_FA_KEYBOARD, "Keys, mouse and controller (F1)", app.show_help):
        app.show_help = not app.show_help
    imgui.end()
    imgui.pop_style_var(3)


# ---- side panel ----------------------------------------------------------------------------------
def panel_rect(W, H, S, inset_shown) -> tuple:
    """(x, y, width, height) of the side panel: under the icon row, above the inset map."""
    w = min(PANEL_W * S, max(220 * S, W * 0.42))
    y0 = 76 * S
    bottom = H - (inset.BOX + 28) * S if inset_shown else H - 24 * S
    h = max(240 * S, bottom - y0)
    h = min(h, H - y0 - 8 * S)
    return W - w - 16 * S, y0, w, h


def side_panel(app, W, H) -> None:
    S = theme.S
    x, y, w, h = panel_rect(W, H, S, app.show_inset)
    imgui.set_next_window_pos(V2(x, y))
    imgui.set_next_window_size(V2(w, h))
    imgui.push_style_var(imgui.StyleVar_.window_padding, V2(6 * S, 0))
    imgui.begin("##panel", None, FIXED | imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse)
    imgui.pop_style_var()
    panel.tab_strip(app)
    imgui.push_style_var(imgui.StyleVar_.window_padding, V2(12 * S, 10 * S))
    imgui.begin_child("##panelbody", V2(0, 0), imgui.ChildFlags_.always_use_window_padding)
    panel.TAB_DRAW[panel.current_tab(app)](app)
    imgui.end_child()
    imgui.pop_style_var()
    imgui.end()


# ---- messages (top centre) -----------------------------------------------------------------------
def toasts(app, W) -> None:
    S = theme.S
    text, until = app.notice
    now = time.perf_counter()
    if not text or now >= until:
        return
    a = max(0.0, min(1.0, (until - now) / 0.8))
    dl = imgui.get_foreground_draw_list()
    mono = theme.font("mono_medium") or theme.font("mono")
    w = theme.text_w(mono, 11, text) + 28 * S
    x, y = W / 2 - w / 2, 26 * S
    bad = text.startswith(("internal error", "could not"))
    dl.add_rect_filled(V2(x, y), V2(x + w, y + 26 * S), c32(0, 0, 0, 0.55 * a), 13 * S)
    dl.add_rect(V2(x, y), V2(x + w, y + 26 * S), c32(*panel.CORAL, 0.8 * a) if bad else white(0.28 * a), 13 * S, 1.0)
    put(dl, mono, 11, V2(x + 14 * S, y + 6.5 * S), white(0.92 * a), text, shadow=False)


# ---- welcome card --------------------------------------------------------------------------------
WELCOME = [
    (fa.ICON_FA_COMPUTER_MOUSE, "Drag", "turn the sponge (2D: move the carpet)"),
    (fa.ICON_FA_MAGNIFYING_GLASS_PLUS, "Wheel", "fly towards the point under the cursor, without limit"),
    (fa.ICON_FA_HAND, "Right-drag", "slide sideways; Ctrl + drag circles the point you grab"),
    (fa.ICON_FA_KEYBOARD, "W A S D  R F", "fly; Q E roll; Shift is faster"),
    (fa.ICON_FA_CUBES, "4D", "Shift + drag turns the slice, Shift + wheel slides it"),
    (fa.ICON_FA_HOUSE, "Home", "back to the overview"),
    (fa.ICON_FA_GAMEPAD, "Controller", "left stick flies, right stick turns, R2 / L2 dive; hold L1 in 4D"),
    (fa.ICON_FA_CIRCLE_QUESTION, "F1", "every key; Tab hides the interface"),
]


def welcome(app, W, H) -> None:
    """First-run card with the basic controls, closed for good with its button."""
    S = theme.S
    if app.settings.welcome_seen:
        _state["welcome_open"] = False
        return
    if not imgui.is_popup_open("Welcome##card"):
        imgui.open_popup("Welcome##card")
    imgui.set_next_window_pos(V2(W / 2, H / 2), imgui.Cond_.always, V2(0.5, 0.5))
    imgui.set_next_window_size(V2(min(W - 40, 540 * S), 0))
    imgui.push_style_var(imgui.StyleVar_.window_padding, V2(24 * S, 20 * S))
    opened = imgui.begin_popup_modal("Welcome##card", None, imgui.WindowFlags_.no_title_bar
                                     | imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_move
                                     | imgui.WindowFlags_.no_saved_settings
                                     | imgui.WindowFlags_.always_auto_resize)
    imgui.pop_style_var()
    if not (opened[0] if isinstance(opened, tuple) else opened):
        _state["welcome_open"] = False
        return
    _state["welcome_open"] = True
    dl = imgui.get_window_draw_list()
    p = imgui.get_cursor_screen_pos()
    put(dl, theme.font("semibold"), 12, p, theme.acc32(), "WELCOME TO HYPERSPONGE", 0.28, shadow=False)
    imgui.dummy(V2(1, 22 * S))
    imgui.push_text_wrap_pos(0.0)
    imgui.text_disabled("The Sierpinski carpet, the Menger sponge and the 4D Menger sponge, with zoom "
                        "that never runs out. Every frame is drawn live on your graphics card.")
    imgui.pop_text_wrap_pos()
    imgui.dummy(V2(1, 8 * S))
    if imgui.begin_table("##welcomekeys", 2, imgui.TableFlags_.sizing_fixed_fit):
        for icon, key, what in WELCOME:
            imgui.table_next_row()
            imgui.table_set_column_index(0)
            imgui.text(f"{icon}  {key}   ")
            imgui.table_set_column_index(1)
            imgui.text_disabled(what)
        imgui.end_table()
    imgui.dummy(V2(1, 10 * S))
    imgui.push_style_color(imgui.Col_.button, V4(*theme.ACCENT, 0.30))
    if imgui.button("Start exploring", V2(-1, 36 * S)):
        app.settings.welcome_seen = True
        imgui.close_current_popup()
    imgui.pop_style_color()
    imgui.end_popup()


def welcome_open() -> bool:
    return bool(_state["welcome_open"])
