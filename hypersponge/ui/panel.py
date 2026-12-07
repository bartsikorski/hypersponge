"""The side panel's tabs (design sections 6.1 and 17.5, restyled in section 23) and the status
text the readouts are made of."""
from __future__ import annotations

import math
import time

from imgui_bundle import icons_fontawesome_6 as fa
from imgui_bundle import imgui

from ..core.rule import MAX_LEVEL_LIMIT, shape_choices
from ..core.rule import matches as rule_matches
from ..render.styles import PALETTES, STYLE_NAMES, styles_for
from ..settings import ACCENTS, settings_path
from . import theme
from .theme import V2, V4, section

MODE_ORDER = ("2d", "3d", "4d")
MODE_SHORT = {"2d": "2D", "3d": "3D", "4d": "4D"}
PRESET_LABELS = {"menger": "Menger", "corner": "Corner", "facet": "Facet", "dust": "Dust", "diagonal": "Diagonal",
                 "face diagonal": "Face diag.", "cell diagonal": "Cell diag.", "generic": "Generic"}
JOGS = (("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2), ("xw", 0, 3), ("yw", 1, 3), ("zw", 2, 3))
JOG_SPEED = 0.5                     # plane jogs: degrees per pixel dragged
AUTO_PLANES = ("right", "up", "forward")
ORANGE = (1.0, 0.62, 0.2)
CORAL = (0.94, 0.44, 0.40)
GREY = (0.7, 0.72, 0.76)

# (key, label, icon); the 4D tab is shown in 4D only
TAB_LIST = (("explore", "EXPLORE", fa.ICON_FA_COMPASS), ("slice", "4D SLICE", fa.ICON_FA_CUBES),
            ("look", "LOOK", fa.ICON_FA_PALETTE), ("controller", "CONTROLLER", fa.ICON_FA_GAMEPAD),
            ("settings", "SETTINGS", fa.ICON_FA_GEAR))


def visible_tabs(mode: str) -> list:
    return [t for t in TAB_LIST if t[0] != "slice" or mode == "4d"]


def current_tab(app) -> str:
    keys = [t[0] for t in visible_tabs(app.mode)]
    return app.settings.panel_tab if app.settings.panel_tab in keys else "explore"


def _slider_float(label, value, lo, hi, fmt="%.2f", flags=0):
    theme.label(label)
    theme.full_width()
    return imgui.slider_float(f"##{label}", value, lo, hi, fmt, flags)


def _slider_int(label, value, lo, hi):
    theme.label(label)
    theme.full_width()
    return imgui.slider_int(f"##{label}", value, lo, hi)


def toggle_piece(app, i: int) -> bool:
    """Keep or remove piece i of the current shape.  Returns False (with a message) when that
    would leave no piece, or every piece."""
    kept = list(app.rule.kept_pieces())
    kept[i] = 1 - kept[i]
    if not any(kept):
        app.notify("keep at least one piece")
        return False
    if all(kept):
        app.notify("remove at least one piece")
        return False
    app.set_rule(mask=tuple(kept))
    return True


def piece_grid(rule) -> int | None:
    """The 3^n pieces of a cell as clickable squares (design 26.4): 2D one 3 x 3 grid, 3D the
    three layers along z side by side, 4D the nine (z, w) layers, z across and w down.  In each
    grid x goes right and y up.  Returns the index of a clicked piece."""
    S = theme.S
    n = rule.n
    kept = rule.kept_pieces()
    cols = 1 if n == 2 else 3                   # grids across (z)
    rows = 3 if n == 4 else 1                   # grids down (w)
    avail = imgui.get_content_region_avail().x
    gap = 10 * S
    cell = min(30 * S, (avail - gap * (cols - 1)) / (3 * cols))
    p0 = imgui.get_cursor_screen_pos()
    dl = imgui.get_window_draw_list()
    A = theme.acc32()
    clicked = None
    for gw in range(rows):
        for gz in range(cols):
            ox = p0.x + gz * (3 * cell + gap)
            oy = p0.y + gw * (3 * cell + gap)
            for y in range(3):
                for x in range(3):
                    d = (x, y) + ((gz,) if n >= 3 else ()) + ((gw,) if n == 4 else ())
                    i = sum(v * 3 ** a for a, v in enumerate(d))
                    a = V2(ox + x * cell, oy + (2 - y) * cell)
                    b = V2(a.x + cell - 2 * S, a.y + cell - 2 * S)
                    imgui.set_cursor_screen_pos(a)
                    if imgui.invisible_button(f"##piece{i}", V2(cell - 2 * S, cell - 2 * S)):
                        clicked = i
                    hov = imgui.is_item_hovered()
                    if kept[i]:
                        dl.add_rect_filled(a, b, A if not hov else theme.acc32(0.75), 3 * S)
                    else:
                        dl.add_rect(a, b, theme.white(0.45 if hov else 0.22), 3 * S, 1.0)
            if n >= 3 and gw == rows - 1:          # layer captions under the last row of grids
                dl.add_text(V2(ox, oy + 3 * cell), theme.white(0.45), f"z = {gz}")
    h = rows * 3 * cell + (rows - 1) * gap + (16 * S if n >= 3 else 2 * S)
    imgui.set_cursor_screen_pos(V2(p0.x, p0.y + h))
    imgui.dummy(V2(avail, 2 * S))
    if n == 4:
        theme.note("Rows of grids: w = 0, 1, 2 from the top. In each grid x goes right, y up.")
    return clicked


# ---- tabs ----------------------------------------------------------------------------------------
def tab_explore(app) -> None:
    from .app import MODE_LABELS
    section("Mode")
    hit = theme.segmented([MODE_LABELS[m] for m in MODE_ORDER], MODE_ORDER.index(app.mode), key="mode")
    if hit >= 0:
        app.set_mode(MODE_ORDER[hit])
    rule = app.rule
    section("Shape")
    choices = shape_choices(rule.n)
    cur = next((i for i, (_, c) in enumerate(choices) if rule_matches(rule, c)), None)
    if cur is None and rule.base == 2:             # a halving rule with m > 2: the simplex entry
        cur = len(choices) - 1
    custom = cur is None
    labels = [c[0] for c in choices] + (["Custom shape"] if custom else [])
    theme.full_width()
    changed, idx = imgui.combo("##shape", len(choices) if custom else cur, labels)
    if changed and idx < len(choices):
        c = choices[idx][1]
        if c["mask"] is None:
            app.set_rule(m=c["m"], base=c["base"], regular=c["regular"])
        else:
            app.set_rule(mask=c["mask"], base=3)
    rule = app.rule
    lo = 2 if rule.base == 2 else 1
    if rule.mask is None and lo < rule.n:              # the triangle has no other m
        changed, m = _slider_int("Rule m", rule.m, lo, rule.n)
        if changed:
            app.set_rule(m=m)
    if rule.base == 3:
        theme.label("Kept pieces (click to change)")
        toggled = piece_grid(rule)
        if toggled is not None:
            toggle_piece(app, toggled)
    else:
        theme.note("Halves at every level: a piece goes where m or more coordinates are in the upper "
                   "half. m = 2 is the Sierpinski triangle, tetrahedron or pentatope, regular or in "
                   "the corner of the cube (corner form); m > 2 is shown in corner form.")
    theme.note(app.rule.label())
    unlimited = rule.max_level is None
    ch, unlimited_new = imgui.checkbox("Unlimited levels", unlimited)
    if ch:
        app.set_rule(max_level=None if unlimited_new else min(MAX_LEVEL_LIMIT, max(1, app.camera.depth + 4)))
    if app.rule.max_level is not None:
        changed, lv = _slider_int("Max level", app.rule.max_level, 1, MAX_LEVEL_LIMIT)
        if changed:
            app.set_rule(max_level=int(lv))
    section("View")
    w = (imgui.get_content_region_avail().x - 4 * theme.S) / 2
    if imgui.button(fa.ICON_FA_HOUSE + "  Reset (Home)", V2(w, 30 * theme.S)):
        app.camera.reset()
    imgui.same_line(0, 4 * theme.S)
    if imgui.button(fa.ICON_FA_CAMERA + "  Picture (F12)", V2(w, 30 * theme.S)):
        app.screenshot_request = True
    if app.mode != "2d":
        cam = app.camera
        changed, fov = _slider_float("Field of view", cam.fov, 30.0, 90.0, "%.0f deg")
        if changed:
            app.set_fov(fov)
        changed, vr = _slider_float("View distance", cam.view_range, 10.0, 300.0, "%.0f",
                                    imgui.SliderFlags_.logarithmic.value)
        if changed:
            app.set_view_range(vr)
        imgui.set_item_tooltip("how far you see, in units of the scene scale")
    _, app.show_inset = imgui.checkbox("Inset map (M)", app.show_inset)
    if app.mode == "4d":
        imgui.spacing()
        theme.note("The 4D SLICE tab has the presets, the offset and the turns.")


def tab_slice(app) -> None:
    """Presets, offset, plane jogs, automatic motion and read-outs (design 6.1, 17.5)."""
    cam = app.camera
    if cam.mode != "4d":
        theme.note("Switch to 4D to turn and slide the slice.")
        return
    key0 = cam.key()
    section("Preset slices")
    names = list(cam.presets)
    for row in (names[:3], names[3:]):
        cur = row.index(cam.preset_name) if cam.preset_name in row else -1
        hit = theme.segmented([PRESET_LABELS[n] for n in row], cur, key="preset" + row[0])
        if hit >= 0:
            cam.preset(row[hit])
    theme.note("Home comes back to the last preset.")
    section("Slice")
    H = cam.offset_range()
    imgui.begin_disabled(not cam.overview())
    changed, h = _slider_float("Offset along the fourth direction", cam.h(), -H, H, "%.3f")
    if changed:
        cam.set_offset(h)
    imgui.end_disabled()
    imgui.set_item_tooltip("where the slice cuts the cube" if cam.overview()
                           else "only from outside the cube; inside, use Shift + wheel")
    theme.label("Turn the object in a plane (drag)")
    gap = 4 * theme.S
    w = (imgui.get_content_region_avail().x - 2 * gap) / 3
    for i, (label, a, b) in enumerate(JOGS):
        if i % 3:
            imgui.same_line(0, gap)
        imgui.set_next_item_width(w)
        changed, deg = imgui.drag_float(f"##jog{label}", 0.0, JOG_SPEED, 0.0, 0.0, f"{label} %.0f")
        if changed and deg:
            cam.rotate_object(a, b, math.radians(deg))
        imgui.set_item_tooltip(f"drag to turn the object in its {label} plane")
    section("Motion")
    _, cam.auto_slide = imgui.checkbox("Auto slide", cam.auto_slide)
    _, cam.auto_turn = imgui.checkbox("Auto turn", cam.auto_turn)
    imgui.same_line()
    imgui.set_next_item_width(-1)
    _, cam.auto_plane = imgui.combo("##autoplane", cam.auto_plane, [f"{p} into w" for p in AUTO_PLANES])
    imgui.set_item_tooltip("which way auto turn tips into the fourth direction")
    a = cam.ana()
    imgui.spacing()
    theme.note(f"ana ({a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}, {a[3]:.3f})   h {cam.h():.3f}")
    if cam.key() != key0:
        app.sigma_moving = True


def tab_look(app) -> None:
    st = app.style
    section("Style")
    names = styles_for(app.mode)
    cur = names.index(st.style) if st.style in names else 0
    theme.full_width()
    changed, idx = imgui.combo("##style", cur, [STYLE_NAMES[s] for s in names])
    if changed:
        st.style = names[idx]
    if st.style == "levels":
        pal = list(PALETTES)
        hit = theme.segmented([p.capitalize() for p in pal], pal.index(st.palette), key="palette")
        if hit >= 0:
            st.palette = pal[hit]
    theme.label("Background")
    hit = theme.segmented(["Dark", "Light"], 0 if st.background == "dark" else 1, key="bg")
    if hit >= 0:
        st.background = ("dark", "light")[hit]
    section("Surface")
    if app.mode == "2d":
        _, st.inverted = imgui.checkbox("Inverted (swap holes and material)", st.inverted)
    else:
        _, st.fog = imgui.checkbox("Fog", st.fog)
        _, st.occlusion = _slider_float("Occlusion", st.occlusion, 0.0, 1.0)
    _, st.quality = _slider_float("Quality", st.quality, 0.0, 1.0)
    if app.mode == "2d":
        imgui.set_item_tooltip(f"{st.supersample} x {st.supersample} samples per pixel while moving")
    else:
        imgui.set_item_tooltip(f"detail down to {st.lod:.2f} pixel, at most {st.max_steps} steps per ray")


def tab_settings(app) -> None:
    s = app.settings
    section("Accent colour")
    names = list(ACCENTS)
    gap = 6 * theme.S
    d = 26 * theme.S
    dl = imgui.get_window_draw_list()
    for i, name in enumerate(names):
        if i:
            imgui.same_line(0, gap)
        p = imgui.get_cursor_screen_pos()
        if imgui.invisible_button(f"##accent{name}", V2(d, d)):
            s.accent = name
        c = V2(p.x + d / 2, p.y + d / 2)
        dl.add_circle_filled(c, d * 0.32, theme.c32(*ACCENTS[name]))
        if s.accent == name:
            dl.add_circle(c, d * 0.48, theme.white(0.85), 0, 1.5)
        imgui.set_item_tooltip(name)
    section("Interface")
    _, s.show_hints = imgui.checkbox("Show hints", s.show_hints)
    scale = s.ui_scale if s.ui_scale > 0 else 1.0
    changed, v = _slider_float("Interface size (next start)", scale, 0.75, 2.0, "%.2f x")
    if changed:
        s.ui_scale = round(v, 2)
    if imgui.button("Follow the system", V2(-1, 0)):
        s.ui_scale = 0.0
    if imgui.button("Show the welcome card again", V2(-1, 0)):
        s.welcome_seen = False
    section("Settings file")
    theme.note(str(settings_path()) if not app.selftest else "not saved in the scripted test")
    if imgui.button("Reset all settings", V2(-1, 0)):
        app.reset_settings()
    section("About")
    theme.note(f"Hypersponge {app.version}")
    theme.note(app.gl_name or "")


def tab_controller(app) -> None:
    from ..core.pad import PAD_ROWS
    s = app.settings
    g = app.gamepad
    section("Controller")
    if g is None:
        theme.note("Controller support is off: the GLFW library was not found.")
    elif app.pad_name:
        imgui.text(fa.ICON_FA_GAMEPAD + "  " + app.pad_name)
    else:
        theme.note("No controller connected. PlayStation, Xbox and Switch Pro controllers work over USB "
                   "or Bluetooth; a new one is noticed within a second.")
    if g is not None and g.error:
        imgui.text_colored(V4(*ORANGE, 1.0), g.error)
    _, s.pad_enabled = imgui.checkbox("Use the controller", s.pad_enabled)
    section("Feel")
    _, s.pad_speed = _slider_float("Speed", s.pad_speed, 0.25, 4.0, "%.2f x", imgui.SliderFlags_.logarithmic.value)
    _, s.pad_deadzone = _slider_float("Stick dead zone", s.pad_deadzone, 0.05, 0.4)
    _, s.pad_invert_look = imgui.checkbox("Invert looking up and down", s.pad_invert_look)
    _, s.pad_invert_zoom = imgui.checkbox("Swap R2 and L2", s.pad_invert_zoom)
    section("Buttons")
    col = 2 if app.mode == "2d" else 3
    flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.sizing_stretch_prop
    if imgui.begin_table("##padrows", 2, flags):
        imgui.table_setup_column("control", imgui.TableColumnFlags_.width_fixed, 118 * theme.S)
        imgui.table_setup_column("action", 0, 1.0)
        for row in PAD_ROWS:
            what = row[col - 1]
            if not what:
                continue
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text(row[0])
            imgui.table_next_column()
            imgui.push_text_wrap_pos(0.0)
            imgui.text_disabled(what)
            imgui.pop_text_wrap_pos()
        imgui.end_table()
    theme.note("A pad that is not recognised: put gamecontrollerdb.txt from SDL_GameControllerDB in the "
               "settings folder (Settings tab) and restart.")


TAB_DRAW = {"explore": tab_explore, "slice": tab_slice, "look": tab_look, "controller": tab_controller,
            "settings": tab_settings}


# ---- status --------------------------------------------------------------------------------------
def depth_text(E: int, b: int = 3) -> str:
    """'3^-41 (10^-19.6)': the power of ten is E * log10(b); b is the shape's base."""
    if E == 0:
        return f"{b}^0"
    return f"{b}^-{E} (10^-{E * math.log10(b):.1f})"


def status_parts(app) -> list:
    """The status as (text, colour or None) parts (design 17.6); the HUD draws them as readouts."""
    from .app import MODE_LABELS
    cam = app.camera
    tb = cam.table
    r = app.rule
    what = f"m = {r.m}" if r.mask is None else f"{r.kept_cells()} of {3 ** r.n} kept"
    rule = f"{r.name()} ({what}" + (f", max level {r.max_level})" if r.max_level else ")")
    parts = [(MODE_LABELS[app.mode], None), (rule, None), (f"depth {depth_text(cam.depth, r.base)}", None)]
    if cam.mode != "2d":
        parts.append(("overview" if cam.overview() else "immersed", None))
    parts += [(f"{app.fps:.0f} fps", None), (f"scale {app.renderer.scale:.2f}" if app.renderer else "scale -", None),
              (f"rows {len(tb.w)}", None)]
    if app.renderer is not None and not app.renderer.complete:
        parts.append((f"sample {app.renderer.samples}/{app.renderer.max_samples}", GREY))
    if app.renderer is not None and app.renderer.bands > 1:
        parts.append((f"slow frames: {app.renderer.bands} bands", GREY))
    if tb.dropped:
        parts.append((f"rows dropped: {tb.dropped}", ORANGE))
    if getattr(tb, "covered", 0):
        parts.append((f"inside a level {tb.covered} hole", ORANGE))
    text, until = app.notice
    if text and time.perf_counter() < until:
        parts.append((text, ORANGE if text.startswith(("internal error", "could not")) else GREY))
    return parts


def warnings(app) -> list:
    """Readout warnings, upper case: rows dropped, the whole 2D view inside one hole."""
    tb = app.camera.table
    out = []
    if tb.dropped:
        out.append(f"ROWS DROPPED: {tb.dropped}")
    if getattr(tb, "covered", 0):
        out.append(f"INSIDE A LEVEL {tb.covered} HOLE")
    return out


def tab_strip(app) -> None:
    """Text tab strip: the current tab shows icon and name in the accent, the others an icon."""
    S = theme.S
    tabs = visible_tabs(app.mode)
    cur = current_tab(app)
    dl = imgui.get_window_draw_list()
    p0 = imgui.get_cursor_screen_pos()
    avail = imgui.get_content_region_avail().x
    h = 42 * S
    sb = theme.font("semibold")
    label = next(t[1] for t in tabs if t[0] == cur)
    icon_cur = next(t[2] for t in tabs if t[0] == cur)
    icon_w = imgui.calc_text_size(icon_cur).x
    active_w = icon_w + 8 * S + theme.spaced_w(sb, 10, label, 0.22) + 26 * S
    other_w = (avail - active_w) / max(1, len(tabs) - 1)
    x = p0.x
    for key, name, icon in tabs:
        w = active_w if key == cur else other_w
        imgui.set_cursor_screen_pos(V2(x, p0.y))
        if imgui.invisible_button(f"##tab{key}", V2(w, h)):
            app.settings.panel_tab = key
        hov = imgui.is_item_hovered()
        iw = imgui.calc_text_size(icon).x
        ih = imgui.get_font_size()
        if key == cur:
            colour = theme.acc32()
            tx = x + 13 * S
            dl.add_text(V2(tx, p0.y + (h - ih) / 2), colour, icon)
            theme.put(dl, sb, 10, V2(tx + iw + 8 * S, p0.y + (h - 10 * S) / 2 - 1 * S), colour, name, 0.22,
                      shadow=False)
            dl.add_rect_filled(V2(x + 4 * S, p0.y + h - 2 * S), V2(x + w - 4 * S, p0.y + h), colour)
        else:
            dl.add_text(V2(x + (w - iw) / 2, p0.y + (h - ih) / 2), theme.white(1.0 if hov else 0.72), icon)
            if hov:
                imgui.set_tooltip(name.capitalize())
        x += w
    dl.add_line(V2(p0.x - 6 * S, p0.y + h), V2(p0.x + avail + 6 * S, p0.y + h), theme.white(0.14), 1.0)
    imgui.set_cursor_screen_pos(V2(p0.x, p0.y + h + 1))
    imgui.dummy(V2(1, 1))

