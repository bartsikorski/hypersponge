"""The interface theme, after mandelscope's Cinematic HUD: thin outlined panels over the picture,
small-caps section labels, Inter for labels and JetBrains Mono for numbers, one accent colour.

The fonts (SIL OFL 1.1, see assets/fonts) are loaded by `load_fonts`; without them everything
falls back to ImGui's own font, so the program still runs from a partial copy."""
from __future__ import annotations

from pathlib import Path

from imgui_bundle import hello_imgui, imgui

from ..settings import ACCENTS

V2 = imgui.ImVec2
V4 = imgui.ImVec4
ASSETS = Path(__file__).resolve().parents[1] / "assets"
FONTS: dict = {}
PANEL_BG = (0.018, 0.026, 0.042, 0.82)
LINE = 0.20                       # outline alpha of panels and frames
ACCENT = ACCENTS["gold"]
S = 1.0                           # interface scale: em size / 16 px (follows display scaling)
_meas: dict = {}
_applied = {"accent": None}


def update_scale() -> float:
    global S
    try:
        S = max(0.75, hello_imgui.em_size() / 16.0)
    except Exception:
        S = 1.0
    return S


def c32(r, g, b, a=1.0) -> int:
    return imgui.color_convert_float4_to_u32(V4(r, g, b, a))


def white(a: float) -> int:
    return c32(1.0, 1.0, 1.0, a)


def acc32(a: float = 1.0) -> int:
    return c32(*ACCENT, a)


# ---- fonts ---------------------------------------------------------------------------------------
FONT_FILES = (("ui", "fonts/Inter/Inter-Regular.ttf", True),
              ("semibold", "fonts/Inter/Inter-SemiBold.ttf", True),
              ("mono", "fonts/JetBrainsMono/JetBrainsMono-Regular.ttf", False),
              ("mono_light", "fonts/JetBrainsMono/JetBrainsMono-Light.ttf", False),
              ("mono_medium", "fonts/JetBrainsMono/JetBrainsMono-Medium.ttf", False))


def load_fonts() -> None:
    """hello_imgui callback: Inter (with the Font Awesome icons merged in) is the default font."""
    for key, path, icons in FONT_FILES:
        if not (ASSETS / path).exists():
            continue
        try:
            load = hello_imgui.load_font_ttf_with_font_awesome_icons if icons else hello_imgui.load_font_ttf
            FONTS[key] = load(path, 16.0)
        except Exception:
            pass
    if "ui" not in FONTS:                        # keep ImGui's default font, with icons if possible
        try:
            hello_imgui.imgui_default_settings.load_default_font_with_font_awesome_icons()
        except Exception:
            pass


def font(name):
    return FONTS.get(name)


def text_w(f, size: float, text: str) -> float:
    """Width in pixels of `text` at `size` (unscaled, like push_font)."""
    key = (id(f), size, text, S)
    w = _meas.get(key)
    if w is None:
        imgui.push_font(f, size * S)
        w = imgui.calc_text_size(text).x
        imgui.pop_font()
        if len(_meas) > 4000:
            _meas.clear()
        _meas[key] = w
    return w


def spaced_w(f, size, text, tracking) -> float:
    return sum(text_w(f, size, ch) for ch in text) + tracking * size * S * max(0, len(text) - 1)


SHADOW = None


def put(dl, f, size, pos, colour, text, tracking=0.0, shadow=True) -> float:
    """Draw text at pos (top left) with letter spacing `tracking` (em) and a soft shadow, which
    keeps the readouts legible over the bright sponge; returns its width."""
    ff = f or imgui.get_font()
    px = size * S
    o = max(1.0, round(S))
    sh = c32(0.0, 0.0, 0.0, 0.6)
    if tracking == 0.0:
        if shadow:
            dl.add_text(ff, px, V2(pos.x + o, pos.y + o), sh, text)
        dl.add_text(ff, px, pos, colour, text)
        return text_w(f, size, text)
    x = pos.x
    for ch in text:
        if ch != " ":
            if shadow:
                dl.add_text(ff, px, V2(x + o, pos.y + o), sh, ch)
            dl.add_text(ff, px, V2(x, pos.y), colour, ch)
        x += text_w(f, size, ch) + tracking * px
    return x - pos.x - tracking * px


def section(title: str) -> None:
    """Small-caps section label with a hairline under it."""
    imgui.dummy(V2(1, 4 * S))
    dl = imgui.get_window_draw_list()
    p = imgui.get_cursor_screen_pos()
    w = imgui.get_content_region_avail().x
    size = 10.5
    put(dl, font("semibold"), size, V2(p.x, p.y), white(0.74), title.upper(), 0.22, shadow=False)
    y = p.y + size * S + 7 * S
    dl.add_line(V2(p.x, y), V2(p.x + w, y), white(0.14), 1.0)
    imgui.dummy(V2(1, size * S + 11 * S))


def note(text: str) -> None:
    imgui.push_text_wrap_pos(0.0)
    imgui.text_disabled(text)
    imgui.pop_text_wrap_pos()


# ---- ImGui style ---------------------------------------------------------------------------------
def setup_style(accent: tuple | None = None) -> None:
    global ACCENT
    if accent is not None:
        ACCENT = tuple(accent)
    imgui.style_colors_dark()
    st = imgui.get_style()
    st.window_rounding = 3.0
    st.child_rounding = 2.0
    st.frame_rounding = 2.0
    st.popup_rounding = 3.0
    st.grab_rounding = 2.0
    st.tab_rounding = 2.0
    st.scrollbar_rounding = 2.0
    st.window_border_size = 1.0
    st.child_border_size = 0.0
    st.frame_border_size = 1.0
    st.popup_border_size = 1.0
    st.window_padding = V2(14, 12)
    st.frame_padding = V2(8, 5)
    st.item_spacing = V2(8, 7)
    st.item_inner_spacing = V2(6, 5)
    st.scrollbar_size = 8.0
    st.grab_min_size = 8.0
    ar, ag, ab = ACCENT
    C = imgui.Col_
    colors = {
        C.text: (0.94, 0.95, 0.96, 1.0),
        C.text_disabled: (1.0, 1.0, 1.0, 0.56),
        C.window_bg: PANEL_BG,
        C.child_bg: (0.0, 0.0, 0.0, 0.0),
        C.popup_bg: (0.03, 0.04, 0.06, 0.96),
        C.border: (1.0, 1.0, 1.0, LINE),
        C.border_shadow: (0.0, 0.0, 0.0, 0.0),
        C.frame_bg: (1.0, 1.0, 1.0, 0.03),
        C.frame_bg_hovered: (1.0, 1.0, 1.0, 0.08),
        C.frame_bg_active: (ar, ag, ab, 0.16),
        C.title_bg: PANEL_BG,
        C.title_bg_active: (0.03, 0.04, 0.06, 0.9),
        C.menu_bar_bg: PANEL_BG,
        C.scrollbar_bg: (0.0, 0.0, 0.0, 0.0),
        C.scrollbar_grab: (1.0, 1.0, 1.0, 0.16),
        C.scrollbar_grab_hovered: (1.0, 1.0, 1.0, 0.26),
        C.scrollbar_grab_active: (ar, ag, ab, 0.7),
        C.check_mark: (ar, ag, ab, 1.0),
        C.slider_grab: (ar, ag, ab, 0.9),
        C.slider_grab_active: (ar, ag, ab, 1.0),
        C.button: (1.0, 1.0, 1.0, 0.0),
        C.button_hovered: (1.0, 1.0, 1.0, 0.08),
        C.button_active: (ar, ag, ab, 0.22),
        C.header: (ar, ag, ab, 0.16),
        C.header_hovered: (1.0, 1.0, 1.0, 0.08),
        C.header_active: (ar, ag, ab, 0.24),
        C.separator: (1.0, 1.0, 1.0, 0.14),
        C.separator_hovered: (ar, ag, ab, 0.5),
        C.separator_active: (ar, ag, ab, 0.8),
        C.resize_grip: (1.0, 1.0, 1.0, 0.0),
        C.resize_grip_hovered: (ar, ag, ab, 0.4),
        C.resize_grip_active: (ar, ag, ab, 0.7),
        C.tab: (1.0, 1.0, 1.0, 0.0),
        C.tab_hovered: (1.0, 1.0, 1.0, 0.08),
        C.tab_selected: (ar, ag, ab, 0.16),
        C.tab_selected_overline: (ar, ag, ab, 1.0),
        C.table_header_bg: (1.0, 1.0, 1.0, 0.04),
        C.table_border_strong: (1.0, 1.0, 1.0, 0.14),
        C.table_border_light: (1.0, 1.0, 1.0, 0.08),
        C.table_row_bg_alt: (1.0, 1.0, 1.0, 0.025),
        C.text_selected_bg: (ar, ag, ab, 0.35),
        C.nav_cursor: (ar, ag, ab, 0.8),
        C.modal_window_dim_bg: (0.0, 0.0, 0.0, 0.5),
    }
    for k, v in colors.items():
        st.set_color_(k, V4(*v))
    _meas.clear()
    _applied["accent"] = ACCENT


def apply_accent(name: str) -> None:
    """Restyle when the accent changed (called every frame, cheap otherwise)."""
    acc = ACCENTS.get(name, ACCENTS["gold"])
    if _applied["accent"] != acc:
        setup_style(acc)


# ---- widgets -------------------------------------------------------------------------------------
def ghost(icon: str, tip: str, active=False, dim=False, size=38.0) -> bool:
    """A borderless icon button; the active one is drawn in the accent with a dot under it."""
    if active:
        imgui.push_style_color(imgui.Col_.text, V4(*ACCENT, 1.0))
    else:
        imgui.push_style_color(imgui.Col_.text, V4(1, 1, 1, 0.45 if dim else 0.86))
    imgui.push_style_color(imgui.Col_.button, V4(0, 0, 0, 0))
    imgui.push_style_color(imgui.Col_.button_hovered, V4(1, 1, 1, 0.08))
    imgui.push_style_color(imgui.Col_.button_active, V4(*ACCENT, 0.22))
    imgui.push_style_var(imgui.StyleVar_.frame_border_size, 0.0)
    r = imgui.button(icon, V2(size * S, size * S))
    imgui.pop_style_var()
    imgui.pop_style_color(4)
    if active:
        mn, mx = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        imgui.get_window_draw_list().add_circle_filled(V2((mn.x + mx.x) / 2, mx.y - 4 * S), 1.6 * S, acc32())
    if tip and imgui.is_item_hovered():
        imgui.set_tooltip(tip)
    return r


def segmented(labels, current: int, width: float | None = None, key: str = "seg", enabled=None) -> int:
    """A row of outlined text buttons, the current one in the accent; returns the index clicked
    (or -1)."""
    n = len(labels)
    avail = imgui.get_content_region_avail().x if width is None else width
    gap = 4 * S
    w = (avail - gap * (n - 1)) / n
    hit = -1
    for i, label in enumerate(labels):
        if i:
            imgui.same_line(0, gap)
        on = i == current
        ok = True if enabled is None else bool(enabled[i])
        if on:
            imgui.push_style_color(imgui.Col_.button, V4(*ACCENT, 0.18))
            imgui.push_style_color(imgui.Col_.border, V4(*ACCENT, 0.8))
            imgui.push_style_color(imgui.Col_.text, V4(*ACCENT, 1.0))
        imgui.begin_disabled(not ok)
        if imgui.button(f"{label}##{key}{i}", V2(w, 28 * S)):
            hit = i
        imgui.end_disabled()
        if on:
            imgui.pop_style_color(3)
    return hit


def bar_sep() -> None:
    imgui.same_line(0, 8 * S)
    p = imgui.get_cursor_screen_pos()
    imgui.get_window_draw_list().add_line(V2(p.x, p.y + 11 * S), V2(p.x, p.y + 27 * S), white(0.28), 1.0)
    imgui.dummy(V2(1, 38 * S))
    imgui.same_line(0, 8 * S)


def full_width() -> None:
    imgui.set_next_item_width(-1)


def label(text: str) -> None:
    imgui.text_disabled(text)
