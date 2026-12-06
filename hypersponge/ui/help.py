"""The controls window (F1), design section 5.2."""
from __future__ import annotations

from imgui_bundle import imgui

from ..core.pad import PAD_ROWS

CONTROLS = [               # (input, 2D, 3D and 4D)
    ("Left-drag", "Pan: the picture follows the mouse",
     "Overview: turn the sponge about its centre. Immersed: look around"),
    ("Right-drag", "Pan", "Slide sideways and up or down; the point under the cursor follows the mouse"),
    ("Ctrl + drag, middle-drag", "Pan",
     "Circle the point under the cursor: it stays put while the view turns around it (overview: as left-drag)"),
    ("Wheel", "Zoom by 1.25 per notch, keeping the point under the cursor",
     "Move 20% of the way to the surface under the cursor; wheel back undoes it"),
    ("W S A D", "Pan by one view height per second", "Fly forward, back, left, right"),
    ("R F", "", "Fly up, down"),
    ("Shift", "4 times faster keys", "4 times faster keys"),
    ("Q E", "", "Roll"),
    ("Shift + left-drag", "", "4D: turn the slice into the fourth direction"),
    ("Shift + wheel, comma period", "", "4D: slide the slice along the fourth direction"),
    ("1 2, 3 4, 5 6", "", "4D: turn right, up or forward into the fourth direction"),
    ("Home", "Reset the view", "Back to the overview (4D: to the last preset)"),
    ("Tab", "Hide or show the interface", ""),
    ("F1", "Show or hide this card", ""),
    ("M", "Hide or show the inset map", ""),
    ("F11", "Full screen (fills the monitor's work area)", ""),
    ("F12", "Save the picture as hypersponge_YYYYMMDD_HHMMSS.png in the current folder (Pictures when "
            "started from the icon)", ""),
]

ABOUT = ("Zoom has no limit: positions are kept as exact integers plus a small float, so the "
         "picture stays sharp at any depth. DEPTH, bottom left, is the zoom as a power of 3. In 3D the "
         "camera never enters the solid: every move goes at most half way to the nearest surface ahead.")

ABOUT_4D = ("4D shows a 3D slice of the 4D sponge. The panel's 4D SLICE tab has the presets, the "
            "slice offset, turns in each plane and automatic slide and turn. In the overview the "
            "slice always meets the cube.")


def draw_help(app) -> None:
    """The controls card, centred over the picture (the side panel steps aside while it is open)."""
    from . import theme
    from .theme import V2
    S = theme.S
    io = imgui.get_io()
    W, H = io.display_size.x, io.display_size.y
    w = min(W - 40 * S, 920 * S)
    imgui.set_next_window_pos(V2(W / 2, H / 2), imgui.Cond_.always, V2(0.5, 0.5))
    imgui.set_next_window_size_constraints(V2(w, 0), V2(w, H - 80 * S))
    imgui.push_style_var(imgui.StyleVar_.window_padding, V2(22 * S, 18 * S))
    flags = (imgui.WindowFlags_.no_title_bar | imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_collapse
             | imgui.WindowFlags_.no_saved_settings | imgui.WindowFlags_.always_auto_resize)
    imgui.begin("##controls", None, flags)
    imgui.pop_style_var()
    dl = imgui.get_window_draw_list()
    p = imgui.get_cursor_screen_pos()
    theme.put(dl, theme.font("semibold"), 12, p, theme.acc32(), "CONTROLS", 0.28, shadow=False)
    imgui.same_line(imgui.get_content_region_avail().x - 70 * S)
    if imgui.button("Close (F1)", V2(80 * S, 0)):
        app.show_help = False
    imgui.dummy(V2(1, 6 * S))
    flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_stretch_prop
    if imgui.begin_table("controls", 3, flags):
        imgui.table_setup_column("INPUT", imgui.TableColumnFlags_.width_fixed, 190 * S)
        imgui.table_setup_column("2D CARPET", 0, 1.0)
        imgui.table_setup_column("3D AND 4D SPONGE", 0, 1.4)
        imgui.table_headers_row()
        for key, two, three in rows():
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text(key)
            imgui.table_next_column()
            imgui.text_wrapped(two)
            imgui.table_next_column()
            imgui.text_wrapped(three)
        imgui.end_table()
    imgui.dummy(V2(1, 8 * S))
    p = imgui.get_cursor_screen_pos()
    theme.put(dl, theme.font("semibold"), 10.5, p, theme.white(0.74), "GAME CONTROLLER", 0.22, shadow=False)
    imgui.dummy(V2(1, 18 * S))
    if imgui.begin_table("padcontrols", 3, flags):
        imgui.table_setup_column("CONTROLLER", imgui.TableColumnFlags_.width_fixed, 190 * S)
        imgui.table_setup_column("2D", 0, 1.0)
        imgui.table_setup_column("3D AND 4D", 0, 1.4)
        imgui.table_headers_row()
        for key, two, three in PAD_ROWS:
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.text(key)
            imgui.table_next_column()
            imgui.text_wrapped(two)
            imgui.table_next_column()
            imgui.text_wrapped(three)
        imgui.end_table()
    imgui.spacing()
    theme.note(ABOUT)
    theme.note(ABOUT_4D)
    imgui.end()


def rows() -> list:
    """(input, 2D, 3D and 4D) for the card; a row with the same meaning everywhere repeats it."""
    out = []
    for key, two, three in CONTROLS:
        if key in ("Tab", "F1", "M", "F11", "F12"):
            three = two
        out.append((key, two, three))
    return out
