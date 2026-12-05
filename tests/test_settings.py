"""Settings kept between runs (design section 23.4): round trip, bad files, and the app's use of them."""
import json

import pytest

from hypersponge import settings as S
from hypersponge.ui.app import App


def test_round_trip(tmp_path):
    p = tmp_path / "settings.json"
    s = S.Settings(mode="4d", accent="coral", panel_tab="look", show_inset=False, fov=70.0, view_range=120.0,
                   style={"style": "levels", "palette": "ice"}, welcome_seen=True)
    assert S.save(s, p)
    t = S.load(p)
    assert t == s


def test_missing_and_broken_files_give_defaults(tmp_path):
    assert S.load(tmp_path / "none.json") == S.Settings()
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    assert S.load(p) == S.Settings()
    p.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert S.load(p) == S.Settings()


def test_field_by_field_fallback_and_unknown_keys(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"version": 99, "settings": {
        "mode": "5d", "accent": "gold", "fov": "wide", "view_range": 1e9, "panel_open": 1,
        "pad_speed": 0.01, "ui_scale": 9.0, "something_new": True, "welcome_seen": True}}), encoding="utf-8")
    s = S.load(p)
    d = S.Settings()
    assert s.mode == d.mode and s.fov == d.fov and s.panel_open == d.panel_open     # wrong values: defaults
    assert s.view_range == 300.0 and s.pad_speed == 0.25 and s.ui_scale == 3.0      # clamped
    assert s.welcome_seen and s.accent == "gold"                                     # good values kept


def test_config_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("HYPERSPONGE_HOME", str(tmp_path))
    assert S.settings_path() == tmp_path / "settings.json"


def test_app_applies_and_collects_settings():
    s = S.Settings(mode="4d", show_inset=False, fov=64.0, view_range=90.0,
                   style={"style": "wdepth", "background": "light", "quality": 0.8, "bogus": 1})
    app = App(None, (800, 600), settings=s)
    assert app.mode == "4d" and not app.show_inset
    assert app.style.style == "wdepth" and app.style.background == "light" and app.style.quality == 0.8
    assert app.cams["3d"].fov == 64.0 and app.cams["4d"].view_range == 90.0
    app.set_mode("3d")                                       # W-depth is 4D only
    app.set_fov(55.0)
    app.style.fog = False
    out = app.collect_settings()
    assert out.mode == "3d" and out.fov == 55.0 and out.style["style"] == "sponge" and out.style["fog"] is False
    assert App(None, (800, 600), settings=S.from_dict({"settings": json.loads(json.dumps(
        {"settings": S.asdict(out)}))["settings"]})).style.fog is False


def test_app_mode_argument_wins_over_the_saved_mode():
    app = App("2d", (800, 600), settings=S.Settings(mode="4d"))
    assert app.mode == "2d"


def test_bad_style_values_are_repaired():
    app = App(None, (800, 600), settings=S.Settings(style={"style": "nope", "palette": "x", "occlusion": 7.0}))
    assert app.style.style == "sponge" and app.style.palette == "pastel" and app.style.occlusion == 1.0


def test_reset_settings_keeps_the_welcome_card_closed():
    app = App(None, (800, 600), settings=S.Settings(accent="lime", welcome_seen=True, fov=80.0))
    app.reset_settings()
    assert app.settings.accent == "gold" and app.settings.welcome_seen and app.cams["3d"].fov == 50.0


def test_selftest_never_writes_the_users_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HYPERSPONGE_HOME", str(tmp_path))
    app = App(None, (800, 600), settings=S.Settings())
    assert app.save_settings() and (tmp_path / "settings.json").exists()
    app.selftest = object()
    (tmp_path / "settings.json").unlink()
    assert not app.save_settings() and not (tmp_path / "settings.json").exists()


@pytest.mark.parametrize("mode", ["2d", "3d", "4d"])
def test_hud_texts(mode):
    from hypersponge.ui import hud
    app = App(mode, (800, 600), settings=S.Settings())
    app.fb = (800, 600)
    assert "HYPERSPONGE" not in hud.place_text(app) and hud.place_text(app)
    assert hud.picture_status(app)[0] == "STARTING"
    assert hud.ruler_max(0) == 10 and hud.ruler_max(41) == 50 and hud.ruler_max(3000) == 5000
    assert hud.gpu_short("NVIDIA GeForce RTX 5060 Ti/PCIe/SSE2 | OpenGL 4.6 | NVIDIA") == "RTX 5060 TI"
    assert hud.gpu_short("llvmpipe (LLVM 20) | OpenGL 4.5") == "SOFTWARE OPENGL (LLVMPIPE)"
    chips = hud.chips(app)
    assert ("OVERVIEW" in chips) == (mode != "2d")
    if mode == "4d":
        assert hud.place_text(app) == "4D MENGER SPONGE · DIAGONAL SLICE"
    if mode == "3d":
        assert hud.place_text(app) == "3D MENGER SPONGE"
