"""Settings kept between runs: settings.json in %APPDATA%\\hypersponge (Linux and others:
$XDG_CONFIG_HOME/hypersponge or ~/.config/hypersponge; HYPERSPONGE_HOME overrides both).

Pure Python, no window: the tests read and write it directly.  A missing, broken or older file
falls back to the defaults field by field, and unknown keys are ignored, so a newer file still
opens in an older version.  Camera positions are not saved: every start opens in the overview.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields  # noqa: F401  (asdict is used by callers)
from pathlib import Path

VERSION = 1
ACCENTS = {"ice": (0.561, 0.827, 1.0), "gold": (0.949, 0.757, 0.306), "coral": (1.0, 0.541, 0.502),
           "lime": (0.714, 0.941, 0.612), "lilac": (0.788, 0.722, 1.0)}
TABS = ("explore", "slice", "look", "controller", "settings")


@dataclass
class Settings:
    mode: str = "3d"                    # mode at the last exit
    accent: str = "gold"                # interface accent: one of ACCENTS
    panel_open: bool = True             # the side panel (the icon row's panel button)
    panel_tab: str = "explore"          # one of TABS
    show_inset: bool = True             # M
    show_hints: bool = True             # the first-run hint line and tooltips on the readouts
    welcome_seen: bool = False          # the welcome card was closed
    ui_scale: float = 0.0               # 0 = follow the system's display scaling
    # look (render.styles.StyleSettings)
    style: dict = field(default_factory=dict)
    # shape per mode: {"2d": {"m": 2, "max_level": null, "keep": "0101..." or null}, ...}
    shapes: dict = field(default_factory=dict)
    # 3D and 4D view
    fov: float = 50.0
    view_range: float = 40.0
    # game controller (used from the gamepad pull request on; kept here so the file stays stable)
    pad_enabled: bool = True
    pad_speed: float = 1.0
    pad_deadzone: float = 0.15
    pad_invert_look: bool = False
    pad_invert_zoom: bool = False

    def clean(self) -> "Settings":
        """Clamp every field to its range and replace values of the wrong kind by the default."""
        d = Settings()
        for f in fields(self):
            v, dv = getattr(self, f.name), getattr(d, f.name)
            if isinstance(dv, bool):
                ok = isinstance(v, bool)
            elif isinstance(dv, float):
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
                if ok:
                    v = float(v)
            else:
                ok = isinstance(v, type(dv))
            setattr(self, f.name, v if ok else dv)
        if self.mode not in ("2d", "3d", "4d"):
            self.mode = d.mode
        if self.accent not in ACCENTS:
            self.accent = d.accent
        if self.panel_tab not in TABS:
            self.panel_tab = d.panel_tab
        self.ui_scale = 0.0 if self.ui_scale <= 0 else min(3.0, max(0.5, self.ui_scale))
        self.fov = min(90.0, max(30.0, self.fov))
        self.view_range = min(300.0, max(10.0, self.view_range))
        self.pad_speed = min(4.0, max(0.25, self.pad_speed))
        self.pad_deadzone = min(0.4, max(0.05, self.pad_deadzone))
        self.shapes = {k: v for k, v in self.shapes.items() if k in ("2d", "3d", "4d") and isinstance(v, dict)}
        return self


def config_dir() -> Path:
    env = os.environ.get("HYPERSPONGE_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "hypersponge"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "hypersponge"


def settings_path() -> Path:
    return config_dir() / "settings.json"


def from_dict(d) -> Settings:
    s = Settings()
    if isinstance(d, dict):
        names = {f.name for f in fields(Settings)}
        for k, v in d.get("settings", {}).items() if isinstance(d.get("settings"), dict) else ():
            if k in names:
                setattr(s, k, v)
    return s.clean()


def load(path: Path | None = None) -> Settings:
    path = settings_path() if path is None else Path(path)
    try:
        return from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return Settings()


def save(s: Settings, path: Path | None = None) -> bool:
    path = settings_path() if path is None else Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": VERSION, "settings": asdict(s)}, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception:
        return False
