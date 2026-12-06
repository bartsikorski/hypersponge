"""Windowed entry point (no console window).

Used by the Desktop and Start-menu shortcuts (``pythonw -m hypersponge.launcher``) and by the
stand-alone ``Hypersponge.exe``.  Output goes to a log file instead of a console, F12 pictures go
to the Pictures folder, and a fatal error is shown in a message box instead of vanishing.
"""
from __future__ import annotations

import faulthandler
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "hypersponge"


def pictures_dir() -> Path | None:
    p = Path.home() / "Pictures"
    return p if p.is_dir() else None


def _message_box(title: str, text: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)      # MB_ICONERROR
            return
        except Exception:
            pass
    try:
        print(f"{title}: {text}", file=sys.__stderr__ or sys.stderr)
    except Exception:
        pass


def _redirect_output() -> Path | None:
    """Without a console sys.stdout and sys.stderr are None: send them to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    d = log_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        path = d / "hypersponge.log"
        if path.exists() and path.stat().st_size > 2_000_000:
            path.replace(d / "hypersponge.old.log")
        f = open(path, "a", encoding="utf-8", buffering=1)
        f.write(f"\n===== Hypersponge started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        sys.stdout = f
        sys.stderr = f
        try:
            faulthandler.enable(f)
        except Exception:
            pass
        return path
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    log = _redirect_output()
    pics = pictures_dir()
    if pics is not None and "HYPERSPONGE_SHOTS" not in os.environ:
        os.environ["HYPERSPONGE_SHOTS"] = str(pics)
    try:
        from .cli import main as cli_main
        return int(cli_main(list(sys.argv[1:] if argv is None else argv)) or 0)
    except SystemExit as e:
        return int(e.code or 0) if isinstance(e.code, int) else 0
    except BaseException as e:            # noqa: BLE001 - last line of defence
        tb = traceback.format_exc()
        try:
            print(tb, file=sys.stderr, flush=True)
        except Exception:
            pass
        hint = ""
        low = (str(e) + tb).lower()
        if "opengl" in low or "glcontext" in low or "context" in low:
            hint = ("\n\nHypersponge needs OpenGL 3.3. Update the graphics driver, then start it again.")
        _message_box("Hypersponge could not start",
                     f"{type(e).__name__}: {e}{hint}" + (f"\n\nDetails are in\n{log}" if log else ""))
        return 1


if __name__ == "__main__":
    sys.exit(main())
