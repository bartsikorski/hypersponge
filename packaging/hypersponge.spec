# PyInstaller spec - one-folder build with two programs sharing the same files:
#   Hypersponge.exe      windowed explorer (double-click)
#   hypersponge-cli.exe  console tool: gui / render / bench / info
# Build with "Build Hypersponge.exe.bat" (or: uv run --with pyinstaller pyinstaller packaging/hypersponge.spec)
import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
PKG = os.path.join(ROOT, "hypersponge")

datas = [
    (os.path.join(PKG, "render", "shaders"), "hypersponge/render/shaders"),
    (os.path.join(PKG, "assets"), "hypersponge/assets"),
]
binaries = []
hiddenimports = collect_submodules("hypersponge") + collect_submodules("glcontext") + ["moderngl"]
SKIP = ("demos_python", "demos_cpp", "demos_assets", "imgui_terminal", "immvision", "doc")


def _keep(name):
    parts = name.replace("\\", "/").replace(".", "/").split("/")
    return not any(p in SKIP for p in parts)


d, b, h = collect_all("imgui_bundle")
datas += [x for x in d if _keep(x[1]) and _keep(os.path.basename(x[0]))]
binaries += b
hiddenimports += [x for x in h if _keep(x)]

excludes = ["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PyQt5", "PySide6",
            "cv2", "pydantic", "pydantic_core", "yaml", "pyte", "torch", "sympy",
            "imgui_bundle.demos_python", "imgui_bundle.demos_cpp", "imgui_bundle.imgui_terminal"]
ICON = os.path.join(PKG, "assets", "hypersponge.ico")


def analysis(script):
    return Analysis([os.path.join(SPECPATH, script)], pathex=[ROOT], binaries=binaries, datas=datas,
                    hiddenimports=hiddenimports, excludes=excludes, noarchive=False)


a_gui = analysis("Hypersponge.py")
a_cli = analysis("hypersponge_cli.py")
pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)

exe_gui = EXE(pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="Hypersponge", console=False,
              icon=ICON if sys.platform == "win32" else None, upx=False)
exe_cli = EXE(pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="hypersponge-cli", console=True,
              icon=ICON if sys.platform == "win32" else None, upx=False)

coll = COLLECT(exe_gui, exe_cli,
               a_gui.binaries, a_gui.datas, a_cli.binaries, a_cli.datas,
               upx=False, name="Hypersponge")
