# Hypersponge

A small desktop explorer for one fractal family in three modes: the Sierpinski carpet (2D), the
Menger sponge (3D) and the 4D Menger sponge seen through a moving 3D slice. All three zoom
without limit. The same rule with halves instead of thirds gives the Sierpinski triangle,
tetrahedron and pentatope, also without a zoom limit, regular or in the corner of the cube.

**Status: stage 4, extras.** All three modes work: the 2D carpet, the 3D Menger sponge and the 4D
sponge seen through a 3D slice that turns and slides. Zoom has no limit in all three. Version
0.4.0 brings an interface in the style of mandelscope's Cinematic HUD, settings saved between
runs, and game controller support.

![The interface in 4D (software OpenGL)](docs/images/interface.jpg)

![The regular simplices: the Sierpinski tetrahedron, a dive into it, two slices of the pentatope, the triangle and a deep zoom on its base](docs/images/regular.jpg)

![The corner form of 0.7.0: the tetrahedron, a dive into it, two slices of the pentatope, the triangle and a halving rule](docs/images/simplices.jpg)

![Fourteen stills rendered by the prototype](prototype/images/contact_sheet.png)

These stills come from the prototype: the real fragment shaders on a software OpenGL renderer,
driven by the prototype camera. Top row: the carpet, the carpet at depth 3^-150, Cantor dust,
the Menger sponge. The rest are the 3D sponge from inside and slices of the 4D sponge.

## Run it (Windows)

Needs any GPU with OpenGL 3.3. Double-click `Install Hypersponge.bat` once: it installs
[uv](https://docs.astral.sh/uv/) if needed, Python 3.12 and the packages, checks OpenGL, and puts
a Hypersponge icon on the Desktop and in the Start menu. Run it again after an update. From a
terminal in the repository folder:

```
run.bat                                     the window (same as: uv run hypersponge)
run.bat render -o sponge.png --dive 200 --cursor 30,-12
run.bat render -o slice.png --mode 4d --preset generic --style wdepth
run.bat render -o cross.png --shape vicsek-cross --style levels
run.bat render -o tetra.png --simplex --style levels
run.bat render -o corner.png --simplex --corner --mode 2d
run.bat render -o deep.png --mode 2d --dive 1500 --cursor 137.5,-120.5
run.bat info                                OpenGL details and the shader checks
run.bat bench                               frame times on this GPU
uv run pytest -q                            the tests
```

In 3D: left-drag to turn the sponge (or look around once inside), Ctrl + drag or middle-drag
to circle the point under the cursor once inside, the wheel to fly towards the point under the
cursor, right-drag to slide, W A S D R F to fly, Q E to roll. In 2D: drag or
W A S D to pan, the wheel to zoom about the cursor. In 4D the 3D controls work in the slice,
and Shift + left-drag turns the slice into the fourth direction, Shift + wheel (or comma and
period) slides it, and 1 2, 3 4, 5 6 turn right, up or forward into the fourth direction. The
Explore tab's shape list and grid editor make other shapes: click the pieces of a cell to keep
or remove them (Vicsek cross, snowflake and others are in the list). At the end of the list are
the Sierpinski triangle, tetrahedron and pentatope, which halve instead of splitting in thirds,
in their regular form and in corner form.
The side panel's 4D slice
tab has six presets, the offset, turns in each plane, auto slide and auto turn. Everywhere: Home to reset, Tab to hide the interface, F1 for the controls, M for the inset
map, F11 for full screen, F12 to save a PNG. The icon row top right switches modes, and the
Settings tab picks the accent colour and interface size. Settings are kept in
`%APPDATA%\hypersponge\settings.json`.

A game controller works too: left stick flies, right stick turns, R2 / L2 dive, and in 4D holding
L1 turns the sticks into slice controls (F1 lists every button).

### The stand-alone program

`Build Hypersponge.exe.bat` builds `dist\Hypersponge\Hypersponge.exe` (with `hypersponge-cli.exe`
for the commands above); copy the whole `dist\Hypersponge` folder anywhere, no Python needed. A
tag `v*` pushed to GitHub builds the same folder as a zip on the Releases page, with Mesa's
software OpenGL in `software\`.

Without a usable OpenGL 3.3 driver (a virtual machine, a remote desktop), add `--software` to
any command to run on the processor with Mesa's llvmpipe: slower, the same pictures. From the
source folder, `run.bat get-mesa` downloads Mesa once (on Linux it is part of the system).

## What is here

| Path | Content |
| --- | --- |
| [`hypersponge/`](hypersponge) | The program: `core/` (rule, positions, level table, distance estimator, frames, cameras), `render/` (shaders, renderer, styles), `ui/` (window, panel, inset map, help, scripted session), `cli.py` |
| [`tests/`](tests) | pytest: the prototype checks, both shaders against numpy, golden pictures, the camera rules, the command line, and a scripted GUI session |
| [`docs/design-notes.md`](docs/design-notes.md) | The full design: the maths, rendering, camera and controls, interface, code layout, test plan, stages, and reference sections for whoever writes the code |
| [`packaging/`](packaging) | PyInstaller spec and entry scripts for `Hypersponge.exe` |
| [`prototype/`](prototype/README.md) | Reference code (numpy and GLSL) and seven check scripts. Everything the design claims as verified is checked here |

## The idea in short

- One rule defines every shape. A point of the unit cube is removed at level k when at least m
  of its coordinates lie in the middle third at that level. With m = 2 this gives the carpet in
  2D, the Menger sponge in 3D and its analogue in 4D.
- A position is stored as base-3 digits (base 2 for the simplices), so zoom has no limit. Each frame the CPU builds a short
  table of nearby walls relative to the camera, and a float32 shader does the rest.
- 3D and 4D use distance-estimator ray marching. 4D is shown as a 3D slice that can be turned
  into the fourth direction and slid along it.

## Plan

1. Skeleton, core and the 2D carpet.
2. The 3D sponge.
3. The 4D slice.
4. Extras, picked after stage 3.

Section 19 of the design notes holds a brief for each stage.

## Run the prototype checks

Needs [uv](https://docs.astral.sh/uv/). The shader check needs any OpenGL 3.3; on Linux without
a GPU, Mesa llvmpipe under `xvfb-run` is enough.

```
cd prototype
./run_all.sh
```

## Stack

Python 3.12, uv, numpy, moderngl, Dear ImGui (imgui-bundle), OpenGL 3.3. Windows first. The
same stack as [mandelscope](https://github.com/bartsikorski/mandelscope), without its deep-zoom
machinery.

## Licence

MIT, see [LICENSE](LICENSE). The bundled fonts have their own licences, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
