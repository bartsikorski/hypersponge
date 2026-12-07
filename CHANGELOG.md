# Changelog

## 0.8.0 (unreleased)

The simplex family in its regular form.

- **Regular Sierpinski triangle, tetrahedron and pentatope.** The Explore tab's shape list now has
  each simplex twice: the regular form, with every edge the same length, and the corner form of
  0.7.0. A simplex picked from another shape starts regular; the halving rules (m = 3, 4) stay in
  corner form. The triangle stands on its base and the tetrahedron on a face, apex up.
- Zoom still has no limit: positions stay in the corner form's base-2 digits and the camera sees
  them through a fixed linear map that never shortens a distance, so the distance estimates, the
  motion rule and the picture checks carry over unchanged.
- **4D slices of the regular pentatope**: the corner form's presets seen through the same map.
  The start slice is again the regular Sierpinski tetrahedron; "Corner" is called "Facet" here.
- **Triangle holes drawn whole.** In 2D each middle triangle of the Sierpinski triangle is now one
  hole with one colour (in the Levels style, the colour of its level), and the area outside the
  big triangle is background. This applies to the corner form too.
- The inset map draws the triangle's outline in 2D and centres the regular shapes.
- `render --simplex` renders the regular form, `--simplex --corner` the corner form.
- Settings saved by 0.7.0 with a simplex open it in corner form.
- Tests: the map's geometry and presets, the camera fuzz in regular 3D and 4D, world-space zoom
  and pan in 2D, three marcher scenes and three carpet cases in regular form, the triangle hole
  colours, and a corner-form switch in each mode of the scripted session.

## 0.7.0 (unreleased)

The simplex family: the Sierpinski triangle, tetrahedron and pentatope, in corner form.

- **Sierpinski triangle, tetrahedron and pentatope** at the end of the Explore tab's shape list.
  They follow the same rule as the sponges with halves instead of thirds: a point goes when two or
  more of its coordinates are in the upper half at some level. Zoom still has no limit (positions
  are kept in base 2 for these shapes). In 3D and 4D the m slider also offers the **Halving rule**
  with m = 3 or 4.
- They are drawn in their corner form, with right angles at the origin. The regular form comes in
  a later version.
- **4D slices of the pentatope** have their own presets: the start slice x + y + z + w = 1/2 is
  exactly the regular Sierpinski tetrahedron; Corner, Dust and three more slices sit where they
  cut the pentatope. The camera starts looking at the simplex's centre, and the inset map draws
  the simplex.
- The depth reads in powers of 2 for these shapes. `render --simplex` renders them from the
  command line (`--m 3` for the halving rule).
- Rendering: walls of many levels meet in base 2, so the level table is pruned to stay short at any
  depth, holes that touch face to face are joined, and a hit where several holes meet is checked
  against the nearby cells, so no thin sheets, lines or dots appear in empty space. The sponges'
  pictures do not change.
- On slow machines (CPU mode) the long-frame guard goes back to fewer bands as soon as one band
  takes under 25 ms, so after a slow view the next still pictures finish in far fewer frames.
- Tests: the base-2 estimator against brute force and exact fractions in 2D, 3D and 4D, the
  shader against numpy for four new scenes, five triangle cases in 2D, a camera fuzz on the new
  shapes, the false-hit check, and 8 new steps in the scripted session.

## 0.6.0 (unreleased)

Shapes of your own: a grid editor for the kept pieces.

- **Grid editor** in the Explore tab: the 3^n pieces of a cell as squares (2D one 3 x 3 grid, 3D
  three layers, 4D nine layers). Click a piece to keep or remove it; the shape changes at every
  level and the zoom still has no limit. A shape list holds the m rules and new presets: **Vicsek
  cross**, **Vicsek saltire**, **Corners removed** and **Mosely snowflake** (in 2D: corners and
  centre removed). A grid that equals an m rule becomes that rule again.
- The shape of each mode is saved with the other settings.
- `render --shape vicsek-cross` (or `--keep 010111010`, one digit per piece) renders them from the
  command line.
- The HUD shows GRID 7/27 instead of the rule's m for these shapes.
- Tests: the new estimator against brute force in 2D, 3D and 4D and against exact fractions, the
  shader against numpy for three new scenes in 3D and 4D and three in 2D, a camera fuzz on five
  shapes with the eye checked against the exact rule, saving, the editor's toggle, and 8 new steps
  in the scripted session (88 in all).

## 0.5.0 (unreleased)

Orbit about a point, and a Windows program that needs no Python.

- **Orbit about the point under the cursor**: once inside the sponge, Ctrl + left-drag or
  middle-drag circles the point you grab, which stays under the cursor while the view turns
  around it (a small ring marks it). Every bit of the arc obeys the motion rule, so a wall in the
  way slows the turn to a stop instead of letting the camera through. In overview it is the
  ordinary turn about the centre.
- **Hypersponge.exe**: `Build Hypersponge.exe.bat` makes a stand-alone folder with
  `Hypersponge.exe` (windowed) and `hypersponge-cli.exe` (render, info, bench). Pushing a tag
  `v*` builds it on GitHub and attaches a zip to the release.
- **CPU mode** (`--software`, as in mandelscope): Mesa's llvmpipe instead of a graphics card,
  for virtual machines and remote desktops. `get-mesa` downloads Mesa on Windows.
- The Desktop and Start-menu icons start a windowed launcher: errors go to
  `%LOCALAPPDATA%\hypersponge\hypersponge.log` and a message box, and F12 pictures go to
  Pictures.
- CI: a Windows job runs every test and the scripted session on llvmpipe, builds the program
  and checks that it starts.
- Tests: the orbit keeps its pivot in place to 1e-9 and never enters solid (fuzz), CPU-mode
  switches, and an orbit step in the scripted session (80 steps).

## 0.4.0 (unreleased)

A new interface in the style of mandelscope's Cinematic HUD, and game controllers.

- **Game controllers** (PlayStation, Xbox, Switch Pro, ...): left stick flies or pans, right stick
  turns, R2 / L2 dive in and out, D-pad rises and rolls, R1 is faster. In 4D, hold L1: the right
  stick turns the slice into the fourth direction and the left stick slides it. Buttons switch
  mode, style and preset slice, toggle auto slide, reset, and save a picture. A Controller tab
  sets speed, dead zone and inversion; F1 lists every button.

- The picture fills the window. The shape and picture status sit top left, an icon row top right
  (2D, 3D, 4D, Home, picture, full screen, inset map, panel, controls), the depth as a large
  power of 3 with a ruler bottom left, and the frame figures beside the inset map bottom right.
- An outlined side panel with tabs: Explore, 4D slice (in 4D), Look and Settings.
- Five accent colours (gold by default), Inter and JetBrains Mono fonts, messages as pills at the
  top, a welcome card on the first start and a new controls card (F1).
- Settings are saved between runs in `%APPDATA%\hypersponge\settings.json`: the last mode, the
  look, field of view, view distance, inset map, accent, panel and interface size.
  `gui --mode` still chooses the start mode when given.
- The 3D and 4D modes share the field of view and view distance.
- Fixed: switching to 2D while the 3D view was still settling raised an error every frame.
- Tests: settings, HUD texts, the controller mapping with a 3,000-reading fuzz, and 11 new steps in
  the scripted session (79 in all).

## 0.3.0 (stage 3, unreleased)

The 4D sponge, seen through a 3D slice. The Mode group's 4D button now works.

- Six preset slices: Menger (w = 1/4, exactly the 3D sponge), Dust (w = 1/2, exactly Cantor
  dust), Diagonal (the start), Face diagonal, Cell diagonal and Generic. Home returns to the last
  preset.
- Turn the slice into the fourth direction with Shift + left-drag or the keys 1 to 6; slide it
  with Shift + wheel or comma and period; the offset slider moves it across the whole object.
  In the overview the slice always meets the cube; inside, the camera never enters the solid.
- Six plane jogs (xy to zw) turn the object in its own planes; auto slide and auto turn.
- The W-depth style colours each point by its w coordinate.
- 4D inset map: the tesseract, the four axes and the outline of the slice.
- `render --mode 4d --preset NAME`; `info` checks the marcher on an oblique 4D slice; `bench`
  adds two 4D scenes.
- Tests: the 4D camera rules, presets and automatic motion, a 4D fuzz, a zoom to 3^-100 on an
  oblique slice, golden scenes 9 to 14, the Menger and Dust identities, the 4D input mapping
  and inset map, and 19 4D steps in the scripted session.

## 0.2.0 (stage 2, unreleased)

The 3D Menger sponge. The program now starts in 3D.

- Fly around and into the sponge: left-drag turns it (overview) or looks around (inside), the
  wheel moves 20% of the way to the surface under the cursor, right-drag slides, W A S D R F fly,
  Q E roll, Home returns to the overview. The camera never enters the solid and zoom has no limit.
- Styles Sponge, Levels, Axes and Clay with fog and occlusion; field of view and view distance
  sliders; rule m = 1 to 3 and max level; 3D inset map with the eye and its view direction.
- Long-frame guard: on a slow GPU frames are drawn in bands so the window stays responsive.
- `hypersponge bench` prints frame times for 8 scenes at 1080p and 4K; `info` also checks the
  3D shader; `render` makes 3D stills (`--dive`, `--cursor`, `--fov`, `--no-fog`).
- `Install Hypersponge.bat`: one double-click sets everything up and puts a Hypersponge icon on
  the Desktop and in the Start menu.
- Tests: the 3D camera rules and fuzzing, frames, the marcher against numpy, golden scenes 5 to
  8, the 3D identity, the long-frame guard, and the 3D steps of the scripted session.

## 0.1.0 (stage 1)

The first program: the 2D Sierpinski carpet with unlimited zoom.

- `hypersponge` (or `run.bat`) opens the window: drag or W A S D to pan, the wheel to zoom about
  the cursor, Home to reset. The panel has the Mode, Shape, Style, View and Help groups; the 3D
  and 4D buttons are shown disabled until stages 2 and 3.
- Rule m = 1 (Cantor dust) and m = 2 (carpet), max level 1 to 12 or unlimited.
- Styles Sponge, Levels (palettes Pastel, Ember, Ice) and Clay, dark or light background, and
  Inverted (holes and material swapped).
- Status bar with the depth as 3^-E, frames per second, render scale and table rows; it says
  when the whole view is inside one hole. Inset map of the square and the view (M). Controls
  window (F1), hide the panel (Tab), full screen (F11), save a PNG without the interface (F12).
- `hypersponge render` makes stills without a window, down to any depth (`--dive`, `--cursor`,
  `--center`, `--height`); `hypersponge info` checks the 2D shader against numpy on this GPU.
- Accumulation of 16 jittered samples while the view is still; dynamic resolution while moving.
- Tests: the prototype checks as pytest, golden pictures 1 to 4, the 2D identities, and a
  scripted GUI session (`hypersponge gui --selftest report.json`) that zooms to depth 3^-300.
  CI on Ubuntu with Mesa llvmpipe under Xvfb.
