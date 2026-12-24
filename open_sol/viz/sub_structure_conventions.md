# open_sol/viz — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). What each module, class and page block does is in
its docstring / block comment; this file keeps the rules that span files. GUI-side rules (PlotStyle sharing, Export
plot, imports of `viz.common` / `DARK_CMAPS`, canvas cell edges) live in the gui sub file.

## Matplotlib figures (visualization, result_plots, curve_figure, scene_figure, frame_figure; films: below)

- A table result carrying extras `figure: 'frame'` (frame_shape) saves as frame_figure's line drawing, not as a table
  (`save_result_figure` branches on it first); its extras are the frame type's (mechanics sub file, Frame).

- Every figure is a pyplot-free `matplotlib.figure.Figure` (`_new_figure` in visualization / result_plots): no backend
  switch, nothing in pyplot's registry, nothing to close. The Visualizer holds its Simulation weakly: never give it a
  strong back-reference (the cycle kept dropped script Simulations' GPU arrays until a full gc).
- A new EM physics class joins `Visualizer._em_solvers` (annotations, material map, boundary bars and the dashboard
  read it); a new EM source / monitor class needs its branch in `_annotate_sources` / `_annotate_monitors`, which
  raise TypeError on an unknown class. Open: BORPhysics is not in `_em_solvers` yet (its point current, mode
  port and monitor classes in fdfd_bor / bor_ports need branches first), so the BORFocusedBeam branch draws nothing.
- A panel both modules draw lives once in visualization (`_draw_map`, `_draw_timeseries`, `_draw_flux_panel`,
  `_draw_far_field_panel`; result_plots passes `ascii_text=True`) and result_plots reuses its private helpers; never a
  copy. result_plots takes analytic curves already evaluated (api's job: viz never imports model) and draws them over
  the panel's own abscissa scale (`_draw_timeseries` returns it), never with a second iteration / time test.
- Legends of user-named lines list (line, label) pairs explicitly (result_plots `_legend`, curve_figure): matplotlib's
  automatic legend drops labels starting with '_' (a valid curve / series name).
- Per-pixel reductions of fields live in `display_reduce` (the one rule; model, app_state and io import it from viz):
  scene_figure's cut planes above `plane_cells` go through it too, never a strided pick. Open: `_draw_cells`
  (save_field_figure) still draws native arrays through pcolorfast without a peak reduction.
- Vector overlays of static field figures (`result_plots._draw_vectors`: streamlines / arrows) resample through the
  field viewer's `_uniform_flow`, and api picks the components through the page's `api.pages.flow_plan` (any_type
  for figures): the figure and the page's flow arrows follow one field and one resampling rule; a change of either
  rule changes both.
- Every cell map goes through `_draw_cells` (pcolorfast: cost follows output pixels; never pcolormesh); native graded
  cells pass their edges (`field_data_edges` / `common.edges_from_centers`), never uniform cells over the extent.
- Every wavelength axis / label in nm, as in the GUI (`visualization.WAVELENGTH_UNIT`,
  `core.wavelengths.wavelength_label`).
- curve_figure is the GUI's Export plot: the figure size is exact through the constrained layout (never
  bbox_inches='tight'); the GUI preview calls the same `scale_bar_layout` / `scale_bar_origin`; PlotStyle holds only
  data-independent settings (gui sub file).
- scene_figure puts every solid face (and the field planes) into ONE Poly3DCollection so mplot3d depth-sorts across
  objects; painter's sorting can still fail on interpenetrating faces and ~1e4 faces is the practical ceiling (what
  `model.scene_3d.build_scene`'s automatic n_segments aims below).

## Film figures (film_figure, film_render, film_scene)

- One `film_view` result gives several pictures: `film_pictures(scene)` names them, `Results._film_figure_jobs` files them as
  `<physics>.film_view_<picture>`. They stand for the field figures of a film on an outline or 3D faces, whose grid cells
  are slivers (`Results._figure_jobs` leaves those fields out). A new picture joins `film_pictures` and `_DRAWERS`.
- `film_scene.py` holds the look (colours, vortex marks) for figures and page; the data class is `core.film_scene`.
- mplot3d cannot draw a thin film over its solid: `film_render.render` is a depth buffer in numpy (3 to 4 s per picture, the
  time goes with the triangles). Body faces under the film are dropped (`_uncovered`) by matching centres of cells.
- Enlargement (`_lift`) is one round factor per picture, limited by the free space over the film (`_free_space`) so films
  across a gap or hole do not touch, and always written in the caption, as is the drawn peak of a wave.
- Nothing off the scale may wear a colour of the scale: helium in bulk (holes full of it, the enlarged corner) is
  `BULK_COLOR` (the page's teal: change both), in wave figures as ring and dot on the mouth (`_mouth_marks`); where a film
  ends a wave figure is grey (`CUT`), other figures take the value there.
- The cut along the axis (`_cut`) has one outline round all helium: surfaces as broad lines first, fillings over their inner
  halves, the solid last; raised films of an inner corner meet at the line that halves it (`_joined`). A fillet to scale
  mostly hides in the raised film, so `_corner_inset` shows it at one scale with the film, walls straight like the solver.
- Arrows are drawn by `_arrow`, not matplotlib's arrow styles: their head leaves a curved line.
- Text is ASCII (um, g0/2pi) like all figures here. A sheet is 4.6 inches wide with no text under `TEXT` = 9 pt (6.2 pt at
  8 cm width); a wider sheet needs larger text. Axes are placed in the shares of the picture's own height (`room`);
  `_Sheet.save` adds heading, facts, legend and captions above and below it, so they never run into the picture.
- `film_view_traps` replaces the field figure of `vortex_energy` (`Results._figure_jobs`), whose own range hides the traps.
  Contours of its enlargement cover only the hollow round the trap (`_around`): at the edge the energy falls through every
  level again. `ENERGY_BELOW` is a colour of no scale, so that this rim does not look like a trap.
- Moving vortices that stay within `SHORT_WAY` of the film are drawn in a window (`_window`) with a small map.
- Marks and arrows are sized in points (`_points`, after the limits of the axes are set), not in shares of the film.
- Helium in a corner wears the last colour of a thickness, in a wave the colour of its own rise, which clips; how far beyond
  the bar it goes stands under the bar.
- A field with one row of cells (1D models) is drawn as a curve by `save_field_figure`.

## HTML pages (mode_player, field_viewer, film_viewer)

- The pages are self-contained on purpose (hand-written WebGL2, data embedded at `DATA_MARKER`, work offline in a
  talk): no external scripts, fonts or CDNs. JavaScript they share lives once in `page_common.js` (base64
  helpers, `CMAPS` / `CMAP_CHOICES`, vector math and the camera matrices, `mirrorImages`, the Plot settings store and
  panel glue, bounds / axis limits / stretch, axes, heading, colour bar, movable overlay parts, the MP4 encoder and
  muxer with `video`), spliced in at each page's `/*__PAGE_COMMON__*/` line by `page_common.render_page` when the page
  is written (never a `<script src>`); a page keeps its own orbit frame, camera fit and Record button glue. Its top
  level declares only functions, constants and state with plain start values that read nothing of the page; its functions
  read page globals by name when called (the list is its header comment: a page must declare every one of them before
  the first call). Page and common code share one scope: a page `const` / `let` of a common name is a SyntaxError (blank
  page), a page function of a common name silently replaces it. It never holds a closing script tag
  or a data marker (render_page refuses both). A new page file joins pyproject's package-data, as page_common.js.
  The web GUI serves page_common.js too, wrapped in a function as /static/video.js (web.animation_api: its MP4
  recorder for canvas movies; `recordVideo` awaits `step`, which may return a Promise): its top-level rule holds there.
  CSS (theme variables, `.empty[hidden]`) is still per page: change both.
- Embedded: the web GUI shows the pages in an iframe of its Viewer panel (same origin). Each page takes the
  app theme from a `message` {open_sol_theme: 'light' | 'dark'} of its parent (same origin only; not stored, so a page
  opened on its own keeps its own choice); a new theme-dependent drawing redraws there as in its Theme button.
- Page choices (`store`: colormap, plot settings, part offsets, 3D, flow, contours) are sessionStorage: they last
  for the browser tab (a page the Viewer panel rewrites keeps them), never across browser sessions. Two
  exceptions in localStorage: the page's own theme (store key 'theme'), as the user asked the light / dark choice be
  kept, and field_viewer's 3D view (key 'view3d').
- Changing the field never changes the 3D view: each field is its own page (Qt opens a new browser tab, the web GUI
  reloads its iframe), so a 3D page opens on the view the last page of the same box was left with (`saveView` /
  `keptView` / `restoreView`; dropped after `VIEW3D_HOURS`). A new view control (camera, what is drawn) joins
  `currentView` and `restoreView`; what belongs to the field (levels, colours, limits, frame) stays out. Without a kept
  view a volume page opens on 'cloud', signed or not.
- Plot settings (every page): a page takes the keys and checks from `DATA.figure_rules` (`FIGURE_CHOICES` /
  `_RANGES` / `_LIMITS` / `_LENGTHS` / `_VALUES` / `_COLORS` of page_common.py; `_COLORS` keys take a word or '#rrggbb'
  (a select with 'Custom' beside a colour picker); `_VALUES` and colour limits are in the field unit (mode_player:
  normalised, fractions of the mode's largest value)
  and remembered per file only for the same quantity, `fieldUnitKey`; a numeric choice ('auto' | 4) is read back from
  its select by `FIGURE_CHOICES`); a new setting also needs its default in the page's
  `FIGURE_STYLE`, an `fs_<key>` panel input and a line in describe's export_html entry (choices and ranges there are
  read from `FIGURE_*`; defaults are prose). mode_player offers the subset `MODE_FIGURE_KEYS` (any other key raises): a
  setting joins it only with its input and default on that page. `FIGURE_MATERIALS` ({name: {color, alpha}}) is
  field_viewer's exception: no
  `FIGURE_STYLE` entry or fs_<key> input; the page keeps it in `matStyle` (geometry block: per-file memory, Materials
  rows built in the Plot settings block, `changedSettings` adds it) and every material colour / opacity is read through
  `materialRgb` / `materialCss` / `materialAlpha` / `materialHidden` / `materialSolid`, never `GEOM.materials[i].color`
  directly. Opacity 1 is solid: `drawGeometry` / `drawRevolution(view, proj, solid=true)` draw those surfaces opaque
  with depth writes (polygon offset, so edges and rings stay on top) before flow and everything see-through; the
  see-through passes skip them.
- Mirror images of the mode page: `PlayerMirror` planes sit on the result's `window` (outer faces without PML; a result
  saved without it gets a RuntimeWarning and no Mirror button), never on the mesh bounds (a body may end short of the
  plane). The shader images the linear quantities itself: displacement s a u, normal stress / strain s, shear s a_i a_j,
  potential s; energies and invariants keep their value, so `quantityLimit` needs no images. A new quantity that is not
  an invariant needs its image rule there. A Bloch-periodic axis never mirrors; the cells tile the mirrored body.
- mode_player draws true coordinates (`vPlace`: image, cell, displacement) minus `center`, then the stretch: the axis
  limits cut the moving shape, the box and the axes stand on the rest shape.
- Contours (field_viewer; the mode page has the lines without labels): the labelled lines are the bold (major) ones of
  `contourLevels`; their labels are traced on the CPU (`contourLines`, cached on the shown values) and placed per draw (`placeContourLabels`, before the field pass and
  after `setMotionUniforms`, so they follow the deformed shape); the field shader cuts each label's box out of the
  lines (`uLab[CONTOUR_LABEL_MAX]`: the GLSL array size must match) and `drawContourLabels` writes the text. Lines and
  labels share one colour, `contourRgb` (Plot settings contour_color), never a per-pixel contrast ink. A new
  way of changing the shown values (mix, scale) also enters `shownLayerValues` and the cache key, or the labels sit
  off their lines; anything animating them belongs in `contourLabelsAnimating`.
- Per-sample arrays of a `ViewerLayer` follow every layer rebuild (the class docstring lists them): a new one joins all.
- One page shows one animation clock per thing: api drops the phasor partner when the deformed shape oscillates
  (`ViewerMotion.oscillate`) or a volume is attached, and `viewer_data` refuses a phasor page with volumes.
- Page start-up runs top to bottom and a block's top-level code may call shared functions (limits, syncControls,
  updateReadout) that read another block's state: such state is declared with the page constants near the top (as
  the waves `PHASOR` / `SMOOTH_OK` / `wave`), never inside a later block (a `const` read before its line throws and
  the page stays blank).
- Everything a picture must hold is drawn on the overlay canvas (field_viewer `drawOverlay`, mode_player the end of
  `draw`), never as DOM over the view (PNG and recordings take `composite`, the canvases only); a new overlay part also
  reserves its room in `viewInsets` (a 3D view: `fitBoxCorners`), a new movable part
  is a `MOVABLE` entry plus a `placePart` call in its draw function.
- No help text over the view: the mouse help is the tooltip of the [A] corner button (lower left, both pages; a click
  resets the view as a double-click does). The colour bar's text is `BAR_FONT_SCALE` x the Plot settings font size; its
  default place is 'right' (upright) in field_viewer, 'bottom_right' in mode_player.
- Key bindings live in each block's own keydown listener; taken: V flow, Shift+V arrows / particles (2D flow pages)
  and view cycling (3D volume pages; never on the same page), C contours, R 3D (revolution pages), D deform animation,
  G objects, M mirror. mode_player (one listener): M, C, B box, A axes, T stretch, S spin, L mesh, G rest shape.
  film_viewer: 1 / 2 / 3 colour by, arrows waves, + / - film height, X cut, V vortices, W flow, M, G solid, C, A, S,
  P present, F full screen, O corner inset.
- Planar maps have no value relief (removed: it never earned its place); the only lifted / lit planar map is the
  deformed shape (motion: Deform amplitude, an out-of-plane membrane lit by `uShade`). The 3D button exists only on
  revolution pages and is the revolve turn. A revolution page opens on the drawn half (Mirror off), then mirrors and
  revolves (`REVOLVE_AT_OPEN`, `runRevolveIntro`; skipped with a page view, after any user input, or when this browser
  tab last turned 3D off: store key 'revolve'). Flow opens as arrows; its tab memory is `FLOW_STORE` (renamed when the
  defaults change, so stored untouched defaults do not pin the old ones).
- Revolution (field_viewer `// ---- revolution ----`, api `_viewer_revolution`): the page's mirror faces are
  `unfold_faces` (api `_page_mirror_faces`, also the `_hide_void` crop), so an axisymmetric map's far half is the x_lo
  image of `AXIS_UNFOLD_TYPES` (core sub file "Mirror planes"); other types, and
  azimuthal_order != 0 except helium films, show the drawn half in the glass. Polar / spherical domains take `mirror_faces` (unfold_faces' x_lo is the Cartesian axis; on a
  spherical window it is r_min): `_viewer_revolution` adds the spherical far half itself, for unsigned / scalar fields
  only ((r, theta) components keep their sign under the rotation, no reflection sign does that). viewer_data refuses x mirrors off the axis on a revolution page (no part of the body). While revolved
  the camera orbits in another frame (`setOrbitFrame`: UP / E1 / E2 are `let`): code reading UP assumes nothing about
  z being up; the bodies skip the axis image (whole revolutions) but take the other mirror images.

## Film page (film_viewer; data contract core.film_scene, look film_scene)

- It draws two families in one vertex shader: triangles (planar, surface; a strip is widened into a ribbon by the page)
  and an outline, one mesh of the half plane drawn as instanced pieces in phi. A mesh of a cut face carries `cap: true`
  (drawn at the two sides of the opening only); without it, it is drawn at every piece.
- Every enlargement of the picture (film height, wave height, whirls as symbols) is written into the
  picture by `statement()` and explained by `syncNotes()`: a new one joins both. Colour bar and tooltip give true
  values.
- What moves (`state.move`: a wave index, 'run', 'rest') and what is coloured (`state.show`) are independent. The page
  says nothing it was not given: `flowKnown()` hides speed and particles while vortices drift and the scene keeps no
  velocity in time. With `FilmScene.moving_flow` the page takes the 1/r flow of each vortex out of the stored times,
  interpolates the rest and adds that flow back at the present place (`movingFlow`); plain interpolation would show
  two half vortices. State and place of a vortex at a time come from `holdText` / `vortexPlace`, never from `pinned`.
- Wave heights reach 1e-18 m: colour limits and values are divided by the upper limit before the shader (`uValue`,
  `uEtaUnit`), and the colour bar takes its unit from `barUnits`, not from page_common's `barScale` alone.
- A wave often is highest on few nodes (the liquid surface in a filled hole). `waveReach` is the height 99 % of the
  film's own nodes stay under: colour range and drawn height follow it, the rest takes the last colour (said at the bar
  by `barLabel`) and is drawn compressed (`now.bend`). A wave is first shown at `crestPhase`, held for `STILL` seconds.
- Holes full of helium in 3D are drawn as liquid (`drawDeepHoles`, uKind 5): the far wall seen from the mouth, darker
  the longer the way through the liquid, in a teal no colour bar uses; the mouth over it is more transparent than film.
- Helium in an inner corner (fillet) is drawn at its true size on the lifted film and is easily missed or misread there,
  so `drawInset` shows the deepest corner with film and fillet at one scale (in the PNG too; its room is in
  `insetSize` / `fitDistance`). On an outline the fillet replaces the film cells under it (`underFillet`). In a wave it
  has the corner's own rise (`FilmCorner.rise`): that colour all over, the motion largest in its middle and limited by
  its radius, because its ends sit on the walls (`fillWaves`).
- What lies beyond the colour bar is said there: `beyondBar` gives value and place, the bar gets a pointed end
  (`drawColorbar(beyond=)`). The colouring by flow speed is the steady flow: it leaves the chosen wave (`show`).
- "Print, 8 / 17 cm" (`printed`) lays the picture out anew through page_common's `printSize` (text of 7 pt, 600 dpi in
  the file), at the height the object needs (`fitDistance` returns the height left over). Heading and statement count
  their lines in `headingRoom` / `footRoom`; a new text of the picture joins them. Line widths are px times
  `pixelRatio`; WebGL lines are thickened by `eachLine`.
- `bendLifts` tilts the lift of nodes next to an inner corner of an outline, so the lifted films of its walls do not
  cross; it depends on the drawn height, so `setLift` rebuilds the film meshes.
- A mirror image turns a vortex round: marks and arrows of an image take the sign times the image's determinant.
- Traps of vortices (`_traps` in film_viewer.py; everything of it is hidden without `FilmScene.traps`): energies arrive in
  K above `bottom`, -1e9 where not known, and reach the shader through the slot of the flow speed (`setWave`), so no flow
  is drawn or read there. Limits and marks follow film_figure (`TRAP_RANGE`, `BRIGHT`, `SHORT_WAY`): page and PNG agree.
  The time held is only ever `FilmScene.holding_text`; a trap with number 0 is called an estimate wherever it is named.
- A close look (`fly`, `look`; it opens so when the vortices stay within `SHORT_WAY`
  and no height changes) aims at a part of the film: what is sized by `SIZE` must follow `sizeShown()` there,
  words get a `plate`, particles stay near it (`flowPart`).
- A view setting (`figure['view']`) is checked in film_viewer.py (`VIEW_*`, `_view_fits`), read into `state` / `cam` by
  the page and written by `currentView`: change the three together.

## App page (app_page)
- `app_page.py` is a third, deliberately simple page: no WebGL, no page_common.js, its template inline in the module
  (so no package-data entry). It writes its data at `/*__APP_DATA__*/` with every '<' escaped like render_page and
  sets every model text (titles, labels, errors) through `textContent`, never innerHTML. Runs are precomputed:
  `runs` follow the grid order of `model.app.app_grid` (the last input varies fastest), which `runIndex` assumes.
- Laid-out page: the skeleton at `<!--__APP_BODY__-->` is HTML written in Python (`_node_html`) with every text
  `html.escape`d; the only HTML it does not escape is a Markdown block's, made safe by the caller
  (`app_state.markdown_html` through `model.app.app_page_data`; viz never imports it). The data replaces its marker
  before the body does (model text in the skeleton may spell the data marker; the '<'-escaped data never spells the
  body marker). The script puts each control / output into the slot `app-input-<parameter>` / `app-output-<name>`,
  else into the flat page's containers, so write_app_page refuses a layout without exactly one slot per input and
  output. A new layout kind is one `_node_html` branch (plus its CSS); the flat body (`_FLAT_BODY`) stays as it was.
- Input kinds: 'slider' and 'number' are both range sliders over the grid values (a page holds only grid runs),
  'combo' a select, 'checkbox' a check box over the values [0, 1] (its position is the value).
