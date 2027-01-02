# open_sol/viz — conventions & gotchas

Read only the sections of the files you change (`grep '^#'`); there is no section for everybody. Root rules:
`structure_conventions.md`. What a module, class or page block does is in its docstring or block comment. GUI-side
rules: web sub file (Plots: Export plot), app_state sub file (sharing of PlotStyle, imports of `viz.common` and
`DARK_CMAPS`, canvas cell edges).

## Matplotlib figures (visualization, result_plots, curve_figure, scene_figure, frame_figure)
- Every figure is a `matplotlib.figure.Figure` made without pyplot (`_new_figure`): no backend switch, nothing to close.
- viz never imports api or model: it takes plain data and duck-typed objects. api evaluates analytic curves before it
  hands them over.
- The Visualizer holds its Simulation weakly. Never give it a strong back-reference: the cycle kept the GPU arrays of
  dropped Simulations until a full garbage collection.
- A new EM physics class on a 2D tensor mesh joins `visualization.drawn_em_classes`, which annotations, material map,
  boundary bars and dashboard read. A new EM source or monitor class needs its branch (or an entry in `no_geometry`) in
  `_annotate_sources` / `_annotate_monitors`, for a sphere in `_draw_sphere`: TypeError without one. Selftest
  setup_picture_classes finds both, for classes named in `add_*` methods.
- `_em_solvers` gives the channel FDFDPhysics of a nonlinear physics, never the physics itself.
- Open: the Visualizer refuses triangle meshes (`_frame`). Models on polar, spherical or 1D domains get a map of r and
  angle to one scale, so only the geometry panel of a sphere is readable. Nonlinear media and sheets are not drawn.
- A panel that both modules draw lives once in visualization (`_draw_map`, `_draw_timeseries`, `_draw_flux_panel`,
  `_draw_far_field_panel`), and result_plots calls it: never a copy.
- Analytic curves go over the abscissa scale that `_draw_timeseries` returns, never over a second test for iterations or
  time.
- Legends of lines with user names get explicit (line, label) pairs: matplotlib's automatic legend drops labels that
  start with '_', a valid name.
- Whether a field is a curve (1D model, strip one cell wide, cut of a 3D window one cell thick) is asked of
  `common.field_line` only, and which cuts of a 3D window get a picture of `common.drawn_cuts`: a new picture of a field
  asks them first, never `spec.dimensions` or a shape of its own.
- Reductions per pixel live in `display_reduce` only, also for the cut planes of scene_figure: never a strided pick.
  Open: `_draw_cells` still draws native arrays without a peak reduction.
- Every cell map goes through `_draw_cells` (pcolorfast), never pcolormesh, whose cost follows the cells. Graded cells
  pass their edges (`field_data_edges`, `common.edges_from_centers`), never uniform cells over the extent.
- `result_plots._draw_vectors` and the flow arrows of the field page follow one resampling rule
  (`field_viewer._uniform_flow`) and one choice of components (`api.pages.flow_plan`): a change of either changes both.
- Wavelength axes and labels are in nm (`visualization.WAVELENGTH_UNIT`, `core.wavelengths.wavelength_label`).
- A result with extras `figure: 'frame'` saves as a line drawing: `save_result_figure` branches on it before the table.
- curve_figure is the Export plot of the GUI: its size is exact by the constrained layout, never bbox_inches='tight'.
  The GUI preview calls the same `scale_bar_layout` / `scale_bar_origin`. PlotStyle holds only settings that do not
  depend on the data (app_state sub file, "Results").
- scene_figure puts all solid faces and field planes into one Poly3DCollection, because mplot3d sorts depth only inside
  one. Interpenetrating faces can still fail. About 1e4 faces is the practical limit, below which
  `model.scene_3d.build_scene` chooses its automatic n_segments.

## Film figures (film_figure, film_render, film_scene)
- A film figure stands for the field figure of a film on an outline or on 3D faces, whose cells are slivers, and `traps`
  for that of `vortex_energy` (`Results._figure_jobs` leaves those out). A new picture joins `film_pictures` and
  `_DRAWERS`.
- `film_scene.py` holds the look (colours, vortex marks) of figures and page, `core.film_scene` the data.
- mplot3d cannot draw a thin film over its solid, hence `film_render.render`, a depth buffer in numpy (3 to 4 s a
  picture).
- Every enlargement (`_lift`) is one round factor per picture and is written in the caption, as is the drawn peak of a
  wave.
- Nothing off the scale may wear a colour of the scale: helium in bulk is `BULK_COLOR` (the page gets it as
  `DATA.colors.bulk`), the end of a film in a wave figure grey (`CUT`), the energy rim `ENERGY_BELOW`. Helium in a
  corner takes the last colour of a thickness; how far beyond the bar it goes stands under the bar.
- Text is ASCII (um, g0/2pi). A sheet is 4.6 inches wide with no text under `TEXT` = 9 pt, which gives 6.2 pt at 8 cm
  width: a wider sheet needs larger text.
- Axes are placed in shares of the height of the picture (`room`), and `_Sheet.save` adds heading, facts, legend and
  captions around it: put no text into the picture yourself.
- Marks and arrows are sized in points (`_points`): set the limits of the axes first. Arrows go through `_arrow`,
  because the head of matplotlib's styles leaves a curved line.
- In a cut (`_cut`) the order matters: surfaces as broad lines, fillings over their inner halves, the solid last. That
  gives one outline round all helium.
- Contours of an enlarged trap cover only the hollow round it (`_around`): at the edge of the film the energy falls
  through every level again.

## HTML pages (mode_player, field_viewer, film_viewer, curve_viewer, run_page)
### Shared code and data (page_common)
- The pages are self-contained on purpose (hand-written WebGL2, data embedded, work offline): no external scripts, fonts
  or CDNs. A new page file joins the package-data of pyproject.
- JavaScript that pages share lives once in `page_common.js`, spliced in by `page_common.page_template`, never a `<script
  src>`. The globals it expects from a page are listed in its header: a page declares all of them before the first call.
- Page and shared code have one scope. A `const` or `let` of a shared name is a SyntaxError (blank page), a page
  function of a shared name silently replaces it.
- Its top level reads nothing of a page. The GUI serves the file as /static/video.js too, so this holds there.
- CSS (theme variables, `.empty[hidden]`) stands in every page: change all.
- A page runs top to bottom, and top-level code may call shared functions that read the state of a later block. Such
  state is declared with the page constants near the top: a `const` read before its line leaves the page blank.

### Rules for every page
- Everything a picture must hold is drawn on the overlay canvas, never as DOM over the view: PNG and recordings take the
  canvases only. A new part reserves its room: `viewInsets` (2D pages of field_viewer), `fitBoxCorners` (3D pages of
  field_viewer, mode_player), `headingRoom` / `footRoom` (film_viewer); a movable one is a `MOVABLE` entry plus a
  `placePart` call.
- What moves with time belongs into `advance`, never straight into the loop, or recordings miss it.
- One page has one animation clock per thing: api drops the phasor partner when the deformed shape oscillates or a
  volume is attached, and `viewer_data` refuses a phasor page with volumes.
- Page choices (`store`) last for the browser tab (sessionStorage). Two exceptions in localStorage: the theme and the 3D
  view of field_viewer ('view3d'). Rename a store key when its defaults change (`FLOW_STORE`), or old stored defaults
  stay.
- In the GUI a page runs in an iframe and takes the theme from the message {open_sol_theme}: a new drawing that
  depends on the theme redraws there as in the Theme button.
- No help text over the view: the mouse help is the tooltip of the [A] corner button.
- Every block has its own keydown listener: grep `e.key` in all blocks before you take a key. V is the flow on 2D pages
  and the view of a volume on 3D ones, which never meet.

### Plot settings
- Keys, choices, ranges and checks are the `FIGURE_*` of page_common.py; a page reads them from `DATA.figure_rules`.
- A new setting also needs its default in the page's `FIGURE_STYLE`, an `fs_<key>` input and a line in describe's
  export_html entry, whose defaults are prose. It joins `MODE_FIGURE_KEYS` only with input and default on the mode page.
- `temperature_unit` shifts only what `FieldInfo.temperature` / the result key `temperature` marks as absolute; levels,
  limits, contours and remembered values stay in K inside the page and are converted where text is written or read.
- Values in the unit of the field are remembered per file only for the same quantity (`fieldUnitKey`). On the mode page
  they are fractions of the largest value of the mode.
- `FIGURE_MATERIALS` has no input or default of that kind: field_viewer keeps it in `matStyle`. Read a material colour
  or opacity only through `materialRgb`, `materialCss`, `materialAlpha`, `materialHidden` and `materialSolid`, never
  `GEOM.materials[i].color`.
- Opacity 1 is solid: those surfaces are drawn opaque with depth before the flow and everything see-through, and the
  see-through passes skip them.

### Field viewer (field_viewer)
- Per-sample arrays of a `ViewerLayer` follow every rebuild of a layer: a new one joins all functions its docstring
  lists.
- Every field is a page of its own, so a 3D page opens on the view the last page of the same box was left with. A new
  view control joins `currentView` and `restoreView`; what belongs to the field (levels, colours, limits, frame) stays
  out.
- Contour labels are traced on the CPU, cached, and cut out of the lines in the shader. A new way of changing the shown
  values (mix, scale) also enters `shownLayerValues` and the cache key, or the labels sit off their lines; what animates
  them belongs in `contourLabelsAnimating`. The GLSL array `uLab` has the size `CONTOUR_LABEL_MAX`.
- Lines and labels share one colour (`contourRgb`), never an ink that changes with the pixel.
- Planar maps have no value relief (removed: it never earned its place). The only lifted planar map is the deformed
  shape.
- Revolution pages: the far half is a mirror image at the axis. api `_page_mirror_faces` takes it from `unfold_faces`
  (core sub file "Mirror planes") and adds that of a spherical domain itself, for unsigned and scalar fields only: (r,
  theta) components keep their sign under the rotation, which no reflection sign does. Without an image the page shows
  the drawn half in the glass.
- While revolved the camera orbits in another frame (`setOrbitFrame`): code that reads UP must not assume that z is up.
  The bodies skip the image at the axis but take the others.

### Mode player (mode_player)
- `PlayerMirror` planes sit on the `window` of the result, never on the bounds of the mesh: a body may end short of the
  plane.
- The shader images the linear quantities itself (displacement, stress, strain, potential); energies and invariants keep
  their value. A new quantity that is no invariant needs its rule there.
- A Bloch-periodic axis never mirrors; the cells tile the mirrored body.
- Mesh lines fade out in the shader where triangles are only a few pixels high: slender members would show nothing but
  lines. The band panel is titled by its data: plain mode list, band diagram or a swept parameter.
- A mode's number is `modeNumber` everywhere without a band diagram: the resonance number of the results (nearest the
  target first, as in the tables and labels), never its rank by frequency; only a band diagram counts bands from below.
- Vertices are drawn in true coordinates minus `center`, then stretched (`vPlace`). Axis limits cut the moving shape,
  but box and axes stand on the rest shape.

### Curve page (curve_viewer)
- It draws with the plot of the GUI (`web/static/plot.js`, spliced in by `write_data_page(scripts=)`), one OSPlot per
  unit on a common x: improve curves there, for both.
- Axes, units and series of an xy result come from `result_plots.xy_layout`, which `_draw_xy` uses too: page and PNG
  agree only as long as both read it.
- Numbers travel in the units of the result with a `scale` for the shown unit; axis limits (`figure`) and CSV are in the
  units of the result.
- Whatever is thinned or left out (`MAX_*`) goes into the notes of its plot. The table is drawn row by row while
  scrolling: never read its values from the DOM.

## Film page (film_viewer)
- Every enlargement (film height, wave height, whirls as symbols) is written into the picture by `statement()` and
  explained by `syncNotes()`: a new one joins both. Colour bar and tooltip give true values.
- The page says nothing it was not given: `flowKnown()` hides speed and particles while vortices drift without a stored
  velocity.
- Flow of moving vortices goes through `movingFlow` (the 1/r flow is taken out and added back): plain interpolation
  would show two half vortices. State and place of a vortex come from `holdText` / `vortexPlace`, never from `pinned`.
- What moves (`state.move`) and what is coloured (`state.show`) are independent. The colouring by flow speed is that of
  the steady flow, in a run in time that of waves and steady flow together: colour range and largest value come from
  `speedTop()`, never from `SPEED_TOP` alone. Temperature (runs with a `heat_signal`) moves the page to the run.
- Wave heights reach 1e-18 m: divide colour values by the upper limit before the shader (`uValue`, `uEtaUnit`), and take
  the unit of the bar from `barUnits`, not from `barScale` alone.
- Colour range and drawn height of a wave follow `waveReach` (99 % of the nodes), because a wave is often highest on few
  nodes. The rest takes the last colour and is compressed, which `barLabel` says; values off the bar are named by
  `beyondBar`.
- Helium in an inner corner has its true size on the lifted film and is easily misread there, so `drawInset` shows it
  with film and fillet at one scale.
- `bendLifts` depends on the drawn height: whatever changes the height goes through `setLift`, which rebuilds the
  meshes.
- A mirror image turns a vortex round: marks and arrows take the sign times the determinant of the image.
- A mesh of a cut face carries `cap: true`; without it the mesh is drawn at every piece of the turned body.
- Trap energies and the splitting by one vortex (`placeMap()`, numbers over the place of a vortex) reach the shader
  through the slot of the flow speed (`setWave`), so no flow is drawn or read there. A further map of that kind joins
  `placeMap`, `showable` and `autoLimits`.
  Limits and marks follow film_figure (`TRAP_RANGE`, `BRIGHT`, `SHORT_WAY`): page and PNG must agree. A trap with number
  0 is called an estimate wherever it is named.
- A solid under a film seen from above is a `FilmBody` with `whole`: a surface in 3D, never extruded. With
  `solid_shapes` it, the film and all marks on it move (`swayAt`, attributes 8 and 9 of the shader; `_swayed` in
  film_figure): drawn as much enlarged as the wave, less where it would leave the picture, which the texts say.
- A vortex that moved over a solid has another normal at every place (`normalOf`; `profileNormal` for turned films): with
  that of its start, ways on the underside are drawn on top or left out.
- A path whose vortex is no longer there ends in a cross (`goneFrom`, `_gone_mark`), with its entry in the legend.
- Colours that are read as values get little shine (`uShow` > 0): a highlight looks like another value.
- In a close look, what is sized by `SIZE` follows `sizeShown()`.
- Print widths lay the picture out anew (`printSize`): a new text joins the line counts of `headingRoom` / `footRoom`,
  line widths are px times `pixelRatio`, and WebGL lines are thickened by `eachLine`.
- A view setting (`figure['view']`) is checked in film_viewer.py (`VIEW_*`, `_view_fits`), read into `state` / `cam` and
  written by `currentView`: change the three together.

## Page of a run (run_page)
- It puts the other pages together: their `write_*` functions take a `page_common.PageParts` as path, and the page shows
  each in an iframe (srcdoc), one template per kind. A page must end in `write_data_page`, never in `write_page`.
- Still pictures are `Picture`s with an inline SVG in `currentColor`, so that both themes show them
  (`eye_figure.eye_svg`).
- In it a page has the class `embedded` on <html> (no title, no Theme button). On narrow screens, and always for the
  curve page, the iframe is as high as `.app`: an `.app` or a child sized by vh there grows without end.
- The address of a srcdoc page is `about:srcdoc`: remember things per file under `pagePath()`, never
  `location.pathname`, and compare origins with `window.origin`.

## App page (app_page)
- A deliberately simple third kind of page: no WebGL, no page_common.js, its template inline (no package-data).
- Texts of the model go through `textContent` or `html.escape`, never innerHTML. The one exception is a Markdown block,
  which the caller makes safe (`app_state.markdown_html`).
- Runs follow the order of `model.app.app_grid` (the last input varies fastest), which `runIndex` assumes.
- A new kind of layout is one branch of `_node_html` plus its CSS; the flat body stays as it is.
