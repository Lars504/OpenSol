# open_sol/web — gotchas

Sub file of the root `structure_conventions.md` (read that first): the browser GUI's local server. The protocol
(routes, SSE event types and payloads, the extension contract) lives in the `server.py` module docstring: change it
there and in `static/` together.

- One process = one ModelDocument + one BackendWorker (as one Qt window = one process). A second model needs a second
  server; never a second worker or document in the same process.
- Threading: request threads, the pump thread (`worker_pump.WorkerPump`, 30 ms polls) and the backend worker. Every
  document access and every pump call holds `app.doc_lock` (one RLock shared by both, so no lock order exists). Document
  signal handlers and pump handlers run under it and only queue SSE messages (`EventHub.publish` never blocks): never
  do I/O or wait there. `app.worker_call` blocks for the pump, so it refuses to run while the caller holds the lock.
- Document edits are not re-entrant (as in the Qt GUI): a signal handler must not edit the document.
- `WorkerPump` and `gui.worker_bridge.WorkerBridge` share every job rule (`app_state.worker_jobs.WorkerJobs`: job
  tracking, generations, pause / stop, latest-value order, call callbacks); they differ only in the `_emit_*` hooks:
  `on_error` gets the TaskFailed event (Qt: its message), events carry `current` instead of an `event_is_current` query.
- Payloads go through `jsonify.to_jsonable`: ndarrays become `{'$array': id, shape, dtype}` references into the LRU
  `ArrayStore` (bytes at `/array/<id>`, little-endian); never send arrays as JSON lists. An unknown type raises
  TypeError (an `error` event): extend `to_jsonable`, do not stringify. Non-finite floats become null.
- Errors: `server.USER_ERRORS` -> `{ok: false, error}`; anything else (a reply JSON cannot hold too) -> HTTP 500 + an
  `error` SSE event + stderr. Refuse with an explicit `raise` in open_sol code: a ValueError / KeyError the
  interpreter or a library raised (a missing dict key, numpy) is still a refusal but logs its traceback to stderr.
- Loopback hosts only by default; the Host / Origin / JSON content-type checks (`_Handler._refusal`) guard against
  other web pages driving the server (it can open, save and run files), for every `--host`; on a non-loopback one the
  Host may also be an IP address or this machine's name (DNS rebinding needs another name), and programs that reach
  the port are not stopped. Remote use: SSH tunnel. Origin must equal
  Host (another loopback port is another site), `Sec-Fetch-Site: cross-site` is refused for every method (GETs read
  files too), and a request refused or failed before its body was read closes the connection (`Connection: close`):
  the unread body would otherwise be parsed as the next keep-alive request. JSON bodies refuse NaN / Infinity.
- A restarted server is another `instance` (in `/api/state`; array ids carry a per-process prefix, generations start
  random): the page reloads instead of mixing the old process's ids and views with the new one's.
- Paths in query strings: app.js `pathQuery` (UTF-8 bytes, lone surrogates as surrogateescape) and the server's
  `parse_qs(errors='surrogateescape')`: a folder whose name is not UTF-8 stays reachable.
- Bridge state (built results, summaries): `app.results_bridge()` everywhere (see Results), never `app.pump.results_spec`
  or `app.bridge_state`; Save run's enable rule keeps the raw bridge as Qt's MainWindow._update_run_actions.
- Model tree: `model_view.tree` is `app_state.tree.tree_nodes` as JSON (the Qt tree's nodes, labels and tooltips) and
  its context menus are `app_state.tree.node_actions` (`GET /api/tree/actions`, run by `POST /api/tree/action`;
  model_view is an extension for these routes): a node or menu rule changes there, never in app.js, which only draws
  the entries (separators collapsed as QMenu does; `rename_node` asks for `new_name` first).
- Settings (`app_settings.AppSettings`, one per process: `app.app_settings`, made before the extensions register and
  reused by `settings_api`). Only the `saved` keys outlive the process (the user's choice): `recent_files` (which model
  was opened last), `theme` (light / dark) and `web_windows` (the multi-window registry). Everything else (layout,
  front tabs, plot styles, file-dialog folders, auto-play) lives in the process's memory: a page reload or the window's own tabs keep it, every start
  begins at the defaults. A new setting is a process key unless the user asked for it to be kept. The saved keys are
  one JSON file shared by every server process; each write is read-modify-write of its own key under an inter-process
  file lock (atomic replace), so never cache and write back the whole object. Open / Save record the recent file and
  the model folder outside doc_lock; Open example records the recent file only (not its folder). Open recent is the
  op `open_recent`: an entry inside the examples folder (`app_state.examples.is_example_file`) reopens as an untitled
  copy, as Open example (as the Qt GUI's `_open_recent`), so Save never overwrites an example. `start_directory` falls
  back to the newest recent model's folder (examples skipped), then home. A start without a model file or `--copy`
  reopens the newest recent model (`app._reopen_last_model`, through `_cmd_open_recent`; a failure is a startup
  error); New window passes the internal `--template` so it starts from the template.
- Plot styles: ONE PlotStyle per key (`PLOT_STYLE_KEYS`), shared by every plot of that kind in the process (as the Qt
  GUI's `_SharedPlotStyle`), not one per plot.
- Examples: the only list is `GET /api/examples` (`app_state.examples.examples_menu_tree`, re-exported by
  app_settings; the `list_examples` op calls that route); `open_example` takes its `file`. The catalog is the Qt
  GUI's too: no local copy.

## Results (`results_api`, `static/results.js`)

- Session reads go through `app.worker_call` and are refused (`{available: false, message}`) while
  `bridge_state.busy`, also when no session exists or it was lost (a sweep / refinement level that failed last): a
  call would block the request thread until the job ends; views refetch on `built` / `study_finished`.
- Never hold `app.doc_lock` across `worker_call`: deep-copy the document's definitions under the lock, then call.
- Post-processing (derived values, derived curves, references) comes from the document's current definitions, never
  the built spec's (gui sub file "Post-processing edits"); references over the session parameters.
- The Field tab draws no map: it chooses the field and the model canvas draws it (`os:field-shown`, Model canvas
  below). A user's choice (field, Show, slider release, Play, DFT Show) brings the Model panel to the front and
  selects the tree's Results node (`showCanvas` emits `canvas_show` 'field'); automatic reads (new results, live
  frames, edit reloads) never do. A `GET /api/results/field` /
  `frame` reply carries no arrays, only what the tab and its exports need (title, colour `levels` / `fixed_levels`
  from `display_grid`'s values, else the native cells when `resampled`, note, extent, axes, sweep value, export stem).
- `/page/<id>` serves only pages this process wrote (id -> path map of export_html), never a path from the request.
- No local mirror of Qt-module code: snapshot reads (`model.session.read_snapshot_field`), sweep plots and derived
  texts / checks (`model.result_views`) and the field page rules (`app_state.result_pages`) are the Qt GUI's own.
- Viewer panel (results.js registers it: View column, order 5 = right of the Model tab; the Qt GUI's View in browser
  page inside the app, no new browser tab, no `window.open`). Two views: 'Result page' (an iframe) and '3D model'
  (canvas.js's 3D preview, `OS.preview3d.mount / update / dimensions`; it has no tab of its own; View > 3D preview
  is `OS.showViewer('model')`). The switch shows for a 3D model only (`model_dimensions` event); else the page alone.
  The page has its own Field list (`film_views` of /api/results first: the film views of helium films, shown unless the
  user chose a field, `VW.chosen`; then every physics' fields, grouped; a choice writes that page). A missing or stale page
  is written when it is looked at (`refreshViewer`: panel raised, view switched, results loaded); the Show / Update
  button appears only for what is left (`VW.held`: refused, cancelled, or a mode page too large to write unasked).
  Show in viewer (Field tab; the canvas button emits the local event `viewer_requested`) sets the list to the Field
  tab's shown field. One writer, `writeViewer`: posts export_html (the Field tab's DFT monitor when it shows that
  field, the mode-page size ask) and loads `/page/<id>?v=<n>` into the iframe (`v` busts the cache of a page
  rewritten under the same id; one write in flight, the latest wins); a refusal shows in red on the Viewer's own line.
  A finished study (`study_finished` sets `VW.land`, the reload it starts acts) raises the Viewer and writes the
  list's field without the size ask (a too-large mode page only says so). A new run marks the page stale and drops a write in flight; New / Open clears it and shows the 3D model. The app theme reaches the page
  by `postMessage({open_sol_theme})` on load and on every `theme` event (viz sub file "HTML pages"). Texts:
  `result_pages.RESULTS_VIEWER_*` (Qt keeps `VIEW_IN_BROWSER_TIP`).
- Sweep values (`kept`, an index into the run's sweep; null = the session, i.e. the last value): the Field tab has
  a Sweep value list, the Viewer a slider under its page (`viewerStops`: the value the session holds, `kept_values[].session`,
  reads the session); both hidden without kept fields, back to the session on new results. Field reads of
  a chosen value go through `showChosen`, never `showState` alone (it would show the last value under another label).
  The Viewer's page of a value is `export_html(sweep_index=)`: stored fields only, no DFT maps, no film view; a mode page holds every
  value already. In the canvas field view the sweep slider (`rows[].results`) is that same choice: canvas.js emits
  `results_sweep_requested` {parameter, value}, matched by value (the document's sweep may differ from the run's);
  `results_sweep_refused` puts the slider back. The other views' sliders stay canvas.js' own `choices.sweep`.
- `results_views.ResultsState` is the server-side ResultsPanel: event hooks (hook thread) keep the live series,
  progress, kept values and the last `_LIVE_FRAMES_KEPT` live frames; fetched results are cached per (build, study)
  object identity and dropped on a new `document_generation` (`sync()`). Read its fields under `state.lock`.
- Read the bridge through `app.results_bridge()` (results_api registers its `_bridge_snapshot`; callable under
  doc_lock), never `app.bridge_state` directly: it hides the old model's session after a New / Open
  (`WorkerJobs.results_stale`: the last build's job generation, the one rule; as gui ResultsPanel drops its summary)
  and keeps the summary of a run whose session closed (`closed_study`: a sweep whose last value failed; the pump
  drops it). Lock order: `app.doc_lock` before `state.lock`, never doc_lock inside `state.lock`; `closed_study` is
  written under doc_lock only. The `GET
  /api/results` reply carries `generation`: results.js forgets the shown field / profile when it changes.
- A curve view is one `POST /api/results/view` request (`{view, ...choices, compared}`); every ResultPlotView rule
  (unit groups, colours, markers, overlays per drawn series, compared lines, export stems) is computed there.
  results.js only filters what the shown unit / series choice draws: series by `group`, overlays by `series` tag
  (else `group`, else always), compared lines by `group`. Export curve data re-sends the same request, so the server
  rebuilds exactly the view the user sees.
- Compared sets live in the browser (`[{kind: 'file' | 'run', path?, plot, tag}]`, not saved); files are re-read
  server-side per request (cached by mtime) and tags made unique there.
- Field replies: `levels` is `{plain, symmetric, default_symmetric}`, replay frames add `fixed_levels` (one range over
  all frames, sent to the canvas as `color_range`). A live-frame id can be evicted before it is read: that refusal is
  expected (the next frame follows), not an error.
- Replay: `GET frames` prepares the frames server-side (one replay held, dropped on a new run; snapshot reads of the
  same field/cut/sweep value, the canvas's included, are served from it) and answers only `{count, frame_bytes}`;
  results.js asks frame replies one by one (`GET frame?index`: each a display grid on the server) a bounded window
  ahead (`REPLAY_WINDOW_BYTES`, 2..16), never every frame at once.
  The slider (and the replay's frames) is set up again only for new results or when what it addresses changed (kept
  value, snapshot count / start), never by an edit reload. A shown frame's query is built when it is asked (its
  snapshot = the frame's index): exports name the drawn frame, never the slider's. Any field read ends the replay
  and drops a frame in flight.
- Study tabs (Parity sectors, Convergence, Estimation, Parameter study) arrive whole in the `GET /api/results`
  reply (`_study_views`: texts, colours, table rows from `app_state.results_study` / `results_text` /
  `parameter_study`; never one row per run of a parameter study); Keep adapted mesh / Use
  fitted values are `POST /api/results/keep_adapted_mesh` / `use_fitted` (one document edit each, under doc_lock).
- OS events of the Results panel (no direct calls into canvas.js): it listens to `profile_line` {p0, p1, z?} (the
  canvas profile tool's line, metres in the shown field's axes) and emits `profile_line_set` {p0: null, p1: null}
  (Draw profile line: start the tool) and `results_meshes` {level, meshes, text} (the last refinement level's
  meshes, re-emitted only when they change; level 0 / [] = the model's). A drawn-line profile request carries the
  shown field's query (`field`, mesh dropped) and is read again server-side (`app.read_results_field`).
- `app.read_results_field(body)` is the Field tab's read for other modules (scene_api's canvas field): call it
  without doc_lock; it raises `results_api.FieldRefused` when the field cannot be read now. Never call results_api's
  private helpers from another module: their signatures change.
- Export figure writes the whole shown field at plot_export's default size (no view range: the canvas' own Export
  plot is the WYSIWYG one). The Field tab's Show mesh only sets the canvas field view's (`OS.canvasShowFieldMesh`;
  the canvas has no box of its own, as Qt); field reads carry no `mesh`.
- No number formatting in results.js: slider label and replay rate come from `snapshot_label` (one request in
  flight). The views reply carries no per-snapshot lists (count and start only): it is refetched after every
  document edit, i.e. when a state refetch brings another `version` or `run` (a bare selection reloads nothing).
- `export_html` takes no `path` (refused): the page goes to `result_pages.page_path`, as the Qt GUI's.
- ONE drawn line: the canvas profile line is the Line profile tab's drawn line (`PR.line`); its plot reads the shown
  field's query, so it follows snapshots, replay and live frames; the drawn-line read is cached with its
  `display_grid` (`results_views.line_profile`).

## Iterations tab (`iterations_api`, `static/iterations.js`)

- A results.js tab plugin (`OS.resultsTab(id, {build, update, visible, shown})`, the id listed in results.js TABS;
  `OS.resultsTabsChanged()` after its own data changed): results.js draws the tab bar, the plugin its page. A visible
  plugin tab shows even without results (a failed run: its iterations say why) and is then selected.
- The SSE `iterations` event is a change notice (WorkerJobs `_deliver_iterations`, at most every
  ITERATIONS_PERIOD_S, the last one once the worker idles): the page reads GET /api/iterations only while the tab is
  on screen, one request in flight; off screen only while it has nothing of this run to show. Every curve of a reply
  is one packed float64 array (slices [offset, count]); a reply thins each curve to LIVE_POINTS.
- Titles, readings, status lines, legend names and series colours are `app_state.results_iterations` (Qt-free, for a
  later Qt view): never word or colour anything in iterations.js.
- The log lives on the worker (`BackendWorker.iteration_log`, reset per build / run job; calls do not touch it);
  `pump.iterations_current` is False after New / Open until the next job reports.

## Model canvas (`scene_api`, `static/canvas.js`)

- Every canvas rule is Python: evaluation and view rules (`app_state.canvas_model`), texts (`canvas_texts`: legend
  and badge lines arrive as escaped rich text, banner lines as plain text), colour scale / ticks / view window
  (`canvas_field`), sweep sliders (`canvas_sweep`), colours, glyphs, highlight and hit tests (`canvas_scene`); the Qt
  canvas imports the same. canvas.js keeps only the view choices (mode, view, layer, cuts, last side view, sweep
  choice: sent with every scene GET; a reply's normalised sweep choice is adopted only while the choice is still the
  one it was sent with), pan / zoom, drawing and the node-view switch state. Still mirrored from
  gui.canvas (change both): the `_draw_entities` highlight split; the plot frame rule (`placePlot` = `_place_plot`:
  tight to the fitted box aspect, each side at least MIN_FRAME_FRACTION of its largest, the text box below, the colour
  bar space always kept); the scale bar layout (`scaleBarLayout` / `scaleBarOrigin` = viz.curve_figure
  `scale_bar_layout` / `scale_bar_origin`, style from `GET /api/scene/figure_style`), placed in a corner of the drawn
  images only (pyqtgraph childrenBounds: overlays never count); a bar text longer than its bar starts past the
  other bar (stretched z: no text over the corner). Draw at the backing store's ratio (`pixelRatio`), never
  `window.devicePixelRatio` directly: it changes on a move to another screen before the store is resized.
- The Figure box (canvas.js `figureBox`, also shown in the Results Field tab through `OS.canvasFigureBox`) is
  `OSPlot.createControls` mode 'scene' over the `canvas_plot_style` store; every box shares the store and one export
  file. The toolbar Axes box is the style's `scale_bar` (unchecked = scale bar), not a view choice. canvas.js draws
  the PlotStyle it gets from `GET /api/scene/figure_style` (fonts, sizes, own colours, axis / tick widths, frame,
  grid, title, axis label texts); a new drawn PlotStyle field needs canvas.js and scene_export together.
- Drawing style constants (cut line, layer shade, absorbing fill, highlight alpha, grid lines, label fill, frame
  fraction) live in `app_state.canvas_scene` / `canvas_model` and reach canvas.js as the scene's `style`; never
  retype a gui.canvas colour in JS (only the dark theme's own colours are JS).
- Colormaps reach the page as a 255-entry lookup table with uint8 colour indices (255 = not finite), never as JS
  colormap copies; the field view's style (colour limits, log) is a query of the field image GET.
- The canvas field shows what the Results panel shows: results.js dispatches the DOM event `os:field-shown` with its
  whole GET /api/results/field query (snapshot, kept, live, dft included) plus its colours (colormap, symmetric, the
  fixed replay range as color_range), canvas.js posts it to `/api/scene/field`, read again by
  `app.read_results_field`; SSE `scene_field` switches every page to the field view. A later colour change is
  `os:field-style` -> `/api/scene/field_style` (no re-read; SSE `scene_field_style`). Posts go one at a time in
  dispatch order (a style after a waiting field joins it). The server keeps ONE shown field + style per process
  (`app.scene_field`, cleared on document replace; a read that a New / Open overtook is refused, checked by
  `document_generation` under doc_lock, and SSE `scene_field` goes through `setMode`). The evaluated model is cached per shown field plane and display
  extent, not per field key: live / replay frames of one plane reuse it. canvas.js never cancels a scene load or
  field image in flight on a new frame (coalesced: frames faster than a round trip otherwise show none), keeps the
  last frame drawn until the next lands, and draws the image reply's own `title` (title and image are one frame).
  An array id evicted before it is fetched (404, `ArrayEvicted`) re-reads the whole reply (`readReply`, 3 tries; a
  load a waiting one supersedes drops it quietly); only a store too small for one reply shows an error.
- The scene carries the document `generation`: a new one (New / Open / a copy) makes canvas.js drop every view choice,
  tool state, profile and 3D view (gui: the canvas is reset on document replace).
- The canvas' Show in viewer button only emits `viewer_requested` (results.js `showInViewer`: the Viewer panel).
- Export plot / Export 3D preview ask through `OS.fileDialog` (kind 'export'), never `window.prompt`.
- Mouse (pyqtgraph ViewBox, never aspect-locked): left drag pans, right drag zooms about the press point (1.02 per
  px), the wheel zooms 1.02 per 1/8 notch; over the left / bottom axis margin (Axes shown) each acts on that axis
  alone. The browser context menu is suppressed over the plot (no ViewBox menu: Fit and Export plot are buttons).
  Polygon ROI (pg.PolyLineROI): a click on an edge inserts a vertex, a vertex's right click offers 'Remove handle'
  (`OS.menu`, off at 3 vertices), both commit at once; a right press during a handle drag puts it back. A chorded
  press arrives as `pointermove` with `button` 2, not as `pointerdown`. Pointer events carry no click count
  (`detail` 0): the canvas' `mousedown` writes it into `pointer.clicks`, and the second click of a double click is no
  click (Qt: no second toggle; `dblclick` closes the polygon / picks the layer / fits).
- Fit decisions: the server sends `fit` keys (`canvas_model.fit_state` as JSON strings) and the box; canvas.js only
  compares strings (another sweep value keeps the zoom).
- Edits mutate `document.spec` in place: read under doc_lock into `spec.copy()`, evaluate outside it; evaluated
  models cache per (generation, revision, estimate_inputs_version, mesh, sweep value, field, view, layer, cuts):
  set_element_counts changes estimates without a revision, so the key holds `estimate_inputs_version` and canvas.js
  reloads on `issues` / `mesh_store`.
- The hover readout is one request in flight (the latest point next). It has its own line right under the plot
  (READOUT_PX, always reserved by `placePlot`, even when empty), so the plot and toolbar never move with the pointer. Field and mesh views are per view: canvas.js
  sends the visible range and the plot's pixels (`/api/scene/field_image` at backing-store pixels, dpr included;
  `/api/scene/mesh_view` at CSS pixels) VIEW_DELAY_MS after the last pan / zoom / resize, one request each in flight
  (the latest view next), and draws the last image until the new one lands (field: the previous image of the same
  colours under it). The window rule is `canvas_field.view_window` (the visible range + VIEW_MARGIN at the view's
  pixel size, snapped to uniform cells wider than a pixel; the server keeps the field's NativeCells per field key);
  the mesh rule `canvas_model.mesh_view` (lines at least MESH_LINE_MIN_PX apart, a density shade for closer ones).
- Arrays are stored again per response (ArrayStore keeps views): never cache JSON holding array ids.
- Geometry in metres; all polylines of a response are one `lines` table (points + starts), items refer to runs
  `[first, count]`, a one-vertex run is a marker.
- Hit tests take the client's metres per pixel (`px`); the server never guesses the zoom.
- Material colour = position in `material_preview`'s names, not spec order. The highlight fill is a mask on the
  preview grid (composites have no outline). The scene's preview has few pixels over the whole domain; top views ask
  for the viewed part at screen pixels (`/api/scene/material_view`, the view window on `/selection` and `/hover`:
  `canvas_model.zoomed_preview`), so a pan / zoom re-reads them (`scheduleImage`). The Qt canvas draws the coarse one.
- Entity toggles of a selecting node go through `POST /api/scene/toggle` (no `/api/command` op).
- Edits (`scene_edit`: click, draw tools, ROI commit) take the view query and edit the model evaluated for that
  request; they refuse (`{ok: false}` / a hint, never 400) when `model.revision` no longer is the document's. Pixel
  sizes are metres per CSS pixel per axis (`px`, `py`: they differ with 'Stretch z'); canvas_edit wants scene units
  (divide by `model.scale`). canvas.js drags ROI handles / rubber bands / the profile line locally and commits ONCE on
  release, then re-reads the selection whatever the reply (an edit that changes nothing sends no state event); the
  rubber band preview is one request in flight (latest position next).
- Mesh "Colour by" quality (`app_state.mesh_quality`, `&quality=<measure>` on the mesh view GET, mesh mode only):
  per-element values are cached per mesh object (`app.mesh_quality`, keyed by identity: a new evaluation is a new
  mesh), the view block follows the mesh view rules (visible range + VIEW_MARGIN, elements at least
  QUALITY_FILL_MIN_PX as polygons per colour level, smaller ones as a worst-per-block image). It is an on-screen
  overlay (skipped while `rec` records an export), as the Qt canvas has no quality view. Its legend (colour bar,
  histogram, texts) floats in the info box under the plot, never over it: it would hide the circled worst element.
- Stretch z: the view has two scales (`view.s`, `view.t` px per metre); mesh Path2Ds are transformed with a DOMMatrix
  into device pixels and stroked untransformed (an anisotropic canvas transform would distort line widths).
- Server-event reloads (`scheduleReload`: scene_sweep, mesh_store, issues, results_meshes) never cancel a scene load
  in flight (they wait for it): a newer load supersedes an older one, so events faster than a load would show nothing.
- Labels are boxed as pg.TextItem (`drawText`: translucent fill, anchored by align / baseline in the text's frame);
  recorded for the export at the box centre (ha / va 'center', the box colour as `background`). The domain outline and
  mesh lines stay dark over a dark field (only object outlines turn light, as gui.canvas); the dark theme draws them
  light.
- Del on the focused canvas posts `/api/scene/delete` (`canvas_edit.delete_target`, the Qt Edit > Delete node rule
  that gui.model_tree uses too); a refusal is the server's notice. Edit > Delete node and Del in the model tree post
  the same route (app.js `deleteNode`): there is no other delete path.
- The canvas view follows the model tree only (as Qt): selecting Geometry (or an object in the tree), Meshes / a
  mesh, or Results switches it (`canvas_model.selection_view` -> the scene's `node_view`; Results waits for a field
  and switches when `scene_field` brings one); other nodes, canvas picks (`selected_on_canvas`), new fields, tool
  picks keep it. The view buttons, Study > Show geometry / mesh / results (local event `canvas_show` {mode}), Build
  mesh and the Results tab select the view's tree node (`selectView` over the scene's `view_nodes`), never set the
  view themselves (app.js has no other way to ask the canvas for a view).
- Tools by view (`canvas_edit.tool_view`, the tools reply's `view` / `refusal`): draw tools in the geometry view only,
  the line profile in the field view only; the canvas tool menu and the Geometry / Study menus list only the shown
  view's tools (`OS.canvasMode()`), a view switch drops a tool of another view. The canvas bar shows its tool menu
  in the field view only (geometry's tools are the palette, mesh has Select alone) and Add object in the geometry
  view only (`syncTools`). The top toolbar has no canvas tools:
  the draw tools (Select + view 'geometry') are a vertical glyph-only palette on the right edge of the Settings panel
  (app.js `renderDrawTools`; names in tooltips / aria-labels, so every tool needs an app.css `[data-icon]` glyph),
  shown only while Geometry / a geometry object is selected and the geometry view is shown; it re-renders on the
  state and the local events `canvas_tool` / `canvas_mode` (canvas.js emits `canvas_tool` once its tools load).
- Shape tools (`scene_draw`, `static/draw_tools.js`, rules `app_state.canvas_draw_shapes`): tools-reply entries with
  `shape: true` (rectangle / circle / ellipse / polygon / point / line too) are drawn by draw_tools.js, not canvas.js'
  rubber band / polygon code: canvas.js only hands the pointer, keys, cancel and overlay over (`shapeTool()`) through
  the host object it passes to `OS.drawTools.attach`. Every preview / typed point / commit goes to the server
  (`/api/scene/shape_preview`, `shape_point`, `shape_draw`); the browser keeps points, the `exact` flags (snapped /
  typed points are kept as sent, pointer points rounded like `canvas_edit.to_si`) and `via` flags (arc through-points).
  Snap candidates (`/api/scene/snap_points`, arrays) are cached per scene generation | revision | view query; the
  pick and grid step are the JS mirror of `snap_pick` / `grid_step` (change both). The palette shows one button per
  `group` (right click or a click on the active one: its variants via `OS.menu`) and the snap toggles; Geometry
  menus group by `group_label`. Each tool still needs an app.css glyph. A tool returns to Select after one shape.
- Edit tools (`scene_transform`, `static/edit_tools.js`, rules `app_state.canvas_transform`): edits of the selected
  objects (move / nudge / rotate / scale / mirror / duplicate / clipboard / arrays / booleans / align / convert)
  are `POST /api/scene/edit` {op, values}, one undoable edit each; `GET /api/scene/edit_info` gives the ops (labels,
  tips, shortcuts, dialog fields with defaults, refusal reasons), palette / menu layout, readout lines and the
  selection's outlines for drag previews. With the Select tool canvas.js hands presses to `OS.editTools.press` after
  the ROI handles and before the ROI body (pointer kind 'edit'), plus keys (before its own Escape / Delete), still
  right clicks (the edit menu, after a polygon vertex's handle menu) and its overlay; Del stays canvas.js'. The Edit
  palette is appended under the draw palette (`drawToolsBar`), shown while objects are selected; its glyphs are
  app.css `e-*`. Dialogs use `OS.modal` (app.js `openModal`). Lengths travel in metres, the dialogs show
  `scale` units. The clipboard is the page's (copy reply), so it survives a model switch in the same window.
- A tree click on a node with a canvas view (state `node_views` = `canvas_model.NODE_VIEWS` by first path element:
  Geometry / objects, Meshes / meshes, Results) brings the Model panel to the front (app.js `treeClick`); other
  nodes, keyboard moves and programmatic selections (run start) leave the panels.
- Export plot redraws with `rec` set: the drawing primitives (strokeRun / strokePoints / drawSymbol / drawText /
  drawImageAt / fillBox / strokeBox / drawMesh) record what they draw in metres; draw anything new through them or
  it is missing from exports. Overlays (ROI, rubber band, polygon, profile line) are left out, as in Qt. The colour
  bar, axes ticks and scale bar are rebuilt on the server from flags / the same tick and bar choices. Canvas axis
  ticks are `OSPlot.computeTicks` (the curve plots' placement, in metres) and the export sends `OSPlot.tickJson`:
  `plot_export.drawn_axis_ticks` reads both, so a change of its tick dict changes `tickJson` only.
- A running sweep's value is server state (`app.scene_running`, set by the `sweep_step` hook, cleared on study end /
  document replace): the hook broadcasts `scene_sweep` itself after setting it (hooks run after the broadcast that
  triggered them). A finished sweep's results value comes with the shown field (`POST /api/scene/field`
  `sweep_value`, else its `kept` index, else the session's own: `results_sweep_value` with
  `model.analytic.built_parameters(results_spec, last_study_summary)`, the parameters the session was built at).
- Cross-panel canvas events are local OS events (`OS.emit`): `profile_line`, `field_cut_requested`, `canvas_tool`
  out; `profile_line_set` ({p0: null, p1: null}: start the profile tool), `results_meshes`, `highlight` in (canvas.js
  header). The 3D preview (the Viewer panel's '3D model', `OS.preview3d`) renders on the
  server (one matplotlib render at a time) and only while its picture box has a size (ResizeObserver).

## Canvas animation and movies (`animation_api`, `static/animation.js`)

- The animation is of the canvas's shown field (`app.scene_field`, its results query kept beside it:
  `scene_field.query()`; compare its key with `snapshot()`'s, they are two locked reads): 'replay' (the Field tab's
  Play frames, `app.read_results_frames`: the held replay of results_api, shared, never a second copy) or 'phase' (a
  `_re` / `_im` field and its partner: `model.field_data.phasor_partner` / `phase_animates`, the View in browser
  page's rule too, one place). ONE prepared animation per process, tied to the scene_field key it was prepared for: a
  newer shown field, a newer prepare, `built`, `study_started` or a document replace drops it; a stale frame request
  is `{stale: true}`, never an error.
- Frames are made per request: unfolded replay frames and phase combinations (field cos + sign partner sin on the
  shown field's cells; frame 0 IS the shown field's cells: 0 x a NaN partner cell would blank it), only the last
  FRAMES_KEPT cached; never hold every unfolded frame or PHASE_FRAMES copies. One colour range spans the animation
  (replay: over the unfolded frames; phase: +-max modulus) and replaces the style's color_range in
  `scene_api.field_image_reply` (the Figure low / high / log still win). Choices read nothing
  (`results_replay_count` shares `_replay_source`'s refusals), so a prepare can still refuse.
- A frame is a view image like the shown field's (`frame_image` = the field_image reply with the scene_field key):
  look stacking, title (the frame's moment), colour bar, pan / zoom / resize and Figure limits go through canvas.js'
  usual `loadField` path. Never post an animation frame to `/api/scene/field`: that makes the animation stale. Every
  SSE scene_field ends the canvas animation (`endAnimation`, local event `canvas_animation_ended` {reason}); the player
  (animation.js) reaches the canvas only through the `OS.canvasAnimation*` hooks (canvas.js header).
- `OS.canvasAnimationFrame` resolves only once THAT frame is drawn; playback and recording await it before the next
  (a slow frame slows the movie, never skips one): a new frame-image code path settles the waiter (`settleFrame`) on
  every exit, or the player hangs. Prefetched frame replies hold fetched arrays (not ids), valid for one view window
  and colour query; `scene_field_style` clears them.
- A movie is the canvas backing store, frame by frame (`OSVideo.record`, viz/page_common.js `recordVideo`, which
  awaits its `step`), so it is exactly the figure: draw anything a movie must hold into the canvas, never into DOM over
  it. `OS.canvasRecording(true)` leaves out overlays and the hover highlight (the selection stays, as Export plot).
  A movie has no page behind the canvas (transparent pixels encode black): while recording draw() fills the whole
  canvas with the panel colour (`--panel`) unless the Figure style has its own background.
  Keep the animation bar's item widths fixed: a reflow resizes the canvas mid-recording. Recording rate is at most
  the movie's VIDEO_FPS (every frame in the movie); without WebCodecs H.264 MediaRecorder records a real-time play.
- `/static/video.js` is an exact route over the '/static' prefix (page_common.js wrapped as window.OSVideo; its
  `video` state is set by the wrapper's `record(..., control)`): never put a static/video.js file there. Movies go
  up as base64 chunks of at most MOVIE_CHUNK_BYTES raw to `<path>.partial` (offset 0 recreates it, others must equal
  its size), renamed only after the final chunk's signature check; animation.js checks the suffix before recording.
- Auto-play after a run (process setting `canvas_play_after_run`, on at every start): on study_finished the player waits (AUTO_WAIT_MS) for the
  Results panel's next scene_field, plays the choices' `auto` kind once (a timed replay, else the phase; labelled
  snapshots never) while the canvas is on screen; a field posted again inside the wait restarts it; bar use or a new
  run cancels it.
- The hover readout and the profile line still read the shown field during an animation, not the frame.

## Plots (`static/plot.js`, `plot_export`)

- `OSPlot` (API: plot.js header) is the browser's ResultPlotView; Export plot is WYSIWYG only if the owner gives
  it the shared `curve_plot_style` (`setOptions({style})`, PlotStyle field names) and posts `plot.viewState()`
  unchanged with the series data (same order and names) to `/api/plot/export`; the server never reads the style.
- Sizes: CSS px at 96 per inch (export pt = px * 0.75); style sizes stay in pt.
- Recreate an OSPlot only when its axes change (labels, log modes); data and titles go through `setSeries` /
  `setOptions`, which keep a user zoom (per axis, until resetView / double click / a log switch). `destroy()` the
  old one: it observes the document root and the colour scheme.
- Legend toggles and hidden state go by series name: give series distinct names (unnamed ones have no entry).
- Export draws one y axis: a visible right-axis series is refused (400).
- Fast paths need finite, non-decreasing x (per-pixel min/max decimation, binary-searched hover); anything else is
  drawn and scanned point by point. `viewState().ticks` exist only after the first draw (`change` fires after it).
- PlotStyle defaults, the settings box groups / choices / tips, curve defaults and SERIES_COLORS are
  `app_state.plot_style_form.controls_definitions()` (the Qt PlotPanel's tables), sent by `GET /api/plot/controls`:
  `await OSPlot.load()` before `create` / `createControls` / `ownColors` (they throw otherwise); never retype them in JS.
- `OSPlot.styleStore(key)` is the one store per settings key (`curve_plot_style`, `canvas_plot_style`): every box and
  plot of a key share it, so an edit anywhere redraws all.
- `OSPlot.createControls` is the Qt PlotPanel box (Axes / Curves / Labels / Exports; mode 'scene': the canvas box,
  Axes = axis style + scale bar, no Curves, no apply) over a style store
  (`{style, set, reset, on}`; `style` is null until the settings load). Fixed limits and tick steps apply on edit
  and on new data (`applyFixed`), never per draw (a mouse zoom moves them meanwhile); curve settings are per context
  (plot name) and not saved. Owners call `controls.apply(plot, context, series)` instead of `setSeries`.
- Export plot series go binary (`OSPlot.encodeArray`: base64 little-endian float64), not as JSON number lists.
- Tick texts: plot.js draws them per frame with a mirror of `app_state.results_plots.axis_tick_strings` (pyqtgraph's
  rule with the decimals the step itself needs, `tick_places` / `tickPlaces`: a user step 2.5 labels '2.5', where Qt's
  pyqtgraph rounds the tie); viewState ticks carry the major `step` and `minor_steps` (each label is formatted at the
  step of its tick level; `xinteger` raises them to 1 and labels again), plot_export writes the Python texts and
  refuses (400) an export whose drawn labels differ, so a change to either side shows at the first export. Axis SI
  prefixes follow pyqtgraph 0.14: a unitless axis is scaled ('(x0.001)') only when its largest value is at most 1 or
  from 1e9.
- Tick placement and density are pyqtgraph 0.14's (`computeTicks`: AxisItem.tickSpacing levels, tickValues,
  logTickValues, generateDrawSpecs' textFillLimits labelling finer levels while they fit) plus gui `_ArticleAxis`'s
  uncrowded major step; a change to the Qt axes' tick rule belongs in both.
- `element.osplot` is the instance of an OSPlot's element (UI checks read `viewState()` through it).
- Linked plots: `on('xrange')` fires only on a USER zoom / pan / reset of x and `setXRange` never fires it (so
  linking cannot loop); `on('hover')` / `setCursor` likewise. results.js links by (x label, x unit, x log) through
  one registry (`linkPlot` on create, `unlinkPlot` before every `destroy()`: a destroyed plot left in it leaks).
  All units (stacked) draws one OSPlot per unit group; the settings box applies to the first and Export plot is
  refused there (one view_state per export).

## Mesh & estimates (`mesh_api`, `static/mesh.js`)

- Element meshes and their counts go through ONE `app_state.mesh_store.ElementMeshStore` per process
  (`app.mesh_store`, the Qt GUI's rules): its worker calls are asynchronous pump calls (never `worker_call`), worker
  events reach it through `app.on_event` hooks that take doc_lock and skip `current: false`, its auto-preview timer
  runs under doc_lock. Server-side, so no tab or several tabs never change the counts. Its signals are SSE
  `mesh_store` / `notice` / `log`. `current` is the broadcast's: a hook runs later, so the session-reading ones
  (built, study_finished / failed) also skip while `pump.results_stale` under doc_lock (a New / Open in between).
- `GET /api/estimates` computes the whole study's estimates under doc_lock: mesh.js reads it only while the Estimates
  panel is on screen, a change while hidden is read once when it shows (ResizeObserver / `shown`).
- Mesh kinds reach JS as `element` (bool), never a kind string. Mesh-view segments arrive as float32 `(2k, 2)` end
  points already normalised by the scene's `mesh.frame` ((p - origin) / length): the canvas strokes one Path2D per
  set in that frame (canvas transforms are float32 in some browsers: metre coordinates x a large scale lose
  precision), added to a device-pixel path through a DOMMatrix (see Stretch z above). Tensor and element meshes come per view from `/api/scene/mesh_view` (`mesh.viewed`; triangles above
  `MESH_LINES_MAX_EDGES` are still thinned before, by viz.common.triangle_mesh_lines); polar / spherical meshes
  still arrive whole in the scene reply (`mesh.polylines`, thinned by GRID_LINES_MAX).
- 'Override memory warning' is `POST /api/mesh/memory_override` (one 'all' edit of `solver_defaults.memory_check`),
  offered by the same rule as the mesh form (`memory_verdict` over, or already overridden).

## Forms (`forms_core`, `forms_schema`, `forms_mesh`, `forms_material`, `forms_results`, `static/forms.js`)

- Protocol (sections, field kinds, buttons, grids, notes): the `forms_core` docstring. Every form edit is
  `POST /api/forms/edit` on a field `key` of the node's described form: the server rebuilds that form to find the
  setter, so a field the form no longer shows (or shows disabled: `Form.disable`, a disabled section's fields) cannot
  be edited. Keys are unique per form (`Form._register` raises), section checks and grid cells included. Text-like
  fields send text, parsed server-side by the Param kind or the field's `parse` (expressions stay strings); a parse
  problem refuses (400), a `check_value` problem is stored and shown (as the Qt forms).
- Every node kind of `tree_nodes` has a builder (`_BUILDERS` + the three modules' `BUILDERS`): a new node kind needs
  one, else it answers `{fallback: true, reason}` (forms.js shows the reason; there is no generic editor). forms.js
  decides nothing about kinds.
- Build mesh (element mesh forms) uses `app.mesh_store` (mesh_api's one ElementMeshStore, as `POST /api/mesh/build`
  / `GET /api/mesh/status`): the button starts `request_preview(log=True)` (a refusal: 400), the status note is
  `form_status`. Setters run under doc_lock: never `worker_call` from one, start worker jobs through the store / pump.
- Form edits carry no revision and many setters are index-keyed (Remove pole, estimation items, axis bands): a
  button's accepted commit holds every button of the form until a description fetched after it lands
  (`S.buttonHold`, `nextFetch`); text / value edits are never held. Check lists commit their own checked keys
  (`list._checked`, Qt CheckList order), never the description's stale value; `patch` leaves a list with toggles in
  flight alone and refetches after the last.
- forms.js refetches on a `state.version` change, on `issues` (element counts / memory budgets move issues and
  estimates without a revision) and, for the open mesh form's mesh, on the `mesh_store` event (through
  `OS.refresh()`: that event can precede the state of a replaced document), and touches the DOM only when
  the description changed (same keys / kinds / choices / sections / buttons: patched in place, notes and read-only
  texts included); a focused or uncommitted input keeps its text and focus. Markdown arrives as server HTML (`app_state.markdown_html`, escaped
  first; a lone '~' is never struck through): never render model text as HTML in JS.
- Layout: 'markdown' and 'table' fields (and any field the builder marks `stacked`) put the label above an editor
  across the whole row, never in the value column; a new long-text field kind joins that rule in forms.js `fieldRow`,
  not a per-node special case. The Model form's counts are `counts` chips (`node_forms.model_counts`, the Qt summary's
  numbers), not a summary text.
- A 'grid' table is a CSS grid (`thead` / `tbody` / `tr` are `display: contents`, so row styles go on the cells); its
  column widths are `gridTracks` from the server's `columns[].max_chars`, set again by `patch`.
- `OS.flushEdits()` (forms.js) blurs the focused editor and waits for every commit in flight: anything that reads or
  replaces the model from outside the form (toolbar, menus) awaits it first, else the edit races the operation.
- Hovering a 'selection' entry calls `OS.highlight([entity], field.hover_fill)` (canvas.js; domains filled, as
  SelectionPicker.entities_hovered); leaving the list, a rebuild or another node clears it (`OS.highlight(null)`).
  A model tree row's hover is `OS.highlight({node: path})` (app.js; gui.model_tree.node_hovered), leaving the tree
  clears it.
- Texts, parse rules, titles, tips, Param rewrites and multi-step edits come from `app_state.form_text` /
  `node_forms` (the Qt forms import the same; app_state sub file "Settings forms"): never a local copy. A setter
  may return `(changed, note)`; the note reaches the page as `OS.notice` (the Qt status-bar report). Web-only
  differences: the coupling 'Transfer every' and other spin boxes are plain numbers (`forms_core.plain_number`); the
  Materials root adds a library material by choosing it in a drop-down; Show solve flow… shows the 'flow' panel
  (`action: 'show_panel'`); a Load… button opens the server file dialog (`action: 'file'`).

## Solve flow (`flow_api`, `static/flow.js`)

- The chart, its layout (scene px at 100 %), box texts, measured-values rule and details HTML are
  `app_state.flow_view` (the Qt window paints the same layout): never place or word anything in flow.js. The server
  draws the SVG; with no font metrics it elides box texts by a character-count estimate (`flow_api.elide`) and puts
  the full texts in each box's `<title>`. The chart is cached per (generation, revision, estimate_inputs_version,
  results objects); a click fetches only the details.
- Save picture: `.svg` is the server's `picture.svg`; `.png` is that SVG rendered by the page at twice its size and
  written by the server (it checks the PNG signature).
- The reading path (numbered cards beside the chart) is `app_state.flow_story.story`, sent with the chart (same
  cache) as server HTML (MathML, inline SVG, every model text escaped there); flow.js only places it, keeps the
  scroll position and open expanders across a redraw, and links cards and boxes through `story.box_cards` (a box
  click scrolls to its first card, a card click selects its box and pans it into view; j / k and the arrow keys walk
  the cards when the reading path has focus). The totals and largest items are the story's last section ('Totals');
  the details pane without a box shows `flow_story.DETAILS_HINT` (Qt's overview list would repeat the cards).
- Layout: wide, the chart and details on the left, the cards on the right; below NARROW_PX the cards alone, the
  chart behind 'Show chart' above them (a separate wide / narrow choice). Focus
  moves the panel's root into a fixed overlay on `document.body` (Esc returns); the panel element stays in its area,
  so the overlay works whatever area or tab state. 'Open in its own tab' opens `/?view=flow`: the whole app with the
  panel in focus for good (same server, SSE, theme); its beforeunload is swallowed (the main tab asks about edits).
- Chart theme: the page's SVG is `flow_svg(themed=True)`: every chart colour is `var(--fc-N)` from
  `flow_view.CHART_VARIABLES`, defined light / dark by `chart_palette_css` in the reply's css; picture.svg, the PNG
  and Qt keep the fixed light colours. A new chart colour needs its dark value in `flow_view.CHART_DARK`.
- Running step: `story.running` maps each run status `flow_stage` (build, study, each PROGRESS_STAGES name) to
  {keys, cards, text}, so every `run_status` event marks at once (no fetch to race); a stage made at run time
  ('Mesh level 2') asks `/api/flow/running`, and an unknown stage is an HTTP 400 shown as an error. The last step
  stays marked RUN_HOLD_MS after the job's phase clears, so a short stage is seen; the bar shows the run status'
  memory gauge and elapsed time and jumps to the card.

## Compare runs (`compare_api`, `static/compare.js`)

- Every rule and text (which settings differ and how they read, cost rows and ratios, derived differences, curve
  choices, common-grid differences and their notes) is `app_state.run_compare`; compare.js lays out and draws only.
  The run set is the browser's (localStorage `open_sol.compare_runs` = {instance, runs}, shared with the
  `/?view=compare` tab through the storage event; another server instance's set reads as empty, so a new start
  begins with none), never the model's: every request carries `runs`, and a run that cannot be read is a column
  with its problem text (`_Problem`), not an HTTP error; so is a model.json / results.npz read that fails with one of
  `compare_api._READ_ERRORS` (a curve run's problem joins the plot note). Section titles, empty texts and captions
  come from the server too (`GET /api/compare` texts, the field reply).
- Saved runs are cached per (path, summary.json mtime_ns and size), RUNS_KEPT of them; model.json and each
  results.npz entry are read on first use through `io.results_io.ResultsArchive` (one entry per read, never the
  whole archive) and kept per run up to FIELDS_KEPT_PER_RUN / RESULTS_KEPT_PER_RUN. 'This run' is read on the worker
  (`api.run_pipeline.session_run_data`, the same objects Save run writes) once per finished run, keyed by identity
  of the results bridge's spec / summaries; a busy job or no run is a refusal text, never a stale read.
- Curves reuse the Results PlotView (`OS.ResultsPlotView` with `api: '/api/compare'`): the compare routes answer
  `view` / `export_curves` in the results_views payload shape, so unit / series selectors, Compare data, curve
  export and the plot style come for free. Series follow run order, every run with each series of the plot (missing
  ones all-NaN), and are coloured by run (`View.series_color` -> `run_compare.curve_series_run`), the colours of the
  run list (overview `runs[].color`, SERIES_COLORS by run index), never chosen in JS; the series of one run differ
  by line style (`View.series_dash` -> `run_compare.curve_series_dash`: the first solid, then COMPARED_DASHES).
- Fields: one colour scale over every run (`shared_range`), one symmetric scale over every difference map; the
  difference is direct on identical cells, else both runs are resampled onto a common grid over their overlap
  (`common_grid`, at most COMMON_GRID_PIXELS) and the note says so; 3D cuts at other positions along the same axis
  (another height or cell count) are differenced and the note names both positions. Images and colour bars follow the results image
  rules (display_grid, `app.store_array` ids read as `/array/<id>` bytes, OS.colormap, server tick texts). Class
  names in compare.js are `cmp-` prefixed: app.css styles bare `.group` etc. globally.

## Photonic circuit (`circuit_api`, `circuit_document`, `circuit_drawing`, `circuit_forms`, `circuit_results`, `static/circuit.js`)

- A second kind of document: one `CircuitDocument` per server process (undo, file state, checks), made at the first
  request. It touches neither `app.document`, `app.doc_lock` nor the backend worker. `circuit` is replaced, never
  changed in place, so checks and runs take it under `document.lock` and work outside. Every change broadcasts
  `circuit`; the page then reads `GET /api/circuit` whole (one request at a time) and draws it anew.
- `document.content` (all but places, title, description) decides whether a check or a result still holds: something
  new in the file format that no result depends on is left out in `content_of`.
- The browser holds no rule: box sizes, port places, tag places and snapping of new parts are `circuit_drawing`,
  refusals and issue places Python. Component forms are generic from the catalogue: a new component type needs only a
  line drawing in `GLYPHS` (circuit.js), and shows without one too.
- The view's forms are a second instance of forms.js (`OS.forms.create`) over `/api/circuit/form/*`; its server side is
  `forms_core.Form` with `circuit_forms._CircuitContent` in the document's place, which answers only what `Form` and
  `FormContext` ask: a new demand there needs an answer here.
- A run is one daemon thread on the CPU and cannot be interrupted; Stop drops its result, and the next run waits for its
  end. Never say "cancelled" to the user before the thread has ended.
- Signals reach the browser thinned (`circuit_results.thin`: smallest and largest value per stretch) and are asked for
  again with the `window` zoomed into. Never send `result.to_dict()`: a long pattern holds millions of samples.
- File names of a circuit are relative to its file; an unsaved circuit has no folder, so only whole paths are taken
  then, and Save rewrites them (undo steps too).
- circuit.js takes its keys in a capturing `keydown` listener while the view has the focus: the page's own shortcuts
  mean the model. A new global shortcut of app.js that makes sense for a circuit goes into its `onKey` too.
- Example circuits are package data `static/circuit_example_*.json`, offered in name order.

## Run status, Save run, windows, Quit, Export / Import layout (`run_api`, `windows_api`, `layout_api`)

- Every text of the run status line (beside the menus), Progress tab, memory gauge, build / study log lines and status messages is
  `app_state.run_status.RunStatus` (the Qt MainWindow uses the same object): `run_api.RunFollower` feeds it from the
  on_event hooks and publishes `run_status` (the whole snapshot), `log` and `status` ({text, tab}) events. Never word
  or format a run text in JS; `GET /api/run/status` is the snapshot for a page that (re)connects.
- `log` events (`server._HOOK_ORDERED_EVENTS`) are published from the hook thread, so a hook's own line (e.g. a
  sweep's 'sweep 3/3') stays before the worker lines that follow it; each is kept in `app.job_log`, and `/events`
  sends the last `JOB_LOG_REPLAY_LINES` as one `job_log` event first (a reloaded page keeps the running job's
  Messages). Broadcast a log line from any other thread and it is queued behind the pending hooks.
- Build issues (`build_failed` with issues) are merged into the state's issues by revision (`app.build_issues`), as
  the Qt Validation tab shows them.
- Save run folder rules (never enter an existing folder, free name, invalid names) are `app_state.file_rules`
  (`check_run_folder`, `next_free_name`, `folder_name_problem`), shared with gui.helpers.ask_run_directory. The save
  is a pump job; its end arrives as `log` + `status` events, a failure as `log` + `alert` {title, text} (a message
  box, as Qt's _report_file_failure).
- File failures (new / open / open example / save, window starts) are refusals whose text the server composes as Qt
  does ('Could not open <path>:\n<reason>'); the page logs them on one line and shows `OS.alert`. Window start
  failures are `windows_api.WindowStartError` (a ValueError: 400), never a 500.
- One window = one server process (its own GPU session and memory budget, as one Qt window = one process):
  New window / Open in new window / Duplicate start `python -m open_sol.web --port 0 --no-browser` (Duplicate writes
  the model to `file_rules.window_copy_directory()` and passes `--copy`, as gui.app). Every process registers
  {url, port, model, started} under its pid in app_settings `web_windows` (dead pids pruned on read); the page opens
  the new tab before the request (a later `window.open` is a blocked popup). Its output goes to
  `local_data/window_logs/open_sol_web_window_*.log`, deleted by the window at a clean exit (`--window-log`, not on Windows).
- Build issues' revision and Save run's model file are `app.job_request`, recorded by `_cmd_build` / `_cmd_compute`
  under doc_lock with the submit (MainWindow._start_job), never read in a hook (an Open may land before it).
- `POST /api/shutdown` = Quit: stops the job, waits for the worker (`shutdown` events {state: 'waiting' |
  'stopped'}, Force quit = `{force: true}`), withdraws the registry entry, then stops the HTTP server. The page asks
  the discard question first; the browser's own beforeunload question covers closing the tab while modified.
- File > Export layout… (`layout_api`, app.js `exportLayout`; web only, no Qt counterpart): fields, texts and which
  field applies to which file ending / layer choice are `app_state.layout_export` (app.js only shows a field while
  the ending is in its `formats` and the layer choice in its `layers`); the server checks the answers through the same
  field list and ignores those that do not apply. `api.export_layout` runs on the request thread (CPU only, as the 3D
  preview), never on the worker. A refusal stays in the dialog's red line (fix and retry); the written files and notes
  are Messages lines of the page (`logLine`), not `log` events: they are no job's lines (app.job_log, Save run's log).
- File > Import layout… (`layout_api`, app.js `importLayout`; web only): texts, fields and checks are
  `app_state.layout_import`, the same split as the export (file fields by chosen suffixes, target fields by target);
  Read layers and the import run `io.fab_import.read_layout` / `api.import_layout` on the request thread outside
  doc_lock. 'Replace' is File > New / Open's path: the page asks `confirmDiscard` first, the route calls
  `document.set_spec(model, path=None)` (replaced -> new document_generation). 'Add' is ONE `mutate('all',
  layout_import.import_edit(model), 'Import layout')` (undo / dirty as any edit), refused when `document.revision`
  moved during the import (it was made from that revision's copy). The layer rows the page echoes (`solid`) are the
  last Read layers': `check_imported` refuses a result whose layers differ (files changed since), so a layer the
  dialog never showed is never imported. `layout_import.read_files` keeps the last Read layers result (keyed by
  paths, unit, cell and each file's size and mtime), so the import does not read unchanged files again: it goes to
  `api.import_layout(layout=...)`; a chosen process stack file is read again each time (edited between tries). Its
  table comes with the Read layers reply; 'Save as process stack…' (POST save_stack) never touches the document.
  Reader / import messages pass `dialog_text`, which puts the dialog's words in
  place of the option advice constants (`fab_import.UNIT_HINT` / `CELL_HINT`, `layout_import.SLICES_HINT` /
  `OFFSET_HINT`): new advice in those modules uses the constants.

## Front end (`static/`)

- Every asset path is absolute (`/static/...`).
- Plugins use only `window.OS`; a plugin's `mount` runs once, its `update` after every state refetch.
- `OS.command` rejects after it has already shown the refusal: callers must `.catch` (and not show it again).
- Form `key`s of spec values are dotted paths (`domain.size_x`, `settings.wavelength`, model_view.set_value); names
  change only through the tree's `rename_node` action (it renames the references too).
- Events with `current: false` (a job of a replaced document) never reach `OS.on` handlers.
- Every POST is JSON (the server's origin guard refuses anything else).
- A custom `formRenderer` keeps the focused input itself (a refetch must not steal focus or the typed text).
- The theme variables are copied from `viz/field_viewer.html`: change both together. The chosen theme is app_settings
  `theme`, saved and shared by every window (every window is its own origin, so localStorage would not reach the
  other windows; it only keeps the theme for the first paint).
- One popup menu implementation (app.js `openMenu`; plugins call `OS.menu(entries, x, y, owner)` and
  `OS.menuShownBy(owner)` for a toggling button): keyboard navigation (F10, arrows, Escape returning the focus to
  its opener) lives there, never a private dropdown in a plugin.
- Menus (app.js `MENUS`) are built when opened from server lists (templates, `/api/recent`, `/api/examples`,
  `/api/windows`, canvas tools): never cache a list across openings. Menu entries are the node menus' shape plus
  `run` (a page function) and `key` (shortcut text). A first entry `{search, label}` is a search box (Examples):
  `search(text)` returns the entries shown instead of the menu's own while it holds text. A form's 'choice' field with
  `search` opens its list as such a menu (forms.js `searchableChoice`; the material library drop-downs).
- Shortcuts follow the Qt actions except keys the browser keeps: New Alt+N, New window Alt+Shift+N, Duplicate
  Alt+Shift+D, Quit Alt+Q (Ctrl+N / Ctrl+Shift+N / Ctrl+Q / Ctrl+W cannot be intercepted). Alt combinations are
  matched on `e.code` (Alt+letter types other characters on some layouts), Ctrl / Cmd ones on the typed letter `e.key`
  as Qt (QWERTZ / AZERTY), `e.code` only when the layout types no Latin letter. Undo / redo stay the browser's inside a
  text field.
- An Escape app.js uses (closing a dialog, What's this, a menu) is `preventDefault`ed; plugins act on Escape only when
  not `defaultPrevented` (flow / compare Focus). app.js adds its document keydown listener before any panel mounts
  (same-target listeners run in the order added): keep it so.
- A successful command / tree action refetches the state only when no refetch was sent meanwhile (`refreshAfter`):
  the SSE event it caused usually refetched first; with the SSE connection down none comes.
- Layout: pane sizes, hidden panes and moved tabs are app_settings `layout` of this process (`tree_width`,
  `settings_width`, `bottom_height`, `<pane>_hidden`, `bottom_collapsed`, `area_<panel>` = index into AREAS; a null entry removes the
  key: the default). The bottom (output) area sits under the Settings column only (`applyLayout` moves it to the
  View column, else the tree column, when Settings is hidden; default height about a quarter of the column,
  app.css `--bottom-h`); the other columns run down to the status bar.
  Collapsed it shows its tab strip only; raising one of its tabs (`showPanel`, remember) opens it again.
  `PANEL_AREAS` puts Results in the middle column beside the right column's model canvas (Qt's Results dock beside
  the central canvas: a profile line drawn on the canvas shows in the profile plot at once); the View column holds
  Model (canvas), Viewer and the other right-area panels in `order`. The front tab per area
  is app_settings `front_tabs` of this process ({area: panel id}), except the View column's: a (re)opened page starts
  on Model with Geometry selected (`start` selects it; `document.set_spec` selects it on New / Open too).
  Tabs follow the selected tree node (`PANEL_NODES`, by the path's first part): Estimates beside the nodes that size
  a run, Results beside the result nodes, every other panel always. `showPanel(id)` with remember raises a hidden
  tab until the next selection (a run, Show results). An area left with one tab hides its strip (not the bottom:
  Collapse lives there). Web only: Qt's docks stay.
- `OS.fileDialog` mode 'open_many' resolves to a list of paths (Ctrl / Shift+click, typed names `"a" "b"`); the other
  modes to one path. `OS.alert(title, text)` is the OK message box (QMessageBox.warning / critical). Save mode adds
  the first filter suffix to a name typed without one before its Replace question, which lists the target's own
  folder (a typed `sub/name` or full path included); a bare name with no folder listed is refused, never sent as a
  relative path.
- Dialogs stack (app.js `openModal` -> handle {close, open}): one opened over another (a question, the file browser
  over Save run, an SSE alert / shutdown) covers it and the covered one shows again when it closes; never re-open a
  covered dialog yourself, and close your own through its handle after an await (`closeModal` closes the top one).
- The tree redraws on every state refetch: keyboard focus is put back on the selected row when the tree had it, so
  arrow keys keep working (also after a click: the click focus is on the row, the redraw replaces it); it scrolls to
  the selected row only when the selection changed. Groups start collapsed except the model root (`treeOpen`:
  `S.treeToggled` holds the user's flips, as gui.model_tree `_open_paths`); a new selection opens the groups above
  its row (`revealTreePath`). A selection by
  click or by key raises Settings, on the Results node the results (Qt shows both docks side by side; here they share
  the middle column).
- Messages: a reconnect's `job_log` adds only the replay's lines after the longest start of it that ends the lines
  already received (job_log / log / error events, compared by level + message): no duplicates, the gap filled.
- What's this prefers `data-whatsthis` (a Param's `help`, sent as field `help`) over `title` (the tooltip).
- An EventSource connection failure dispatches a plain `error` Event on the source: listenSSE ignores non-
  MessageEvents, or every disconnect would show as a server `error` event.
- Icons: `data-icon="<name>"` on a button gives it a currentColor glyph from app.css (a CSS mask over an inline SVG
  data URI: self-contained, and a script setting the button's `textContent` keeps it; Pause / Resume and the theme
  button swap `dataset.icon` with their text). `class="icon-only"` hides the text (keep `aria-label` / `title`). Tree
  rows get a `.ticon` from app.js `TREE_ICONS`, keyed by the first part of the node's path; a new node kind without
  an entry shows none.
- Layers (z-index): full-window overlays (Solve flow / Compare runs Focus) 30, `.modal` dialogs 40, `.menu` 50,
  What's this 60: an overlay above 40 hides the dialogs and menus opened from it.
- Segmented controls: `.group` around buttons (toolbar groups, the canvas tools, the canvas view switch) joins their
  borders; `aria-pressed="true"` marks the chosen one. The tree's selection is a soft tint, solid while the tree holds
  the keyboard focus.
- Results with nothing to show (no run, or after New / Open: `available` false and not `busy`) hide the tab bar and
  pages behind one empty state (`R.empty`: the server's reason and a Compute button that clicks `#btnCompute`).
