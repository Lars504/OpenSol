# open_sol/web — conventions & gotchas

The GUI: a stdlib HTTP server (`server.py`, one extension module per panel) and plain JavaScript (`static/`) that the
user's browser shows. Its rules and texts are in `app_state`: read that sub file too. Read "Read always", then the
sections of the files you touch (`grep '^#'`).

Contracts are written where they live; change them together with `static/`: routes, SSE events and the extension
contract in the docstrings of `server.py` and each `*_api.py`; the plugin contract in the header of `static/app.js`;
canvas and plot APIs in the headers of `canvas.js` and `plot.js`; the form protocol in `forms_core.py`.

## Read always
### Where code goes
- Every rule, text, number format, colour and geometry test is Python (`app_state`, else `model`). JavaScript keeps pan
  / zoom, drawing, tool state and view choices. Never word, format, place or colour anything in a `.js` file.
- Plugins use only `window.OS`. No direct calls into canvas.js or results.js and no private helper of another `*_api`
  module (their signatures change): use OS events, `app.read_results_field`, `app.read_results_frames`.
- One process = one ModelDocument + one BackendWorker. A second model needs a second server (New window), never a second
  worker or document. Only the photonic circuit is a separate document (its section below).

### Threads and locks
- Every document access and every pump call holds `app.doc_lock`. Document signal handlers and the pump's `_emit_*`
  methods run under it: they only queue SSE messages, never do I/O, never wait, never edit the document.
- `app.on_event` hooks run on the hook thread without the lock: take it yourself for document and pump state.
- Never hold `app.doc_lock` across `app.worker_call` (it raises): copy the definitions under the lock, then call. Work
  on `spec.copy()`: edits change `document.spec` in place.
- Lock order: `app.doc_lock` before `ResultsState.lock`, never the other way round. Read ResultsState's fields under its
  lock; write `closed_study` under doc_lock.
- Read results through `app.results_bridge()`, never `app.pump.results_spec` or `app.bridge_state`: these still show the
  old model's session after New / Open and lose the summary of a run whose session closed. Only Save run and the
  event hooks of ResultsState, which act on their own job, use the raw bridge.
- A long read can be overtaken by New / Open: compare `document_generation` under doc_lock before you publish or store.
- An event's `current` is that of the broadcast, and a hook runs later: a hook that reads the session also skips while
  `pump.results_stale`, checked under doc_lock.
- What belongs to a submitted job (revision, model file) is recorded with the submit in `app.job_request`, never read in
  a hook: an Open may land before it.

### Payloads, refusals, requests
- Arrays travel as ArrayStore references, never as JSON lists. An id can be evicted before it is read: never cache JSON
  that holds array ids, and on a 404 read the whole reply again (canvas.js `readReply`).
- A payload type that `to_jsonable` does not know raises: extend that function, do not stringify.
- Refuse with an explicit `raise` in open_sol code. A ValueError / KeyError of a library is also sent as a refusal, but
  logs a traceback.
- Every POST is JSON. The Host / Origin checks stop other web pages, not programs that reach the port: remote use only
  through an SSH tunnel.
- A GET route changes nothing: a link on another web page can open it (`_refusal` lets navigations through).
- A new `generation` (New / Open) must clear per-model page state: new state joins `documentReplaced` (canvas.js) or
  `forgetResults` (results.js).
- `OS.command` shows a refusal itself and then rejects: `.catch` it, and do not show it again.
- `OS.flushEdits()` first, before anything outside the form reads or replaces the model, or the edit races it.
- Asset paths are absolute (`/static/...`).

## Settings, windows, start (app_settings, settings_api, windows_api, app)
- A new setting is a process key, in memory, unless the user asked to keep it (kept: `recent_files`, `theme`,
  `web_windows`).
- The kept keys are one file shared by every server process: write one key through AppSettings, never cache and write
  back the whole object.
- Record a recent file or folder outside doc_lock.
- The theme cannot live in localStorage: every window has its own port, so its own origin.
- Open a new tab before the request that needs it: a later `window.open` is blocked as a popup.
- New window passes `--new-window`, else it would reopen the last model.

## Results (results_api, results_views, results.js)
- Session reads are refused while the worker is busy or has no session: views fetch again on `built` / `study_finished`.
- Field tab and canvas: the Field tab draws no map. It dispatches `os:field-shown` with its whole query, and the canvas
  draws that field. A new choice that changes the shown field must be part of that query.
- Only a user's choice brings the Model panel to the front (`showCanvas`); automatic reads never do.
- Field reads of a chosen sweep value go through `showChosen`, never `showState` alone: that shows the last value under
  another label.
- The canvas' sweep slider in the field view and the Sweep value list are one choice, matched by value: the document's
  sweep can differ from the run's.
- Replay: ask frames one by one a bounded window ahead, never all at once. An export names the frame drawn, not the
  slider's.
- The slider is set up again only for new results or another address (kept value, count, start), never by an edit
  reload.
- `GET /api/results` is read again after every edit: no per-snapshot lists and no row per run in it.
- `/page/<id>` serves only pages this process wrote, and `export_html` takes no path: never add a path from a request.
- A stacked view (all units) is refused by Export plot: one `viewState()` per export.
- Exports send the view's own request again, so the server rebuilds exactly what the user sees.

### Iterations tab (iterations_api, iterations.js)
- A plugin of the results tab bar (`OS.resultsTab`, its id also listed in results.js TABS); it shows even without
  results, because a failed run's iterations say why.
- The `iterations` event is only a change notice: read the route only while the tab is on screen.
- Titles, readings and series colours are `app_state.results_iterations`.

## Model canvas (scene_api, scene_edit, scene_draw, scene_transform, scene_export, canvas.js)
Mirrors of Python, change both sides:
- `scaleBarLayout` / `scaleBarOrigin` = viz.curve_figure `scale_bar_layout` / `scale_bar_origin`; `tickJson` =
  `plot_export.drawn_axis_ticks`; `snapPick` / `gridStep` in draw_tools.js = `canvas_draw_shapes`.
- Drawing style constants come with the scene's `style`: never retype a colour (only the dark theme's own are JS).

Drawing and export:
- Draw through the recording primitives (`strokeRun`, `strokePoints`, `drawSymbol`, `drawText`, `drawImageAt`,
  `fillBox`, `strokeBox`, `drawMesh`): anything else is missing from Export plot. Overlays are left out on purpose.
- A new drawn PlotStyle field needs canvas.js and scene_export together (a field of the colour bar also
  `plot_export.field_colorbar`, which the Field tab's Export figure uses).
- Typed limits and tick steps (`PlotStyle.axis_view`, `colorbar_step`) go only through `POST /api/scene/figure_view`:
  `app_state.figure_view` refuses wrong ones with a message. They are kept in metres per axis name and can miss the
  next model: canvas.js and scene_export then leave them out, and the Figure box says so.
- Degrees C are display only: data, limits sent to the server's colour scale and exported data stay in K.
  `canvas_field.shown_zero` is the one rule of which field is shifted; a log scale stays in K.
- Use `pixelRatio`, never `window.devicePixelRatio`: that changes on a move to another screen before the canvas store is
  resized.
- Mesh lines arrive normalised and are stroked untransformed: canvas transforms are float32 in some browsers, and an
  anisotropic one distorts line widths.
- Text, legends and the pointer readout never move or cover the plot: they have reserved lines, the box under the plot.
- The scale bar sits in a corner of the drawn images; overlays never count for it.

Loads and caches:
- A server event never cancels a scene load or a field image in flight (`scheduleReload`): events that come faster than
  a load would then show nothing. Only a user's choice supersedes one.
- The evaluated-model key holds `estimate_inputs_version`, because built element counts change estimates without a
  revision. Something new that changes the evaluated model joins the key in `scene_api`.
- There is ONE shown field per process (`app.scene_field`). A colour change goes through `/api/scene/field_style`, not a
  new read.
- Reply title and image are one frame: draw the title of the image reply.
- The `sweep_step` hook sets `app.scene_running` and then sends `scene_sweep` itself, because hooks run after the
  broadcast that triggered them.

Views, tools, edits:
- The view follows the model tree only: ask for a view with the event `canvas_show` / `selectView`, never set the mode.
- Edits refuse when `model.revision` is no longer the document's. `px` and `py` (metres per CSS pixel) differ with
  'Stretch z'; `canvas_edit` wants scene units (divide by `model.scale`).
- Drags are local and commit ONCE on release. Then read the selection again whatever the reply: an edit that changes
  nothing sends no state event.
- Every tool needs an app.css `[data-icon]` glyph.
- The only delete path is `POST /api/scene/delete`.
- Shape tools live in draw_tools.js and edits of existing objects in edit_tools.js; canvas.js only hands them pointer,
  keys and overlay. canvas.js passes a press to ROI handles, then edit_tools, then the ROI body.
- Mouse: a second button pressed during a drag arrives as `pointermove` with `button` 2, not as `pointerdown`. Pointer
  events carry no click count: use `pointer.clicks`.
- Quality colours belong to the mesh object (`app.mesh_quality`, keyed by identity) and stay out of exports.

Open point: File > Export layout and Import layout are not yet driven in a browser.

## Canvas animation and movies (animation_api, animation.js)
- ONE prepared animation per process, of the shown field. Never post an animation frame to `/api/scene/field`: that
  makes the animation stale. A stale frame request answers `{stale: true}`, not an error.
- Hold only the last FRAMES_KEPT frames and the held replay of results_api, never every unfolded frame.
- Every exit of a new frame-image path in canvas.js calls `settleFrame`, or the player hangs: playback and recording
  wait for exactly that frame.
- A movie is the canvas itself: draw anything it must hold into the canvas, never into DOM over it. Transparent pixels
  encode black, so `draw()` fills the background while recording.
- Keep the item widths of the animation bar fixed: a reflow resizes the canvas in the middle of a recording.
- `/static/video.js` is an exact route built from viz/page_common.js: never put a file of that name into `static/`.
- Hover readout and profile line read the shown field during an animation, not the frame.

## Plots (plot.js, plot_export)
- `await OSPlot.load()` before `create`, `createControls` or `ownColors`.
- The curve pages (`viz/curve_viewer.html`) embed plot.js without a server: `create` and its methods may fetch nothing,
  only the settings box and the style store may.
- Export plot is WYSIWYG only if the owner passes the shared `curve_plot_style` and posts `viewState()` unchanged, with
  the series in the same order and under the same names.
- Give series distinct names: legend toggles go by name.
- Make a new OSPlot only when its axes change (labels, log); `setSeries` / `setOptions` keep the user's zoom.
  With a settings box, set the series through `controls.apply(plot, context, series)`.
- `destroy()` the old OSPlot when you make a new one: it observes the page root and the colour scheme.
- `unlinkPlot` before every `destroy()`, or the destroyed plot stays in the link registry.
- `on('xrange')` and `on('hover')` fire for the user only, never for `setXRange` / `setCursor`: keep it so, or linked
  plots loop.
- Series with non-finite or decreasing x are drawn point by point (slow).
- `viewState().ticks` exist only after the first draw.
- The export draws one y axis: a visible right-axis series is refused.
- The tick rule exists in plot.js and in `app_state.results_plots.axis_tick_strings`. The export refuses labels that
  differ from the Python rule, so a one-sided change shows at the first export.
- Style defaults, choices and series colours come from `GET /api/plot/controls`; never retype them.

## Mesh and estimates (mesh_api, mesh.js)
- Element meshes and their counts go through the ONE `app.mesh_store`. Its worker calls are asynchronous pump calls,
  never `worker_call`.
- `GET /api/estimates` computes the whole study under doc_lock: read it only while the panel is on screen.
- Mesh kinds reach JavaScript as the bool `element`, never as a kind string.

## Forms (forms_core, forms_schema, forms_mesh, forms_material, forms_results, forms.js)
- Every node kind needs a builder (`_BUILDERS` or a module's `BUILDERS`), else the page shows only a fallback text.
  forms.js decides nothing about kinds.
- Setters run under doc_lock: never `worker_call` in one; start worker jobs through the store or the pump.
- Form edits carry no revision, and many setters go by index. So a button's commit holds every button until a new
  description has landed (`S.buttonHold`); a new way to commit needs the same care.
- Check lists commit their own checked keys (`list._checked`), never the description's stale value.
- The form reads again on `state.version`, on `issues` and on `mesh_store`: estimates change without a revision.
- Never render model text as HTML in JavaScript: Markdown comes escaped from the server.
- A long-text field kind joins the stacked rule in `fieldRow`, not a per-node special case.
- A custom `formRenderer` must keep focus and typed text over a refetch.
- Names change only through the tree's `rename_node` action, which renames the references too.

## Solve flow (flow_api, flow.js)
- Chart, layout and texts are `app_state.flow_view`, the reading path `flow_story`: never place or word anything in
  flow.js.
- A new chart colour needs its dark value in `flow_view.CHART_DARK`, a colour of `DETAILS_CSS` its page colour in
  flow.js under `.flow-body.flow-body` (fewer classes lose against the scoped rules of the server).
- Buttons (data-flow-action) are added by flow_api, never in `flow_view`. In the whole-page view the status bar is
  covered: tell a refusal with `OS.alert`.

## Compare runs (compare_api, compare.js)
- Rules and texts are `app_state.run_compare`. A run that cannot be read is a column with its problem text, not an HTTP
  error: a new kind of read failure joins `_READ_ERRORS`.
- Read saved runs through `io.results_io.ResultsArchive`, one entry per read, never the whole archive.
- Cached 'This run' data belongs to the identity of the results objects; a busy job is a refusal, never a stale read.
- The run set is the browser's, never the model's.
- The curves reuse the Results PlotView: compare routes must answer in the payload shape of results_views.
- Class names in compare.js start with `cmp-`: app.css styles bare `.group` for the whole page.

## Performance (performance_api, performance.js)
- The page of the run history. Verdicts, noise and reasons come from `times_report.history`: never judge a run anew, only
  word it (`app_state.run_history_view`) and draw it (`run_history_charts`, SVG made on the server for the width asked).
- What cannot be compared, did not complete or is a first run stays in a section of its own and out of every sum.
- What is saved starts from `history.shared`; a drawing for a file (`themed=False`) carries no data-* attributes: model
  keys hold paths.
- The mark tells which run it is (ring first, line previous, filled current), the colour the kind of solver: a new solver
  type joins `SOLVER_KINDS`, a new colour the checks named at `COLORS`.
- `window.solveFlow` (flow.js) shows a box from another panel; `OS.openModel` opens a model file.

## Photonic circuit (circuit_*.py, circuit.js)
- A second kind of document: it touches neither `app.document`, `app.doc_lock` nor the worker.
- `circuit` is replaced, never changed in place: checks and runs take it under `document.lock` and work outside.
- `content_of` decides whether a check or a result still holds: leave out there a new entry of the file format that no
  result depends on.
- `circuit_forms._CircuitContent` stands in for the document in `forms_core.Form`: a new demand of `Form` or
  `FormContext` needs an answer there.
- A run is a thread that cannot be interrupted: never say "cancelled" before it has ended.
- Send signals thinned (`circuit_results.thin`), never `result.to_dict()`: a long pattern holds millions of samples.
- circuit.js catches keys before the page does: a new shortcut in app.js that makes sense for a circuit goes into its
  `onKey` too.

## Run status, Save run, layout dialogs (run_api, layout_api)
- Every run text is `app_state.run_status.RunStatus`: never word or format one in JavaScript.
- `log` events come from the hook thread, so a hook's line stays in order. A line sent from another thread queues behind
  the pending hooks. Lines of a dialog are the page's `logLine`, not `log` events: those go into Save run's log.
- Layout export and import run on the request thread outside doc_lock, never on the worker. 'Add' is refused when
  `document.revision` moved meanwhile, 'Replace' asks `confirmDiscard` first.
- `layout_import.check_imported` refuses an import whose layers differ from the last Read layers reply: a layer the
  dialog never showed is never imported.
- New advice in `io.fab_import` / `model.layout_import` uses their constants (`UNIT_HINT`, `CELL_HINT`, `SLICES_HINT`,
  `OFFSET_HINT`): `dialog_text` replaces them by the dialog's words.

## Front end (static/app.js, app.css, index.html)
- Use the shared pieces: `OS.menu` (never a private dropdown), `OS.modal`, `OS.fileDialog` (never `window.prompt`),
  `OS.alert`.
- Build a menu when it opens; never keep a list from the last time.
- Dialogs stack. Close your own through its handle after an await (`closeModal` closes the top one), and never open a
  covered one again: it returns by itself.
- Escape: app.js adds its keydown listener before any panel mounts and calls `preventDefault` on an Escape it uses. A
  plugin acts on Escape only when not `defaultPrevented`.
- Shortcuts: the browser keeps Ctrl+N / Ctrl+W / Ctrl+Q, so those actions use Alt. Match Alt combinations on `e.code`,
  Ctrl ones on `e.key` (other keyboard layouts).
- An EventSource connection failure is a plain `error` event: ignore events that are no MessageEvent, or every
  disconnect shows as a server error.
- Layers (z-index): full-window overlays 30, dialogs 40, menus 50, What's this 60. An overlay above 40 hides its own
  dialogs.
- The theme variables are a copy of those in `viz/field_viewer.html`: change both.
- A new node kind needs an icon in app.js `TREE_ICONS`, a panel shown only beside some nodes an entry in `PANEL_NODES`.
