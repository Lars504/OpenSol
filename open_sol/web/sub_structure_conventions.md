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
- `WorkerPump` is a port of `gui.worker_bridge.WorkerBridge` (job tracking, generation, latest-value order): a change of
  one is a change of the other. Differences: `on_error` gets the TaskFailed event, events carry `current` instead of an
  `event_is_current` query.
- Payloads go through `jsonify.to_jsonable`: ndarrays become `{'$array': id, shape, dtype}` references into the LRU
  `ArrayStore` (bytes at `/array/<id>`, little-endian); never send arrays as JSON lists. An unknown type raises
  TypeError (an `error` event): extend `to_jsonable`, do not stringify. Non-finite floats become null.
- Errors: `server.USER_ERRORS` -> `{ok: false, error}`; anything else -> HTTP 500 + an `error` SSE event + stderr.
- Loopback hosts only by default; the Host / Origin / JSON content-type checks (`_Handler._origin_allowed`) guard against
  other web pages driving the server (it can open, save and run files). Remote use: SSH tunnel.
- Model tree: `model_view.tree` is `app_state.tree.tree_nodes` as JSON (the Qt tree's nodes, labels and tooltips) and
  its context menus are `app_state.tree.node_actions` (`GET /api/tree/actions`, run by `POST /api/tree/action`;
  model_view is an extension for these routes): a node or menu rule changes there, never in app.js, which only draws
  the entries (separators collapsed as QMenu does; `rename_node` asks for `new_name` first).
- Settings (`app_settings.AppSettings`, one per process: `app.app_settings`, made before the extensions register and
  reused by `settings_api`): one JSON file shared by every server process; each write is read-modify-write of its own
  key under an inter-process file lock (atomic replace), so never cache and write back the whole object. Open / Save
  record the recent file and the model folder outside doc_lock; Open example does not (as the Qt GUI: a recent entry
  would open the example titled, and Save would overwrite it). `start_directory` falls back to the home folder.
- Plot styles: ONE PlotStyle per key (`PLOT_STYLE_KEYS`), shared by every plot of that kind (as the Qt GUI's
  `_SharedPlotStyle`), not one per plot.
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
- Field images reach the browser on uniform cells through the Qt canvas' rule (`app_state.canvas_scene.display_grid`):
  native non-uniform cells (graded snapshots) are resampled server-side to the containing cell, uniform centres keep
  their cells (extent = centres +- half a spacing, so use the reply's `extent`), float64 maps stay float64 (`dtype`);
  `resampled` says whether it resampled.
- `/page/<id>` serves only pages this process wrote (id -> path map of export_html), never a path from the request.
- No local mirror of Qt-module code: snapshot reads (`model.session.read_snapshot_field`), sweep plots and derived
  texts / checks (`model.result_views`) and View in browser rules (`app_state.result_pages`) are the Qt GUI's own.

## Model canvas (`scene_api`, `static/canvas.js`)

- Every geometry rule is Python: colours, cell frame, layers, face texts, glyph geometry, highlight request and hit
  tests from `app_state.canvas_scene` (the Qt canvas imports the same); canvas.js only draws and pans / zooms.
  Still mirrored from gui.canvas (change both): `_Scene` methods vs `_EvaluatedModel`, `_evaluate` (top view only),
  the absorbing ring, domain outline and the `_draw_entities` highlight split.
- Edits mutate `document.spec` in place: read under doc_lock into `spec.copy()`, evaluate outside it; scenes cache
  per (document, revision, active mesh, z).
- Arrays are stored again per response (ArrayStore keeps views): never cache JSON holding array ids.
- Geometry in metres; all polylines of a response are one `lines` table (points + starts), items refer to runs
  `[first, count]`, a one-vertex run is a marker.
- Hit tests take the client's metres per pixel (`px`); the server never guesses the zoom.
- Material colour = position in `material_preview`'s names, not spec order. The highlight fill is a mask on the
  preview grid (composites have no outline).
- Entity toggles of a selecting node go through `POST /api/scene/toggle` (no `/api/command` op).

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

## Mesh & estimates (`mesh_api`, `static/mesh.js`)

- Element counts reach the estimates only through `document.set_element_counts` with the `element_mesh_key` taken
  under doc_lock before meshing (copy spec + parameters, release, `worker_call(needs_session=False)`, lock again);
  skip when `app.document` was replaced. Counts of an older key are kept but apply only while it is current.
- Built / failed-build / study-end counts are server-side (`app.on_event` hook on built, build_failed,
  study_finished, study_failed; `current` False skipped), never a browser call: no tab or several tabs must not
  change them. Hooks share one daemon thread and a `worker_call` there waits while the worker runs a study, so a hook
  never worker_calls on a run job's `built` (job 'run': skip; its study_finished / study_failed applies the counts).
- Mesh kinds reach JS as `element` (bool), never a kind string. Preview arrays are float32 `(2k, 2)` segment end
  points (element meshes; tetrahedra as a plane cut) or grid-line coordinates (tensor); triangles above
  `MESH_LINES_MAX_EDGES` arrive thinned.
- The canvas draws one Path2D per data set in normalised coordinates (canvas transforms are float32 in some browsers:
  metre coordinates x a large scale lose precision); line width `1 / scale` keeps one CSS pixel.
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
  one, else it answers `{fallback: true}` (forms.js then draws `OS.genericForm`). forms.js decides nothing about kinds.
- A setter that waits for the worker (Build mesh) is registered `unlocked=True`: `apply(app, value)` runs after the
  document lock is released (`worker_call` refuses under it). Build mesh calls mesh_api's route through
  `app.find_route` (no copy of its rules) and keeps its status in `app.forms_state['mesh_builds']` per mesh name
  (stale on another `document_generation` or element mesh key). The Mesh panel does not redraw from a form build.
- forms.js refetches on a `state.version` change and touches the DOM only when the description changed (same keys /
  kinds / choices / sections / buttons: patched in place, notes and read-only texts included); a focused or
  uncommitted input keeps its text and focus. Markdown arrives as server HTML (`app_state.markdown_html`, escaped
  first; a lone '~' is never struck through): never render model text as HTML in JS.
- `OS.flushEdits()` (forms.js) blurs the focused editor and waits for every commit in flight: anything that reads or
  replaces the model from outside the form (toolbar, menus) awaits it first, else the edit races the operation.
- Texts, parse rules, titles, tips, Param rewrites and multi-step edits come from `app_state.form_text` /
  `node_forms` (the Qt forms import the same; app_state sub file "Settings forms"): never a local copy. A setter
  may return `(changed, note)`; the note reaches the page as `OS.notice` (the Qt status-bar report). Web-only
  differences: the coupling 'Transfer every' and other spin boxes are plain numbers (`forms_core.plain_number`); the
  Materials root adds a library material by choosing it in a drop-down; Show solve flow… is disabled until flow_api
  exists; a Load… button opens the server file dialog (`action: 'file'`).

## Front end (`static/`)

- Every asset path is absolute (`/static/...`).
- Plugins use only `window.OS`; a plugin's `mount` runs once, its `update` after every state refetch.
- `OS.command` rejects after it has already shown the refusal: callers must `.catch` (and not show it again).
- `set` keys are dotted paths (`domain.size_x`, `settings.wavelength`); names change only through `rename`.
- Events with `current: false` (a job of a replaced document) never reach `OS.on` handlers.
- Every POST is JSON (the server's origin guard refuses anything else).
- A custom `formRenderer` keeps the focused input itself (a refetch must not steal focus or the typed text).
- The theme variables are copied from `viz/field_viewer.html`: change both together.
