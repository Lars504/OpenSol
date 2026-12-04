# Qt GUI -> HTML GUI port plan

Working plan for the sprints after sprint 1 (not a changelog: update status columns, delete rows once done; delete this
file once the Qt GUI is retired). Target layout: `web/server.py` (stdlib HTTP + SSE, one lock around every document
call) with route modules `results_api`, `forms_schema`, `scene_api`, `mesh_api`, `plot_export`, `settings_api`;
`web/static/` = `app.js` (core, `window.OS` plugin API), `plot.js`, `forms.js`, `canvas.js`, `mesh.js`, `results.js`;
`app_state/` = Qt-free state + logic shared by both GUIs. Browser = thin view: every rule, text, number format and
geometry test is computed in Python and sent as data.

Status legend: **done** (sprint 1, in tree) / **partial** / **not started**. Status checked against the tree at the
end of the planning run. Present then: `app_state/{document,signals}.py`; `web/{__main__,app,app_settings,jsonify,
model_view,server,worker_pump}.py`; `web/static/{index.html,app.css,app.js}` (app.js: toolbar, tree + stub node menu,
generic dict/list settings form, issues, messages, progress, memory, live-frame heat map, file dialog modal, theme).
Arriving while this was written (being written, not reviewed here): `mesh_api.py` (`/api/estimates`,
`/api/mesh/preview`, `/api/mesh/built_counts`, `/api/mesh/memory_override`), `results_api.py` (result views, field
arrays, View in browser page), `settings_api.py` (`/api/settings`, `/api/recent`, `/api/start_dir`, `/api/examples`).
Since then (commits bd12a7b, 2f880fa; not reviewed here): all six `server.EXTENSIONS` modules exist
(`forms_schema`, `scene_api`, `plot_export` too) and `static/{canvas,mesh,plot,results}.js`; no forms.js. Rows below
for canvas*, mesh*, results*, plot*, forms / settings forms marked "not started" are now at least partial: re-check
them at the start of sprint 2. Section 0 extraction started: `app_state/examples.py`, `app_state/defaults.py`.

## 0. Blocking constraint: `gui_on_top` contract

`import_contracts.gui_on_top`: nothing outside gui imports gui. Many gui modules hold **Qt-free logic** the web side
needs (0-5 Qt references: `canvas_field_image`, `examples`, `results_common`, `results_sweep`, `result_settings_form`,
`canvas_sweep`, `mesh_preview`, `_EvaluatedModel` / `_NativeCells` / `_display_grid` in canvas, text helpers in forms
and helpers). Rule for every sprint: **move** that logic to a Qt-free module (app_state or a new `open_sol/view/`
package; add it to import_contracts), make the Qt module import it from there, and have the web module import the
same function. Never copy it into web/ or JS (the sprint-1 copies of `gui.examples` and `model_tree._tree_nodes` in
`web/model_view.py` are folded: `app_state.examples`, `app_state.tree`).

Sprint-1 duplications to remove in sprint 2 (each a second copy of a rule that already lives in Python):
| copy | original | fix |
|---|---|---|
| ~~`web/app_settings.ExampleCatalog` / `examples_menu_tree`~~ | `gui/examples.py` | **done**: moved to `app_state/examples.py`; gui/examples and app_settings re-export it |
| ~~`web/model_view.examples` (third catalog copy)~~ | `app_state/examples.py` | **done** (bd12a7b: `/api/examples` is the one list); model_view still takes `EXAMPLES_DIR` through the app_settings re-export: import it from `app_state.examples` directly |
| `app_state.examples.markdown_plain_text` (regex) vs `gui/forms.markdown_plain_text` (Qt QTextDocument render) | - | kept apart on purpose: the gui one needs Qt; the regex one moved with the catalog (example summaries). Revisit with the server-side Markdown renderer |
| ~~`web/model_view._flat_nodes` tree order~~ | `gui/model_tree._tree_nodes` | **done**: `app_state/tree.py` (`tree_nodes`, `issues_by_node`, `tooltip_paragraphs`; mesh texts / colours -> `app_state/mesh_texts.py`, estimation label / blocker / switch -> `app_state/estimation.py`, re-exported by gui/helpers / estimation_form); model_tree and model_view draw it |
| `server.DEFAULT_TEMPLATE` | `app_state.defaults.DEFAULT_TEMPLATE` (gui/app imports it) | server imports it from app_state (server agent) |
| app.js `LIST_OF` / `ROOT_OF` (node path -> spec list), node dict resolution | app_state/document node tables | server always sends `state.node`; delete the JS fallback |
| app.js `parseValue` (number / bool / JSON guess) | `gui/forms.parse_number_or_text`, `parse_list`, `parse_table` | forms_schema: JS sends text, server parses per Param kind |
| app.js `fmtNumber`, `fmtDuration`, progress/ETA texts | `gui/forms.format_number`, `helpers.format_duration`, main_window `_eta_text` / `_stages_text` | server sends formatted text |
| ~~app.js `nodeActions` (Add… free-text prompt, Rename / Duplicate / Delete for every node)~~ | `model_tree` context menus | **done**: `app_state.tree.node_actions` / `run_node_action` (the QMenus are built from it); `GET /api/tree/actions`, `POST /api/tree/action` (model_view extension); app.js draws the menu |
| ~~`app_state.tree.DERIVED_OPERATION_LABELS` / `derived_operation_text`~~ | `gui/forms` (same names) | **done**: gui.forms re-exports them from app_state.tree (result_settings_form, results import them through it) |
| ~~`web/results_api` snapshot reads, sweep plots, derived rows / notes / evaluation, `_uniform_image`~~ | `gui/results_common`, `results_sweep`, `results`, `canvas._display_grid` | **done**: `model.session.read_snapshot_field` / `nearest_snapshot_cut`, `model/result_views.py` (curve_xy, sorted_xy, sweep_plots / sweep_xy, operation_text, derived_reference_check, curve_error_notes, evaluate_derived_values), `app_state.canvas_scene.display_grid`; gui keeps its old names as aliases |
| ~~`web/scene_api` colours, `_Cells`, layer helpers, `_face_texts`, glyph geometry, `_cell_box`, highlight request, hit tests~~ | `gui/canvas`, `gui/canvas_interaction` | **done**: moved to `app_state/canvas_scene.py`; canvas / canvas_interaction / scene_api import it (canvas re-exports the colours for preview_3d) |
| `web/scene_api._Scene` (face_segments, inside_domain, objects, contains, near_boundary, preview_mask) / `_evaluate` | `gui/canvas._EvaluatedModel` / `ModelCanvas._evaluate` (+ side views, sweep values) | move `_EvaluatedModel` + the evaluation to app_state.canvas_scene (needs the view / cut / sweep inputs as arguments) |
| `web/scene_api._absorbing_json`, domain outline, `_selection_json` entity split | `gui/canvas._draw_pml` / `_draw_outer_rings` / `_draw_domain_outline` / `_draw_entities` (Qt items mixed in) | split into data + drawing; ring text: `app_state.form_text.face_cell_counts_text` (moved) |
| ~~`web/results_api._page_target` / `web_page_directory` / `_file_stem` / `MODE_PAGE_ASK_BYTES`~~ | `gui/main_window`, `plot_view.file_stem` | **done**: `app_state/result_pages.py` (page_target, page_path, mode_shape_keys, file_stem; plot_view re-exports file_stem) |
| ~~`web/forms_schema` text / parse copies, `_Context`, `selection_choices`~~ | `gui/forms` | **done**: `app_state/form_text.py` (value / list / table texts and parsing, format_number / quantity, param_label / tooltip, readback_text, face_cell_counts_text, face_labels_3d, FormContext with problem / readback, selection_entries); gui.forms re-exports them |
| ~~`web/forms_schema._ROOT_TITLES` / `_NODE_TITLES`, tips, `_coupling_params`, `_slot_display`, feature rewrite~~ | `gui/settings_panel` | **done**: `app_state/node_forms.py` (+ `axis_params`, `shown_physics_settings`); settings_panel aliases the old names |
| ~~(missing in web: Geometry root falls back)~~ | `gui/settings_panel._DOMAIN_PARAMS` | **done**: `node_forms.DOMAIN_PARAMS` / `domain_edit`; forms_schema describes the domain form |
| ~~(missing in web: mesh mode read-only)~~ | `gui/mesh_form._set_mesh_mode` | **done**: `node_forms.set_mesh_mode(document, mesh, mode)` (one edit, returns a note); both forms call it |

## 1. Module inventory (open_sol/gui, 19 789 lines)

| module | lines | what it does | Qt-only parts | Qt-free logic to extract first | takes it over | status | hard parts |
|---|---|---|---|---|---|---|---|
| `__init__` | 3 | PySide6-before-pyqtgraph import order | all | - | `web/__init__` (nothing) | n/a | - |
| `__main__` | 7 | `python -m open_sol.gui [model]` | - | - | `web/__main__` -> `server.main` | **done** (`web/__main__`, `web/app.py`) | opening the browser, port choice |
| `app` | 165 | QApplication, excepthook -> Messages, QSettings names, doc/bridge/window wiring, open argv model | QApplication, QSettings, QMessageBox | excepthook text | `server.py` (sys.excepthook -> SSE `message`; app_state handlers raise into it) | partial (`DEFAULT_TEMPLATE` -> `app_state/defaults.py`; `web/app.py` CLI + browser open; excepthook -> `server.report_error` / `error` SSE) | uncaught errors in request threads and pump must reach the page |
| `document` | 8 | re-export of app_state.document | - | - | `app_state/document.py` | **done** (moved) | - |
| `canvas_common` | 18 | `_POSITION_PARAMS`, side-view hint, pixel limit, `_PassiveScatter` | `_PassiveScatter` | `_POSITION_PARAMS`, hint, `_DISPLAY_PIXELS_MAX` | `scene_api` | not started | - |
| `results_common` | 63 | worker snapshot reads, key/time/error texts, reference pen | reference pen | texts (`_time_text`, `_key_text`) | `results_api` | partial (snapshot reads -> model.session, `_sorted_xy` -> model.result_views) | snapshot reads must stay worker-side (`pump.call`) |
| `settings_widgets` | 80 | slots, button rows, group boxes, issue colours | all | issue level colours -> CSS | `forms.js`, `app.css` | partial (app.css) | - |
| `canvas_field_image` | 124 | display image, colour levels, zoomed detail resample | none (numpy) | whole module | `scene_api` (image + levels as `$array` uint8/float32) + `canvas.js` (LUT, ImageData) | not started | detail resample on every zoom/pan = request per view change (debounce) |
| `estimation_results` | 186 | Estimation tab: fitted values, errors, measured vs model, plots, Use fitted values | widgets | table rows from `analytic.estimation_report` | `results_api` + `results.js` + `plot.js` | not started | - |
| `canvas_sweep` | 191 | sweep sliders, shown sweep value, `at_sweep_values` estimates, status, Build mesh at value | sliders | `_sweep_axes`, `_nearest_index`, status text | `scene_api` + `canvas.js` | not started | estimates per slider move (CPU) -> debounce |
| `results_sweep` | 203 | Sweep tab plots + overlays | ResultPlotView | overlays (references, analytic curves per value) | `results_api` + `results.js` | partial (plots + labels: `model.result_views.sweep_plots` / `sweep_xy`, shared; overlays Qt only) | - |
| `examples` | 217 -> 7 | Examples catalog (raw JSON scan) | none | **moved**: `app_state/examples.py` (+ `examples_menu_tree`, thread lock); gui/examples re-exports | `settings_api` `/api/examples` | **done** (no web copy left) | - |
| `results_convergence` | 230 | Convergence tab, adapted meshes on canvas, Keep adapted mesh | widgets | table rows, Richardson text | `results_api` + `results.js` | not started | adapted meshes -> `mesh_api` |
| `preview_3d` | 235 | mplot3d picture, drag to turn, stretch z, field cut planes, Reset, Export image | FigureCanvasQTAgg, mouse drag | redraw from `viz.scene_figure` | `scene_api` `/preview3d.png?azim&elev&stretch&planes` (Agg) + `canvas.js` drag -> throttled re-render | not started | matplotlib render cost per drag step: render small while dragging, full on release |
| `mesh_preview` | 291 | `ElementMeshStore`: built + preview element meshes, keys, auto previews | QObject signals, QTimer | key/outdated/pending logic, `_built_mesh_drawings` | `mesh_api` + `mesh.js` | not started | tetra meshes: send edges as `$array` float32, cut planes server-side |
| `results_profile` | 318 | Line profile tab: analytic line or drawn line, session/snapshot read, export | widgets | profile fetch (worker) | `results_api` + `results.js`; profile ROI in `canvas.js` | not started | - |
| `worker_bridge` | 330 | BackendWorker Qt adapter, 30 ms poll, job tracking, generations | QTimer, signals | job rules | `web/worker_pump.py` | **done** | keep the two in step until Qt is deleted |
| `helpers` | 353 | user-error handling, file dialogs, last dir, Save-run folder dialog, mesh colours/texts, durations | QFileDialog, QIcon, dialogs | `memory_estimate_text`, `format_duration`, `study_summary_text`, `next_free_name`, `_folder_name_problem`, every `mesh_*` text/colour, `physics_mesh_name`, `coupling_mesh_text`, `evaluation_mesh`, `run_user_operation` | shared module; dialogs -> `settings_api` file browser + `app.js` modal | partial (`/api/files` + app.js file modal; `app_settings` directories / recent files; mesh colours / texts, `physics_mesh_name`, `coupling_mesh_text` -> `app_state.mesh_texts`) | file dialogs (see risks) |
| `results_spectra` | 500 | Probes, Spectra, Far field (polar), DFT maps | widgets, pg polar | curve dicts already in `analytic.result_curves` | `results_api` + `results.js` + `plot.js` (polar mode, heat map) | not started | far-field polar plot in plot.js; DFT float64 maps (1e-35 underflow in float32) |
| `canvas_interaction` | 576 | ROI of current object, clicks/hit tests, rubber band, polygon, profile ROI | pg.ROI, mouse events, QShortcut | `_polyline_distance`, `_uses_expressions`, `_snap_segment`, `_ellipse_polyline`, `_roi_params` (half-pixel keep), `_to_si`, `_on_cell_centre`, `_select_at`, `_hit_entity`, `_hit_object`, `_drawn_shape` | `scene_api` (`/hit`, `/roi_commit`, `/draw`) + `canvas.js` (handles, rubber band, polygon preview) | not started | ROI drag feels laggy if every move round-trips: JS moves handles locally, commits once on release |
| `material_form` | 576 | material form, dispersion poles, crystal data | editors | texts | `forms_schema` + `forms.js` (table editor) | not started | - |
| `plot_view` | 589 | ResultPlotView toolbar, Export curve data, Compare data, note/error lines | widgets, file dialog, QInputDialog | curve conversion already in model.analytic | `plot.js` + `results_api` (`/compare` upload) + `plot_export` | not started | Compare data needs a file upload or server path |
| `estimation_form` | 614 | estimation group/node form, Load measured data | widgets, file dialog | `estimation_blocker` | `forms_schema` + `forms.js` | partial (blocker, on / off switch, tree label, overview, `new_estimation` -> `app_state.estimation`; form not started) | blocker must stay one function (validate rules) |
| `result_settings_form` | 654 | derived values, analytic/derived curves, derived plots, Results node | few | almost all | `forms_schema` | not started | - |
| `results_field` | 712 | Field tab: field/plane choice, live follow, symmetric, unfold, show mesh, snapshots, kept sweep values, replay (play/loop/fixed limits), export data/volume, View in browser | widgets, QTimer replay | snapshot index rules, export writers | `results_api` + `results.js` + `canvas.js` | not started | replay frame rate vs array transfer; native re-fetch for export |
| `model_tree` | 897 | tree, issue icons, context menus, in-place rename, Add physics/coupling/solver menus | QTreeWidget, QMenu | `_tree_nodes`, menu contents and enabled/tooltip rules (`physics_type_misfit`, `solver_fits`, coupling fits) | `app_state.tree` (nodes, tooltips, `node_actions`) -> `model_view.tree` + `/api/tree/actions` + `app.js` | partial (tree nodes, tooltips, mesh swatches, menus with every Qt rule; open: geometry group selection in the tree (Ctrl / Shift click), in-place rename (a prompt), hover highlight) | JS only renders the list |
| `mesh_form` | 1000 | Meshes overview, mesh form, sizes, refinements, axis options, bands/segments, memory override, Build mesh | widgets | texts, `_tensor_graded`, `_form_mesh` | `forms_schema` + `forms.js` | partial (mode switch: `app_state.node_forms.set_mesh_mode`; web mesh form: MESH_PARAMS fields only) | structure-changing edits rebuild (kind, mesher, sweep_axis, mode) |
| `solve_flow_view` | 1089 | Solve flow window: boxes + arrows, details, totals, Fit/100 %/Save picture | QGraphicsScene, QPainter | `_box_lines`, `_share`, `_story_html`, `_overview_html`, `_totals_table`, layout (`_box_rect`, `_draw_flow` geometry) | new `web/flow_api.py` (server returns SVG + details HTML) + `flow.js` or a `results.js` panel | not started | eliding to box width needs font metrics: elide server-side by char count, full text in `<title>` |
| `results` | 1246 | ResultsPanel: tabs/visibility, out-of-date banner, sweep/level labels, Curves & tables, Derived values (Evaluate, Export table), Derived curves, Parity sectors, raw result export | widgets | tab visibility, `_curve_parameters`, stale rule (`results_current`), xy-table rows | `results_api` + `results.js` | partial (derived-value texts / checks / evaluation and curve notes: `model.result_views`) | derived values evaluated on worker; generation drop on `replaced` |
| `forms` | 1444 | editors (Expression, list, table, bool, combo, CheckList, SelectionPicker, Markdown), ParamForm, all text formatters | every editor class, QTextBrowser markdown | `format_number`, `display_label`, `format_quantity`, `value_text`, `parse_*`, `list_text`, `table_text`, `param_label`, `param_tooltip`, `markdown_plain_text`, `selection_entries`, `FormContext` | shared module + `forms_schema` (Param -> JSON field) + `forms.js` | partial (text / parse rules, FormContext, selection_entries -> `app_state.form_text`; display_label, markdown_plain_text, table_number stay; DERIVED_OPERATION_LABELS -> `app_state.tree`) | Markdown: no CDN -> render server-side (Python, single '~' not struck); expression validation server-side per keystroke-debounce |
| `main_window` | 1489 | docks, menus, toolbar, progress/ETA, Messages/Validation/Progress, open/save/recent, windows, Save run, View in browser, examples/templates menus, About | QMainWindow, QAction, QSettings geometry | ETA/stages texts, `window_copy_directory` (View in browser rules: `app_state.result_pages`, done) | `server.py` + `app.js` + `settings_api` | partial (server ops new / open / open_example / save / build / compute / pause / resume / stop / undo / redo / set_live_field; `/api/files`; toolbar, bottom tabs, status bar; no menus, windows, Save run, View in browser) | see feature checklist |
| `plot_controls` | 1495 | PlotPanel: Axes/Curves/Labels/Exports tabs, shared PlotStyle per key, WYSIWYG export | pg PlotWidget, `_ArticleAxis` ticks | PlotStyle (viz.curve_figure), `_scene_layers` mapping | `plot.js` (axes, ticks, legend, per-curve settings) + `plot_export` (`save_curve_figure` from what plot.js drew) + `settings_api` (PlotStyle store) | not started (`app_settings` already stores style entries) | WYSIWYG: plot.js must send its ticks, ranges and visible items; tick formatter in Python |
| `settings_panel` | 1662 | form of current node: `_build_node` dispatch, model/parameter/geometry/selection/physics/coupling/solver/study forms, refreshers, issues | widgets | `_adaptation_blocker`, sweep / adaptation / solver-defaults Params, `_selection_hint`, form structure | `forms_schema` (`/form?path` -> JSON) + `forms.js` | partial (titles, tips, domain / coupling / feature / axis Params -> `app_state.node_forms`; forms_schema describes model, parameters, domain, geometry, selection, material, physics, feature, coupling, solver, study, mesh) | rebuild-vs-refresh rule moves to server: form JSON carries a structure hash, JS rebuilds only when it changes |
| `canvas` | 2224 | ModelCanvas: geometry/mesh/field views, 3D layers/cuts/side views, outlines, PML, glyphs, face labels, highlight/hover, legend/banner/mesh badge, scale bar, colour bar, readouts, scene export | pyqtgraph scene, items, layout | `_EvaluatedModel` (`NativeCells`, `display_grid`, `CellFrame`: done, app_state.canvas_scene) (plane extent, faces, inside, contains, near_boundary, preview masks, layers, scene axes), readout texts, legend/badge/banner texts | `scene_api` (`/scene?view&layer&cut&sweep` -> polylines, fills, glyphs, labels, texts as data) + `canvas.js` (pan/zoom, draw, scale/colour bar) | not started (sprint-1 `#heat` live frame only) | biggest module; keep every geometry rule in Python |

## 2. Feature parity checklist

Target column: P = Python route module, J = JS file. Tick when reachable in the browser and checked by the user.

### Menus and toolbar (main_window)
| feature | target | done |
|---|---|---|
| File > New (Ctrl+N), New from template submenu | `server` `/new`, `model_view.templates`; J app.js modal | [ ] |
| File > Open… (Ctrl+O), Open recent (+ Clear list) | `/api/files` + app.js modal (done); recent list in `app_settings` | partial |
| File > New window (Ctrl+Shift+N), Open in new window, Duplicate window (`window_copy_directory`) | `server` spawns a new server process on a free port, opens tab | [ ] |
| File > Save (Ctrl+S), Save As…, dirty mark, discard prompt on new/open/close | `server`; `beforeunload` + modal | [ ] |
| File > Save run… (`ask_run_directory`: never enters an existing folder) | `settings_api` folder picker + `next_free_name`; `keep_if_replaced` | [ ] |
| File > Quit | `/shutdown` (stop worker, then exit) | [ ] |
| Edit > Undo / Redo (Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z), enabled state | `/undo` `/redo`; SSE `undo_state_changed` | [ ] |
| Edit > Delete node (Del, tree + canvas focus only) | `/delete`; app.js keymap scoped to tree / canvas | [ ] |
| Geometry > Select / Draw rectangle / circle / ellipse / polygon / Add point / Draw line; toolbar subset | canvas.js tools + `scene_api` | [ ] |
| Geometry > Add object submenu (`_populate_add_object_menu`) | `model_view` / `scene_api` list of GEOMETRY_KINDS | [ ] |
| Study > Build (F7), Compute (F8, `with_gui_run_features`), Pause/Resume, Stop | `server` + `worker_pump` | partial (buttons) |
| Study > Show geometry / mesh / results | canvas.js mode | [ ] |
| Study > Line profile tool | canvas.js + results.js | [ ] |
| View > dock toggles, 3D preview, toolbar toggle | app.js pane toggles | [ ] |
| Examples menu (folders, spaces, groups; rebuilt on open; README "Naming") | `settings_api` `/api/examples` (`app_state.examples`) | partial (server side done; menu UI in app.js) |
| Help > What's this (tooltips), About | app.js | [ ] |
| Toolbar progress bar + ETA + stages, Progress tab fields (`_PROGRESS_FIELDS`) | SSE `progress`; texts from Python | partial |
| Status bar: memory (device info, GPU budget tooltip), run state, file path | SSE `memory`, `device` | partial |
| Messages tab (levels, timestamps, Clear messages context menu), uncaught exceptions | SSE `message` | partial |
| Validation tab (issues, double-click selects node via `issue_node_path`) | `model_view.issues_json` | partial |
| Document notices (`notice` signal) and refused edits (`_report_refused_edit`) | SSE `notice` / `message` | [ ] |
| Commit pending edit before Build / Compute / save / discard | forms.js flushes on blur; app.js awaits the commit before the command | [ ] |
| Window geometry / dock state persistence | `app_settings` layout key (shared by processes, inter-process lock) | partial |
| View in browser (canvas button + Field tab button, mode-page group dialog `_MODE_PAGE_ASK_BYTES`) | `server` writes `web_page_directory` page, opens it in a new tab | [ ] |

### Model tree context menus (model_tree)
| feature | target | done |
|---|---|---|
| Tree with issue icons, selection, multi-object group mark (`geometry_group`) | `model_view.tree` (`app_state.tree`) | partial (no group mark / Ctrl-Shift selection in the tree) |
| In-place Rename; Rename plot (derived_plot) | `/api/tree/action` rename_node (a prompt) | partial |
| Delete / Delete N objects; Duplicate; Move up / down; Enabled toggle | `/api/tree/action` | [ ] |
| Add parameter / geometry / selection / material (Blank, From library) / mesh / New mesh for this physics | `app_state.tree.node_actions` (`/api/tree/actions`) | [ ] |
| Add physics (per `PHYSICS_GROUPS`, disabled 'Not available in this model' with reason) | `node_actions` | [ ] |
| Add feature, Add coupling (source -> target, fits), Add solver (`solver_fits`) | same | [ ] |
| Union / Intersection / Difference of grouped objects | same | [ ] |
| Add / Remove parameter estimation (blocker tooltip) | same, `estimation_blocker` | [ ] |
| Add derived value / analytic curve / derived curve (to this plot) | same | [ ] |

### Settings forms (settings_panel + mixins)
| feature | target | done |
|---|---|---|
| Every Param editor (expression, number, list, table, bool, choice, ref combo, int spin, CheckList, stored cuts) with red marks and tooltips | `forms_schema` + forms.js | [ ] |
| SelectionPicker (domain/boundary/point/line/interface; Add selection buttons) | `forms_schema.selection_entries` | [ ] |
| Markdown description view/editor | server-side Markdown render | [ ] |
| Parameters table (Add / Remove selected), sweep (keep fields, reuse build), adaptation (delta_s), estimation group, Load measured data | forms_schema | [ ] |
| Solver node 'Used by', Show solve flow…, greyed unavailable choices, Automatic label | forms_schema | [ ] |
| Mesh forms (Add mesh, sizes, Edit these sizes, refinements, axis options, bands, segments, Reset to automatic, memory override, Build mesh, estimate texts) | forms_schema + mesh_api | [ ] |
| Material form (poles, crystal data) | forms_schema | [ ] |
| Result settings forms (derived values, curves, plots, Results node) | forms_schema | [ ] |
| Issues list under each form | forms_schema | [ ] |

### Canvas (canvas + mixins)
| feature | target | done |
|---|---|---|
| Geometry view: materials, outlines, PML, outer rings, domain outline, face labels, feature glyphs, highlight / hover from panels | `scene_api` + canvas.js | [ ] |
| Mesh view: tensor cells, triangle / tetra edges, mesh badge, multi-mesh colours | `scene_api` + `mesh_api` + mesh.js | [ ] |
| Field view: display grid, colour map, colour bar, symmetric, detail image on zoom, hover readout (field / mesh / material) | `scene_api` + canvas.js | [ ] |
| 3D: View combo (Top/Front/Side), layer combo, cut spin + cut line drag, Stretch z, field plane follows `field_cut_requested` | `scene_api` | [ ] |
| Polar / spherical domains via `domain_map` | `scene_api` only | [ ] |
| ROI of current object (move/resize, expression lock, half-pixel keep, `_to_si`, snap to cell centre) | `scene_api` `/roi_commit` + canvas.js handles | [ ] |
| Click select, Ctrl/Shift group select, hit tolerance in pixels | `scene_api` `/hit` (JS sends px tolerance in model units) | [ ] |
| Draw tools: rectangle, circle, ellipse, polygon (double click / Esc), point, line (snap) | canvas.js + `scene_api` `/draw` | [ ] |
| Line profile ROI | canvas.js + results_api | [ ] |
| Sweep sliders, Model values, Build mesh at value, status line | `scene_api` + canvas.js | [ ] |
| Legend / banner / mesh badge in the scroll box under the plot (plot never resizes) | texts from `scene_api` | [ ] |
| Scale bar (default on), axes hidden with it | canvas.js | [ ] |
| Canvas Export plot (WYSIWYG, `scene_export`) | `plot_export` | [ ] |
| View in browser button | `server` | [ ] |

### Results tabs (results + mixins)
| tab / feature | target | done |
|---|---|---|
| Out-of-date banner, sweep label, refinement level label, tab hiding without content | `results_api` | [ ] |
| Field: field/plane combo, Follow live updates, Show, Symmetric limits, Unfold mirror planes, Show mesh | results_api + results.js | partial (live frame only) |
| Field: snapshots, kept sweep values, replay (Play/Pause, Loop, Fixed colour limits) | results_api + results.js | [ ] |
| Field: Export data… (native refetch), Export volume… (3D), Export figure, View in browser | results_api + plot_export | [ ] |
| Probes | results_api + plot.js | [ ] |
| Spectra (overlays, references) | same | [ ] |
| Far field (polar plot) | same, plot.js polar | [ ] |
| DFT (maps through worker call) | same, canvas.js heat map | [ ] |
| Curves & tables (combo, raw result export) | same | [ ] |
| Derived values (Evaluate, Export table…) | same | [ ] |
| Derived curves | same | [ ] |
| Sweep | same | [ ] |
| Parity sectors | same | [ ] |
| Convergence (table, plots, adapted meshes on canvas, Keep adapted mesh) | same + mesh_api | [ ] |
| Estimation (fitted values, plots, Use fitted values) | same | [ ] |
| Line profile (analytic line / drawn line, Raw profile export) | same | [ ] |

### Plot box (plot_view + plot_controls)
| feature | target | done |
|---|---|---|
| Plot / unit / series combos, note and error lines | plot.js | [ ] |
| Axes tab (log x/y, log colour, limits, Auto, tick steps, widths, grid) | plot.js | [ ] |
| Curves tab (show, legend text, colour, line, width, marker, size, reset) | plot.js | [ ] |
| Labels tab, shared PlotStyle per settings key (+ Defaults) | plot.js + settings_api (store: `app_settings` style entries) | [ ] |
| Exports tab: Export plot… (WYSIWYG via `save_curve_figure`), Choose… | plot_export | [ ] |
| Export curve data, Compare data (file + column choice) | results_api | [ ] |
| Mouse zoom kept across redraws; wheel over an axis zooms that axis | plot.js | [ ] |

### Other windows
| feature | target | done |
|---|---|---|
| 3D preview (drag, Reset view, Stretch z, Field cut planes, Export image) | scene_api PNG | [ ] |
| Solve flow window (boxes, click details, Totals, Fit, 100 %, Save picture, measured values only while results current) | flow_api SVG | [ ] |
| Mesh preview store (auto previews, built meshes after Build/Study, failures) | mesh_api | [ ] |

## 3. Risks

| risk | why | mitigation |
|---|---|---|
| Large array transfer | fields up to 4 M display px, tetra meshes, replay frames, DFT float64 | already: `$array` binary GET, LRU 512 MB. Add: server-side display grid (`_display_grid`, `_DISPLAY_PIXELS_MAX`), uint8 colour-indexed images for the canvas (float only for hover/readout on demand), detail resample on view change (debounced), `max_pixels` on live frames, replay prefetch window of N frames; never JSON lists |
| Threading / doc lock | app_state is one-threaded, no lock; handlers run under the emitting call; not re-entrant | one server lock around every document call and pump poll (worker_pump already); handlers only queue SSE events; an edit triggered by a handler goes into a post-call queue run after the lock section; SSE writers never hold the lock while writing to a socket |
| File dialogs | browser cannot pick server paths | `settings_api` file browser (list dir, last dir = `start_directory`, recent files), server-side `ask_run_directory` rules (`next_free_name`, `_folder_name_problem`); measured-data / compare-data: same browser (files are on the server machine); never `<input type=file>` uploads as the primary path |
| Multi-window / process GPU budget | one window = one process = one worker; budget and caches per process | New window / Duplicate start a new server process on a free port (`launch_window` equivalent); a registry file (port, pid) so windows can be listed; note in the UI that two computing windows can run out of memory, as Qt does |
| Browser tab closed while running | no window to close the worker | heartbeat on SSE; on last client gone for N s: keep running (results are kept), shutdown only via Quit; reconnect re-sends full state |
| Stale state on reconnect / late array GET | LRU drop -> 404 | client re-reads `/state` on 404 (already designed in jsonify) |
| Plot export WYSIWYG | export must match what plot.js drew | plot.js sends drawn ranges, visible items, tick positions + texts; tick text formatter is Python (send ticks computed by server) |
| Markdown without CDN | descriptions are Markdown | Python renderer, escape HTML, single '~' kept literal |
| Font metrics in solve flow | Qt elides by font width | server elides by char estimate, tooltip has full text |
| Shortcuts | browser owns Ctrl+N/W/T | use Ctrl+N only if not reserved; document alternatives (Alt+N); Del scoped to tree / canvas |

### Geometry and view rules that must NOT be duplicated in JS (keep server-side)
| rule | where today | proposal |
|---|---|---|
| Containing cell (edge reads the upper cell), `edges_from_centers` on graded cells | `_NativeCells.cell_indices`, viz.common | server resamples images; hover readout = `/readout?x&y` (or JS gets the edge arrays and calls one binary search mirrored by a test) - prefer server |
| Display grid / decimation / float64 kept for DFT | `_display_grid`, `_decimate_uniform` | server |
| Plane extent, faces, angle_wrap rays, inside test, polar mapping | `_EvaluatedModel` + `geometry.DomainMap` | server sends polylines in scene units |
| Layers, `_absent_from_layer`, sheets as outlines, side-view cut segments, scene axes (u,v) | canvas | server |
| Hit tests (`_nearest_outline`, `_hit_entity`, `_hit_object`, pixel tolerance) | canvas_interaction | server (`/hit`, JS sends tolerance in metres from its current scale) |
| ROI commit: half-pixel keep, `_to_si` rounding, snap to cell centre, expression lock | canvas_interaction, canvas_common | server `/roi_commit` (JS sends handle positions + pixel size per axis) |
| Drawn shape -> params (`_drawn_shape`, `_snap_segment`, ellipse polyline) | canvas_interaction | server `/draw` |
| Material preview masks, PML ring, outer rings, highlight masks, interface highlight | canvas | server (masks as uint8 `$array`) |
| Mesh colours by index, mesh names / badges | helpers | server texts and colours |
| Sweep slider nearest value, `at_sweep_values` | canvas_sweep, document | server |
| Tetra cut planes, triangle edges | mesh_preview / viz.common | server |
| Blockers (estimation, adaptation), physics / solver / coupling fits, unavailable choices | estimation_form, settings_panel, schema | server (form JSON carries enabled + reason) |
| Number formats, `display_label` (λ), `format_quantity`, durations | forms, helpers | server sends formatted text next to raw values |
| JS may keep only: pan/zoom math, screen<->scene transform, drawing primitives, colour LUT application, tool state machine | - | - |

## 4. Proposed sprints

| sprint | goal | contents (in order) |
|---|---|---|
| 2 | Shared logic + model editing parity | (a) extract Qt-free logic to a shared module (texts/formatters of forms + helpers, examples catalog, `_EvaluatedModel` / `_NativeCells` / `_display_grid` / `_CellFrame`, canvas_field_image, ROI/draw/hit math, blockers, snapshot reads), Qt imports it, add import contract; fold `model_view` duplicates into it. (b) `forms_schema` + forms.js for every node form (settings_panel, mesh, material, result settings, estimation) with refresh-vs-rebuild hash. (c) tree context menus (`app_state.tree.node_actions`: done), rename / delete / duplicate / move / enable. (d) File menu: file browser, recent, save/save as/discard prompt, templates, examples. (e) Validation / notices / refused edits / Messages complete |
| 3 | Canvas + results | (a) `scene_api` geometry/mesh/field views (2D, then 3D layers/side views, polar), canvas.js pan/zoom/scale bar/colour bar/readouts. (b) ROI, select, draw tools, profile ROI. (c) sweep sliders. (d) `mesh_api` + mesh.js previews and built meshes. (e) `results_api` + results.js: Field tab (live, snapshots, kept values, replay, exports), then Probes/Spectra/Far field/DFT/Curves & tables/Derived/Sweep/Line profile. (f) plot.js core (axes, curves, zoom) |
| 4 | Remaining windows, export, multi-window, polish | plot_controls tabs + shared PlotStyle (`settings_api`), `plot_export` WYSIWYG (curves + canvas scene), Convergence, Estimation, Parity sectors, 3D preview PNG, solve flow (`flow_api`), Save run, View in browser, New / Open in / Duplicate window (processes), shortcuts, persistence; then the retirement checklist below |

## 5. Before deleting open_sol/gui

- Every box of section 2 ticked by the user on real models: 2D, 3D (layers, side views, cuts), polar / spherical, tensor
  + triangle + tetra meshes, multi-mesh, sweep (keep_fields, reuse_build, failed last value), mesh refinement, parameter
  estimation, mode animation View in browser, a long FDTD run with pause/stop/live field.
- Nothing outside gui imports gui (`gui_on_top` already) and nothing in app_state / shared modules still mentions a Qt
  helper; move every Qt-free helper still in gui first (grep each name in section 1 "extract" column).
- Delete: `open_sol/gui/`, `gui/sub_structure_conventions.md` (move rules still true for the web GUI into
  `web/sub_structure_conventions.md` / app_state sub file first: thread rule, bridge state, post-processing,
  snapshots, meshes, examples naming, solve flow), `worker_bridge` (keep worker_pump), `app_state/document`'s
  gui re-export note, `gui/document.py`.
- Update import_contracts (`qt_only_in_gui`, `gui_on_top`, `PHYSICS_RUNTIME_LAYERS` 'gui.*'), `structure_index.md`
  (regenerate), root `structure_conventions.md` (folder tree, "gui by nothing", PySide6 rule), README / INSTALL
  (PySide6 / pyqtgraph no longer required; `python -m open_sol.web`), pyproject dependencies / entry points,
  examples/README.md ("Examples menu"), CLI help, any docstrings saying "the GUI" meaning Qt.
- `viz` and `api.pages` stay (View in browser pages, exported figures); check none imports gui-only names.
- QSettings data (recent files, last directory, plot styles, window state): migrate into `app_settings` JSON or accept loss; its file
  location documented.
- Run selftests `import_contracts`, `examples_validate`, ruff F clean after deletion (user runs them).
