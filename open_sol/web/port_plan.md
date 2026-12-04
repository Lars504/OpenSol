# Qt GUI -> HTML GUI port plan

Working plan for finishing the port (not a changelog: update the status columns, delete rows once done; delete this file
once the Qt GUI is retired). Layout: `web/server.py` (stdlib HTTP + SSE, one lock around every document call) with
the route modules in `server.EXTENSIONS` (`model_view`, `settings_api`, `forms_schema` + `forms_core` /
`forms_mesh` / `forms_material` / `forms_results`, `scene_api` + `scene_edit` / `scene_export`, `mesh_api`,
`results_api` + `results_views`, `plot_export`, `flow_api`, `run_api`, `windows_api`); `web/static/` = `app.js`
(core, menus, tree, `window.OS` plugin API), `forms.js`, `canvas.js`, `mesh.js`, `results.js`, `plot.js`, `flow.js`;
`app_state/` = the Qt-free state and logic both GUIs import. The browser is a thin view: every rule, text, number
format and geometry test is computed in Python and sent as data.

Status legend: **done (agent-verified)** = in the tree and driven in the browser by a port agent (App, Results or
Canvas round), not yet ticked by the user / **partial** (what is missing is named) / **[ ]** or **not started**. The
user's own check on real models is section 5.

## 0. Open duplications (`gui_on_top`: nothing outside gui imports gui)

Rule: Qt-free logic **moves** to app_state (or model / viz), the Qt module imports it from there and the web module
imports the same name. Never copy it into web/ or JS. Copies still open:
| copy | original | fix |
|---|---|---|
| `app_state.examples.markdown_plain_text` (regex) | `gui/forms.markdown_plain_text` (Qt QTextDocument) | kept apart on purpose (the gui one needs Qt); goes with gui |
| `web/results_views._fetch_feature_results`, `_derived_curve_plots` | `gui/results._fetch_feature_results`, `_evaluate_derived_curves` | move both to `app_state/results_study` (or model.result_views); gui and web import them |
| `plot.js` style groups (LABEL / AXIS / LEGEND / SCALE_BAR / EXPORT groups), `LINE_CHOICES`, `MARKER_CHOICES`, `CHOICE_LABELS`, `CURVE_DEFAULTS`, tips; `DEFAULT_STYLE` | `gui/plot_controls._*_STYLE_GROUPS`, `_LINE_CHOICES`, `_MARKER_CHOICES`, `_CHOICE_LABELS`, `_DEFAULT_CURVE_SETTINGS`, `_*_TIP`; `viz.curve_figure.PlotStyle` defaults | one app_state module with the groups / choices / tips; the server sends them (as the canvas tools texts); `PlotStyle().to_dict()` for the defaults |
| `plot.js SERIES_COLORS` | `app_state.results_plots.SERIES_COLORS` | send it with the plot data (or with `/api/results/tabs`) |
| `web/scene_export` imports the private `plot_export._export_path`, `_ticks` | - | make them public in plot_export (two users) |

## 1. Module inventory (open_sol/gui, 12 660 lines)

| module | lines | takes it over | status |
|---|---|---|---|
| `__init__`, `__main__` | 10 | `web/__main__` -> `web/app.py` | **done** |
| `app` | 166 | `web/app.py`, `server.report_error` (excepthook -> `error` SSE) | **done**; `_LIGHT_PALETTE` has no web use (app.css themes) |
| `document`, `examples` | 15 | re-exports of `app_state.document` / `app_state.examples` | **done** (delete with gui) |
| `canvas_common` | 14 | `app_state.canvas_model` / `canvas_scene` | **done** |
| `canvas_field_image` | 74 | `app_state.canvas_field` + `scene_api` | **done** |
| `canvas_sweep` | 118 | `app_state.canvas_sweep` + `scene_api` + `canvas.js` | **done** |
| `canvas_interaction` | 275 | `app_state.canvas_edit` / `canvas_scene` + `scene_edit` + `canvas.js` | **done** |
| `canvas` | 1303 | `app_state.canvas_model` / `canvas_scene` / `canvas_texts` + `scene_api` + `canvas.js` | **partial**: no Figure box (the canvas PlotPanel: Labels, scale bar and Exports editing of `canvas_plot_style`, export path, dpi); the stored style is used (scale bar, export) |
| `preview_3d` | 220 | `scene_export` (Agg PNG) + `canvas.js` | **done** |
| `mesh_preview` | 47 | `app_state.mesh_store` + `mesh_api` + `mesh.js` | **done** |
| `worker_bridge` | 120 | `web/worker_pump.py`; both mix in `app_state.worker_jobs.WorkerJobs` (every job rule) | **done** |
| `helpers` | 160 | `app_state.mesh_texts` / `file_rules` / `estimation`, `settings_api` file browser, `app_settings` | **done** |
| `settings_widgets` | 80 | `forms.js`, `app.css` | **done** |
| `forms` | 1073 | `app_state.form_text` + `forms_core` + `forms.js` | **done** (`markdown_plain_text`: section 0) |
| `settings_panel` | 1089 | `app_state.node_forms` / `study_form` + `forms_schema` | **done** |
| `mesh_form` | 476 | `app_state.mesh_form` + `forms_mesh` | **done** |
| `material_form` | 314 | `app_state.material_form` + `forms_material` | **done** |
| `estimation_form` | 347 | `app_state.estimation` + `forms_schema` | **done** |
| `result_settings_form` | 221 | `app_state.result_settings` + `forms_results` | **done** |
| `model_tree` | 332 | `app_state.tree` + `model_view` + `app.js` | **done** (hover highlights the canvas node) |
| `main_window` | 1249 | `server`, `run_api`, `windows_api`, `app_state.run_status` / `file_rules` / `result_pages`, `app.js` | **done** (App round 2: menus, toolbar, shortcuts, windows, Save run, Quit, layout) |
| `solve_flow_view` | 418 | `app_state.flow_view` + `flow_api` + `flow.js` | **done** |
| `results_common` | 25 | `model.session`, `model.result_views`, `app_state.results_text` | **done** |
| `results` | 1034 | `app_state.results_tabs` / `results_text` + `results_api` / `results_views` + `results.js` | **done** (copies: section 0) |
| `results_field` | 610 | `app_state.results_field` + `results_api` + `results.js` (+ the canvas) | **partial**: the Qt Field tab embeds the canvas Figure box (see `canvas`) |
| `results_sweep` | 63 | `model.result_views` + `results_views` | **done** |
| `results_spectra` | 319 | `results_views` + `plot.js` (polar) | **done** |
| `results_profile` | 186 | `app_state.results_profile` + `results_api` + `canvas.js` profile line | **done** |
| `results_convergence` | 93 | `app_state.results_study` + `results_api` | **done** |
| `estimation_results` | 77 | `app_state.results_study` + `results_api` | **done** |
| `plot_view` | 458 | `results.js` (toolbar, Export curve data, Compare data) + `plot.js` | **done** |
| `plot_controls` | 1464 | `plot.js createControls` + `plot_export` + `app_settings` (PlotStyle store) | **partial**: the canvas PlotPanel (Figure box) is not ported; the style groups are JS copies (section 0) |

## 2. Feature parity checklist

### Menus and toolbar (main_window)
| feature | done |
|---|---|
| File > New, New from template | done (agent-verified) |
| File > Open…, Open recent (+ Clear list) | done (agent-verified) |
| File > New window, Open in new window, Duplicate window | done (agent-verified) |
| File > Save, Save As…, dirty mark, discard prompt | done (agent-verified) |
| File > Save run… | done (agent-verified) |
| File > Quit | done (agent-verified) |
| Edit > Undo / Redo, enabled state | done (agent-verified) |
| Edit > Delete node (tree + canvas focus only) | done (agent-verified) |
| Geometry > Select / Draw tools / Add object submenu; toolbar subset | done (agent-verified) |
| Study > Build, Compute, Pause / Resume, Stop | done (agent-verified) |
| Study > Show geometry / mesh / results (`canvas_show`) | done (agent-verified) |
| Study > Line profile tool | done (agent-verified) |
| View > pane toggles, 3D preview, toolbar toggle | done (agent-verified) |
| Examples menu | done (agent-verified) |
| Help > What's this, About | done (agent-verified) |
| Toolbar progress bar + ETA + stages, Progress tab | done (agent-verified) |
| Status bar: memory, run state, file path | done (agent-verified) |
| Messages tab (Copy / Select all / Clear messages), uncaught exceptions | done (agent-verified) |
| Validation tab (Level / Node / Message, tab title counts, double-click selects the node) | done (agent-verified) |
| File failures: log line + message box (open / save / example / new window / Save run / Save picture) | done (agent-verified) |
| Compute refused for validation errors (Validation tab, status text) | done (agent-verified) |
| Document notices and refused edits | done (agent-verified) |
| Commit pending edit before Build / Compute / save / discard | done (agent-verified) |
| Window layout persistence | done (agent-verified) |
| View in browser (canvas + Field tab button, mode-page dialog) | done (agent-verified) |

### Model tree (model_tree)
| feature | done |
|---|---|
| Tree, issue icons, selection, group mark, Ctrl / Shift selection | done (agent-verified) |
| Rename; Rename plot | done (agent-verified) |
| Delete / Duplicate / Move up / down / Enabled | done (agent-verified) |
| Add parameter / geometry / selection / material / mesh / physics / feature / coupling / solver | done (agent-verified) |
| Union / Intersection / Difference | done (agent-verified) |
| Add / Remove parameter estimation; derived values / curves | done (agent-verified) |
| Hover highlights the node on the canvas | done (agent-verified) |
| Keys (Up / Down / Home / End, Left / Right collapse / expand / parent / child, F2 rename), empty-area menu, a click raises Settings (Results node: the results), a study start selects Results | done (agent-verified) |

### Settings forms
| feature | done |
|---|---|
| Every Param editor with red marks and tooltips | done (agent-verified) |
| SelectionPicker | done (agent-verified) |
| Markdown description view / editor (`app_state.markdown_html`; double-click, Enter, F2) | done (agent-verified) |
| What's this on a setting label: the Param's full help | done (agent-verified) |
| Parameters table, sweep, adaptation, estimation group, Load measured data | done (agent-verified) |
| Solver node 'Used by', Show solve flow…, greyed choices | done (agent-verified) |
| Mesh forms (sizes, refinements, axis options, bands, segments, memory override, Build mesh, estimates) | done (agent-verified) |
| Material form (poles, crystal data) | done (agent-verified) |
| Result settings forms | done (agent-verified) |
| Issues list under each form | done (agent-verified) |

### Canvas
| feature | done |
|---|---|
| Geometry view: materials, outlines, PML, outer rings, domain outline, face labels, glyphs, highlight / hover | done (agent-verified) |
| Mesh view: tensor cells, triangle / tetra edges, mesh badge, multi-mesh colours, one Show mesh state | done (agent-verified) |
| Field view: display grid, colour map / symmetric / fixed limits from the Results tab, colour bar, detail image on zoom, hover readout | done (agent-verified) |
| Field of a finished sweep: session geometry at the shown value, kept sweep values | done (agent-verified) |
| 3D: view / layer / cut, cut line drag, Stretch z | done (agent-verified) |
| Polar / spherical domains | done (agent-verified) |
| ROI of the current object (move / resize, polygon vertex insert / Remove handle, expression lock, snap) | done (agent-verified) |
| Click select, Ctrl / Shift group select | done (agent-verified) |
| Draw tools | done (agent-verified) |
| Line profile ROI | done (agent-verified) |
| Sweep sliders, Model values, Build mesh at value, status line | done (agent-verified) |
| Legend / banner / mesh badge | done (agent-verified) |
| Mouse: pan, wheel / right-drag zoom about the pointer, axis-margin zoom | done (agent-verified) |
| Scale bar, axes | done (agent-verified) |
| Export plot (WYSIWYG, with and without axes) | done (agent-verified) |
| Figure box (Labels, scale bar, Exports of `canvas_plot_style`) | partial: the stored style is drawn and exported, not editable |
| View in browser button | done (agent-verified) |

### Results tabs
| tab / feature | done |
|---|---|
| Out-of-date banner, sweep label, level label, tab hiding | done (agent-verified) |
| Field: field / plane, Follow live, Symmetric, Unfold, Show mesh | done (agent-verified) |
| Field: snapshots, kept sweep values, replay (Play, Loop, Fixed colour limits) | done (agent-verified) |
| Field: Export data…, Export volume…, Export figure, View in browser | partial: Export figure has no Figure box (canvas row) |
| Probes, Spectra, Far field (polar), DFT | done (agent-verified) |
| Curves & tables, Derived values, Derived curves, Sweep, Parity sectors | done (agent-verified) |
| Convergence (adapted meshes on the canvas, Keep adapted mesh) | done (agent-verified) |
| Estimation (Use fitted values) | done (agent-verified) |
| Line profile (Raw profile export) | done (agent-verified) |

### Plot box (plot_view + plot_controls)
| feature | done |
|---|---|
| Plot / unit / series combos, note and error lines | done (agent-verified) |
| Axes, Curves, Labels, Exports tabs; shared PlotStyle per key (+ Defaults) | done (agent-verified) |
| Export plot (WYSIWYG), Export curve data, Compare data (several files: `OS.fileDialog` open_many) | done (agent-verified) |
| Mouse zoom kept across redraws; wheel over an axis zooms that axis | done (agent-verified) |

### Other windows
| feature | done |
|---|---|
| 3D preview (drag, Reset view, Stretch z, Field cut planes, Export image) | done (agent-verified) |
| Solve flow window | done (agent-verified) |
| Mesh preview store (auto previews, built meshes, failures) | done (agent-verified) |

## 3. Risks and rules (the mitigations are in place: keep them)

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

## 4. Remaining work

| item | owner files | what is missing |
|---|---|---|
| Canvas Figure box | `canvas.js`, `plot.js createControls` | a canvas mode of `createControls` (Labels, scale bar and Exports groups over `canvas_plot_style`, no Curves tab), canvas.js applying the PlotStyle fields it draws (font, sizes, scale bar), export path / dpi; the Field tab shows the same box |
| Section 0 copies | results_views, plot.js, scene_export | as listed there |
| Canvas differences kept on purpose | `canvas.js` | ellipse ROI handles are four edge grips (pyqtgraph: one scale and one rotate handle); no pyqtgraph ViewBox context menu (View All, X / Y axis, Mouse mode, Export…: the toolbar has Fit and Export); double-click fits the view (web only); View in browser sits in the canvas toolbar, not the plot corner |

## 5. Before deleting open_sol/gui

- Every row of section 2 checked by the user on real models: 2D, 3D (layers, side views, cuts), polar / spherical,
  tensor + triangle + tetra meshes, multi-mesh, sweep (keep_fields, reuse_build, failed last value), mesh refinement,
  parameter estimation, mode animation View in browser, a long FDTD run with pause / stop / live field.
- Section 0 empty, except `markdown_plain_text` (goes with gui).
- Qt-free names still defined in gui (ast scan: top-level functions / constants naming no Qt object). None is imported
  outside gui; check each against section 0 before deleting:
  - with a web or app_state counterpart (delete with gui): `app._install_exception_hooks` (`server.report_error`),
    `helpers.run_user_operation` (the server's USER_ERRORS refusals), `results._fetch_feature_results` / `_evaluate_derived_curves` (section 0),
    `results_common._error_text` (bridge call failures: worker_pump), `plot_view.write_export` (results_api export
    replies), `PlotPanel._best_corner` (plot.js 'best' legend), the `plot_controls` style groups, choices and tips
    (section 0).
  - Qt export / drawing glue with no web use (plot_export draws from what plot.js sends): `plot_controls._shared_style`,
    `_drawn_tick_levels`, `_keep_drawn_ticks`, `_drawn_axis_ticks`, `_single_sample`, `_data_range`,
    `_colorbar_data`, `_pen_width_pt`; `canvas._PG_SYMBOLS`, `_plain_html`; `InteractionMixin._ellipse_origin`.
  - widget glue and Qt style colours (go with gui): `app._LIGHT_PALETTE`; `main_window._MEMORY_WARNING_STYLE`,
    `_LEVEL_COLORS`, `_COMPUTE_ICON_COLOR`, `_STOP_ICON_COLOR`, `_node_text`, `_issue_key`, `_add_example_submenu`;
    `settings_widgets._LEVEL_COLORS`, `_form_label_of`, `_on_click`, `_form_layout`; `forms.ERROR_COLOR`,
    `HINT_COLOR`, `_markdown_source_fix`, `error_label`, `_checked_keys`, `make_param_editor`;
    `canvas_sweep._OVER_BUDGET_STYLE`; `material_form._set_property_placeholder`; `plot_view.POINT_OPTIONS`,
    `fill_combo`; `results._DERIVED_TABLE_SECTIONS` and the `ResultsPanel` / `ConvergenceTabMixin` combo helpers
    (`_fill_list`, `_fill_combo`, `_selected_keys`, `_current_key`, `_derived_curve_options`,
    `_convergence_curve_options`), `estimation_results.estimation_curve_options`; `settings_panel._LIST_BACKED_NODES`;
    `model_tree._PATH_SEPARATOR` / `decode_node_path`; `preview_3d._EXPORT_ERRORS`; `solve_flow_view._FONTS`,
    `show_solve_flow`.
- QSettings data (organisation and application 'open_sol', set in `gui/app.py`; native QSettings store: the registry
  on Windows, `~/.config/open_sol/open_sol.conf` on Linux, a plist on macOS). The web store is `web.app_settings`:
  `<config dir>/open_sol/open_sol.json`, `OPEN_SOL_WEB_SETTINGS` overrides the path.

  | QSettings key | written by | web key |
  |---|---|---|
  | `recent_files` | main_window | `recent_files` (same rules, 10 entries) |
  | `last_directory` | helpers | `last_directory`, plus `directories` per kind (model, run, export, import) |
  | `main_window/geometry`, `main_window/state` | main_window | `layout` (pane sizes; Qt byte blobs: not migrated) |
  | `curve_plot_style`, `canvas_plot_style` (PlotStyle JSON text) | plot_controls | same keys (an object of PlotStyle fields) |
  `web.qt_settings.import_qt_settings` (web.app start) imports recent_files, last_directory and the two plot styles
  once per settings file from the Linux INI (Qt-free reader; checked against QSettings(IniFormat)); keys the JSON
  holds win; the window layout is not imported. Windows (registry) and macOS (plist) are not imported (INSTALL.md
  says so).
- Delete: `open_sol/gui/`, `gui/sub_structure_conventions.md` (move rules still true for the web GUI into
  `web/sub_structure_conventions.md` / the app_state sub file first: thread rule, bridge state, post-processing,
  snapshots, meshes, examples naming, solve flow), `app_state/document`'s gui re-export note.
- Update import_contracts (`qt_only_in_gui`, `gui_on_top`, `PHYSICS_RUNTIME_LAYERS` 'gui.*'), `structure_index.md`
  (regenerate), root `structure_conventions.md` (folder tree, "gui by nothing", PySide6 rule), README / INSTALL
  (PySide6 / pyqtgraph no longer required; `python -m open_sol.web`), pyproject dependencies / entry points,
  examples/README.md ("Examples menu"), CLI help, docstrings saying "the GUI" meaning Qt, and the many
  "(gui.xxx)" provenance notes in app_state / web docstrings.
- `viz` and `api.pages` stay (View in browser pages, exported figures); check none imports gui-only names.
- Run selftests `import_contracts`, `examples_validate`, ruff F clean after deletion (user runs them).
