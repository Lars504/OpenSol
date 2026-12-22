# open_sol/app_state — conventions & gotchas

Sub file of the root `structure_conventions.md`. The model document both GUIs share (Qt: gui, browser: web).

- Headless: no PySide6, no gui / web / api import (contracts `qt_only_in_gui`, `app_state_headless`). A front-end
  need (a timer, a dialog, QSettings) becomes a hook the front end sets or a call it makes, never a Qt import here.
  gui/document is a re-export only: new code goes here.
- Signals (`signals.Signal`) are synchronous: handlers run inside the document call that emits, in connection order,
  on the caller's thread. A raising handler goes to sys.excepthook and the rest still run (as Qt did), so a front end
  must install a hook that shows it. Handlers are strong references and are never dropped automatically: an owner that
  can go away before the document disconnects (`disconnect` of an unknown handler raises). `emit` checks only the
  argument count.
- One thread: the document has no lock. The Qt GUI calls it on the GUI thread only (worker results arrive through
  WorkerBridge's GUI-thread poll); a threaded server holds one lock around every document call, its handlers included
  (they run under it, so they must not block on that lock or on the client).
- Not re-entrant: an edit (`mutate`, undo / redo, `set_spec`, node operations) from a signal handler raises
  RuntimeError; defer it to after the emitting call returns (Qt: `QTimer.singleShot(0)`; server: after the handler).
- Never cache `spec` (replaced on undo / redo / set_spec and after a failed mutate) or change it outside `mutate`;
  never modify `spec_dict()` (shared, serialised once per edit). A new cached estimate goes into `SpecEstimates`
  (shared with `SweepValueEstimates`) and must depend only on `results_inputs` (an edit leaving them unchanged carries
  the cache over); `set_element_counts` / `set_memory_budget` change estimates without an edit and emit
  `issues_invalidated`.
- Signal order: `replaced` only on new / open (`set_spec`), just before `changed('all')` (undo / redo emit only
  `changed('all')`): run data of the old model is dropped there. After an edit: `changed`, then `node_selected` (node
  moved), `geometry_group_changed`, `undo_state_changed`. `notice` reports same-edit side effects of `add_physics`,
  `add_feature`, `duplicate_node`, `add_mesh`, `add_solver`, `keep_adapted_meshes` (their docstrings).
- Node paths are tuples: `('model',)`, section roots, `(kind, name)` items, `('feature', physics, name)` features.
  Group nodes (`RESULT_GROUP_NODES`, ('derived_plot', plot), `COMPUTED_RESULTS_NODE` = the tree's 'Results',
  `MESHES_NODE`, `PHYSICS_NODE` = 'Physics (n)', always shown and the parent of every physics, `ESTIMATION_NODE`)
  are not spec items: no rename / delete / move (renaming a derived_plot sets the
  plot of its curves). Issues are placed on nodes only through `issue_node_path`; mutate fns look nodes up by name.
- Chip layers (`ModelDocument.add_chip_layers`, buttons on the web material form): one etched film seen from above =
  two `effective_index` features; the 'all' one comes first (later features win). It adds no model parameters (the
  features' own fields hold plain numbers). Indices are copied once from the materials (`chip_layer_indices`: layer and
  'all' material; substrate CHIP_SUBSTRATE), so a later library change does not reach the features.
- Canvas view rule (both GUIs): the view follows the tree selection only, `canvas_model.selection_view` (NODE_VIEWS:
  Geometry, Meshes / mesh, Results); a canvas pick selects with `on_canvas=True` (`selected_on_canvas`, cleared by
  any other selection change) so it never switches the view; `view_node` is the node a "show this view" request
  selects. Tools work in their own view only (`canvas_edit.tool_view` / `tool_refusal`).
- Node tables: a new node kind is an entry in every table at the top of document.py (SECTIONS, _ROOT_NODES,
  _NAMED_NODES, _TREE_NODE_KINDS, _PARENT_NODES, _SECTION_OF_KIND, _REFERENCED_KINDS) and in `spec_renames` /
  `delete_node`, then in `tree.tree_nodes` / `node_actions` (both front ends draw them).
- Shared front-end logic (port_plan.md section 0): Qt-free code both GUIs need moves here and the gui module
  re-exports it (gui is imported by nothing outside gui); web imports it from here, never a copy. So far:
  `examples` (Examples menu catalog, raw JSON only; `examples_menu_tree` = the menu as JSON, the same tree
  `MainWindow._populate_examples_menu` builds: change both with examples/README.md "Naming"; `ExampleModel.summary`
  uses the regex `markdown_plain_text`, the Qt tooltip passes gui.forms' Qt-rendered one), `defaults`
  (`DEFAULT_TEMPLATE`), `canvas_scene` (model canvas: colours, `CellFrame`, the field's `field_cells` (`NativeCells`) and the
  Results `display_grid` / `display_reduction`, reductions only through viz.display_reduce, 3D layer slabs, face texts, glyph geometry, `highlight_request`, hit tests), `canvas_model` (the evaluated model
  `EvaluatedModel` / `evaluate` per view, view rules, mesh-view drawing data and the per-view `mesh_view`, fit
  keys, scale bar lengths, the text box share INFO_BOX_MAX_FRACTION, composite `label_point`),
  `canvas_texts` (legend, banner, mesh badge, titles, readouts, the canvas / 3D preview control tooltips: plain
  text, the Qt canvas escapes it; badge /
  materials lines are rich text), `canvas_field` (colour scale, view window / image, field title / readout, colour bar
  ticks; field moments: "Field moments" below), `canvas_sweep` (sweep slider rows, shown sweep value, status line), `canvas_edit` (canvas tools, Add object
  kinds, ROI target / handles / read-back, draw tool shapes, select click, default profile line, Edit > Delete node
  target `delete_target`: scene units, `pixel` = one screen pixel in scene units), `canvas_draw_shapes` (CAD-style
  shape tools of the web draw palette: SHAPE_TOOLS with groups / stages / typed fields, `drawing` = preview + objects,
  `typed_point`, snap candidates `snap_points` / `snap_pick` / `grid_step` (mirrored in web draw_tools.js: change
  both), `add_drawing` -> `Document.add_geometry_objects`, one undoable edit; Qt does not use it yet),
  `canvas_transform` (edits of existing geometry: EDIT_OPS move / rotate / scale / mirror / duplicate / clipboard /
  linear + polar arrays / booleans / align / distribute / convert to polygon, `run_edit` = one undoable edit in the x-y
  plane (heights never change), `edit_menu` = ops, palette, menu, readout; values in metres; expressions survive
  offsets / factors / quarter turns by folding (`fold_offset`, `fold_factor`), anything else is refused
  (`TransformRefused`) with a reason; copies join their original's materials, booleans / arrays take over their
  inputs' entity lists (`_hand_over`: consumed objects cannot be selected); Qt does not use it yet), `mesh_store` (`ElementMeshStore`: built
  meshes and previews) and `result_pages` (the field page of Qt's View in browser and the web Viewer panel:
  target, page folder / path, `MODE_PAGE_ASK_BYTES`, `file_stem`, button texts). The data side of the result views (snapshot reads,
  sweep plots, derived-value texts and checks) is not front-end state: it lives in model (`session.read_snapshot_field`,
  `model.result_views`). canvas_scene functions take a duck-typed `model` (the attributes each
  docstring names: `canvas_model.EvaluatedModel`) and hit tolerances as metres per screen pixel
  (`pixel`; Qt: `_tolerance(1)`); results are plain floats / tuples / numpy arrays, never Qt symbols or pens (the
  front end maps style names: gui.canvas `_PG_SYMBOLS` / `_GLYPH_PEN_STYLES`). A rule change there changes both
  canvases: keep the Qt behaviour the reference.
- `mesh_quality` (mesh view "Colour by" quality; web only so far, the Qt canvas has no such view): every measure maps
  to one score, 0 = worst .. 1 = best (`QualityMeasure.score`), so colours, histogram bins and "poor" thresholds read
  the same for angles, ratios and log aspect ratios; formulas stay in `fem.quality` (`triangle_smallest_angles`,
  `triangle_radius_ratios`, `neighbour_width_ratios`; tetrahedra: the mesh's own `quality.radius_ratio`, over the
  elements the shown cut crosses). Tensor grids never build per-cell arrays: per-axis widths and block reductions.
- Results panel rules (`results_*`: tabs, field, text, study = Convergence / Estimation, profile = Line profile):
  `results_profile.line_curve_fetch` returns a plan dict and `read_line_curve(session, plan)` is the worker-side read
  (both front ends run it through their worker call), so profile rules never touch a session directly;
  `ProfileRefused.error` says whether a refusal is an error (plot error line) or an info text.
  `results_plots.axis_tick_strings` is the one curve-axis tick text rule (pyqtgraph's, with the decimals the step
  needs: `tick_places`; web plot.js mirrors it and plot_export refuses a differing label; the Qt axes still draw
  pyqtgraph's own tickStrings, which differ only for user steps like 2.5).
- Field moments: ONE time text (`canvas_field.time_text`, zero '0 fs' as main's Qt GUI; `moment_text` rewrites a
  solver's own 't = ...' label with it) for titles, snapshot labels, replay rates and the probes' iteration axis. A
  session state / snapshot / replay frame the Field tab shows goes through `results_field.labelled_field` (its
  time_label = the snapshot slider's moment; the state: the snapshot holding the live state), so the canvas and
  Results titles say what the slider says, except a field whose own label is not a time label ('λ = 1000 nm',
  'f = 5e+06 Hz, solve 7', a mode's λ, a stationary 'solve 1'): it keeps it, as before the rule; and a field with
  no label on an unlabelled snapshot keeps none (stationary / frequency runs: their one snapshot is 't = 0 fs', a
  title saying so names a time the study does not have; main's titles showed only the field's own label). The
  title's mesh refinement level is `results_study.results_level_text`.
- `canvas_model.evaluate` leaves the canvas' own state to the caller: keep `model.layer` as the edited layer unless
  `model.field_cut` (a field's z cut picks its layer), and the view 'xy' when `model.size_z is None`.
  `EvaluatedModel` caches preview masks: the server shares one cached model between request threads.
- `worker_jobs.WorkerJobs` holds the worker job rules of both GUIs (a mixin without `__init__`: WorkerBridge is also a
  QObject); a front end only implements its `_emit_*` hooks and calls `_deliver_events` from its poll. A rule change
  goes there, never into one front end.
  `_emit_iterations(run, version)` is a change notice of the worker's core.iteration_log (rate-limited there, the
  last one once the worker idles): a front end reads `iteration_snapshot` only while its view is shown.
- `results_iterations` turns that snapshot into the Iterations tab's plot groups (plain-words title with the method as
  a side note, status and reading texts, legend names, series colours); the browser draws it (web sub file
  "Iterations tab"), the Qt GUI has no view yet (WorkerBridge `iterations_changed` is there for one).
- `mesh_store.ElementMeshStore` runs on one thread at a time (the document's: Qt GUI thread, the server under
  doc_lock); its `bridge` is WorkerBridge or WorkerPump (failure callbacks get a message or a TaskFailed: read
  `getattr(error, 'message', error)`). `canvas_texts.element_mesh_status` may start an automatic preview
  (`request_auto_preview`): call it only from a view that is shown.
- Model tree (`tree`): node order, labels (mesh sizes from `tree_mesh_estimates`), plain-text tooltips
  (`tooltip_paragraphs`: Qt passes them to `rich_tooltip`, web joins them), mesh colours, disabled state, issue
  placement (`issues_by_node`) and the context menus (`node_actions` -> entries with op / args / enabled / reason, run
  by `run_node_action`: ModelDocument methods plus `set_estimation`). gui.model_tree only draws them (QTreeWidget,
  QMenu, in-place rename for `RENAME_OP`); web.model_view sends them as JSON. A menu rule (what fits, why not, which
  node offers what) is changed there only; the Qt menu is the reference. Helpers it needs: `mesh_texts` (mesh colours
  by index, kind / size / summary texts, `physics_mesh_name`, `coupling_mesh_text`; gui.helpers re-exports them) and
  `estimation` (blocker, on / off edit, tree label, overview; gui.estimation_form re-exports them);
  `parameter_study` (blocker, on / off edit, the settings as text tables with their parsers, the result tab's rows and
  plots; browser only: the Qt form shows no parameter study).
- Settings forms: `form_text` (editor texts and parse rules, number / quantity texts, Param label / tooltip / readback,
  `FormContext` with `problem` / `readback`, `selection_entries`; gui.forms re-exports them) and `node_forms` (node
  titles, tips, `DOMAIN_PARAMS`, Param rewrites `axis_params` / `feature_params` / `coupling_params` /
  `shown_physics_settings`, and the edits `domain_edit` / `set_mesh_mode`; settings_panel / mesh_form alias them to
  their old private names). The Qt editors are the reference: web.forms_schema turns the same Params, texts and
  rewrites into JSON fields. An edit with a rule beyond setting one value (`set_mesh_mode` fills in automatic sizes,
  `domain_edit` picks section 'all' for faces-changing fields) is a function here, never a front-end mutate fn.
  Per form family: `study_form` (sweep, mesh refinement, stored fields / cuts), `mesh_form`, `material_form`,
  `result_settings`, `estimation`; edits return `apply` or `(section, apply, label)` as each docstring says, and the
  form texts (intros, tips, hints, status lines such as `element_build_status`) live next to them. Qt keeps only its
  rebuild flags (`*_REBUILDING`) and widget code; the web forms rebuild on every change anyway.
- Parameter units (`parameter_units`, shown by `node_forms.parameter_value_text` in both GUIs) are display only:
  parameters stay plain floats in base units, nothing may compute or validate with the inferred unit. Unknown stays
  unknown (a plain-number parameter, a sum of different units), never a guess. A new builtin constant of
  `model.expressions` needs its entry there (checked at import).
- Main window (`run_status`, `file_rules`, `defaults.about_html`): `run_status.RunStatus` is the run state behind the
  toolbar progress, Progress tab (`PROGRESS_FIELDS`), memory gauge and the build / study log lines and status texts
  (`eta_text`, `stages_text`, `memory_gauge`, ...): MainWindow and web.run_api both feed it the worker events and only
  show its `snapshot()` and returned lines, so a run text changes there only. `file_rules`: Save run folder rules
  (`check_run_folder`: never enters an existing folder, `next_free_name`, `folder_name_problem`), the window-copy
  files of Duplicate (`write_window_copy`, `copy_arguments`, `copy_path_problem`) and their texts. Times come from
  the injected clock (`RunStatus(clock=...)`), so tests can drive ETAs.
- `layout_export` (browser File > Export layout…, web.layout_api): `dialog_fields` is both the dialog the page draws
  and the answer check (`export_arguments` reads only the fields that apply to the file's ending and layer choice),
  so a new option is one field entry plus its argument there; format and layer labels are checked against
  `io.fab_export.FAB_FORMATS` / `model.fab_layout.LAYER_MODES` at import.
- `layout_import` (browser File > Import layout…): `file_fields` / `target_fields` are both the dialog and the answer
  check (`read_arguments` / `import_arguments` read only what applies to the chosen files and target), as the export.
  Heights apply in a 3D model ('add') or always for a new model ('replace': any height or a solid layer makes it 3D,
  then every flat layer needs both); expressions use the model's parameters only for 'add' (a new model has none).
  `import_edit` copies every ModelSpec dataclass field, so a new spec field needs nothing here.
  An answer `stack_file` (a process stack file) replaces every per-layer answer: `import_arguments` then ignores the
  rows and `layers` is None (no `check_imported`); `stack_table` is the dialog's read-only view of it. `save_stack`
  writes the per-layer answers as such a file through the same `import_arguments`, so both refuse alike.
- Geometry outside the simulated region (a layout larger than the window) is one canvas problem line
  (`canvas_model.OUTSIDE_DOMAIN_TEXT`), never per-object Messages: validate skips the outside warning for material
  selections (features still warn), the import report drops `model.layout_import.OUTSIDE_NOTE`. Select domain (draw
  tool `canvas_draw_shapes.DOMAIN_TOOL`) is no shape: `add_drawing` hands its box to `canvas_transform.select_domain`
  (geometry moved so the box corner is (0, 0), domain resized; physics positions are not moved, the note says so).
- `markdown_html` is the browser's Markdown renderer (the Qt one is QTextDocument's): escape first, links only for
  http(s) / mailto, a lone '~' stays a tilde.
- Solve flow teaching (`math_markup`, `flow_diagrams*`, `flow_story`; content rules: model sub file "Solve flow
  teaching"). `math_markup` renders only the TeX subset of the `core.solve_method` docstring and raises ValueError
  naming the token and the equation; extend the subset there and in both renderers, never pass raw TeX through.
  Chromium gotchas it works around (keep them when changing the output): `<mtd>` ignores text-align, so aligned
  rows are a CSS grid of one `<math>` per cell; a single equation is not wrapped in `<mrow>` (an mrow of text and one
  operator is an 'embellished operator' in MathML Core and loses the operator's spaces); `<mtext>` trims edge spaces,
  so they become no-break spaces. Qt has no MathML: it shows `tex_to_plain` and no pictures (`flow_view`).
- Diagrams (`flow_diagrams` docstring is the contract): colours only through the page's CSS variables, no ids or
  `url(#...)` (many SVGs share one page), deterministic (the chart's cache), numbers from the context or the spec's
  params, never guessed. The family modules (`flow_diagrams_general` / `_waves` / `_continuum`) are separate files so
  agents do not collide; a name is registered once across them.
- `flow_story` (the browser's reading path) and `flow_view` (chart, details, Qt) read the same `SolveFlow`; wording
  of a step lives in the estimator / solve_steps / solve_flow, never in flow_story or flow.js. `running_boxes` maps
  `RunStatus.flow_stage` to boxes through `PROGRESS_STAGES` and raises for an unknown progress stage: a new study
  stage name needs its entry (the `solve_flow_teaching` selftest reads every `*_STAGE = '...'` constant, public or
  `_`-prefixed, of model/study*.py). A stage several studies share (optomechanics' 'Optical solve' reused by quantum
  noise) maps to a tuple of FlowStage titles; the first the flow makes with boxes wins.
  `RunStatus.phase` is 'build' from a job's start and on a 'Building' progress stage (each sweep value's build),
  'study' from study_started and on any other named stage; the browser keeps marks client side from
  `story['running']` (`running_view`).
- Measured pictures: after a run a solve-method card's diagram context carries the step's measured counts
  (`flow_story.measured_context`, from its time entries: needs a machine profile) and a solver job's box context the
  role counters of the summary (`model.solve_flow.solver_counts_context`: iterations, solves); diagrams draw them as
  measured (`iteration`: the measured rounds per solve, `time_steps`: the steps run).
- `run_compare` (browser Compare runs) works on load_summary dicts and ModelSpecs only, so saved runs and 'This run'
  read alike; every per-run list is in run order with a slot for each run (NO_VALUE, an all-NaN curve, None), so
  columns and curve colours stay aligned. The model diff walks the spec itself (`_flatten`: a new spec section or
  item kind needs its entry there, else its changes go unlisted); runs without model.json never make a difference.
