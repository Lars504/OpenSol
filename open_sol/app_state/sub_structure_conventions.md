# open_sol/app_state — conventions & gotchas

The model document and every rule, text and edit both GUIs share (Qt: `gui`, browser: `web`). Read "Read always", then
the sections of the files you touch (`grep '^#'`). What a module offers is in its header; here is only what spans files.

## Read always
- Headless: no PySide6 and no gui / web / api import (contracts `qt_only_in_gui`, `app_state_headless`). A front-end
  need (a timer, a dialog, QSettings) becomes a hook the front end sets or a call it makes.
- Code both GUIs need lives here, never as a copy in a front end. `gui` modules re-export it under their old names, so
  new code never goes into a re-exporting module (gui/document, gui/examples).
- Reading session data for the result views (snapshot reads, sweep plots, derived-value texts) is not front-end state:
  it lives in `model.session` / `model.result_views`.
- The Qt behaviour is the reference for a shared rule. A change here changes both GUIs.
- Return plain floats, tuples and numpy arrays, never Qt symbols or pens. The front end maps style names (gui.canvas
  `_PG_SYMBOLS` / `_GLYPH_PEN_STYLES`, canvas.js).
- Mirrored in JavaScript, change both: `canvas_draw_shapes.snap_pick` / `grid_step` (draw_tools.js),
  `results_plots.axis_tick_strings` / `tick_places` (plot.js).
- The front-end thread (Qt GUI thread, server request threads) calls only spec / schema / expressions, numpy geometry,
  validate, `model.estimates`, templates, io, the registry and `gpu_memory.format_bytes`. Everything that touches cupy
  or a Session goes through the worker (`call(fn)`; a cupy array in the returned value fails the task).

## Document and signals (document.py, signals.py)
- Signals are synchronous: handlers run inside the document call that emits, on the caller's thread.
- A raising handler goes to `sys.excepthook` and the rest still run, so a front end must install a hook that shows it.
- Handlers are strong references. A view or window that can go away before the document must `disconnect` them.
- The document has no lock: one thread (Qt), or one lock around every call (server). Handlers run under that lock, so
  they must not block on it or on the client.
- Not re-entrant: an edit from a signal handler raises RuntimeError. Defer it until the emitting call has returned (Qt:
  `QTimer.singleShot(0)`).
- Never cache `spec`: undo, redo, `set_spec` and a failed mutate replace it. Change it only inside `mutate`; never
  modify `spec_dict()` (shared, serialised once per edit).
- mutate functions look their nodes up by name, never through a kept object.
- `replaced` comes only on new / open, just before `changed('all')`; undo and redo emit only `changed('all')`. Run data
  of the old model is dropped on `replaced`.
- After an edit the order is `changed`, `node_selected`, `geometry_group_changed`, `undo_state_changed`.
- `set_element_counts` and a budget change alter estimates and issues without an edit or a new revision. They emit
  `issues_invalidated` and bump `estimate_inputs_version`: every cache of estimates outside the document needs that
  version in its key, and every view of estimates refreshes on the signal.
- A new cached estimate goes into `SpecEstimates` (shared with `SweepValueEstimates`) and must depend only on
  `results_inputs`: an edit that leaves those unchanged carries the cache over.
- Results are out of date by `document.results_current(built_spec)` alone. It also accepts the `with_gui_run_features`
  variant that Compute runs (model sub file "Studies: rules of all"). A new GUI-only change of the run spec must join
  that comparison, or every such result reads as out of date.
- Post-processing edits (title, description, derived values, analytic and derived curves; section 'results') neither
  outdate results nor drop estimates. Post-processing is evaluated from the document's current definitions, never the
  built spec's; references and analytic curves over the session's parameters (a swept model's Build is at the base
  value).
- `geometry_group` is the one record of a multi-selection of objects; every `select` clears it. Form and ROI stay the
  current node's.

## Nodes and model tree (document.py tables, tree.py)
- Node paths are tuples: `('model',)`, `(kind, name)`, `('feature', physics, name)`. Use the node constants and helpers
  of document.py, never a local copy.
- Node tables: a new node kind needs an entry in every table at the top of document.py, in `spec_renames` and
  `delete_node`, in `tree.tree_nodes` / `node_actions`, a form builder in both GUIs (web: `_BUILDERS` / `BUILDERS`) and
  an icon in app.js `TREE_ICONS`.
- Group nodes (`RESULT_GROUP_NODES`, `COMPUTED_RESULTS_NODE`, `MESHES_NODE`, `PHYSICS_NODE`, `ESTIMATION_NODE`,
  ('derived_plot', plot)) are no spec items: no rename, move or delete. Exceptions: renaming a derived_plot sets the
  plot of its curves; Delete on `ESTIMATION_NODE` switches the estimation off (it exists only while the study has one).
- Match issues to nodes only through `document.issue_node_path`: validation reports estimation issues on ('study',)
  with messages starting 'estimation'.
- Menu contents, reasons for greyed entries, labels and tooltips are tree.py's; both front ends only draw them. Only the
  physics present restrict Add physics: `add_physics` switches 2D <-> 3D in the same edit when the type needs it.

## Forms (form_text, node_forms, study_form, mesh_form, material_form, result_settings, estimation, parameter_study)
### Settings forms
- Form texts, parse rules, Param rewrites (`axis_params`, `feature_params`, ...) and edits are here. An edit with a rule
  beyond setting one value is a function here, never a front-end mutate function (`set_mesh_mode` fills in automatic
  sizes, `domain_edit` picks section 'all' when faces change).
- Edits return `apply` or `(section, apply, label)`: see each docstring.
- Qt rebuilds a form only for the keys in the `*_REBUILDING` flags; a Param that changes a form's structure joins them.
  The web forms rebuild on every change, so a missing flag shows only in Qt.
- The switch-on blockers (`study_form.adaptation_blocker`, `estimation.estimation_blocker`,
  `parameter_study.parameter_study_blocker`) repeat rules of `model.validate`: a new refusal there goes into the blocker
  too.
- Solver fits: a solver type over the whole model goes through `document.solver_fits`; one (physics, role) through
  `schema.solver_misfit` on values with `with_node_precision`. No third local rule. Machine availability comes from
  `schema.unavailable_reason` and `expected_auto_choice`, never a local find_spec.
- `parameter_units` are display only: nothing may compute or validate with the inferred unit, and unknown stays unknown,
  never a guess. A new constant of `model.expressions` needs an entry there (checked at import).
- `display_label` changes text for display only ('lambda = ' -> 'λ = '): match and store the raw label.
- Chip layers (`add_chip_layers`) copy the refractive indices once; a later library change does not reach the features.

## Meshes and memory (mesh_store, mesh_form, mesh_texts)
- It must always be clear which mesh a physics uses: every view names and colours meshes through `mesh_texts`
  (`mesh_color` goes by the index in `spec.meshes`), never its own text.
- `meshes[0]` is the default mesh. A physics on it stores ''; so moving a mesh first writes the default's name into the
  physics that used it.
- Views draw element meshes from `store.drawing(mesh)`, which is None once the model would give another mesh: never show
  stale elements. 'Show mesh' over a field takes `store.built_drawing`, the mesh the field lives on.
- `ElementMeshStore` runs on the document's thread only. Its bridge is WorkerBridge or WorkerPump: a failure callback
  gets a message or a TaskFailed, so read `getattr(error, 'message', error)`.
- `canvas_texts.element_mesh_status` may start an automatic preview: call it only from a view that is shown.
- Mesh refinement: `results_spec` stays the submitted spec (level 0 meshes). The last level's meshes exist only in
  summary 'convergence' adapted_meshes, so code that shows the results' meshes takes them from
  `results_study.adapted_mesh_estimates`.
- Over the memory budget is an error, except on an element mesh not built yet: there a warning (`Issue.awaits_mesh`),
  and the build decides on the built counts. The override (`solver_defaults.memory_check`) is offered only on the mesh
  that `document.memory_verdict()` names.
- `mesh_quality`: every measure maps to one score, 0 = worst to 1 = best (`QualityMeasure.score`), so colours, bins and
  "poor" thresholds read alike. Formulas stay in `fem.quality`. Never build per-cell arrays on tensor grids: use
  per-axis widths.

## Worker jobs (worker_jobs.py)
- `WorkerJobs` holds every job rule of both GUIs (generations, pause / stop, bridge state, callbacks). A rule change
  goes there, never into one front end; a front end only implements the `_on_*` / `_emit_*` hooks.
- It is a mixin without `__init__`, because WorkerBridge is also a QObject: call `_setup_jobs`.
- Callbacks of `call` are dropped once the document is replaced, unless `keep_if_replaced` (Save run and the field page:
  they act on the run they captured).
- Bridge state (`results_spec`, `last_build_summary`, `last_study_summary`) says whether a session or finished run
  exists. A sweep whose last value failed leaves a summary but no session.
- With `SweepSpec.reuse_build` a sweep emits one Built only; mesh refinement emits one per level. Views must not assume
  one Built per value.
- `_emit_iterations` is only a change notice: read `iteration_snapshot` only while its view is shown. Titles, readings
  and colours of it are `results_iterations`' (web sub file "Iterations tab").

## Model canvas (canvas_scene, canvas_model, canvas_texts, canvas_field, canvas_sweep, canvas_edit)
- The view follows the tree only (`canvas_model.selection_view` over NODE_VIEWS). A canvas pick, another node, a new
  field or a tool pick never switches it: canvas picks select with `on_canvas=True`. "Show this view" requests select
  `view_node`.
- A tool works in its own view only (`canvas_edit.tool_view` / `tool_refusal`); the front ends list only the shown
  view's tools.
- When the view refits is `canvas_model.fit_state` alone: a mode switch, a new field or another sweep value never
  refits.
- `canvas_model.evaluate` leaves the canvas' own state to the caller: keep `model.layer` as the edited layer unless
  `model.field_cut`, and the view 'xy' when `model.size_z is None`.
- `EvaluatedModel` caches preview masks, and the server shares one cached model between its request threads.
- Units of `pixel` (one screen pixel) differ: scene units in `canvas_edit` and `canvas_draw_shapes`, metres in
  `canvas_transform` and the hit tests of canvas_scene. Points of the shape tools and values of `canvas_transform` are
  metres; `canvas_edit` takes scene units, except `select_at`: point and `pixel` in metres.
- Polar / spherical domains: the canvas keeps the drawing plane, and everything that maps it to cells goes through
  `EvaluatedModel.domain_map` (None on Cartesian). `model.cells` is None there: no cell snapping, no mesh readout.
- Front / Side views use scene coordinates (u, v) = (x, z) / (y, z) (`scene_axes`). Outlines, hits and preview belong to
  one view: evaluate again on a view or cut change.
- Field images: `canvas_scene.field_cells` keeps the shown field's cells, and every zoom makes one image of the visible
  window (`canvas_field.view_window`, `view_image`). Hover, colour limits and drawn profiles read the cells, never the
  image.
- Cell edges come from `viz.common.edges_from_centers`, never from midpoints of centres (wrong on graded cells).
- Mesh lines are chosen per view (`canvas_model.mesh_view`), not thinned; only polar / spherical meshes are thinned.
- Sweep sliders are view only: geometry, estimates and meshes shown come from `document.at_sweep_values(pairs)`, while
  validation, Compute and forms stay the document's.
- Geometry outside the simulated region is one canvas line (`OUTSIDE_DOMAIN_TEXT`), never per-object Messages. So
  validate skips the outside warning for material selections (features still warn) and the layout import drops
  `OUTSIDE_NOTE`.
- Colours, colour maps and drawing helpers are imported where they live (`canvas_scene`, viz `DARK_CMAPS`,
  `viz.common`), never copied.

### Drawing and editing geometry (canvas_draw_shapes, canvas_transform; browser only)
- `canvas_transform` keeps parameter expressions by folding offsets, factors and quarter turns into them; anything it
  cannot fold is refused with a reason (`TransformRefused`), never replaced by a number.
- Booleans and arrays take over the entity lists of their inputs (`_hand_over`): the bare name of a consumed object
  cannot be selected. Selected parts of the inputs ('<composite>.<part>') become parts of the result.
- Edits are in the x-y plane; heights never change.
- Select domain moves the geometry so that the box corner is (0, 0), but not the positions held by physics: its note
  says so.

## Results (results_*.py, result_pages)
- `results_profile.line_curve_fetch` returns a plan and `read_line_curve(session, plan)` runs on the worker: profile
  rules never touch a session.
- Every session snapshot read goes through `model.session.read_snapshot_field`, never `session.snapshots[i].fields`
  (kept solutions: model sub file "Studies: rules of all"). Kept sweep values are host data: read them without the
  worker; they hold no solutions.
- Curves of a result dict come from `analytic.result_curves`, sweep plots from `analytic.sweep_quantities` /
  `sweep_overlay_xy` (model sub file "Curves and derived values"), never an own conversion. Plot names key the overlays.
- Series colour = position in the whole xy, not in its unit group.
- A `viz.curve_figure.PlotStyle` is ONE object per settings key, shared by every plot of that kind in the process. So a
  style value must suit every plot; anything that depends on the data goes to the Axes / Curves tables.
- `display_field` is reduced to pixels, so 'Export field data' reads `Session.field(native=True)` again while it can.
  Live frames and snapshots of large windows export resampled, and say so (polar snapshots: the cells they keep).
- Field moments: every time text goes through `canvas_field.time_text` / `moment_text`, and a field the Field tab shows
  through `results_field.labelled_field`, so title and slider name the same moment. A field whose own label is no time
  ('λ = 1000 nm', 'solve 1') keeps it.

## Run texts, files, examples (run_status, file_rules, examples, markdown_html)
- `run_status.RunStatus` makes every run text of both GUIs; the front ends feed it events and show `snapshot()`. Times
  come from its injected clock, never time.time().
- One window = one process with its own document, worker, GPU budget, element-mesh and ordering caches: two windows
  computing at once can run the later one out of memory.
- Save run never enters an existing folder (`file_rules.check_run_folder`).
- An example always opens as an untitled copy, also from Open recent (`examples.is_example_file`), so Save never
  overwrites it.
- Kept between starts: only what the user asked for (Qt: recent models; browser: also theme and windows). A new setting
  stays in memory unless the user asks.
- The examples menu exists twice, `examples_menu_tree` and gui `MainWindow._populate_examples_menu`: change both
  together with examples/README.md "Naming". The catalog reads raw JSON only, never load_model / validate.
- `markdown_html` escapes first, and a lone '~' stays a tilde (descriptions write '~0.3 %'); Qt needs its own fix
  (gui sub file).

## Layout export and import (layout_export, layout_import; browser only)
- The field list is both the dialog and the check of the answers: a new option is one field entry plus its argument.
- `import_arguments` ignores the per-layer rows when a process stack file is given, and `layers` is None then (no
  `check_imported`). `save_stack` goes through the same function so that both refuse alike.
- `import_edit` copies every ModelSpec field, so a new spec field needs nothing here.

## Solve flow (flow_view, flow_story, flow_diagrams*, math_markup)
- The wording of a step lives in the estimator / solve_steps / solve_flow (model sub file "Solve flow teaching"), never
  in flow_story, flow_view or flow.js.
- A new progress stage of `model/study*.py` needs its entry in `flow_story.PROGRESS_STAGES`: an unknown one raises. The
  selftest `solve_flow_teaching` reads every `*_STAGE = '...'` constant.
- Tables and texts of measured times are `flow_times_view`. A solver counter shows without any entry there; a plain name
  goes into its `COUNTER_LABELS`. An estimated time is always shown with its range (`range_text`), also in new places.
- A class of `DETAILS_CSS` must not be a bare class of the browser's app.css (`.group` is a flex row there).
- `math_markup` renders only the TeX subset of the `core.solve_method` docstring and raises on anything else. Extend the
  subset there and in both renderers, never pass raw TeX through. Keep its Chromium workarounds (comments at the code)
  when you change the output.
- Qt has no MathML: it shows `tex_to_plain` and no pictures. In `flow_view`'s details HTML never put a table right after
  a list (Qt draws it over the list's text): put text or a heading between.
- Diagrams: no ids and no `url(#...)`, because many SVGs share one page; colours only through the page's CSS variables;
  numbers from the context or the params, never guessed; a name is registered once across the family modules.

## Compare runs (run_compare; browser only)
- Every per-run list has a slot for each run, in run order (NO_VALUE, an all-NaN curve, None), or columns and curve
  colours shift.
- A new spec section or item kind needs its entry in `_flatten`, else its changes go unlisted without a word.
