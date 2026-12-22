# open_sol/gui — conventions & gotchas

Sub file of the root `structure_conventions.md`. GUI gotchas.

- Panel modules: SettingsPanel, ResultsPanel and ModelCanvas are each one QWidget composed of plain mixins, one module
  per form / tab / layer: SettingsPanel = estimation_form, mesh_form, material_form, result_settings_form (the
  `_build_node` dispatch, model / parameter / geometry / selection / physics / coupling / solver / study forms and the
  shared editors stay in settings_panel); ResultsPanel = results_field (Field: planes, snapshots, kept sweep values,
  replay), results_spectra (Probes, Spectra, Far field, DFT), results_sweep, results_profile (Line profile),
  results_convergence (bridge / document signals, Curves & tables, Derived values / curves, Parity sectors, the
  analytic curve helpers and public API stay in results; Estimation is its own widget, estimation_results);
  ModelCanvas = canvas_sweep (sweep sliders), canvas_field_image (field view image, colour levels, title),
  canvas_interaction (ROI, clicks / hit tests, draw tools, profile ROI). Mixins define no `__init__` (their widgets
  and state are made in the composite's `__init__`), no Qt signals and no name of another mixin or of the composite
  (no overrides: the MRO only collects), and never import the composite's module: module-level names they share
  with it live in settings_widgets / results_common / canvas_common (the composite imports them from there).
- Thread rule: the GUI thread calls only model.spec / schema / expressions, geometry with numpy, validate,
  `model.estimates` (mesh, memory and time estimates: `document.model_estimates()`), templates, io, the registry and
  `gpu_memory.format_bytes`; GPU work goes through `WorkerBridge.call(fn)` (worker side: model sub file "Worker"; cupy
  in the returned value fails the task). Its callbacks are dropped once the document is replaced
  (`advance_generation`, called by ResultsPanel on `replaced`) unless `keep_if_replaced` (Save run, View in browser:
  they act on the run they captured).
- WorkerBridge only emits signals: its job rules are `app_state.worker_jobs.WorkerJobs` (shared with web.worker_pump);
  change a rule there.
- Bridge state (`WorkerBridge.results_spec`, `last_build_summary`, `last_study_summary`; when each is cleared: its
  handler) says whether a session / finished run exists: File > Save run, View in browser and the results panel read
  it (a sweep whose last value failed leaves no session: the banner names the cause, session fetches are skipped).
- View in browser has one handler: the canvas button and the Results Field tab's button both emit
  `canvas.view_in_browser_requested` -> `MainWindow._view_in_browser` (target: `_web_page_target` over `app_state.result_pages`). Compute runs
  `schema.with_gui_run_features` of the document spec (model sub file "GUI run features"), so the mode animation needs
  no feature in the model: the run spec (results_spec, Save run's model.json) holds it, the document and tree do not.
- Post-processing edits (title, description, derived values, analytic and derived curves: `document.results_inputs`)
  neither make results out of date nor drop cached estimates. Post-processing is evaluated from the document's current
  definitions, never the built spec's: derived values by `Session.derived_value` on the worker (shown only while
  `results._derived_definition` is unchanged), derived curves likewise (`analytic.derived_curve_plots`), references
  and analytic curves on the GUI thread over `ResultsPanel._curve_parameters` (the session's parameters: a swept
  model's Build is at the base value). A 'results' / 'all' edit redraws every result view.
- Result curve plots (all but the Field / DFT maps, tables and the far-field polar plot) are
  `plot_view.ResultPlotView`s made by `ResultsPanel._plot_view` (contract: the class docstring). Owners call
  `request_redraw(live=)` on every data change and never draw themselves (a hidden view redraws when shown). Series
  colour = position in the whole xy (not its unit group): overlays take the colour `DrawnPlot.drawn` hands them or
  one off `SERIES_COLORS`. A tab plotting a result dict takes its curves from `analytic.result_curves`, the Sweep tab
  its plots from `analytic.sweep_quantities` / `sweep_overlay_xy` (model sub file "Result curves"), never its own
  conversion; plot names (Spectra quantities, Sweep labels) key the overlays.
- `plot_controls.PlotPanel` ends every redraw (`apply(context)`); axis limits, tick steps and per-curve settings
  belong to that view / context and are not saved (a redraw keeps a mouse zoom). The `viz.curve_figure.PlotStyle` is
  ONE object per settings key shared by every panel of the process (`_SharedPlotStyle`; defaults at every start, not
  saved), so a style value must suit every plot:
  data-dependent settings go to the Axes / Curves tables. Export plot is WYSIWYG: `PlotPanel.export` hands what the
  screen drew (visible items, view range, shown axis texts, SI scales, the ticks `_ArticleAxis` drew last) to
  `save_curve_figure` (pt -> px through `_px_per_pt`), never the pyqtgraph exporters (cosmetic pens stay thin).
- Canvas field images are view images (both canvases): `canvas_scene.field_cells` keeps the shown field's cells
  (`NativeCells`, of its display image when it has one; edges from `viz.common.edges_from_centers`, never midpoints of
  centres: wrong on graded cells) and every zoom / pan / resize makes one image of the visible window at the view's
  pixels (`canvas_field.view_window` + `view_image`: `viz.display_reduce`, peak by default; ViewBox pixels x
  devicePixelRatioF, VIEW_DELAY_MS after the last change). Hover, colour limits and drawn profiles read the cells
  (`containing_cells`, the rule of line_profile); the title names the image's reduction (`field_title(...,
  reduction)`), the readout a display image's. The Results Field tab keeps `canvas_scene.display_grid`. Mesh lines are
  drawn per view too (`canvas_model.mesh_view`: lines at least MESH_LINE_MIN_PX logical pixels apart, a grey density
  shade for closer ones), never thinned (polar / spherical meshes excepted: GRID_LINES_MAX).
- Model descriptions are Markdown (`forms.MarkdownTextEdit`: QTextBrowser view / CommitTextEdit editor), always rendered
  through `forms.set_markdown` (never a bare `setMarkdown`: Qt's GitHub dialect strikes single '~' through, and
  descriptions write '~0.3 %' for "about"); a plain-text reader of one (tooltips) flattens it through
  `forms.markdown_plain_text`, never shows the raw markers.
- Examples menu (catalog: `app_state/examples.py`, re-exported by gui/examples; `MainWindow._populate_examples_menu`):
  menu path and title convention are written up in examples/README.md "Naming": change both together. The catalog reads raw JSON only, never load_model /
  validate (why: `ExampleCatalog.scan`). Menus are rebuilt on every aboutToShow and old submenus deleteLater'd
  (`QMenu.clear()` keeps addMenu's submenus).
- More windows = more processes, never more documents in one MainWindow: one window owns one document, one
  WorkerBridge and one worker session (`main_window.launch_window`; Duplicate: `window_copy_directory`). The GPU budget
  and the element-mesh and cuDSS ordering caches are per process, so two windows computing at once can run the later
  one out of memory. Windows share QSettings.
- Remembered between starts: only the recent models (`helpers.recent_files` / `set_recent_files`, QSettings
  'recent_files'); the Qt GUI has no theme choice (`app._force_light_theme`), the web GUI's theme is saved. Window size, dock layout, plot styles and the file-dialog folder start from their defaults every
  start (the folder: `helpers.remember_directory` for this process, else the newest recent model's folder, examples
  skipped); a new setting stays in memory unless the user asked for it to be kept. An opened example is a recent
  file too; `_open_recent` reopens an entry inside the examples folder (`app_state.examples.is_example_file`) as an
  untitled copy (`_open_example_copy`), never titled. A start without a model file or `--copy` reopens the newest
  recent model (`MainWindow.open_last_model`, as Open recent); New window (`--cascade`) starts from the template.
- PySide6 is imported before pyqtgraph (`gui/__init__`). `app.main` sets `imageAxisOrder='col-major'` (images are
  `[i, j]`) and the QSettings names, ini format and folder (local_data/settings) every bare `QSettings()` relies on.
- Views: defer rebuilds with `QTimer.singleShot(0)` and a pending flag; block an editor's signals before deleting it;
  mutate fns look nodes up by name; catch `helpers.USER_ERRORS` around user edits (`helpers.run_user_operation`; every
  panel's refused edit reaches `MainWindow._report_refused_edit`). File dialogs via `helpers.start_directory` /
  `remember_directory` / `ask_save_path`; Save run uses `helpers.ask_run_directory` (never a QFileDialog in save mode:
  it enters an existing folder typed as the name). `MainWindow._commit_pending_edit` clears focus before Build,
  Compute, saves and the discard prompt (an external rebuild drops uncommitted editor text). SettingsPanel rebuilds
  only on a node change, section 'all' or the cases of `_on_document_changed`, else refreshes in place: an edit outside
  'all' that changes a form's structure must select another node, and every editor a non-'all' edit can change needs a
  refresher.
- ModelDocument is `app_state.document` (gui/document only re-exports it; its rules: app_state sub file). Canvas and
  3D preview skip re-evaluating on 'model' / 'results' edits. On `replaced` views drop run data (canvas, ResultsPanel,
  mesh previews), and ResultsPanel advances the bridge generation. Its signals are plain `app_state.signals.Signal`s:
  a view or window that can be deleted before the document must disconnect its handlers (Qt no longer does it); a
  handler that edits the document defers with `QTimer.singleShot(0)`.
- Node paths: tree, forms and issue placement use the node constants and helpers of app_state/document (app_state
  sub file), never a local copy.
- Add physics menu (`app_state.tree._physics_menu`, rebuilt on every context menu; every tree menu is
  `app_state.tree.node_actions`, ModelTree only draws it): one submenu per
  `schema.PHYSICS_GROUPS` entry; misfits (`physics_type_misfit`, also a missing `solver_backend`) disabled under 'Not
  available in this model' with the reason as tooltip. Only the physics present restrict it: `add_physics` switches
  2D <-> 3D in the same edit when the picked space needs it.
- `solver_defaults.model_check` is the 'Override model checks' tick box of the Solvers node's defaults
  (`node_forms.MODEL_OVERRIDE`, both GUIs): a bool in the form, 'warning' / 'error' in the spec.
- Memory budget: `solver_defaults.memory_check` is edited only by the mesh form's 'Override memory warning' tick box
  (`mesh_form._MEMORY_OVERRIDE`), shown on the mesh the budget issue is reported at (`document.memory_verdict()`)
  while over a budget or overridden. Built element counts (previews, built meshes, the meshes a failed build kept)
  reach the estimates through `document.set_element_counts` (mesh_preview); it and a > 5 % budget change drop the
  cached `model_estimates` (memory, plain roles and every time estimate with it) and emit `issues_invalidated`, which
  SettingsPanel refreshes on. Over the budget on an element mesh not built yet is a warning (`Issue.awaits_mesh`):
  Compute goes through and the build decides on the built counts; on tensor meshes and built counts it is an error and
  Compute stays refused until the override is ticked or the model fits.
- Meshes (it must always be clear which mesh a physics uses): `MESHES_NODE` between Couplings and Solvers, one
  ('mesh', name) child per ModelSpec.meshes entry (rename / delete / move are 'all' edits; meshes[0] is the default, so
  `set_physics_mesh` stores '' for it and a move names the default mesh in the physics on it). Every view names and
  colours meshes through the mesh helpers (`app_state.mesh_texts`, re-exported by gui/helpers; `mesh_color`: by index
  in spec.meshes), never its own text.
  The mesh form addresses its MeshSpec by the form's node name inside every mutate (`_form_mesh`). Canvas
  `_active_mesh_name` = the shown field's mesh in the field view, else `document.mesh_of_node(current node)`, else the
  default; 'Show mesh' draws the document's current estimate (triangles: the built ones; after mesh refinement the
  last level's).
- Mesh refinement (StudySpec.adaptation): the results_spec stays the submitted spec (level 0 meshes); the last level's
  meshes exist only as summary 'convergence' adapted_meshes, so code showing the results' meshes takes them from there
  (`app_state.results_study.adapted_mesh_estimates` -> `canvas.set_results_meshes`; the web panel emits OS
  `results_meshes`). A run emits Built per level
  (`_refinement_level` counts them).
- Switch-on blockers (`settings_panel._adaptation_blocker`, app_state `estimation_blocker`) repeat validation's
  rules (`validate._check_adaptation` / `_check_estimation`): a new refusal there goes into the blocker too. The
  off-state groups re-check them in a refresher (a sweep or parity-sector edit only refreshes). AdaptationSpec.delta_s
  (scattering-parameter stop): a check box + number row; switching it changes the target choices (a 'None' target
  exists only with it), so it rebuilds, and switching it off with no target picks the first derived value; a model
  without derived values switches refinement on with delta_s alone. The Convergence tab shows the target columns only
  with a target and a delta S column / curve with delta_s.
- Parameter estimation: `ESTIMATION_NODE` exists only while the study has one (no rename / move; Delete switches it
  off, a 'study' edit). Validation reports its issues on ('study',) with messages starting 'estimation': match issues
  to nodes only through `document.issue_node_path`, which moves them to the node.
- Element meshes (`mesh_preview.ElementMeshStore`, a Qt wrapper of `app_state.mesh_store.ElementMeshStore`: rules
  there, the wrapper only adds the QTimer and Qt signals; triangles and tetrahedra): views draw `store.drawing(mesh)` (None
  once the document's `element_mesh_key` no longer matches: never stale elements), 'Show mesh' `store.built_drawing`
  (the mesh the fields live on). The worker keeps the last element mesh per name (`meshing.remember_element_meshes`
  in `BackendWorker._serve`), so a Build after a preview of the same key reuses it. The canvas field view stays a
  raster on every mesh kind (tripcolor only in exported figures).
- Solver fits: a solver type over the whole model goes through `document.solver_fits` (Add solver menu, `add_solver`'s
  automatic assignment, `_line_block_fits`); the physics form's Solver combo judges its one (physics, role) by
  `schema.solver_misfit` on the node values resolved for that role (`with_node_precision`). No third local rule.
  Machine availability (a package not installed, GPU-only on the cpu) is the SolverType's `unavailable_choices`: the
  node form greys those choices, the physics' Solver combo greys nodes set to one (`schema.unavailable_reason`), and
  Automatic labels name what 'auto' runs as here (`schema.expected_auto_choice`), never a local find_spec.
- New node kind: the node tables of app_state/document first (app_state sub file "Node tables").
- Canvas views follow the tree only: selecting Geometry / an object, Meshes / a mesh, or Results switches to that
  view (`canvas_model.selection_view`; Results waits for a field, `show_field` switches when one comes); canvas
  picks, other nodes, new fields and tool picks never switch it. Show geometry / mesh / results, Build mesh and the
  Results panel's Show / Draw line select the view's node (`ModelCanvas.show_view`, `canvas_model.view_node`). A
  tool works in its own view only (`canvas_edit.tool_view`: else refused with `tool_refusal`); MainWindow shows only
  that view's tool actions (`mode_changed`). When the view refits: `_reset_view_if_needed` over `canvas_model.fit_state` (a mode switch, a new field or another
  sweep value never refits). The canvas' evaluation, view rules, texts, colour scale and sweep rules are app_state's
  (`canvas_model`, `canvas_texts`, `canvas_field`, `canvas_sweep`; the browser canvas draws the same): a canvas rule
  changes there, the Qt modules only draw.
- Canvas sweep sliders: the canvas shows the model at `_shown_sweep_value()`; geometry, material preview, mesh
  estimate, element meshes (store calls take `estimates=`) and the status line then come from
  `document.at_sweep_values(pairs)` (`SweepValueEstimates`). View only: validation, Compute, forms and the 3D preview
  stay the document's.
- Canvas layout: the plot never changes size with the mode or its texts: a new canvas text line goes into the scroll
  box below the plot (banner, mesh badge, legend), never above or below it. The aspect is never locked (fits allow
  unequal scales, a wheel over an axis zooms that axis alone): code needing a pixel size takes both `viewPixelSize()`
  components.
- Canvas Export plot (`canvas.plot_panel`, `scene_export`) writes what was drawn: a new overlay item type needs a case
  in `plot_controls._scene_layers`, and a tick text / format that must match the file comes from the drawn ticks
  (`drawn_ticks`), never a second formatter. With the scale bar (default on) all axes are hidden, so nothing may rely
  on an axis being painted (its drawn_ticks are stale). The bar sits on the view box's `childrenBounds`: content items
  count for the bounds, overlays are added with ignoreBounds (as for the auto range).
- Canvas interaction: every new ScatterPlotItem overlay is a `canvas_common._PassiveScatter` (clicks pass through). An ROI commit
  keeps every param within half a pixel of its stored value (a drag never re-rounds what it did not move); new
  coordinates round via `_to_si`.
- Object multi-selection: `ModelDocument.geometry_group` (`toggle_geometry_group` / `select_geometry`, cleared by every
  `select`) is the one record; form and ROI stay the current node's, the tree stays SingleSelection
  (`_sync_current_item` marks the group). Hover highlight flows one way, panels -> canvas (`hover_entities`,
  `set_hover_node`), never from canvas hover.
- Canvas fields are display grids: `Session.display_field` reduces per pixel (viz.display_reduce, peak by default;
  `FieldData.native_shape` and `reduction` set; polar: peak-reduced images of the cells binned by their centres over the sector's box, NaN outside), so 'Export field data' refetches
  `Session.field(native=True)` while it still can (`_session_state_field`, worker idle); snapshots and live frames
  export resampled.
- Snapshots: every session snapshot read goes through `model.session.read_snapshot_field` (worker; kept solutions: model
  sub file "Snapshot solutions"), never `session.snapshots[i].fields`. Kept sweep values (SweepSpec.keep_fields: the
  Field tab's 'Sweep value' combo, `_kept_snapshots`) are host Snapshots read on the GUI thread, never through
  `bridge.call`, and keep no solutions. With SweepSpec.reuse_build a sweep emits one Built only: views must not
  assume one per value.
- GUI texts: shared wordings and formatters live in gui/forms (labels, `display_label`, `format_quantity`),
  `helpers.format_duration` and `app_state.tree.RESULT_SETTINGS_TIPS`: grep there before writing a local one.
  `display_label` turns ASCII 'lambda = <nm> nm' into 'λ = <nm> nm' for display only: match and write raw labels.
  Tooltips show `Param.tip` (else help) / `summary` (else description) through `forms.rich_tooltip` (Qt wraps only
  rich-text tooltips). Text a user may want to copy (hints, errors, issues, estimates, banners, notes) is a
  `forms.hint_label` / `error_label` / `wrapped_label` or wrapped in `forms.selectable` (it takes click focus, so a
  click on it commits a pending edit); form row labels and the status bar stay plain.
- Red marks go through `forms.mark_invalid`; combos are marked by palette, never a style sheet colour (Qt applies a
  style sheet `color` to the popup list in every colour group, so greyed-out entries turned red too).
- Colours, colour maps and drawing helpers are imported where they live (canvas `MATERIAL_COLORS` /
  `CATEGORY_COLORS` / `HIGHLIGHT_COLOR`, viz `DARK_CMAPS`, `viz.common`), never copied into another GUI module.
- Polar / spherical domains: the canvas keeps the drawing plane; everything mapping it to cells goes through
  `_EvaluatedModel.domain_map` (None on Cartesian): plane extent, faces (rays joined by `angle_wrap` are no faces: not
  drawn, labelled, picked or highlighted), inside test, outline, mesh view. `model.cells` is None there (no cell
  snapping or mesh readout).
- 3D models: z params show only in 3D or while set (so they can be cleared); a prism along x / y relabels params by
  model axis (`settings_panel._axis_params`), so an axis edit rebuilds the form. Front / Side views use scene
  coordinates (u, v) = (x, z) / (y, z) (`_EvaluatedModel.scene_axes`); outlines, hits and preview belong to one view
  (re-evaluated on a view or cut change); side views select and highlight only (no draw tools or ROIs). In the field
  view the shown field's plane rules (`canvas._field_view`): its View combo / cut spin ask ResultsPanel
  (`field_cut_requested`) and keep the shown cut until the fetched field arrives. Sheets (entity kind 'sheet') draw
  as outlines only (no fill, no material): a horizontal one in the Top-view layer holding its plane
  (`_absent_from_layer`), vertical ones as their cut segments; a cad_solid draws its gmsh bounding box.
- 3D preview (`preview_3d`): field cut planes come only through `ResultsPanel.fetch_cut_planes` from its own redraw,
  refetched on `ResultsPanel.field_view_changed` (every way the shown session field changes emits it).
- Mesh form (`mesh_form.MeshFormMixin`): its rows depend on kind, mesher, sweep_axis (`_tensor_graded`) and mode (`_set_mesh_mode` rewrites the
  sizes), so those edits rebuild; axis options are addressed by (index, axis), bands / segments by index
  (`_mesh_axis_at` / `_mesh_axis_item`: KeyError -> rebuild).
- Solve flow window (`solve_flow_view.py`): GUI thread, nothing run: it draws `model.solve_flow` from the document's
  cached estimates; measured values (`bridge.last_build_summary` / `last_study_summary`) only while
  `document.results_current(bridge.results_spec)` (the Results panel's out-of-date rule). A box's estimate and
  measured lines come from `app_state.flow_view.box_lines` alone, in the same terms (model sub file "Solve flow"), and are elided to the
  box: the tooltip repeats them in full, so a longer line needs no wider box. A physics with a solve method
  (`SolveFlow.method_of`, model sub file "Solve methods") shows its steps in the study boxes of that physics
  (sizes, work and the lifetime grid), a set-up box its "What is done here" list (`FlowStep.actions`); always above
  the box's own explanation and facts ("About this box"), and as one mesh-to-results list at the top of the overview.
  Study steps are not boxes and are not drawn: the work box names its step, and the overview lists them all. In the
  details HTML never put a table right after a list (Qt draws it over the list's text): text or a heading between. A Compute's results_spec is
  `with_gui_run_features` of the model, which results_current also accepts: a new GUI-only run change of the spec
  joins that comparison, or every result of such a run reads as out of date.
- App form (`app_form.AppWindow`, `python -m open_sol.gui --app MODEL`, `app._app_form`): its own process and
  WorkerBridge, no ModelDocument (the model is read once; edits belong in the editor). A run is `bridge.run` of
  `model.app.app_run_spec`, then on `study_finished` one `bridge.call` of `model.app_outputs.collect_app_outputs`
  writing PNGs into a fresh folder per run (the GUI thread only loads them as QPixmaps); the GUI thread itself calls
  only `model.app` (light). The form ignores bridge signals while it is not running a job of its own.
  With a layout the form is built from `model.app_layout.app_layout` (`_build` rebuilds the central widget after
  App > Edit layout saves; controls register a value getter in `_inputs`, outputs their labels in `_value_labels` /
  `_image_labels`, which `run` / `_show_outputs` read whatever the arrangement). Markdown blocks are
  QTextDocument Markdown through `forms.set_markdown`, shown as a rich-text QLabel (Qt 6 always has Markdown, so
  there is no plain-text fallback). Edit layout writes the whole spec back with `io.model_io.save_model` into the
  file the form opened (normalised JSON; a main window holding the same file does not notice) and is refused while
  a run is going.
