# open_sol/model — conventions & gotchas

Read the first section always, then those whose heading names the files you touch (`grep '^#'`). How one module works
is in its header and docstrings; here is only what spans files. "Not yet" lists are open work.

## Read always
- Geometry, meshing and estimate functions take the evaluated {name: float} parameters
  (`reference_parameters.model_parameters(spec)`, which leaves out a parameter without a value that only references
  read), never the spec's list; self-tests pass `{}` for parameter-free specs only.
- A loop over `spec.physics` that skips unregistered types (validate reports them) takes
  `schema.known_physics(spec, registry)`.
- analytic, app, geometry, validate, estimates, solve_flow and result_views run on the GUI thread: no cupy, no GPU
  query.
- A new spec field or Param that holds a name follows the renames: a 'ref' / 'names' Param through `_map_refs`, others
  in the matching `rename_*` of `spec.py`, app inputs, outputs and layout included. A deleted feature leaves a dangling
  'physics.feature' key, which validate reports.
- `schema.reference_names(spec, ref_kind)` is the one list of names a 'ref' / 'names' Param may hold; a new REF_KINDS
  entry also needs its `_map_refs` call.
- Labels are an interface: memory and time item labels, ledger owners (`ledger.track`), phase constants and counter
  paths are matched by the solve flow. A new or renamed one: section "Solve flow".
- An out-of-memory error is recognised by `gpu_memory.is_out_of_memory` alone (section "GPU OOM").

## Import contracts (`import_contracts`)
- A stale exception or importer pattern in `CONTRACTS` fails the check: delete it with the code it excused.
- Imports by `importlib.import_module` are invisible to the check.

## Registry, start models, describe (`schema`, `describe*`)
- Models to start from are files in `examples/`, never code. `describe_goals.START_EXAMPLES` is the one list of those
  shown first (Start here of the GUI, `describe examples`); the first of them opens at a first start. A model only a
  self-test needs is a plain builder in that selftests module.
- `describe()` must be deterministic: sorted sets, declared order, floats '%.6g', ASCII, no addresses or timestamps.
- Its hand-written tables are checked (`_table_problems` names the one a new key misses). Not checked: a new nested spec
  dataclass also goes in `spec._NESTED_FIELDS`, by which load builds it and every assignment is checked.
- Each rule lives in one help topic, others point to it. What every physics, feature, coupling and study entry shares
  lives once in the spec notes 'Physics, couplings and study'.
- Repeated help texts stay identical word for word: consecutive params then share one entry, and the reference prints a
  long text once.
- The command shows a text over `describe.SHORT_VIEW_CHARS` in its short view (`describe_brief`), which has to stay
  below that itself; Python `describe(topic)`, `--json`, `--out` and `--update-reference` always give the whole.
- A line of the results notes that starts with the name of a command, summary key or function is a part of its own
  (`describe results.summary_json.build`, `describe Results.field`): start new lines so (`describe_search._NOTE_PART`).
- describe shows a long description or help text as a list, an item per sentence and a sub-item per part between
  semicolons (`_listed_text`): give each column or setting its own part. The GUI shows the text as it is written.
- The description of a feature with a result names the series, columns or extra keys as they are spelled in the dict.
- A new kind of entry in `describe._reference` is found by a search only after an `_add_*` line in
  `describe_search._entries`. `SYNONYMS` holds only words that no text has; `SENSES` those that mean something else
  beside a certain word ('vortex lifetime'); `PURPOSES` leads a whole phrase to the topic that does it when its words
  are names of other things ('tolerances', 'yield').
- Photonic circuit files have the chapter 'circuits' (`describe_circuits`). One-word component names ('laser') and their
  parameters are no names of their own in `describe_search._names_of`: they would hide the model features.
- The everyday name of a device or process ('loudspeaker', 'battery') leads to the nearest examples and topics by
  `everyday_subjects.SUBJECTS`: a new example or feature that covers one better goes first in its row, and its sentence
  'No ... example' goes.
- A validate callback that warns "the value is 0 / both are equal: it does nothing" asks `varied_values.stays_idle` /
  `stays_equal` first: the value may be the first of a sweep or parameter study.
- The list at the head of plain `describe` (`describe_brief.WISHES`: what one wants -> the model entry that does it)
  holds what people otherwise write a script for. A new entry of that kind goes there, and the words people use for it
  into its help text.
- Which features belong together for a goal is a `GoalTable` a definition module registers (`register_goals`; chapter
  'goals', `describe_goals`). Names in its texts go in backticks: describe checks those against the parts of the goal. A
  search with none of the `subjects` of a table ranks its goals behind the best other hit. `Goal.examples`
  are the models to start from; one whose physics and study fit none of the steps fails describe.
- Topics `mesh.<kind>` are cut from the mesh chapter: a note of `_mesh_section` names its kinds, a param tells them by
  its visible_if; what neither says (outer_dx, axes, size_points, ...) is in `describe._MESH_FIELD_KINDS`.
- The Python tools (`describe_tools`) are read from the `__all__` and docstrings of the scripting packages by `ast`:
  never import them there. They have an index of their own and only add to an answer, so that they cannot displace a model
  feature. A new top-level package with an `__all__` goes into `SCRIPTING_PACKAGES` or `_PROGRAM_PACKAGES`. The first
  docstring sentence is what a search shows: say there what the tool is for, in the words of a user.
- In a search 'example(s)' is no text to find: it asks for the example models (`_MODEL_WORDS`). Other kind words
  (`_KIND_WORDS`) only rank their kind higher, since they are also ordinary words.
- `PhysicsType.automatic_results`: the result callback gets runtime and feature_spec None. A model feature of the same
  name wins. `FeatureType.listed` leaves one out of models it says nothing about (`Session.automatic_results`);
  sweeps keep those of kind 'table'. `describe_topics` and the 'features' of `describe` hold them too (key 'automatic').
- `Registry.register_shared_feature` is for a result computed only from other results of the run: no apply, no
  selection. The model holds it on one physics by convention only.
- A feature whose result only some study types fill declares `FeatureType.result_studies`: validate tells it (info), and
  `Session.feature_result` turns the error of its result callback into `ResultNotApplicable` in the others, with no
  warning. No text of its own per type, except `effect_elsewhere`: a port, load or probe that still acts in a study that
  does not fill its result says there what it does, else the info reads as if it did nothing. In the listed studies a
  missing result stays an error, so list every study that fills it (an optimization study counts as filling all).

## Expressions (`expressions`, `expression_derivatives`)
- `Expression.evaluate` is silent on invalid values and division by zero: whoever uses the values checks that they are
  finite (as `evaluate_scalar` and the builder's `_check_range` do).
- It refuses a complex result, so parameters, materials, features, derived values and curves are always real; complex
  numbers exist only inside one expression.
- A new function gets: its table with arity, a FUNCTION_DESCRIPTIONS entry, a rule in `DERIVATIVE_RULES` (else
  differentiating it raises), and `_REAL_ONLY_FUNCTIONS` if it takes real values only. It must act element by element.
- A new built-in unit makes the name reserved: a model that has a parameter of that name fails at the check, and
  `rename_parameter` renames such a parameter in every expression too. Its dimension goes into
  `app_state.parameter_units`.
- `gradient` and `cumtrapz` exist only in derived curves (`analytic.CURVE_FUNCTION_ARITY`): every place that compiles
  such an expression passes them as `functions=`, else they are unknown names.
- Which names an expression may use is in `describe('expressions')`, "Names available where". The rules behind it are
  `schema._number` (settings, features, materials), `analytic.curve_variables` (curves), `output_field_names` and
  `scalar_output_names` (derived values): validate, forms and evaluation call these, never a list of their own.
- Curve variables, input aliases, result samples and `Param.variables` (phi of a polar_curve) shadow parameters.
  `rename_parameter` skips the names that `ModelSpec._parameter_shadows` lists, so a new shadowing rule goes there.

## Schema (`schema` Params, value checks)
- Param min / max apply only to values that the parameters alone decide. The builder checks material properties of x, y,
  state or t under their region (`eval_field(bounds_param=)`, dynamic updates by device extremes read at
  `_check_dynamic_range` and once at the study end). Other field-dependent params are checked only for finite values.
- The extremes must keep NaN: a reduction that skips NaN would let a broken value pass.
- Param kind 'table' as a material property writes no array: the type's `create` reads `ctx.material_regions` (a
  region's mask lives until `release_caches`) and resolves the rows by `resolve_values` (magnetostatics `bh_curve`).
- Soft range of a Param (`soft_min` / `soft_max`, `soft_consequence`): the one way to refuse a computable value by
  default. `check_value` and `resolve_values` judge the hard limits only; validation judges numbers and parameter
  expressions, the builder what depends on x, y, state, t or a followed sweep value: its `_check_range` calls that
  pass `model_check`.
- A text with parameters inside (a 'str' Param that is no name, choice or free text) declares `Param.parameter_text`:
  'braces' (SPICE waveforms, harmonics), 'netlist' or 'expression'. That alone makes validation, sweeps, reused builds,
  renames and describe see them. Resolved values hold plain numbers; code that reads the raw feature params
  (estimates, validation before a build) puts them in itself: `braced_text.with_numbers`, for a circuit
  `circuit_feature.netlist_text`.
- An `optional_material_schema` array exists only when triggered: a solver asks `materials.property_names()` before it
  reads one.

## Overridable refusals (`core.model_check`, `solver_defaults.model_check`)
- Rules: header of `core.model_check`. Validation reports by `schema.refusal_issue`; solvers and features by
  `model_check_of(domain).refuse`.
- A second evaluation of a model already judged (estimates, the build after its validation) passes
  `reported_elsewhere()`, never STRICT: STRICT would undo the user's override.
- A refusal that validation and build both judge goes through `definition_helpers.build_refusal_issues`, else an
  overridden one is reported twice.

## Validation (`validate`)
- Whether two objects touch or overlap is asked of `shape_contact.contact_of` (every array copy by its own outline),
  never of bounding boxes; its 'unknown' goes into the message with the reason. Against an outer face boxes are exact.
- Validation never raises: an exception in a callback becomes an 'internal error in <owner>' Issue.
- A type's validate runs after the generic checks (unknown keys, visible param values, 'ref' / 'names' targets,
  selection kinds and counts, `requires_uniform_mesh`): do not repeat them. The ValidationContext helpers return None or
  [] for problems reported elsewhere.
- Two features on one place where only the last would act: a refusal naming both, what is dropped and the cure
  (`face_conflicts`; `holds=` marks held values, which replace others on object outlines too, `both=` says how the model
  gets both), never a warning. Regions painted in feature order (materials, media, initial values) are drawing and stay.
- `held_face_issues`: both act and a held value makes the load idle (a warning); `own_mirror_face_conflicts`: on a
  mirror plane (an error). A port or absorber under a hold gives wrong results, not idle ones: its physics refuses it.
- Model-wide material checks run once: `definition_helpers.reports_model_checks` (EM: the first physics of family 'em').
- A property that a present type drops, though it changes the physics, is declared in
  `PhysicsType.ignored_material_properties`; a type makes no such check of its own (`check_materials` is the one place).
- The opposite, a property a type reads that nothing sets, is a `schema.UnsetValue` in `PhysicsType.unset_values`
  (`unset_values` module; one message per physics and entry, materials grouped; `solved_only` for a damping that a
  background physics of the study does not read). Declare one only where the default is
  an assumption that changes the result (absorption: always a warning); a property without an entry is silent. Several
  physics that read one gap name a material once. An explicit 0 counts as set: never test the value for "set". Errors
  for values the type cannot run without stay in the type's validate.
- Messages name the offending value (`short_repr`) and the valid alternatives.
- Checks see the base parameter values only. `_check_sweep` repeats parameters, geometry, domain size, mesh and memory
  estimates per sweep value, nothing else.
- An error raised only because an optional package or program is missing here sets `Issue.missing_package`: selftest
  examples_validate then lists the file as not checked instead of failing.
- No refusal on estimated element counts: before the element mesh is built, a memory or solver-size refusal is a warning
  with `Issue.awaits_mesh`, so the GUI lets Compute through.
  - A type's callback just returns its size error. `_Validator._awaiting_mesh` asks it again on the smallest counts and
    downgrades what vanishes, so the text may vary with the counts in digits only, and the counts come from
    `vctx.mesh` / `vctx.meshes`.
  - Whoever calls validate and acts on an awaits_mesh warning must mesh (`built_mesh_estimates`) and validate again; the
    builder, api.check and `study_adaptation._next_level` do.
  - Refused on estimated counts all the same: a mesh that would not fit in the free RAM itself (`mesh_memory_problem`)
    and adaptation `max_cells`. MAX_MESH_CELLS holds for tensor grids only, whose counts are exact.
  - A mesh made before is judged on its own counts at any memory_check level: `built_mesh_estimates(cached_only=True)`
    reads the kept mesh or the gmsh cache on disk and never runs a mesher (`fem.gmsh3d.cached_meshes_only`).
- `schema.solver_backend` 'auto' says 'gpu' on cupy alone until some thread has asked `gpu_available` (worker start, api
  `_apply_backend`); before that a machine without a device looks like one with.
- Periodic sides (`periodic_sides`): a type with a periodic / Bloch pair whose holes or empty materials carry no
  unknowns sets `PhysicsType.solved_materials`, and `pairs_solved_sides=True` when an unknown at the hi side without a
  partner at the lo side stops its build (solids tie solid elements only: False). A pair that is not a plain shift goes
  to `side_mismatch` as a SymmetryMap with `periodic_axes`; slanted cells pass the shift. CAD solids at a side, 1D and
  polar domains are not compared.
- `periodic_shift` (slanted Bloch cells, `definition_periodic.periodic_shift_param` / `_issues` / `_of`): a type offers
  it only when every reader of its periods takes the lattice vectors (L_x, 0), (shift, L_y); else it has no such
  setting, which counts as shift 0, and `_requirements` refuses two shifts on one mesh. A new feature that reads a
  period of such a type converts or refuses.
- Memory issues name the solve flow's owners (`meshing.memory_by_owner` of `estimate.peak_items()` / `host_items`) and
  judge that same estimate: a second count of the model's memory drifts from the chart.

## Curves and derived values (`analytic`, `session.derived_value`)
- Analytic curves never touch a run: they are drawn over `built_parameters(spec, summary)`, sweep overlays over
  `parameters_with(spec, parameter, value)`.
- A line on an element mesh reads the solution at its own points (`Session.cut_line_profile`), never the picture that
  field() holds; the picture only where a saved run has no profile, and then the curve says so (`PICTURE_READ`).
- Snapshots hold only the mid-height cut, so validate refuses a line curve with both a plane and a snapshot, except on
  tetrahedra. The profile of a 3D segment, and on element meshes of every line curve, is stored per snapshot
  (`Snapshot.segments`): read it through `session.stored_line_profile` / `read_snapshot_line`, which check that it is
  the line and field asked for.
- Result curves: `analytic.result_curves` is the one rule from a result dict to curves (GUI tabs, curve files, sweeps).
  Its series names ('power', 'power_per_cw', the component) are keys of AnalyticCurveSpec.series: never rename them.
- `sweep_quantities` and `sweep_overlay_xy` are the one rule of what a sweep plots (GUI Sweep tab and api figures; api
  draws no 'final' / 'table' entries).
- Derived curves are computed from final results only, never per sweep value. Consumers pass `fetch(key)`.
- A derived value whose source has no '.' reads a derived curve (`is_curve_source`), so sweeps get it per value, unless
  that curve is one across the sweep.
- Values and curves across the sweep (`across_sweep`; source 'sweep', curve inputs 'sweep:NAME', and the values that
  read only such ones) stand in the same spec lists as the others. Whoever evaluates, lists or plots takes
  `spec.run_values()` / `run_curves()` or `across_values()` / `across_curves()`, never the whole list: a Session knows
  only its own point. All curves of a finished run: `across_sweep.curve_plots`.
  - They read the sweep table alone, so a saved run or a run of a study gives them again. Points that failed or did not
    converge are NaN in every series: a derivative never reaches across them, and the run says what else does.
- A new fit adds its names to FIT_QUANTITIES / PEAK_FIT_QUANTITIES only (`fit_quantities` serves validate, run and GUI).
- A new field operation goes into every `evaluate` of `field_access*` (tensor also per plane and over an interface) and
  into INTERFACE_OPERATIONS / RING_WEIGHTED_OPERATIONS where it applies. 'max' / 'min' set `extreme_position`.
- A derived value with `over_time` is the extreme, or the time a level is reached (`analytic.PASSAGES`), of the last
  time-dependent run (`Session.run_extremes`), whoever reads it; `derived_value(at_this_state=True)` is the value now.
  A new DerivedValueSpec field that changes the value joins `run_extremes.definition` and
  `results_field.derived_definition`.
- Units of derived values: `derived_units` is the one rule (the spec's `unit`, else that of a field, result or curve read
  unchanged, that of the time or x axis for PASSAGES, else none), never a guess from an expression.
  `derived_temperatures` names the absolute temperatures.
- A field of a derived value that holds an expression of samples or fields (`expression`, `by`) goes through
  `analytic.derived_names`, the renames of `spec` and `validate`: a new one needs all three.
- A derived value reads only those listed before it: whoever evaluates a list passes `earlier=`. A series keeps only
  values whose references are in the series too (`session.earlier_derived_names`).
- Operation 'expression' is branched in `Session.derived_value` before `evaluate`, so every consumer takes it. Figures
  of merit (stored energy, Purcell, n_eff) are recipes over the operations (help of DerivedValueSpec.expression), no
  code of their own.
- Curve errors all go through analytic. A new curve target kind or series rule changes both `feature_curve` and
  `feature_curve_samples` (they share `_axis_variables`).
- `tolerance` is judged by `analytic.misses_tolerance` alone, always on the largest error, never the rms; the
  entries of a run (`reference_check.comparison_entries`) serve its warning, `selftest --examples` and, for a GUI run,
  `session_warning`, which must read a line as `Results._line_profile` does: else a saved GUI run warns twice.
- A line curve is compared at the centres of the sampled cells (`line_cell_curve_values`), on element meshes at the
  sample points: half a cell of offset would cost about pi dx / lambda of a pulse peak.
- A line that ends on a material interface still samples one cell of the other side: example lines start a fraction of a
  cell off it.
- Derived values over the unfolded model: every access kind reduces the drawn selection plus its images by
  `FieldAccess._mirror_images` (core sub file "Mirror planes"). Each field read there needs a parity (renderer
  FieldInfo, else the type's state_fields entry); without one it raises.
- Ring angle of a derived value: `definition_helpers.ring_angle_conflict` is the one rule of Session (NaN and a warning)
  and validate (an error). A feature that lets two physics differ in azimuthal order joins `ORDER_SPLIT_READERS` only if
  no field passes between the orders.

## Interface samples (`interface_sampling`; selections of kind 'interface', 2D only)
- A derived value over exactly one interface selection reduces one-sided samples of the outline; the
  INTERFACE_VARIABLES then shadow parameters, and mirror images reflect the normals and tangents too.
- Line curves with `AnalyticCurveSpec.interface` go through `interface_line_profile` in api and GUI alike, on triangles
  through `cut_line_profile(side=)` (`nearest_outline` serves both). On polar
  windows every read takes the (r, angle) cells (`native_cells`); only saves of format 1 and snapshots above
  `STORED_MAPPED_CELLS` cells have just the image.
- A side thinner than about 4 cells has no usable samples (an error).

## Sensor figures (`definition_sensor`, numerics `core.sensor_noise`)
- They read spectra only as derived curves over 'Hz' and numbers as derived values. A result of another physics needs no
  code here, but x_unit 'Hz' and true `series_units`.
- `app_state.document.results_inputs` keeps the curves and values they read among the inputs of a run, so that an edit
  outdates the results: a new Param of such a feature that names a post-processing item joins it.

## Threshold switches (`definition_switch`, `switches`, `switch_run`; the tick loop: coupling sub file)
- `parameters` of a build is a `SwitchedParameters`: the factors of the switches stand beside the parameters and change
  in place. Never keep a copy of a factor: read `ctx.parameters[name]` at every use, or register a `refresh` with
  `BuildContext.follow_switches(names, physics names whose inputs it changes, refresh)`.
- Code that evaluates feature values outside a build (estimates, checks, forms) puts the switches in with
  `switches.with_switches`, else their names are unknown there. A sweep checks its values the same way.
- A value that a switch must reach needs `Param.time_dependent` or `follows_parameters` and an incremental setter;
  `sweep_reuse.refused_uses` refuses the uses fixed at build time, `builder._check_switched_values` what no setter took.
- A netlist names a switch in its own grammar (S ... CONTROL(name)): `spec.rename_switch` and `refused_uses` read it
  there. A new text that names switches joins both.

## Geometry (`geometry`, `curve_chords`)
Resolved objects against spec objects:
- Splines: the resolved values['points'] are the sampled polygon, the spec's points are values['control_points']. Code
  on polygons tests `kind in POLYGON_KINDS`, never == 'polygon'; code that moves an object moves the control points,
  array copies move both.
- Curves r(phi) (`polar_curve`): as splines, but the spec's formula has no control points (values['r'] is its text);
  code that moves one moves cx, cy. What both kinds share tests `SAMPLED_KINDS`.
- `curve_chords` places the chords of r(phi), and of a spline with a `tolerance`: equal distance from the curve, chord
  ends on corners, the same chords in every part that repeats (unequal dents would split and mix degenerate modes).
  Code must not take equal steps of phi or of the outline for granted. Resolved values['segments'] is the number made,
  not the one asked for. The area between curve and chords (`chord_area`) feeds the warning of resonance studies.
- Sampled curves have no curved elements: meshers see their chords, so `segments` sets the element size at the boundary.
  Not yet: canvas handles; the GUI draw tool makes a polygon.
- Polygons with rounded corners (`corner_radius`, `corner_radii`): the resolved values['points'] are the outline with
  chords on the arcs (masks, layouts), values['corner_points'] the vertices as drawn (`polygon_corners`; only there when
  a corner is round) and values['corner_radii'] one radius per vertex. True arcs come from `rounded_polygon_pieces` only:
  a mesher or exporter that can follow arcs asks it, code that moves or offsets a polygon changes all three.
- Polygon point tests: more than `_LOOPED_EDGES` edges take the sorted or counted route, bit-identical to the loop. A
  change of one is compared with the others on random, self-crossing and comb polygons in float32 and float64.
- Arrays: an array counts as a union (`UNION_KINDS`). `composite_inputs` of a resolved array gives its copies, of spec
  params only the base. Code that lists spec objects from the resolved dict skips the copies (`is_array_copy`).
- Copy values are base + i pitch as exact float sums, so copies written out by hand mesh identically. Not yet:
  `smallest_side` takes the whole box of an array for automatic sizes.
- Arrays of varying copies (`varied_array`): resolved as a 'union' (values['varied']) of shapes evaluated per copy index
  and named as array copies, so meshers, painters and exporters do not know the kind. Code that evaluates a setting of
  a spec object outside `resolve_geometry` takes `value_parameters` (parameters, i, j, k and the names of `define`), never
  the bare parameters. Text that holds expressions with names of its own is the Param kind 'definitions'; code that
  renames or searches parameters handles it beside the expression kinds.
- An input of a composite is selected as '<composite>.<part>' (`object_parts`; the outermost composite, then any object in
  it): its region as drawn, in every copy of an array, as an object drawn again there would be. The bare name stays an
  error, because it is most often a slip for the composite. `resolve_geometry` adds a union (array) per part that the
  spec names, meshers tag it (`tagged_objects`). Code that looks up spec objects by entity name goes through
  `drawn_object` (or takes the resolved shapes, which have the dotted names too), code that renames or hands over entities must map both sides.
- Printed shapes (kind 'printed', `lithography`): resolved as a 'union' of hidden shapes '<name>[k]', so meshers,
  painters and exporters do not know the kind. The mask shapes under it are left out of the resolved dict, because
  meshers read every shape in it: only drawing code asks `resolve_geometry(masks=True)`, and code that walks the spec
  must expect a name to be missing.
- `printed_region` puts straight sides back on lines parallel to their mask edge and aligns coordinates that agree to
  round-off (`_aligned`): without it walls carry tiny kinks, no mesh line snaps, and `polygon_booleans` refuses a later
  offset.
- A printed shape that ends at the domain edge is rounded there: draw it 3 blur lengths past.

Masks and paint order:
- Grid masks go through `rasterize_window`, never `rasterize` on full meshgrids. It tests only bounding boxes, so a new
  composite kind must keep them exact.
- Previews and coverage warnings use float64 centres, build masks float32 clamped ones: a cell exactly on a boundary can
  differ, also a prism end on a cell centre. Tests that compare them keep ends off the centres.
- `material_paint_order` / `paint_material_index` is the one painting order: later materials win whole cells, a
  selection with 'all' fills only free cells. Builder, preview, validation, estimates and symmetry check use it.
- Only properties that a material sets are written; which arrays that touches:
  `builder.merged_property_params` / `owned_property_writes` (shared with `Simulation.add_material`). Which property
  writes an array (eps_xx wins over eps_r): `schema.array_owner`.

### 3D prisms (`_section`, `_footprint`)
- Everything that needs a shape at a height calls `geometry._section(shape, z)`, the footprint `_footprint`, a vertical
  cut `vertical_section` / `section_mask`. So a new 3D kind or prism option extends `_section`, `surface_faces` and
  `contains_points_3d`, never a consumer; its solid for gmsh: "Tetrahedron meshes"; for export: "Fab layouts".
- A taper makes every z cell its own run (`cross_section_runs`). Only flat faces (`axis_parallel_faces`) snap to mesh
  lines; curved and tilted walls stay staircases on tensor meshes.

### CAD solids and sheets (tetrahedra only)
- open_sol knows only the bounding box of a `cad_solid`: previews, rasters, estimates and `contains_points_3d` see that
  box. Whether an element is inside comes from `tetrahedral_meshing.element_membership`, never from a point test. It
  cannot be an input of a composite.
- Resolving one runs a cached gmsh query, so such a model needs gmsh even to validate. values['file_stamp'] brings
  edits of the file into the element-mesh key.
- Relative paths start at `ModelSpec.source_folder`, a class attribute: `copy()` keeps it, `dataclasses.replace` and
  `from_dict` drop it. Code that rebuilds a spec carries it over.
- A 'boundary' feature with `FeatureType.surface_kinds` also takes lines (2D) and sheets (3D), on an outer face or inside:
  they stand in `selection.objects`, `ctx.boundary_edges` / `boundary_faces` return their facets. Element meshes only
  (validation refuses rectangular cells); named boundary selections do not hold them.
- A `sheet` has its own entity kind: no selection kind of its own, material, region or raster. Code that walks objects by entity
  kind skips it unless it draws it. Its refinements become SizedFaces (`meshing._sheet_sized_faces`), popped from the
  object sizes, whose rasters would test points in it.
- `validate._check_gmsh_only_object` mirrors the refusals of `tetrahedralize`: change both.

### Polar / spherical domains (`geometry.DomainMap`; core sub file "Coordinate metric")
- `DomainMap` is the one map between the drawing plane and the logical cells (on ValidationContext, MeshEstimate,
  BuildContext and Session; None on a Cartesian MeshEstimate).
- Masks test the mapped centres over the whole window (`rasterize_mapped`), never `rasterize_window` on logical centres.
- `material_preview` is index 0 outside the sector: shares and statistics count only pixels in `DomainMap.contains`.
- `BuildContext.point` maps; `line` and `rect` raise there.
- An `angle_wrap` joins the angle faces for outlines too: a neighbour stencil over a mask looks across the seam
  (`wrap_y` of `geometry.perimeter_mask` / `perimeter_weights`, the halo in `outline_pieces_of`). Test it by
  turning the object.
- `_mapped_plan` rounds widths to float32: compare edges to the float32 widths, not to the size (1e-8 off).

- A planar polar window can have padding (`_padded_mapped_widths`: PML rings outside x_hi, mirror ghost cells at the
  rays): read the drawn sector from `window_edges`, and map `Domain.mask_centres` (clamped), never all cell centres.
- `core.mirror.mirror_faces` is {} on a polar domain: a mirrored ray is only a boundary condition, nothing unfolds.

### Cylindrical (r, phi, z) sectors ('polar' with size_z, heat only)
- The DomainMap is the (r, phi) plane, z is unmapped, and the Domain3D has no padding. xy masks are full (nx, ny) mapped
  rasters per cross-section (`build_masks.SectorMasks`), never `rasterize_box` / `box_window` on the logical centres.
- x and y values of any 3D build come from `BuildContext.plane_coordinates`.
- Session cuts exist only at constant z. Not yet: the GUI (it draws the logical box), cuts at fixed phi.

### 1D models (`DomainMap(line=True)`)
- They run on the polar path. An object selects the cells whose centres lie on the x axis of the drawing: a circle about
  the origin is a shell, a rectangle across y = 0 a layer.
- Not yet: the GUI (`schema.type_spaces` ignores 1D), EM types other than em_fdfd_sphere.

## Fab layouts (`fab_layout`, `polygon_*`, `layout_*`, `process_stack`, `lithography`)
- `fab_layout` works on exact regions (`polygon_booleans`), never rasters. A new solid kind also extends
  `fab_layout._sliceable` / `_object_triangles`, else it is refused or drawn as a shell.
- Whatever an export skips or approximates goes into `Layout.notes`, which every front end shows.
- Not possible: 3D booleans. Spheres, tapered and x / y prisms are shells as drawn, refused inside an intersection or
  difference. A cad_solid is skipped with a note. Mapped domains and mirror faces on both sides of an axis are refused.
- `polygon_booleans` stitches on exact float equality: x positions on a slab line are snapped, and a new producer of
  trapezoids keeps the shared points of the slab lines (watertight STL). Outer loops run counter-clockwise, holes
  clockwise; writers of formats without holes use `hole_free_polygons`.
- Offsets in layout coordinates first, turning last: `polygon_booleans` refuses a turned box, whose edges miss the axes
  by round-off (`layout_lines`).
- Offset a region by `polygon_offset.offset_region`, never by `geometry._inward_mitres`, which knows a single polygon
  and no merging or vanishing details.
- `layout_rules.check_rules` expects united rings with the region on their left; a Layout made by hand with overlapping
  loops goes through `loops(boolean(...))` first.
- "Narrow" there means what `core.length_scale` measures, but a dent narrower than the limit counts however shallow, so
  outlines drawn as steps of a grid fail. A rule about drawn vertices (grid snapping) does not fit: unions add
  crossings.
- `layout_import`: a hole becomes a difference of polygons, never a keyhole polygon, whose doubled edges the meshers do
  not take. There is no mesh geometry kind: STL solids become z prisms, exact or in `slices` steps the caller asks for.
- `process_stack_model(layout, stack, base=)` is the one builder of a stack, without files: front ends, layout cells and
  layout cuts use it or its parts, never a second one.
- Paint order is per material in a model but per entry in a stack, so `_paint` may split a material ('silica_2'): code
  that looks for a stack's material by name must expect the suffix.
- Tilted walls are tapered prisms only where `polygon_offset.check_taper` passes, else `steps`. STL export refuses a
  tilted hole (a boolean of tapers); with `steps` it exports.
- `layout_cell`: the model's own `s_matrix` refers to the monitor planes (hence export False); only
  `CellModel.sparameters(results)` refers to the ports of the layout. It reads the text of
  `port_sweep3d.PortSweep3D.planes`: change both.
- The sign of a mode is fixed along the global axes, not along the port: the S matrix of a cell that is turned in a
  circuit can flip the sign of single ports, never |S|.

## Meshing: rules of all kinds (`meshing`, `mesh_refinement`)
- Per-physics meshes: a meshing entry takes a mesh name; None is `default_mesh_name`, the first used mesh. Sizes,
  requirements, fallback and padding come from the physics on that mesh only.
- A set dx is the smallest cell size in auto mode, and the dataclass default 20e-9 counts as set: an auto mesh that
  should follow the rule alone sets dx None (null in JSON).
- Several physics on a mesh need equal boundary configurations, else `_requirements` raises.
- The automatic wavelength rule takes the index at wavelength_min only, so metals mesh by skin depth.
- `MeshEstimate.uniform` judges the window, `ValidationContext.mesh_uniform` the full grid with PML.
- nonuniform and auto fall back to `Domain.uniform` when nothing asks for finer cells than the base size (`note` says
  why), and to the finest size when a feature `requires_uniform_mesh`.
- `MeshSpec.axes` are checked only by `_axis_plans`: validate reports their errors as 'mesh estimate failed'.
- An axis without band ends or custom edges is one segment, whose rescaling moves a band by up to half an outer cell.
- Element meshes: `meshing.element_mesh` makes and reuses them. A mesher input outside `element_mesh_key` must enter the
  key, else a stale mesh is reused.
- Reuse is on in the GUI worker, in `run_study` around loops and in `run_estimation`. It is off elsewhere, because a
  mesh kept from another self-test case would hide the mesher from the selftest cache.
- A size rule has a twin in the estimate, which decides memory, run time and MAX_MESH_CELLS: `triangle_sizing` /
  `tetrahedron_sizing` serve both; `size_density.raster_density` integrates the mesher's own `mesher_size_field` (no
  twin in 2D), every gmsh size field pairs with `size_density.tetrahedron_element_density`, the curved walls gmsh
  sizes by itself with `gmsh3d.wall_pieces` (from the outlines, never the voxels: pins are often thinner than one).
  Change both.
- Every size is floored at h_min (`meshing._smallest_size`): unset it is h_max / 100, or the smallest typed size
  (refinement, size point, face size) below that; set above a typed size it is an error. Automatic sizes (auto mode, a
  physics' edge sizes, the curvature rule) lower nothing: below it they stay at the floor, a refinement with a warning.
- Boundary layers: the estimate adds `boundary_layer_triangles` (the layers less what the size field counts in their
  place) and the thinnest layer as smallest size. A change of the row rule in `triangle_meshing._layered` changes both;
  `mesh_refinement` scales `first` like every size.

## Triangle meshes (MeshSpec kind 'triangles'; `triangle_meshing`; mesh data: fem sub file)
- `triangulate` tags elements by the build-mask rule (`element_masks`, bit-identical to rasterize): never a second point
  test.
- The builtin mesher also refines where no size asks for it: at gaps narrower than h (sharp thin plates) and outline
  pieces shorter than h. `narrow_features` counts these triangles, and whole rows of elements in gaps of about h.
- After a change of the mesher's refinement rule recalibrate TRIANGLE_FILL / TRIANGLE_EDGE_FILL and
  `narrow_features.FEATURE_GROWTH` (selftest mesh_triangle_estimate).
- `mirror_x` / `mirror_y` mesh half the window and reflect it. Material objects that are not symmetric only warn.

## Tetrahedron meshes (MeshSpec kind 'tetrahedra'; `tetrahedral_meshing`)
- `film_only`: `film_mesh` makes it for the check and the run alike (exact counts, kept in memory by `element_mesh_key`);
  a new mesh option must join `_film_solids`' refusals or `film_mesh`, never be ignored. Object sizes for
  `mesh_objects.misfits` are the volumes the faces enclose. Typed refinements act there in every mode (nothing graded
  has to stay uniform); on other uniform meshes they are ignored with a warning.
- `PhysicsType.film_edges` asks for small elements beside sharp edges of a `film_only` mesh; they join the mesh's key
  through the sizing. Volume meshes have no such thing: a check message there, never another mesh.
- `element_membership` is the one inclusion rule of the builder's object masks and of the mesh's `object_faces`.
- `mesh.shell_shares` say how much of an object the absorbing layer holds behind the window: elements there are not
  fitted to an object that ends at the window, so a thin one is lost or doubled (`make_domain` warns).
- An object is on the mesh by its element centroids, so one that no edge follows can vanish. `mesh_objects` refuses that
  in `make_domain` for triangles and tetrahedra: a new mesh kind needs its sizes in `meshed_sizes` and a remedy.
- `_solids` alone decides which primitives gmsh conforms to (the validate warnings read it): a new 3D kind or prism
  option adds its solid there and its twins in fem.gmsh3d, and is told to users in `schema.GMSH_SHAPES_TEXT` /
  `GMSH_SIZES_TEXT` only (help texts quote them).
- `check` starts gmsh (`gmsh_io.gmsh_start_problem`, once per process) only for a mesh with mesher gmsh.
- gmsh counts are estimates (volume fill + layers at every region face and curved wall: `_tetrahedron_estimate`);
  builtin and polar swept counts are exact, since mesher and estimate share `builtin_axis_edges` / `polar_sizing`.
- A physics whose unknowns live on part of the mesh scales its estimate by `material_elements` (elements per material by
  the builder's rule, exact once the mesh is built; solids: `definition_common.solid_share` with the ring of an elastic
  PML).
- A physics other than EM gets a PML ring by any boundary_config with npml_sides (`pml3d.PMLPadding`).
- Builtin: an unrefined film thinner than h_max / 4 keeps one face only: refine it to resolve both. Cells of a rounded
  segment may reach 1.5 x their target size.

### Swept prism layers (`MeshSpec.sweep_axis` 'z'; `swept_meshing`, fem `prism_layers`)
- The footprint goes through `triangle_meshing._plain_parts(size_field=)`: a change to the 2D mesher reaches swept
  meshes.
- With geometry_order 2 the walls of `tetrahedral_meshing.swept_solids` are bent, conforming primitives only: a new
  conforming footprint kind needs its curved surface in `_solids`. A polar grid is bent by its rings instead
  (`bent_polar_mesh`); `polar_fold_problem` judges one layer of it, exactly, for `check`.
- Boundary layers reach them through the footprint (x / y faces and objects); z faces take `face_sizes`.
- `polar_segments` > 0 replaces the footprint by a structured polar grid: code that reads the footprint as output of the
  triangle mesher (time estimate, GUI texts, em3d port rules) tests `sizing.polar_segments` too.
- The polar axis is always z through the window centre; only centred circles, ellipses, z cylinders and boxes that fill
  the window conform. A matching sliding_interface validates against `sizing.polar_centre` / `polar_segments`.

## Build (`builder`)
- Every step runs under `_issue_at(path)`, so an exception becomes an Issue at that node, and under
  `ledger.track(owner)` (nesting raises): a new step gets both. Untracked bytes land in 'other (untracked)'.
- Per-mesh contexts: the first mesh's context holds the others, the shared dict only weak references, so that a closed
  Session frees them without gc. A new holder of contexts keeps that direction. `for_physics` is the context of a
  physics (its own one where it keeps its own permittivity, `own_materials`), `context_of_mesh` that of the mesh.
- A mesh's material arrays are those of `meshing.mesh_material_types`, for the build and the estimate alike.
- A value of state names or t becomes a DynamicMaterialUpdate, ahead of the time updates and user couplings. CPU code
  that asks "is this property dynamic" calls `definition_helpers.dynamic_material_values` / `material_follows_state`.
- Feature values of t: the apply hands them to `BuildContext.follow_time`. A setter is cheap and incremental (it adds
  the change to its applied array or updates a face value in place) and allocates nothing per step.
- BuildContext masks (`object_window_mask`, `object_box_mask`, `perimeter_mask`, `perimeter_weights`) are cached and
  shared across features: never write into them, cupy does not protect them. `domain_mask` is fresh.
- A flux through the perimeter of an object takes `definition_helpers.perimeter_flux_weights(ctx, solver, objects)`;
  `ctx.perimeter_weights` alone lacks the (r, z) and polar face scales. Bare perimeter cells overcount a circle by 27 %.
- On 3D tensor meshes `perimeter_weights` is a `BoxValues` on the box of the union: read it on its box, never through a
  window-sized array. It reads the smoothed normal at the face, not at the cell centre, where a curved surface comes out
  5 % short at r = 6 cells. Cylindrical sectors refuse it.
- An outline ends where the object continues: a source on it carries nothing on a mirror plane. Rectangular perimeters
  leave the window sides out by themselves; on element meshes a new outline source takes
  `fem.object_surfaces.object_facets`.
- Conformal boundaries: one host `boundary_locator.geometry_locator(ctx)` per build. It tests float64 points, so a cell
  centre within float32 rounding of an edge may disagree with the build mask: callers then keep the staircase link.
- Conformal self-tests set tolerances below the staircase error, so that a silent fallback fails: keep it so.
- Subpixel smoothing: `subpixel_geometry` is backend neutral, so an array operation there must exist in numpy and cupy;
  `subpixel_memory_estimate` is rough and passes only because the arrays are small.
- Only cells that `edge_cells` finds from the outlines are sampled finely; every other cell takes one value. So a kind
  whose edge `geometry.outline` does not follow is smoothed wrongly without a word: a new kind gives its whole outline.
- The sample coordinates of padding cells repeat the outermost window centre, so an axis may step back there: `_paint`
  splits both axes into runs that do not decrease before it paints.
- A long build stage calls `core.build_progress.report(share done)` where it loops; the line in the log follows by
  itself. `core.build_progress` logs from a helper thread, so nothing in a log callback may touch the GPU.
- 3D faces treat interfaces as vertical within a layer (n_z only 0 or 1). Slanted walls have a true n_z only in the
  interface cells (`cells=True`), whose normal has an arbitrary sign per cell: use n_i n_j only.

### Build memory (ledger, `estimate_verdict`)
- The peak is read right only if `build_session` emptied the pool first and nothing calls `free_all_blocks` during the
  build.
- The record (`Session.build_memory`, summary.json, BuildFailed) is CPU data only, so that it can travel with an
  exception.
- A cpu build is judged against a range up to all host items: only an array that no item lists and that exceeds the
  unbuilt and library-held items is seen there.
- Judge estimators in a fresh process: a run beside open Results hides temporaries in stranded pool blocks and reads low
  (a build peak of -61 % instead of -12 %).

### GPU OOM
- `gpu_memory.is_out_of_memory` covers the cupy pool and the CUDA libraries, never a type or text match of your own; a
  host MemoryError is an ordinary failure.
- A handler that turns failures into NaN or warnings raises it again, except `Session.derived_values`, where the results
  of the run stay valid.
- `run_study` closes the session that ran out; memory is released before BuildFailed / StudyFailed is sent.

## Shared features (`definition_*.py`)
- A type takes these by their factories, never by a copy: resonance_monitor (declare a `ResonanceProbe`),
  periodic_condition, infinite_elements, bem_exterior, force_calculation, shape_region, the gas-film Params. What a type
  adds comes in as texts and hooks: these modules import no physics.
- Param names, choices and order are model JSON: a change in a factory reaches every type that uses it.
- Periodic conditions are applied at create, after the mirror faces and before anything reads ties or copy factors, so
  the feature's own apply is None. `periodic_conditions(ctx, physics_spec)` is the one build-time list; the force
  feature takes its sector copies from it.
- force_calculation: a type wraps its scalar_outputs with `with_force_scalars(own, dims)` and appends
  `force_scalars_help(dims)`. A type that runs in 2D and 3D (dims None) also sets
  `PhysicsType.scalar_outputs_dimensions`; scalar_outputs are read only by `schema.physics_scalar_outputs`.
- A feature that reports totals of its own implements `solver_hooks.ScalarFeature`; `Session._physics_scalars` merges
  them, so no solver class changes.
- Thin gaps (`stress_gaps`) are bound at the first evaluation, because a gap feature may be applied after the force.
- A body that crosses both cuts of a translation is an overridable refusal: the force is that of one period, the torque
  NaN.
- Time-stepped force types (`transient=True`): the solver needs `add_step_recorder` (record(solver) after each step
  whose fields are published, clear() in reset_records), the type its own memory_estimate and `force_time_items` in its
  time estimate.
- A solver with items in a turning rotor frame exposes `rotor_frame()`; `ForceTotal` turns the body to the lab and
  refuses one that is split across the frames.
- electrostatics_bem has no field beside a body: it takes Params and validation from `force_feature_type` but its own
  runtime (`physics/potential/forces_bem.py`). A change of `ForceTotal` does not reach it.

## Session reads (`session`, `field_access*`, `field_data`)
- FieldData, LineProfile and VolumeData take their info from `FieldAccess.field_info(physics, component)`, never from the
  renderer: it adds the scale of a shown mode. Displays write `FieldInfo.shown_unit`; `unit` stays the unit of the
  numbers. A study that shows solved modes passes `mode_shapes=True` to `_numbered_snapshots` or calls
  `Session.show_mode_of`; a new type with modes, or a new field of one, goes into `model.mode_scale`.
- Per-mesh Session: a read of a physics' fields enters through `_physics_view(physics)` (expressions:
  `_evaluation_view`), so that it acts on the mesh of that physics; then it delegates to `session.access`. A read across
  meshes asks the view of the SOURCE (`values_on_window`, `values_at`).
- A cache that spans meshes lives on the parent Session and is freed by `close` (as `_window_transfers`).
- Triangles: a physics' `fem_field` holds node means that mix both sides of an outline. Every number (derived values,
  raster samples, transfers) reads `one_sided_field` instead (renderer, else `fem_field`): go through
  `TriangleAccess.fem_field`. Only the display triangulation takes the node means (`drawn=True`): the page needs the
  same nodes for every field and frame. Tetrahedra: `renderer.sample` applies the own values; `lagrange_field` is the
  mixed field.
- `FieldData.active_triangles` comes from the physics' `field_elements(component)` (OutlineFieldsMixin: its void
  elements) within the elements of the field's dof map. A new triangle physics that can leave elements out gives one of
  them; without, the mask is None (not known).
- `Session.values_at(physics, field, points)` is the public point read on the physics' own mesh.
- `Session.close()` frees the GPU data without gc and leaves only snapshots, spec, registry and parameters. The
  Simulation it clears is dead: `core.solver_base.drop_attributes` empties its solvers, domains and mesh contexts,
  because reference cycles would keep their arrays until gc runs. A helper object that holds its solver and belongs to
  one session alone declares `one_session = True`; objects without it are left whole (results may share them).
- Any read of an emptied object raises `SessionClosedError`, also through `getattr(solver, name, default)` and
  `hasattr`. Code that goes on after the close keeps what it needs before it: the object a solve returned
  (`BucklingSolve`, a mode), not the solver. Such an object must not read its solver later. A self-test that goes on
  with the solver leaves the session open.
- Session lifetime: the leak warning of `release_session` compares counters of the whole process, so a Session that
  still lives reads as a leak (api `Results.close` skips the check then).
- 3D field access: every read takes its planes from `TensorAccess._plane_source` (the renderer's `device_plane`, else
  one volume per read), never a `device_field` per plane. A closed or loaded Results has no `field(plane=)`, only
  `snapshot_field(..., plane=)` on the nearest of `study.stored_cut_planes(session)`: `StudySpec.stored_cuts` and the
  cut of a window one cell thick (`field_data.layer_axis`, which the memory counts of the snapshots read too).
- `FieldInfo.requires_study` fields stay in `output_fields`: code that lists readable fields takes
  `Session.available_fields`. The value may be a tuple of studies: test by `required_studies` / `available_in`.
- Analysis values vs display images: a peak or mean image is an envelope, not values.
  - Display code takes `field_data.display_data`, analysis code `analysis_data`, which raises on a reduced image. A new
    producer or reader picks one of the two, never `.values` of whatever arrives. Live frames are display data only.
  - A `display` of finer samples (tetrahedra, `StudySpec.cut_samples`) has reduction None: `finer_picture`. Only such
    images may be combined linearly (Re / Im pages, parity sectors).
  - `Session.stored_field` is the one snapshot read: cells or cell samples, with the image in `FieldData.display`. Keep
    its sampling rule (`TensorAccess._sample_indices`) bit-identical, so that old and new saves agree.
- Polar / spherical fields (`mapped_fields.MappedFieldData`) keep the window cells; `.values` and `.display` are
  painted when read.
  - The pictures are shared and read-only, and forgotten when many are painted: read `.values` once, not in a loop.
  - Change such a field through `relabelled`, `without_display` or `blank`: `dataclasses.replace` works, but gives a
    plain FieldData with a painted picture. Sizes come from `stored_bytes`, never `values.nbytes`.
- Display reduction (`viz.display_reduce`, which never imports model):
  - The mode follows from the field (`default_reduction`): change the default there, never per caller.
  - cupy's `ufunc.reduceat` can only add: no `np.maximum.reduceat` on device arrays. No host read inside a reduction.
  - Its device temporaries (`reduction_temporaries`) are booked by `meshing._display_read_elements`; 'mean' needs 3 to 4
    times the plane and is not booked.
- `Session.feature_result` (and `study_sectors._combined_results`) hands out plain numbers in place of numpy scalars
  (`result_views.plain_scalars`): a feature need not convert its rows, code that calls a result callback itself must.

## Worker (`worker`; GUI side: app_state sub file "Worker jobs")
- The worker is the only thread of the GUI process that touches cupy or a Session; its events carry CPU data.
- Each job ends with exactly one final event (Built / BuildFailed, StudyFinished / StudyFailed); a sweep may send Built
  or BuildFailed per value before it.
- Progress, LiveFrame, LiveResults and MemoryStatus are latest-value slots: some are never seen. The rest is queued.
- LiveResults series above 4000 samples are min / max per bin (`decimation_stride` > 1): never FFT them.

## Studies: rules of all (`study`, `solver_hooks`)
- The log line of an eigen solve is its `summary()`: the result, short, ending with `core.run_log.modes_text`. Unknowns,
  times, memory and counts go into `solver_summary()`, a second line marked '<name>: solver: '.
- Study catalogue: `study.register` registers the four basic studies, then the `study_*.py` modules. frequency_domain
  scans wavelengths, frequency_response frequencies in Hz.
- `run_study` never raises for a failed run and returns the last Session that is still alive. A failed sweep value is
  listed in the table's `failed`, the status stays 'completed' (api: 'partial', CLI exit 1).
- Study loops of several builds: every item goes through `study._build_and_run`, one `_collect_baseline` around the
  whole loop (never nested), sweep tables through `_SweepTable`. A new loop uses them, never a copy. A sweep and the
  sweep in each run of a parameter study share `_sweep_points`; `run_inner_sweep` returns what `_build_and_run` does.
- Cases beside each other (`parallel_cases`, `RunControl.jobs`, cpu): a loop over independent cases asks
  `cases.take(index, session)` first and builds and logs through `cases.build` / `cases.emit`.
  - A new setting that makes a case need the one before must be named in `parallel_cases.serial_reason`: nothing else
    notices that the results are wrong.
  - Which process computes a case, and when, follows the wall time: nothing that a case leaves behind in its process (a
    cache, a loaded library, a kept factor analysis) may change the digits of the next.
  - What is logged once per study asks `warning_log.first(key)`, never a set of its own: cases log out of turn.
  - `SentCase` is pickled: no session, solver or cupy array in a summary, a failure or a kept snapshot.
- Time loops run chunks of ~0.1 s wall time, for progress, live view and cancel only. An end criterion is tested at
  ticks of the model: a pulse by `_PulseClock`, a rule of a solver by `runner.advance(until=)` (host-only, every tick).
- Loops that stop on a cancel between items test `control.checkpoint_cancelled(service)`.
- Timing: such a loop sums ticks, seconds and time_check by `study.summed_runs`; `run_study` sums the builds
  (`build_seconds_total`). Otherwise the time split shows the last run only.
- A result pass after the study but inside the loop is timed into `results_seconds` (hand the summary to
  `_feature_results`), else it counts as 'other'.
- Whoever computes the final results of a session calls `study.tell_result_warnings` after them (sweep values, sectors,
  api, GUI): it also logs `runtime_warnings` that came after the study's last check, and as
  info a solver's `runtime_notes` (a property about the state shown now).
- What a sign or size of Q means is said once per run by `study._log_eigen_solve` (`growing_modes`, `solvers.rounding`):
  an eigen solver puts no line of its own about growing modes into info['warnings'].
- `FieldAccess.field_range` reads the elements that hold a field; a statistic of the default cut alone is 0 or empty
  where that cut misses the object. A new grid kind or part-of-domain renderer must serve it.
- A study-specific record of the summary reaches summary.json only through api `_STUDY_SUMMARY_KEYS`.
- Progress stages: a run creates one `study._StageProgress` with the stages it has and hands `stage_emit(name)` to each
  as its `emit`, else the bar restarts at 0. A stage emits its own fraction 0 to 1, never decreasing, and names the
  physics (`_physics_text`). A new study sets `tick_unit`.
- `Progress.counted` only for equal pieces of the whole run whose number is known beforehand: the terminal measures the
  time left from it (`api.time_left`). A loop that repeats such a study an unknown number of times clears it.
- Progress times and rates come from `study.run_clock()`, which leaves pauses out, never from `time.perf_counter()`;
  only wall_time in the summary is the wall clock.
- `study.measured_phase(session, physics, phase)` records the memory of a hook call under the phase constant that its
  estimator books. That estimate holds only the arrays of the call. Each start returns the pool's cached blocks: keep it
  out of loops over steps or solves. The optomechanics study is not wrapped.
- Snapshot lists: code that rebuilds one (sectors, levels, a failed last value) sets `summary['live_snapshot']` anew
  (`live_snapshot_index`).
- Snapshot solutions (`RunControl.keep_solutions`, GUI runs only):
  - A study that selects a kept solution (mode, resonance, frequency, channel) passes `selections` to `record` and
    selects through `study._select`; one that solves a physics again after a snapshot leaves it out of
    `recorder.fixed_physics`.
  - Solutions never leave the session: snapshots copied out of it lose them.
- `StudySpec.stored_fields` [] stores every available field: a new renderer field must be readable after every solve of
  the studies its `requires_study` allows, else each default run of the type fails at its first snapshot. A costly one
  is `on_request`.
- Derived series are in summary.json, not in results.npz.
- GUI run features (`FeatureType.gui_run_studies`): a GUI Compute and `api.run(html=)` / `run --html` add them
  (`schema.with_gui_run_features`), any other headless run has no such result. The tuple mirrors the validate rule of the feature, else a GUI Compute fails at a
  feature that the tree does not show.

### Conservation checks (`conservation`)
- A residual is imbalance over gross throughput, never over net totals, which cancel in a flow through the model.
- A new check is an entry of CHECKS. A failure threshold stays far above solver precision, and is None where a correct
  model can exceed it, because it turns the run 'failed'.
- NaN passes every `>`: a residual that is not finite is a failed check, never a compared one.
- A configuration that a check cannot judge returns {check, skipped: reason}, never a guess. A check that raises is
  skipped with a warning: it is dead, not passed. A record that cannot be judged (its name is not in CHECKS) is an
  error line of its own, the other checks go on.
- Result checks go by content (`s_matrix_*`, `fraction_*` series, a `q_factor` column, current / charge columns,
  `uncertainty_margin`): a new result that uses these names is checked too.
- Open: the balances of the solvers cover the last build only, so of a sweep only its last value.

### Stationary fixed point (`solve_stationary`, also the background step of other studies)
- With a loop-back coupling sweep 1 never counts as converged: it solved with slots from before the solve, and a stale
  fixed point then shows a change of 0.
- A change that is not finite raises, since NaN compares False.
- A loop-back update of a kind whose target can become insensitive to it (a material value) sets
  `judged_at_convergence`: it can be wrong by decades while the primary fields stand still.
- A loop that does not converge stays 'completed' (`fixed_point`, sweep table `converged`).
- Warm starts compare every mesh (`study._mesh_key`).

### Background studies (`StudyType.background_study` 'stationary')
- A new one starts from `_solver_roles` (solved = solvers with its Protocol, the rest needs dt_limit inf) and
  `_background_stage`.
- Nothing may read a physics that the study solves (`_check_background_study`), except by `coupled_points`,
  `solution_feedback` or `joint_modes`.
- `StudySpec.solved_physics`: the run side (`_selected_physics`, `optomechanical_roles`) and validate
  (`_solved_by_study`) must read the list alike. A type whose rules depend on it asks `spec.study.solves(name)`.
- Prestress: a study that eigen- or harmonic-solves solids calls `study._solve_static_states` right after its
  background stage; with_loads is False only in frequency_response, whose loads are the drive.
- `solution_feedback`: only for a study whose solve ends in ONE operating point, never for wavelengths, modes or
  resonances. Couplings that read the solved physics are then unrelaxed inputs of the background stage and
  `_feedback_rounds` alternates; a DynamicMaterialUpdate never is such a coupling. The monitor's copies are the run item
  `meshing._feedback_copy_count`: change both.
- A SlotSum that mixes solved and background sources is a feedback coupling as a whole: its background part too is then
  refreshed only before each background sweep.
- `joint_modes` (`JointModeSolver`): the only couplings between two physics that an eigenfrequency, optomechanics or
  quantum_noise study solves. `joint_order` puts the source first, `join_modes` hands its modes over right before the
  target's solve. The runner coupling carries the attribute too. The coupling type refuses every other study.
- After joining, the source's own modes are no modes of the system: whatever collects modes leaves out
  `study.joint_sources`.

### Frequency domain and response (`study`, `study_frequency_response`)
- A time-stepped background physics needs `attach_harmonic`; `_run_harmonic_pulse` steps only those, never by
  `runner.advance`, which would step the background too.
- Coupled wavelength scan (`coupled_points`): chosen when a coupling or material update reads a harmonic physics.
  Nothing is reset between wavelengths, so the list order is the scan direction. A solver needs a settable `omega`. It
  refuses sweep_method 'reduced', because the materials change per wavelength.
- Reduced wavelength sweep: every basis starts before the line-block plans and is finished in the same finally.
- The setting `snapshots` of frequency_response gates only the recorder: a new output per frequency belongs in the
  solver's records, never in snapshots.
- `publish_frequency_response()` runs after every sweep with a solved frequency, also after a cancel, before the 'last'
  snapshot.
- Window around a resonance (`resonance_window`, `frequency_range` 'resonance'; also quantum_noise and, as detunings
  from it, nonlinear_vibration: `detuned_range`): the range is
  unknown before the run, `study_frequencies` gives [] and `study_frequency_band` None. A check that needs frequencies
  skips it. A type joins by the `ResonanceWindowSolver` hooks and `PhysicsType.resonance_window_grids`; its search must
  use the static state of the drive and leave no resonance behind. `followed_modes` (one dict per run_study, handed to
  every session) keeps the followed shape from sweep value to sweep value.
- `resonance_follow` (eigenfrequency, `follow_resonance`) follows by the same shapes and keeps its track in
  `followed_modes` too. It never reorders the resonances: loss budgets and other lists are aligned with them by index.
  `Session.sweep_point` is set by `_run_sweep` alone; without it nothing is followed.
- A resonance_table result holds `list(solve.info['warnings'])` as 'warnings' (each family builds its own table).
- Physics drives (`PhysicsDriveSolver`): bound after the background stage and the static states, before
  `reset_frequency_response`. The hook leaves the background physics as it is, since snapshots and results read it
  later: extra solves go through `solve_moved_beam`. A new drive feature joins
  `definition_helpers.PHYSICS_DRIVE_FEATURES` (solve flow).
- `ModalNonlinearitySolver` (eigenfrequency) must leave the shown resonance and solution as they are; a new feature
  joins `MODAL_NONLINEARITY_FEATURES`. The same holds for `DispersionSweepSolver` (`DISPERSION_SWEEP_FEATURES`).

### Studies along a path or a period (`study_buckling`, `study_pull_in`, `study_load_path`, ...)
- Buckling and load path solve their static state inside the hook: no `_solve_static_states` call.
- Nonlinear vibration: rows are states, not frequencies; nothing keyed by the frequency (probe and port records, windows,
  reduced sweeps) may be fed from it. The snapshot number counts pictures, the label names the row of the table.
- Pull-in: the solid's hook solves the electrostatics itself, so the study takes the names in the curve's `moved` out of
  `recorder.fixed_physics`. A hook that solves a background physics again must report it the same way.
- Periodic steady state: a type with `steps_in_time` True is not stepped here. `HARMONIC_CHOICES` / `SOLVER_OPTIONS`
  repeat names of physics/magnetic (model/ imports no physics): change both. `definition_periodic.is_periodic_study` is
  in physics/magnetic, not in model.definition_periodic.
- Port sweep: its stop rule is that of `study._run_harmonic_pulse`: change both. The physics prices the steps of all
  pulses itself, since `time_estimate._with_study_steps` knows no step count for this study.

### Time-dependent start
- `_run_time_dependent` calls `runner.start(show)` before the snapshot at t0 and the first tick (rules: coupling sub
  file, "Start of a run"), and before that `_solve_steady_start`. A script that only calls `advance` gets the first.
- Stages (`time_stages`): whoever needs the steps or the length of a time-dependent run takes the resolved settings:
  'duration' there is the sum of the stages (`Param.derives`), steps are `planned_steps` / `step_duration`, never
  duration / time_step of the raw settings.
- Corners in time (`time_corners`): `interpolate` and `temperature_cycle` of `core.piecewise_linear` tell their corners.
  A solver that divides its steps there takes `feature_corners` and sets `PhysicsType.meets_corners`; the others get an
  info where a corner falls inside a step. A new waveform function of expressions joins PIECEWISE_LINEAR.
- Derived series at t0: only `session.ScalarNotReported` is quiet there. A solver without a value yet leaves the key out
  of `scalars()`; a NaN or another exception is reported as a failure.

## Reused sweep builds (`SweepSpec.reuse_build`, `sweep_reuse`)
- `reuse_issues` is the one list of what refuses it; `_run_sweep` fails a refused spec through `_fail_sweep_setup`.
- A study whose run cannot be repeated on a kept build joins `REUSE_REFUSED_STUDIES`.
- What follows the sweep: a feature value or physics setting flagged `Param.follows_parameters`, or a material value
  that `_material_follows` accepts. An EM type is repainted only with `PhysicsType.rereads_materials`: set it where
  every solve reads the arrays afresh, ports and subpixel averages included. A feature that writes the permittivity of
  its cells sets `FeatureType.writes_materials`.
- The apply (or create) of a flagged value sets the build value first, then calls `BuildContext.follow_parameters`
  (mechanics: `follow_load`, `follow_held_values`). Followers keep host data only.
- `follow_parameters` returns whether the value really follows this sweep.
- Validation: a physics with a following setting that the sweep reaches has its `validate` called at every value
  (`_followed_setting_problem`); the run does so too, with the validates of its features and the library data check,
  and folds what they repeat with other numbers into one line (`validate.KeptBuildChecks`, `repeated_warnings`): a
  validate must be right for other parameters than the built ones. Feature values are not checked against
  their range per value (materials are): flag only unbounded params, or check the bounds in the setter, whose
  ValueError fails that value.
- `check` only suggests reuse_build (`reuse_suggestion`); a run never switches it on.
- `state_dependent` on a material property promises that the solver reads the array again on `materials_changed`. A
  coupling that keeps such an array names it in `CouplingType.kept_material_arrays`.
- The build is kept only if every physics is a `RerunSolver`, every live value found a follower (`unfollowed_values`
  matches the raw spec dict by identity: never pass a copy) and no repaint would overwrite a design region
  (`design_repaints`). Otherwise each value is built, and the log says so.
- A solver that cannot rerun in some models gives `rerun_refusal()`; one whose materials keep what a coupling wrote
  sets `rerun_refuses_loops` (`refused_reruns`). Both build every value with a log line, they never fail.
- Per later value: take the kept snapshots, `study._take_values`, `_run_built`. A failed run
  drops the build, the next value builds anew.
- A custom build callback accepts and passes on `**options` (`live_parameters`), as api's `_BuildRecorder` does.
- The build sees only the spec of one value (study.sweep None): an estimator asks `definition_helpers.reused_sweep`,
  never `study.sweep`.
- The build judges the memory at the first value only: where a later one needs more (the complex pencil of k != 0), the
  estimator counts that one (`definition_helpers.bloch_memory_settings`).
- A repainted coefficient of the operator is assembled and set up inside the run: memory estimators book these phases
  when `definition_helpers.material_follows_sweep` says so (potential and heat do; the others still only for
  materials that follow a state).

### Peak search (`peak_search`, `SweepSpec.peak_value`; scripts: `api/peaks`)
- `PeakSearch` (ask / tell / record) is the one search for a resonance over a parameter; it knows no model. A study that
  needs one (a retuned optimisation) drives it itself and keeps its `PeakError`: a peak is never a guess.
- `analytic.fano_fit` is the one line fit with background. A line that one sample alone shows is no line there.
- In a sweep the values come from a generator (`study._SweepPeak`): nothing in `_run_sweep` may ask for their number
  beforehand. The failure of a search ends the run as 'partial' with its message, the table stays.
- The samples of the table are in the order of the runs, not ascending.

### Continued sweeps (`sweep_continue.py`, SweepSpec.continue_previous)
- Every value is a build of its own that takes the last state (`ContinuedSweepSolver`); a type that can says so with
  `PhysicsType.continues_sweep`. Geometry, mesh and materials may not follow the parameter.
- Two results at the same value are two results. The table carries 'continued': True; whatever draws or stores over
  the parameter keeps the row order then ('ordered' of an xy), and looks values up by index, never by value.
- A failed value breaks the branch: the later ones are recorded as failed too, never started from the undeformed shape.

## Parity sectors (`study_sectors`, setting `study._PARITY_SECTORS_PARAM`)
- `run_study` dispatches to them before the sweep. The merge assumes a linear model; enabled couplings only warn.
- The model's own signs run last, so the live session and plain feature results are those of the last sector.
- The summary's `derived` holds the combined values, NaN for an eigen study or a missing sector. Values per sector and
  combined feature results are in summary `parity_sectors` alone.
- Open: the GUI unfolds by the user's spec, wrong when physics disagree on the sign of a face.

## Mesh refinement levels (`study_adaptation`, `mesh_refinement`)
- Level 0 is the user's spec: its failure fails the study. When a later level fails, the previous one is run again,
  because its session was closed before the build (the GPU never holds two levels).
- 'adaptive' makes a tensor mesh nonuniform and adds `snap_refinements`, else grading moves object faces off the cell
  edges. A mesh that must stay uniform raises, which ends the loop as 'failed'.
- Take window shapes for indicators from the level's `estimate_mesh`, never from the Session, and counts of element
  meshes from the built mesh (`_built_counts`).
- Indicators: the solver's `ErrorIndicatorSolver` hook, else `core.error_indicators` on `PhysicsType.indicator_fields`
  (tensor meshes only). A 3D tensor heat or diffusion physics has none: it warns and does not steer.
- Known gap: the jump at the outline of an FDFD TFSF plane wave is flagged as error.
- A band refines whole slabs: a coarse 3D grid (below about 15 cells per axis) grows by more than `growth` even for one
  marked cell.

## Parameter estimation, studies and surrogates (`study_estimation`, `study_sampling`, `surrogate*`)
- `resolve_estimation` and `resolve_parameter_study` are the one rule set of validate and run. validate imports the
  former inside `_check_estimation`, so that only such models depend on it in the selftest cache.
- Not yet: parameters that only derived values read still cost a build and run each.
- The nominal value of a varied parameter is its value in the model and its expression is replaced per run: a varied
  parameter that depends on another varied one loses that link (a warning).
- A study with a sweep in every run: table, limits and statistics hold the values across the sweep only
  (`spec.across_values`). The runs go to the processes of --jobs whole; nothing (build, warm start) passes from one run
  to the next. Report `sweeps` holds the sweep tables of the kept runs without their feature results.
- Correlations and 'k sigma' are meant for the normal scores behind the parameters: only `Marginal.values` turns a score
  into a value.
- Failed or unconverged runs stay in the table, enter no statistic and count as outside the limits (`yield_record`).
- Warm starts come from the nominal run, never from the previous sample. Records per run stay O(1): a study can have
  thousands of runs. Stored fields are kept of at most `kept_fields.KEPT_RUNS` of them (`kept_run_indices`): index
  `case_snapshots` by run, where a run without fields holds an empty list.
- Surrogates: a value crosses between parameter units, scaled coordinates and the standardised or log result only by
  `Surrogate.scaled` and `_Output.modelled` / `limits` / `physical`.
- `extrapolated` tests the range of the runs behind that result, not the search box.
- Whatever needs y^T Q y or Q y takes `surrogate._whitened_fit`: R^-1 y minus a trend cancels, and swamps results that
  the trend fits exactly.
- `optimize_parameters` and `optimize_function` (api/surrogates.py) share the loop `_optimize`; both write the record of
  a parameter study, which `surrogate_from_report` and `start=` read.
- Yield and Sobol indices refuse a poor Q^2; the search does not, since its first fits are poor by nature. Imputed
  values of failed and pending runs live only inside one proposal, never in the kept runs.

## Optimization (`study_optimization`, `volume_limit`, `definition_shape`)
- Any physics with `AdjointSolver` joins. `eps_sensitivity().cell_gradients` names the material arrays that the regions
  write, whatever the property (heat k_xx, potential sigma_dc_*). A new one sets `objective_unit`.
- Robust runs solve 3 scenarios per evaluation, the nominal one last. `optimization_evaluations` already holds that
  factor: a recipe never multiplies it itself.
- `_DesignProblem.evaluate` returns ln J with objective_scale log: everything shown or stored goes through
  `problem.reported`, and the optimisers take `scale` / `log_start`.
- retune: the gradient is right only at the peak (or a window edge) of the J of that physics, scenario by scenario, so
  nothing may be added to J that depends on the wavelength after `solve_at_resonance`. material_cost does not.
- J of a retuned design depends on which peak it follows: an evaluation starts from `_peaks_to_follow`, so that trials
  of one line search stay on one peak. A tuned design takes many driven solves and one adjoint solve: run-time recipes
  ask `em.memory_estimates.tuned_solves`.
- q_limit changes the solver (`set_loss_tangent`), which outlives the run: every exit takes it out again.
- `material_cost` (DesignRegion.cost_terms) enters J and its gradient in the study, never in a physics'
  `eps_sensitivity`.
- `PulsedDesignSolver` (em_fdtd_3d): a cancel can come inside an evaluation, and `_DesignProblem.restore_last` puts the
  last solved densities back. It follows its own regions only: another physics' region on its mesh is refused.
- `DesignFollowingSolver` (em_eme_3d) takes dJ/d eps only where the design lies: the study gives it the regions of other
  physics on its mesh by `follow_design` before the first solve.
- Minimum width / gap (`_LengthScalePhase`) solves the finished design once as nominal, also in a robust run: that J is
  not the robust J. A new design_region type gets the phase by a planar `map.layout`; other setting names for beta or
  filter_radius need a case in `_length_issues`.
- Volume limit: MMA replaces L-BFGS-B, which takes bounds only. Off by default, and compliance alone never asks for less
  material: `design_issues` of the solids warns without a limit or a material_cost.
- Shape parameters: only the outline follows a varied parameter, while geometry and mesh keep its start value (a
  warning). `_ParameterFormulas` differentiates the raw expressions (`feature_spec.params`), not the resolved values.
- Several starts (`shape_starts`): the state of one climb (history, last design, warm-start peaks) is reset in
  `_DesignProblem.begin_start`. New per-climb state belongs there, else a start depends on the ones before it.
- Another physics gets shape_region by an `add_shape_region` that builds a region of `core.shape_map` (tensor mesh in
  the plane; tetrahedra would need polygon-element areas) and `shape_params(plane)`; `shape_outline` and
  `validate_shape` take the same plane.

## Optomechanics and quantum noise (`study_optomechanics`, `study_quantum_*`, `quantum_seam`, `definition_quantum`)
- Both studies run the public helpers of `study_optomechanics`: a change there changes both. Without quantum features
  the quantum_noise run equals optomechanics (selftest quantum_noise_optomechanics_parity).
- A coupling whose optical resonance was not found has a table with 'absent' True and nan rows: code that chooses a
  coupling skips it.
- `em.definition_common.eigen_solved` says which FDFD physics is eigen-solved. One that no optomechanical_coupling
  names runs as background, yet `_check_background_study` refuses readers of it, because its type lists the study.
- `open_sol.quantum` is imported by `quantum_seam` alone, and physics imports the seam only inside functions.
- Units: rates cross into the seam in rad/s, by `hz_to_rad` / `rad_to_hz`; the full table, frames and pump chain are in
  its header. Detuning is omega_L - omega_c everywhere (negative = red = cooling).
- Which optical physics is solved: `quantum_optical_physics` on the spec, `record_optical_physics` on the run. Change
  both.
- A quantum feature kind needs a handler in `_QUANTUM_STAGES` or an entry in `SOLVER_FILLED_KINDS`, else validation and
  run refuse it. The order of the stages matters: bath, drive, sidebands, readout, feedback, transducer, source.
- A drive whose light film waves turn around (coupling table 'dispersive' False) is `study_quantum_scattering`:
  `run.drive` then holds 'waves' and 'scattering' instead of 'mechanical', 'drive' and 'cooling', and what reads those
  is refused in `scattering_relation_issues`. The names of its wave series end in _with / _against.
- Where the drive power goes (`power_split`, `add_power_split`) is shared by both drive stages. `power_absorbed` is left
  out, never guessed, where the split of the loss is not known (`OpticalModeData.absorption_rate`).
- Heat of the absorbed light: whatever computes it puts the columns `HEAT_FIELDS` (`definition_quantum`) into the
  coupling table, for counter-propagating light also into the dicts of `opposite_waves`. The seam then takes
  `_heated_cooling`; without the columns nothing changes, bit for bit. The key `HEAT_STATED` of the table says that the
  model has an answer about this heat, also "none": without it `heat_left_out` warns that a drive leaves it out.
- The column `heating_per_photon` (HEATING_FIELD) is optional and serves `mean_heating_notes` alone: a warning where the
  photons of the drive heat steadily by more than `noticed_heating`. It is not asked of `opposite_waves`. A table with
  `STEADY_PHOTONS` has that heat in its waves: `steady_photon_notes` then compares this number with the drive instead.
- With that heat a growing mode keeps its row (occupations nan), so readers of the drive numbers must expect nan;
  `rad_to_hz` refuses nan. `uncertainty_margin_absent` tells the conservation check that no detuning is steady.
- A `photon_bath` (occupation and damping measured against the photon number) acts in the seam alone: `_in_light` hands
  every calculation the modes at its own photon number. A new seam function that reads `bath_temperature` or `gamma`
  goes through it, or refuses the table.
- Later stages read the bath only from `run.mechanical_modes`, never the tables of the solid again.
- A source's numbers are computed once (`_parametric_numbers`). A readout that names a source is filled from them: it
  needs no drive and is not in `run.readouts`.
- An empty feedback readout means the only readout of the drive, where a source's readouts do not count:
  `_drive_relation_issues` and `_solve_feedback_cooling` must resolve it alike.
- Relations between features are validated in `_drive_relation_issues` / `_parametric_relation_issues`, rules of one
  feature in its own validate.
- Records are cleared at the start of a run, so that no stale result survives.
- A bathed mode is just the one nearest target_frequency. Under a standing whispering-gallery wave a wine-glass mode has
  g0 = 0 by symmetry and all its numbers are empty (the drive warns): disk models and self-tests aim
  `target_frequency` at the breathing mode.

## Memory estimate (`estimates`, `meshing.estimate_memory`; rules for estimators: root "Estimates mirror the solver")
- Estimate sequence: one `estimates.estimate_model` per spec feeds validate (`estimates=`), build, api and GUI. A stage
  that raised is kept as a `StageError`: readers report it, never run the stage again, and never wrap estimate calls of
  their own in try / except. `with_meshes(built)` repeats the memory stages on built meshes.
- MESH_ESTIMATE_ERRORS are errors of the model, reported at their node; any other exception is a bug of the estimator,
  an internal error at ('meshes',).
- The budget is judged in three places: `validate.check_memory`, `_sweep_value_problem` and
  `study_adaptation._memory_problem`. A new one does as they do: `fitted_memory_estimate` through `backend_memory` at
  `schema.memory_check_level`.
- Budgets: the builder subtracts the pool bytes of other live sessions, the GUI takes the worker's last MemoryStatus,
  the CLI the host RAM, `api.check` only its arguments.
- Memory estimate parts: a feature whose arrays depend on a solver setting sets `FeatureType.memory_estimate_context`
  and reads `context.solvers`, never a raw node; its physics type then needs a memory_estimate of its own.
- Session reads keep no pixel-sized device arrays, so they book nothing. Updates of fields after a solve do book
  (DiffusionSystem: `diffusion_system_estimate(flux=, dissipation=)`).

## Run-time estimate rules (`time_estimate`; ops and pricing: core sub file "Run-time estimate")
- `PhysicsType.time_estimate` counts the physics' own work and asks its roles by `context.solver_work(role, ...)`. Each
  operation is priced once, by the module that does it: matrix work on the host between assembly and factor
  (restriction to free dofs, complex casts) is an item of that module, since no factor curve holds it.
- A complex operator goes to a role as value_bytes 16, never as a factor_scale of your own.
- A count of a feature or study setting may be a parameter name or an expression: estimates read the resolved values
  (`resolve_values`, `study_counts`) or `definition_helpers.count_value`, never `isinstance(value, int)` with a default.
- Work without a recipe is listed as not estimated, never as 0 s. A guessed count is a named `*_GUESS` constant.
- Shared counts come from their helpers, never derived again: in `definition_helpers` `eigen_search_counts`,
  `frequency_sweep_counts`, `reduced_sweep_time_items`, `scalar_harmonic_build_items`, `harmonic_frequency_items`,
  `coupling_target`, `material_follows_state`; `TimeContext.static_solves` for a stationary fixed point.
- Items counted from the code of another module change with that code: `scalar_harmonic_build_items` and
  `harmonic_frequency_items` with fem (dofs, elements, assembly, harmonic), `snapshot_read_items` with fem.sampling.
- A run time on element counts that are not built yet names its meshes (`TimeEstimate.guessed_meshes`, shown by
  `caveat_text`); `check` builds them when that time is long (`check_report.MESH_FOR_TIME_SECONDS`).
- `estimate_overheads` (build and output) stays outside `estimate_time`: time_check and study totals never hold it.
- Every owner of memory items gets a build item ('build of <owner>'), so a host item that is allocated only in the study
  is priced as build work too. Heavy build work that no counter times goes into `PhysicsType.build_time_estimate`.
- Study work that a counter times at build (a factorisation in finalize) is `seconds_at_build` of time_check; without
  it (api `_study_work_at_build`) the 'study' rest would be short by that work.
- Only mesh items may start with "mesh '<name>': ": `build_time_text` and the solve flow sum by that prefix. The
  element-mesh constants are uncalibrated; unswept tetrahedra have no item yet.

## Solve flow (`solve_flow`; layout and placing rules: its header)
- Its interface is text: labels of estimate items, `work.counter(...)` paths, ledger owners, phase constants. Where a
  new one goes:
  - label prefix: `_Builder._memory_step` / `_time_step` and `meshing.memory_item_owner`;
  - ledger owner, new or renamed: `builder.build_step`;
  - study type: `_study_steps`, with the solver job classes that each step runs;
  - permanent-bytes counter of a cuDSS runtime: `_CUDSS_PERMANENT_COUNTERS`;
  - 'domain' owner, `CHECK_MESHING_STAGE` and the wall_time / build / study seconds of the summary:
    `place_measured_overheads`;
  - label of a repeated pass ('<p> = <v>: <sector>'): `time_estimate._sector_runs` and the merged time_check alike.
- An item without a rule lands in the red 'Unplaced estimate items' step: never drop one.
- Phase names of the same work are one constant (`direct_estimates.CUDSS_SOLVE_PHASE`), and memory and time items name
  the object they act on in the same words.
- Figures of a box have one basis, estimated and measured alike: the arrays at the peak of the step, never a sum over
  phases or over card and processor. Times cover the whole run: a repeated study shows every pass summed.
- A measured value is shown only for exactly what a counter recorded, never split over steps or items by a guess. cuDSS
  bytes are its own plan figures: 'reported', never 'measured'.
- Solver time is placed by `TimeItem.role` or a seconds counter, never by a count counter: heat's assembly is counted by
  the role's factorisations but is work of the physics.
- With a run_times record (`flow_times`) every measured time comes from it alone: boxes + loops stepped together + 'in
  no box' = wall time. The older way (counters, study rest) is only for summaries without a record: never mix the two.
- A new solver phase name or time item unit goes into `flow_times._UNIT_PHASES` / `_COUNTER_PHASES`, else its estimate
  stands beside no measured time. An item that covers two phases is compared with both (`PhaseEstimate.covers`).
- Which physics is background follows the rule of the study (`_is_background`, `_optomechanical_solved`): a change of
  `study_optomechanics.optomechanical_roles` or of the coupled wavelength scan (`_harmonic_readers`) changes it too.
- A box is a place where something is done or held. A study step is a `FlowStage` without a box, the couplings box
  exists only with coupling nodes, and a set-up box never lists solve steps of the study.
- Subpixel and conformal items that name a physics go to its set-up box; only the interface geometry stays in Materials.

### Solve methods (`core.solve_method`, `MemoryEstimate.methods`)
- A memory estimator returns the steps of its solve with its items, from the same resolved values, so that texts and
  lifetimes follow the branches of the solver.
- A step takes its memory labels from the item tuples and its time labels from the recipe's constants: never type a
  label again. Work that the recipe prices only in some runs goes in `also_work`, else its absence is a note.
- The steps of a solver job are worded once, in `solvers.solve_steps`: an estimator puts them between its own.
- A wrapper that adds items of a study to a base estimate keeps the base's method: replace it by `with_methods` when
  the study runs another solve.
- A later step that repeats a solve in the memory of an earlier one names those items in `MethodStep.again`, else the
  memory shown for it is too low.
- Every item of the physics belongs to a step ("in no step of the list" means an incomplete list); memory of a feature
  is listed apart.
- What the build already computes for the solve goes in `SolveMethod.set_up`. A type without a method shows plain item
  tables and a generic line.
- Texts are for a user who knows mesh, materials and physics but not the numerics: names of methods only in the title's
  brackets, explained once in `solve_method.TERMS`.

### Solve flow teaching (`equation`, `symbols`, `diagram` of a step; the browser's reading path)
- The TeX subset is in the header of `core.solve_method`. It has no `*`: a conjugate is `\bar{..}`, listed in the
  symbols.
- `symbols` explains every symbol that a reader cannot guess. Numbers that only the physics knows go in the params of
  the diagram, from the same resolved values as the texts.
- A diagram draws from `SolveFlow.context_of(box)`: add a key there and in the flow_diagrams docstring, never let a
  diagram read the spec.
- Gate: `python -m open_sol selftest solve_flow_teaching` (no GPU, about 15 s); a failure names example, physics, step
  and field.

## Self-test machinery (`selftest_cache`, `selftest_examples`, `selftest_helpers`, `api.selftest_runner`)
- A case that needs a solver without a model builds the real class on a small `Domain` (`_strip` of the superfluid
  `selftests_nonlinear`): a hand-made stand-in breaks with every attribute that the code starts to read.
- Runs at the same time may share a report folder: the cache keeps the entries of all, a report file is that of the run
  that ended last.
- `selftest_cache` (reuse rule: root "Self-tests and examples"): code that a case uses only as data built at import time
  is not traced. Its reader joins `_DATA_FOLDER_READERS`, which makes the whole folder a dependency.
- `DependencyTrace` must call `sys.monitoring.restart_events` at every start: code told to an earlier trace is silent, and
  a missed unit reuses a stale pass. A check that starts a trace inside a self-test takes another tool id.
- Gap: a plain class used only through attributes of an instance that was built outside the trace.
- A new optional package or external program that changes results joins `environment_key` (every case then reruns once).
- The store of parsed units is keyed by the hash of this file: a unit rule kept elsewhere must enter `_units_store_key`.
- A new run path goes through start / finish of `_SelftestPlan`, else numbering and time estimates drift.
- `SelfTestCase.backends`: without a usable GPU the check gets only the cpu runs, so a cpu-vs-gpu check must cope. A
  check({}) case that uses cupy declares ('gpu',); one that compares both backends itself declares both and skips its
  gpu half by `gpu_available()`.
- Code that repeats the runs of a variant takes them from `api.selftest_runner.variant_specs`, never `case.specs()`.
- A cpu-vs-gpu case calls `selftest_helpers.require_roles_on`, else a cpu run that fell to the gpu compares the gpu with
  itself. Scalars are compared by `relative_difference`, cuDSS with SuperLU eigen solves by `cudss_eigen_comparison`.
- The flag sweep_not_converging of `selftest_examples` sees a refinement sweep only if the swept parameter changes dx
  (auto: points_per_wavelength), not MeshSpec.refinements.
- Every run goes through `_run_times` of the runner and `TimesLog.add`, else it is missing in `times`
  (`times_report`, its sub file).
- A reused case keeps its old wall_time: compare run times only between `--reset` runs. Reports are written through
  `_write_report_keeping_timings` (`<stem>_prev.json` holds the run before).
- CLI time split ('build / study / output / other'): 'other' is the whole check. A large one means a reference solve in
  the check or its reads, usually point location on tetrahedra: read through the Session or keep one `locate` result.
- `selftests_analytic` checks calculus, fits and windows on synthetic results: keep it in step with analytic.

## Apps (`ModelSpec.app`; `app`, `app_layout`, `app_outputs`)
- `app` and `app_layout` stay light (expressions, schema, spec at module level). Outputs of a run are read only by
  `app_outputs.collect_app_outputs`, on the thread of the session.
- A run of an app is `app_run_spec` (inputs become numbers, no sweep); the user's model is never changed.
- A value that fails is NaN and an error entry, never silent: front ends report `errors` (CLI exit 1).
- `app_layout` is the one parse of `AppSpec.layout`; the page never reads the JSON. A new item kind is a `_Parser.node`
  branch, a text in `LAYOUT_HELP` and a branch in `viz.app_page`.
- Unplaced inputs and outputs go to the default area with an info issue, never dropped.
- Without `widget` an input is a combo (with choices) or a number: never guess a checkbox, so that flat apps keep their
  meaning.
