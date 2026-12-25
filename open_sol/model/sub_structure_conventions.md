# open_sol/model — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first): spec, validation, build, session, studies, worker,
templates, describe. Current state, no changelog.

## Model layer
- Expressions: `evaluate` is silent on invalid / divide on both backends, so consumers of its values check finiteness
  themselves (evaluate_scalar, builder `_check_range`, curves drop non-finite samples). An uncalled function name is a
  free name that only a namespace entry supplies (an FDFD probe xy series 'abs'; the admittance series 're' / 'im'
  of frequency_response likewise, so `re(re)` is refused as name-and-function).
- Complex intermediates: `evaluate` refuses a complex final value, so consumers (parameters, materials, features,
  derived values, references, curves) stay real and never see complex dtypes; complex parameters are impossible. Only
  an expression with a 1j literal or a `COMPLEX_FUNCTION_NAMES` call (`Expression.complex_values`) takes the complex
  function table, where real-only functions and every comparison (AST-wrapped in `real_operand__`) refuse complex
  values; others run the unchanged real table, so real arrays are never cast to complex. Every `**` compiles to a call
  of the table's pow (`power__`, `expressions._power`): numpy semantics for real operands of any scalar type (Python's
  float ** float would be complex), the operator itself on arrays (dtype, fast ** 2 / ** 0.5). The complex Bessel
  functions (besselj ... spherical_yn) are scipy only: a cupy argument raises (no host round trip); references,
  analytic and derived curves always evaluate on numpy, field expressions only on cpu runs. A new function goes in
  one of the tables with its arity and FUNCTION_DESCRIPTIONS entry (describe checks the keys); a real-only one also
  joins `_REAL_ONLY_FUNCTIONS`. Self-test: `expressions_complex` (selftests_analytic).
- Expression trees: `parse_expression` returns the checked AST before the power / comparison rewrites and
  `expression_from_tree` compiles a hand-built tree (copied, so shared subtrees are safe); `expression_derivatives`
  differentiates such trees exactly (folding constructors, memoised per node). A new real function also needs a
  rule in `DERIVATIVE_RULES` (or it refuses differentiation by name); complex functions are never differentiable.
  Self-test: `pde_expression_derivatives` (physics/pde/selftests_forms) checks every rule is exercised.
- Names: `<physics>_<field>` always, plain `<field>` when one physics alone provides it (parameters may not use it).
  Settings / feature params / material properties see parameters + x, y (field_dependent) + state names and t
  (state_dependent) / t alone (time_dependent: no x, y with t, `schema._number`); coupling 'expression': value + x, y +
  parameters; derived values: + t + `output_field_names` + `scalar_output_names` (settings resolved per call: names
  follow e.g. n_modes; with a `source`: the result's sample names instead, which shadow parameters); derived `at` /
  `reference`: parameters only; analytic curves: parameters + `analytic.curve_variables(target kind, series)`
  (variables shadow; the one rule of validate, the settings form and `feature_curve`). z (3D only, root file) is also
  refused in 2D derived values and line curves (cut height: `analytic.field_plane_height`).
- Analytic comparison (`analytic.py`, numpy only, GUI-thread safe): analytic curves never touch a run: drawn over
  `built_parameters(spec, summary)` (also after a cancelled sweep), Sweep tab overlays over `parameters_with(spec,
  parameter, value)`. Snapshots hold the mid-height cut, so validate refuses a line curve's plane + snapshot; a 3D
  segment's profile is stored per snapshot (`Snapshot.segments`, results.npz 'snapshot/<i>/segment/<name>/'; parity
  sectors keep half profiles and mean them for linear signed fields in the combined snapshot). Result keys
  'physics.feature' follow `rename_physics` / `ModelSpec.rename_result_key`; a deleted feature leaves a dangling key
  (validation error).
- Result curves: `analytic.result_curves` is the one result-dict -> curves rule (GUI Probes / Spectra / Far field tabs,
  io `read_curve_data`, `sweep_value_curve` selects from it; `FAR_FIELD_DB_FLOOR`, `FAR_FIELD_SERIES` and far-field
  plot names by `core.wavelengths.wavelength_label` live there); its series names ('power', 'power_per_cw', the
  component) are AnalyticCurveSpec.series keys: never rename them. `sweep_quantities` (what a sweep plots, in order)
  and `sweep_overlay_xy` (one curve per value + series -> value index) are the one rule of the GUI Sweep tab and api
  sweep figures (api draws no 'final' / 'table' entries). power_per_cw is labelled `FLUX_PER_CW_UNIT` 'W/m' although
  em_fdtd_3d / BOR fluxes report W: results carry no per-cw unit yet (open).
- Derived curves (`DerivedCurveSpec`, `analytic.derived_curve` / `derived_curve_plots`): expression names = parameters +
  input aliases (shadowing) + x; `rename_parameter` skips every name that shadows parameters
  (`ModelSpec._parameter_shadows`) and refuses a new name one of them would shadow; `rename_derived_curve` follows the
  derived-value and estimation sources. Consumers pass `fetch(key)`: api `Results.derived_curves()` (host cache, else
  live; summary.json derived_curves with `curve_error` / `y_reference`, read by selftest_examples as 'derived_curve'
  entries; figures/derived_<plot>.png) and the GUI tab (worker). Final results only: no per-sweep-value curves.
- Curve calculus: `gradient` / `cumtrapz` (`analytic.CURVE_FUNCTION_ARITY`) are not FUNCTION_NAMES (not reserved, not
  callable in field expressions): every compile of a derived-curve expression passes them as `functions=` (validate,
  `curve_values`, GUI `FormContext(functions=)`, spec `_expression_names` for renames).
- Derived values over a source: `fit_quantities` is the one rule for `fit` choices (validate, run, GUI): a new fit adds
  its names to FIT_QUANTITIES / PEAK_FIT_QUANTITIES only. A source without '.' is a derived curve (`is_curve_source`),
  built in the ordinary derived-value step (`Session.derived_value`; the GUI passes its document's curves as
  `curves=`), so sweeps get it per value.
- Derived values read the values of the derived values listed BEFORE them (`earlier=`: Session.derived_values, the GUI
  and the derived-series recorder pass them; a series keeps only values whose references are in the series too,
  `session.earlier_derived_names`); validate errors for a later name or one shadowed by a parameter / field / scalar /
  reserved name. Operation 'expression' (source None) is branched in `Session.derived_value` before `evaluate`, so
  every consumer (summaries, sweeps, series, references, parity-sector recomputes) takes it unchanged. Figures of merit
  (stored energy, Purcell, n_eff, perturbative shift) are recipes over the operations (describe
  DerivedValueSpec.expression), no own code.
- Automatic results (`PhysicsType.automatic_results`): FeatureTypes without selection and parameters whose result every
  physics of the type gives as '<physics>.<name>' with no feature in the model (`Session.summary` / `feature_result`; the
  callback gets runtime and feature_spec None). A model feature of the same name
  wins. Example: the films' `film_view`.
- Shared features (`Registry.register_shared_feature`): a FeatureType every physics type has, for a result computed only
  from other results of the run; no apply, no selection, every mesh kind. `describe` lists them once ('Features of every
  physics type', topic = the feature name), not under each type. The model holds them on one physics by convention only.
- Sensor figures (`definition_sensor.py`, numerics and conventions `core/sensor_noise.py`): `noise_equivalent_input` and
  `allan_deviation` read spectra only as derived curves over 'Hz' and numbers as derived values, evaluated on the
  session's own spec (`_SensorReads`), so a result of another physics needs no code here: give it x_unit 'Hz' and true
  `series_units`. What they read must not read a sensor feature again (refused in validate and at the read).
  `app_state.document.results_inputs` keeps those curves and values among the inputs of a run (an edit outdates the
  results): a new Param of such a feature that names a post-processing item joins it. Terms known at every frequency use
  closed forms, a table its power-law continuation, whose share of the variance is limited, never ignored.
- Typed references: `schema.reference_names(spec, ref_kind)` is the one list of names a 'ref' / 'names' Param may hold
  (validate, both GUIs); a new REF_KINDS entry also needs its `_map_refs` call in the matching rename of `spec.py`.
- Interface selections (`interface_sampling.py`; SelectionSpec kind 'interface' + side, 2D only): a derived value whose
  selection is exactly one interface selection reduces one-sided outline samples (INTERFACE_VARIABLES shadow
  parameters; mirror images reflect normal_* / tangent_* too). Line curves with `AnalyticCurveSpec.interface` sample host FieldData through
  `interface_line_profile` (api and GUI alike; polar: live / GUI read `field(native=True)`, saved results and snapshots
  the image); `projection` reads the x component and its `partner_component` (validate checks it is an output field).
  A side thinner than ~4 cells has no usable samples (error).
- Curve errors (summary.json curve_error, api `_curve_errors`) all go through analytic: `feature_curve_samples` uses
  the `_axis_variables` of `feature_curve` (a new curve target kind / series rule updates both); line curves compare at
  the centres of the sampled cells (`line_cell_curve_values`: a half-cell offset would cost ~pi dx / lambda of a pulse
  peak), trilinear 3D segments at the sample points. A line ending on a material interface or void edge still samples
  one cell of either side, so example lines start a fraction of a cell off it.
- `selftests_analytic.py` (CPU, registered by study.register) checks calculus, fits, windows and far-field wrap on
  synthetic results: keep it in step with analytic.
- `selftest_examples.py` (CPU, no api import: api passes summary dicts): `tolerance` on DerivedValueSpec /
  AnalyticCurveSpec is read only there (validate: finite >= 0); sweep_not_converging sees a refinement sweep only when
  the swept parameter changes a used mesh's dx (auto: points_per_wavelength), not MeshSpec.refinements.
- `selftest_cache.py` (no api import; root file "Selftest reuse"; unit rules: module docstring,
  `DependencyTrace.units`). Gap: a plain class used only through attributes of an instance built outside the trace.
  Data built at import time that a case only reads (library Materials) is no traced code: its reader's file joins
  `_DATA_FOLDER_READERS` (every file of the folder becomes a dependency). Past the second hop names are followed only
  through numba dispatchers (njit chains). A new optional package or external program that changes results joins
  `environment_key` (a changed key reruns every case once).
  The case profilers call `code_units` on cProfile's code objects with a path filter and without the MODULE_UNIT
  references and the second hop (tools_profilers/time_profilers sub file "Reuse"): keep its keyword defaults the
  selftest's. run_all_profilers loads the file alone (no open_sol import): no package import at its module level. The
  parsed-units store is keyed by the file's sha1, so an edit to the unit rules lives in this file or changes
  `_units_store_key`. `wall_times` feed the progress estimate: api.selftest / selftest_examples decide reuse for every
  phase up front (`api.selftest_runner._SelftestPlan`; --all plans the examples before the first case), so a new run
  path goes through the plan's start / finish or the numbering and estimates drift.
- Selftest subsets and reports: api `selftest(heavy=False | True | None)`; `--all` = both, then the examples once
  (each on its own backend; a 'gpu' one is `skipped_backend` without a usable GPU); named cases run whatever their
  flag; built-ins run in every unnamed subset, in a named run only when named. Files: `api.SELFTEST_REPORT_FILES`
  (`--all` writes light and heavy, split by case) and `selftest_report_analytic.json`; a run rewrites only its own,
  through `selftest_runner._write_report_keeping_timings` (the old status / wall_time per case go to
  `<stem>_prev.json`, one run back), so run times compare across branches; a reused case keeps its old wall_time, so
  compare `--reset` runs.
- CLI time split ('build / study / output / other'): 'other' = the whole check (its Session reads and any reference
  solve it computes itself, e.g. em3d_conformal_pec_cavity's host ARPACK operators) plus per-run plumbing
  (release_session's `gc.collect()`, validation, estimates, run directory). A large 'other' on few runs is the check:
  a reference solve of its own, or its reads, usually tetrahedron point location (check code sampling its own lattice
  per component re-pays it; read through the Session or reuse one `locate` result). 'output' = run() after the study
  plus the summary `results_seconds`: the derived values evaluated right after each `_run_built` study and a sweep
  value's `_feature_results` (resonance fits), timed outside `study_seconds`. A new post-study result pass inside the
  study loop is timed into `results_seconds` too (pass the summary to `_feature_results`), else it lands in 'other'.
- Whoever computes the final results of a session calls `study.tell_result_warnings` after them (sweep values and
  sectors, the api summary, the GUIs' `fetch_feature_results`): it also logs solver `runtime_warnings` added after the
  study's last `_SolverWarnings.check`. A text that a logged warning contains is not repeated (`_WarningLog`).
- `SelfTestCase.backends`: without a usable GPU the check gets the cpu runs only (a cpu-vs-gpu check must cope); with
  none left the variants still judge the case (record `variants_only`, report warning). A check({}) case using cupy
  declares ('gpu',); one comparing both backends itself declares ('cpu', 'gpu') and skips its gpu half by
  `gpu_available()`. A variant repeats only `SelfTestVariant.runs` when set (a cpu variant leaving out a 3D direct
  solve): code repeating a variant's runs takes them from `api.selftest_runner.variant_specs`, never `case.specs()`
  directly. A cpu-vs-gpu case raises unless its cpu runs recorded every solver role on the cpu
  (`selftest_helpers.require_roles_on`) and compares scalars by `relative_difference`; cuDSS vs SuperLU eigen solves
  go through `cudss_eigen_comparison`.
- Timing: a study of several runs (sweep values, refinement levels, parity sectors, estimation points) sums ticks /
  study_seconds and merges time_check through `study.summed_runs` (a new multi-run loop uses it too; `solvers` stays
  the last run's; the merged time_check keeps each run's own groups in `runs`), and `run_study` sums builds into
  `build_seconds_total` (per ledger stage: `build_stage_seconds_total`, `builds`), else the selftest split counts only
  the last run. Record fields (timing, vram, counts) and the CLI deviation line: api `_run_timing` / `_run_vram` /
  `_run_counts` / `_set_worst_deviations`, `__main__._deviations_text`.
- Schema: Param min/max apply only to values evaluating over the parameters (field- / state-dependent floats become
  Expressions, `schema._number`). The builder range-checks material properties instead (`eval_field(bounds_param=)`
  under the region, one sync); a DynamicMaterialUpdate keeps device running extremes, read at the moments of
  `builder._check_dynamic_range` and once more at the study end (`BuildContext.check_dynamic_ranges`); other
  field-dependent params are checked only for finite values. The masked extremes are fused NaN-keeping reductions on
  the gpu (`builder._masked_extremes`: no where() temporaries per evaluation); a NaN must keep failing the check.
- Param kind 'table' as a material property writes no array: the type's `create` reads `ctx.material_regions` (2D
  `region.mask` until `release_caches`) and resolves the rows with `resolve_values` (magnetostatics `bh_curve`).
- 3D prisms (root file "3D models"; optional z params of the 2D kinds: `geometry.Z_PARAM_NAMES`, axis /
  taper in the kind help): every per-z consumer goes through `geometry._section(shape, z)` -> (key, plain parts) and
  the footprint through `_footprint` (`is_plain` = neither), so a new 3D kind or option extends `_section` (and
  `surface_faces`, the 3D preview surface), never a consumer; vertical cuts (GUI side views) likewise through
  `vertical_section` / `section_mask` / `material_preview(cut=)`. A taper makes every z cell its own run
  (`cross_section_runs`). Mesh snap faces come only from `axis_parallel_faces`: curved and tilted walls stay
  staircased.
- CAD solids and sheets (gmsh tetrahedra only; validate `_check_gmsh_only_object` is the twin of tetrahedralize's
  refusal): a `cad_solid` is a domain object whose only geometry in open_sol is the gmsh bounding box of its volume(s)
  (`_BOX_LIKE_KINDS`: previews, rasters, estimates and `contains_points_3d` see that box); its real membership exists
  only on a gmsh mesh (`tetrahedral_meshing.element_membership` reads `TetrahedronMesh.cad_volumes`, also for the
  region tags), so a new consumer of object membership on tetrahedra goes through element_membership, never a point
  test, and a cad_solid is refused as a composite input. Resolving one runs a cached gmsh query (file path, size,
  mtime), so models holding one need gmsh even to validate; its values carry 'path', 'n_volumes' and 'file_stamp'
  (the element-mesh reuse key follows file edits through it). Relative paths start at `ModelSpec.source_folder`, a
  class attribute, not a field (load_model and the GUI document set it; `dataclasses.replace` / `from_dict` drop it,
  `copy()` keeps it): code rebuilding a spec that may hold a cad_solid carries it over. Sheets conform on gmsh and
  on builtin tetrahedra (meshing `_sheet_snap_faces` makes their plane and vertex lines node planes, even in uniform
  mode: rectilinear polygons only, sheets3d.sheet_faces refuses the rest at build). A `sheet` has entity kind
  'sheet': no selection kind, material, region or raster; geometry handles it only in bounding_box / z_extent /
  outline / vertical_section / surface_faces (drawing), the mesh in tetrahedral_meshing.model_sheets, its refinements
  in meshing `_sheet_sized_faces` (SizedFaces on its bounding rectangle, popped from object_sizes: the object-size
  rasters would test points in it); code walking objects by entity kind skips it unless it draws it.
- Polar / spherical domains (`DomainSpec.coordinates`; core sub file "Coordinate metric"): `geometry.DomainMap`
  (`domain_map(spec, parameters)`; also on ValidationContext, MeshEstimate (None on Cartesian), BuildContext, Session)
  is the one map between the drawing plane and the logical cells. Masks test the mapped centres over the whole window
  (`rasterize_mapped` in the mapped build_masks / field_access classes; validate: `_mapped_window_centres`), never
  `rasterize_window` on logical centres. `material_preview` is index 0 outside the sector, so preview shares /
  statistics go by `DomainMap.contains` (as `definition_helpers.conducting_fraction`). `BuildContext.point` maps;
  `line` / `rect` raise there. `_mapped_plan` widths are float32-rounded like the Domain's cells (edges[-1] off size
  by ~1e-8 relative): compare to the float32 widths, not size.
- Cylindrical (r, phi, z) sectors ('polar' + size_z, heat only): the DomainMap is the (r, phi) plane, z unmapped, on a
  padding-free polar Domain3D. 3D xy masks are full (nx, ny) mapped rasters per cross_section_key
  (`build_masks.SectorMasks`), never `rasterize_box` / `box_window` on the logical host centres; x, y values of 3D
  builds come from `BuildContext.plane_coordinates` (a new 3D x, y consumer uses it too). Session cuts at constant z
  only (validate refuses x / y stored_cuts and 3D segment line curves). Not yet: GUI (canvas / scene_3d / side views
  draw the logical box), meridional cuts at fixed phi.
- 1D models (root file "1D models"): `DomainMap(line=True)` on every kind (`_line_domain_map`), so the polar path
  carries them. Objects select the cells whose centres lie on the drawing's x axis: circles about the origin = shells /
  layers, rectangles across y = 0. Not yet: GUI (forms, canvas, Add physics: `schema.type_spaces` ignores 1, GUI
  solver_misfit calls pass no grid), 1D EM other than em_fdfd_sphere (slab_modes), point-source units in 1D (the 1D
  slab's P unit reads W/m; it is W/m^2, the help says so: `SPACES` has no 1D entry).
- Splines (kind 'spline', `geometry.SPLINE_KIND`, `spline_vertices`): resolved into their sampled polygon, so the
  resolved values['points'] are the `segments`-per-span vertices and the spec's points are values['control_points']:
  code on polygon geometry tests `kind in geometry.POLYGON_KINDS` (never == 'polygon'), code on spec params (canvas
  transforms) moves / maps the control points, array copies move both. No curved elements: meshers and gmsh see
  straight chords (every chord end a PSLG vertex, so `segments` sets the boundary element size), auto sizing reads
  values['curvature_radius']; a fem.Curve per spline (P2 midside projection) is not built. `SPLINE_MAX_VERTICES` caps
  one curve (the meshers' O(n^2) crossing tests). Not yet: canvas handles (not in canvas_edit.POSITION_PARAMS; the
  GUI 'spline' draw tool still makes a polygon). Self-tests: geometry_spline, fem_spline_triangle_mesh,
  membrane_spline_drum.
- Arrays (kind 'array'; `geometry._array_copies`; root file "Arrays, coordinates"): copy values = base + i pitch
  (exact float sums, so written-out copies mesh identically); the resolved array's values['inputs'] = the copies. So
  code walking composites treats an array as a union (`geometry.UNION_KINDS`; `composite_inputs` of a resolved array =
  its copies, of spec params = [base]), and code listing spec objects from the resolved dict skips copies (canvas
  picking / consumed, scene_3d tops, `_section_preview`). Estimate rasters group distance sources by size
  (`meshing.SizedUnions`), so curved copies share one transform. Not yet: `smallest_side` takes the array's whole box
  (auto sizes); the fem mesher's PSLG crossing search over 1e4 curves is untimed.
- Fab layouts (`fab_layout` -> io.fab_export; api.export_layout, CLI `export`): exact regions by
  `polygon_booleans` of the outlines sampled within the chord tolerance (`arc_segments`), never rasters; shapes at a
  height only through `geometry._section`, so a new kind or 3D option extends `_section` and, for solids,
  `fab_layout._sliceable` / `_object_triangles` (else it is refused or drawn as a shell). Material layers apply
  `material_paint_order` (a later material wins; a background 'all' only with background=True); mirror faces unfold
  (mapped domains and both faces of one axis are refused). 3D solids: z slices between the ends of sliceable leaves
  (untapered z prisms, boxes, z cylinders), each slice's region at its mid-height; spheres, tapered and x / y prisms
  are drawn shells, refused inside an intersection / difference (no 3D booleans); a cad_solid is skipped with a note.
  Anything skipped or approximated goes into `Layout.notes` (shown by every front end), never silently.
  Finished designs (`plane_layout(designs=((physics, feature, layout), ...))`, layout = the `layout` entry of a
  design_region result; api `design=`, CLI `--design`): the outline runs past the cells and is cut to the drawn region
  of the feature, which the material layers leave out, so design and guides meet without slivers. A shape_region's
  layout holds its polygon (`outline`) in place of the density image: the same cut, its corners unchanged.
- Polygon booleans (`polygon_booleans`): loops are stitched and triangles matched on exact float equality, which
  holds because x positions on a slab line are snapped (`_snapped`); a new producer of trapezoids keeps the shared
  slab-line points (extrusion walls are subdivided at them: STL watertightness). Outer loops counter-clockwise, holes
  clockwise; writers of hole-free formats use `hole_free_polygons` (keyholes, bisection above max_points).
- Design rules (`layout_rules.check_rules` of a Layout on `polygon_spacing`; api.check_layout, CLI `check-layout`):
  expects the united rings of the readers (a hand-made Layout with overlapping loops goes through
  `loops(boolean(...))` first), region on the left of every ring; the gap is the same search on the reversed rings.
  "Narrow" is what `core.length_scale` measures on its raster (walls within 47 deg of parallel; corners and bends free),
  but a bump or dent narrower than the limit counts however shallow it is, so outlines drawn as steps of a grid fail at
  their flat tops. A new candidate chord belongs to one of the three families of the `polygon_spacing` header, which
  make the shortest one certain. A rule that needs drawn vertices (grid snapping) does not fit: unions add crossings.
- Layout imports (`layout_import.layout_model` of an io.fab_import Layout; api.import_layout, CLI `import-layout`):
  every layer becomes polygon objects (a hole: a difference of polygons, never a keyhole polygon, whose doubled
  bridge edges the meshers' PSLG would not take) and one material, appended after the model's materials (paint order:
  imports win). Object and material names must be identifiers (`layer_material_name`) and unique in the geometry /
  selection namespace. STL solids become z prisms only: exact for stacks of z-extruded shapes (faces horizontal or
  vertical; every distinct vertex height bounds a slice, none joined), else a staircase of `slices` steps the caller
  asks for (refused without it); there is no mesh geometry kind. A hole goes to the smallest outer loop larger than
  it that holds it (an island in the hole also holds the hole's inner point, but is smaller).
- Process stacks (`process_stack`: format and rules in its header; io.stack_io files; api.import_layout(process_stack=)):
  `process_stack_model(layout, stack)` is the file-free core (in-memory Layout + ProcessStack -> ModelSpec): front ends
  and links to layout programs call it, never a second builder. Paint order in a model is per material, a stack's is per
  entry: `_paint` splits a material ('silica_2') where another entry of the same heights was painted in between, so code
  looking for a stack's material by name must expect the suffix. Heights are summed as decimals, so entries that touch
  in the file share the exact float. Tilted walls are tapered prisms only where the end section of every prism equals
  the region's true offset (`polygon_offset.check_taper`); elsewhere refused in favour of `steps`. A hole is the
  subtracted polygon with the opposite angle, which STL export refuses (a 3D boolean of tapers): `steps` exports.
- Layout cuts (`layout_lines`: rules in its header; api.layout_lines_model): the 2D section shares `_masked_entries`,
  `height_window`, `edge_growth` and `_paint` with the 3D builder. Offset regions in layout coordinates and turn them
  only to cut them: `polygon_booleans` refuses a turned box, whose edges differ from the axes by round-off.
- Layout cells (`layout_cell.cell_model`: in-memory Layout + LayoutPorts + ProcessStack -> CellModel; cells of layout
  programs through io.layout_tools, run by api.simulate_cell): builds on `process_stack_model(base=)`, never a second
  stack builder. The sections of the used layers at a port line are drawn on past the window edge by more than bias and
  wall tilt move them; `process_stack_model`'s OUTSIDE_NOTE is dropped for that reason. The model's own `s_matrix`
  result refers to the monitor planes (hence export False); only `CellModel.sparameters(results)` refers to the layout
  ports, by S_ij exp(+j beta_i d_i) exp(+j beta_j d_j) with the monitors' discrete beta and d from the planes the run
  reports (it reads the text of `port_sweep3d.PortSweep3D.planes`). A mode's sign is fixed along the global axes (its
  largest transverse E is positive), not along the port: placing the S matrix of a cell turned in a circuit can flip
  the sign of single ports (never |S|).
- Offsetting a region (bias, wall tilt) goes through `polygon_offset.offset_region` (merges and vanishing details
  handled), never `geometry._inward_mitres` on single loops, which only knows one polygon.
- Printed shapes (kind 'printed', `lithography` on `core.blurred_mask`; the `blur` of a process stack entry): the
  Gaussian image of a polygon is exact (Owen's T per edge), never rastered, and its outline is polygons again, so no
  mesher, painter or exporter knows the kind: `resolve_geometry` returns a 'union' of hidden shapes '<name>[k]' (values
  also `blur`, `mask_box`). The mask shapes under it are drawings: they are left out of the resolved dict, because every
  mesher reads all primitives of that dict; only code that draws them asks `resolve_geometry(masks=True)`, and code
  walking spec objects must expect a consumed name to be missing from `shapes`. Straight sides are put back on lines
  parallel to their mask edge (exactly on it at threshold 0.5 when nothing moves them by a tenth of the tolerance), else
  walls would carry tiny kinks and no mesh line could snap to them. Coordinates that agree to round-off get one value
  (`_aligned`), else a later offset (walls, bias) meets edges that `polygon_booleans` refuses. A shape ending at the
  domain edge is rounded there (validation warns): draw it 3 blur lengths past. Cost: 10 - 20 ms per
  small shape, cached per polygon set.
- Rasterisation precision: `material_preview` and the validate coverage warnings use float64 centres on the CPU,
  build masks float32 clamped centres, so cells on an exact boundary can differ (likewise a prism end exactly on a
  cell centre: float32 in `_section`, float64 in `contains_points_3d`; tests comparing them keep ends off centres).
  Grid masks go through `geometry.rasterize_window` (bounding-box pruning: a new composite kind keeps it exact), never
  `rasterize` on full meshgrids; `rasterize` stays for point probes.
- Per-physics meshes (root file "Meshes per physics"): meshing entries take a mesh name (None = `default_mesh_name`,
  the first used mesh) and the evaluated {name: float} `parameters` (`evaluate_parameters(spec.parameters)`), never
  the spec's: self-tests pass `{}` only for parameter-free specs. Requirements, auto sizes, uniform-feature fallback
  and padding come from the physics on that mesh only. Auto mode: a set dx is the smallest cell size (MESH_PARAMS
  help); the dataclass default 20e-9 counts as set, so an auto MeshSpec / JSON meant to follow the rule alone sets dx
  None / null explicitly.
- Per-mesh build (`builder._build_on_gpu`, `_SharedBuild`): the first mesh's context holds the others
  (`other_meshes`; the shared dict is weak), so a closed Session frees them without gc: a new holder of contexts keeps
  that direction. A mesh's material arrays are `meshing.mesh_material_types` (the build and `_mesh_memory` alike).
- Per-mesh Session (`Session` docstring; per kind: `field_access*.py`): a mesh view (`_mesh_view`) is a cached
  shallow copy sharing everything but domain / context / access; a new Session read of a physics' fields enters
  through `_physics_view(physics)` (expressions: `_evaluation_view`), so it acts on that physics' mesh. Caches that
  span meshes live on the parent (`_window_transfers`, freed by close). Warm starts compare every mesh
  (`study._mesh_key`).
- Triangle meshes (MeshSpec kind 'triangles'): `meshing.triangle_sizing` is the one size rule of estimate and mesher;
  every size is floored at h_min (default h_max / 100), so a finer refinement needs an explicit h_min (validate
  `_check_element_floor` warns for the base parameter values only, gmsh / swept tetrahedra too: a swept parameter
  that shrinks a refinement is not seen, so such a model sets h_min below its smallest value). The raster
  estimate (`_triangle_estimate`) sets memory, run time and MAX_MESH_CELLS: recalibrate TRIANGLE_FILL /
  TRIANGLE_EDGE_FILL against selftest mesh_triangle_estimate when the mesher's refinement rule changes. Element meshes
  (triangles and tetrahedra) go through `meshing.element_mesh`, reused per mesh name while `element_mesh_key` matches.
  Reuse is on in the GUI's BackendWorker, in `run_study` around sweeps, refinement levels and parity sectors and in
  `run_estimation`; off elsewhere (single api / CLI runs, between selftest cases: a mesh made by another case would
  hide the mesher from the selftest cache's tracer).
- Meshing (tensor): equal boundary configs of the physics on a mesh merge, different ones raise (`_requirements`).
  `MeshEstimate.uniform` judges the window widths, `ValidationContext.mesh_uniform` the full grid. nonuniform / auto
  fall back to `Domain.uniform` (`note` says why) when no refinement, band or custom axis is finer than the base size,
  and to the finest size when an enabled feature `requires_uniform_mesh`. Tensor options (core sub file for
  MeshConfig): `MeshSpec.axes` are checked only by `_axis_plans`, so validate reports their errors as 'mesh estimate
  failed'; an axis without band ends or custom edges is one segment whose whole-axis rescale moves a band by up to half
  an outer cell. Auto wavelength rule: the index is taken at wavelength_min only (`_material_index`), so metals mesh by
  skin depth (gold ~11 at 1.55 um).
- Triangle mesher (`triangle_meshing.triangulate`; module header; mesh data and mesher rules: fem sub file):
  `mesher_size_field` is the mesher's form of `meshing.triangle_size_field` (the estimate's raster; size points also
  `_size_point_density`'s sub-pixel samples): a size rule changes in all of them. Element tags use the build-mask
  rule (`element_masks` -> `contained`, bit-identical to rasterize), never a second point test. `mirror_x` /
  `mirror_y` mesh the half window and reflect it (`_mirrored_parts`); the estimate takes the denser of each pixel and
  its image; asymmetric material objects only warn (`mirror_mismatch`).
- Tetrahedron meshes (MeshSpec kind 'tetrahedra'): sizes `meshing.tetrahedron_sizing` (the triangle rules through
  `_element_sizing`), mesher `tetrahedral_meshing.tetrahedralize` (gmsh solids, sized regions / surfaces, Kuhn split:
  its module header), estimate `_tetrahedron_estimate`. Every gmsh size field has its twin in
  `tetrahedron_element_density` (estimate and mesh must agree: a new field adds both); gmsh counts are
  TETRAHEDRON_FILL (uncalibrated) x a size integral, only builtin counts are exact. `material_elements` (elements
  each material paints, the builder's rule) lets a physics whose dofs live on part of the mesh scale its estimate
  (solid_mechanics_3d: stiff materials). Builder object masks and the mesh's `object_faces` both come from
  `element_membership`: a tag rule changes there only. A non-EM physics pads the mesh with any boundary_config
  carrying npml_sides (`pml3d.PMLPadding`). Session reads: `field_access_tetrahedra` (its refusals raise). Which
  primitives gmsh conforms to is `tetrahedral_meshing._solids` alone (validate's `primitives_without_solids` warnings
  read it): a new 3D kind or prism option adds its solid there and its twins in fem.gmsh3d.
- Builtin tetrahedra: `TetrahedronSizing.axis_edges` (`builtin_axis_edges` = `graded_window_edges` + the PML shell)
  is the one grid of mesher and estimate (`sizing_axis_edges`), so the estimate is exact; its repr is
  `axis_edges_digest` (swept: `layer_edges_digest`), so the element-mesh key follows every grading input. Snap merge
  (core `snap_positions`): an unrefined film thinner than h_max / 4 keeps one face only (refine it to resolve both;
  a swept mesh then tags it per element). A remainder-rounded segment may hold cells up to ~1.5x its target.
- Swept prism layers (MeshSpec.sweep_axis 'z'): `model/swept_meshing.py` (rules in its header, user rules in the
  sweep_axis help, refusals `swept_mesh_problem` / `swept_refinement_problem`), fem `prism_layers`. The footprint
  goes through `triangle_meshing._plain_parts(..., size_field=)`: a change to the 2D mesher path reaches swept meshes.
  geometry_order 2 bends the walls of `tetrahedral_meshing.swept_solids` (conforming primitives only: a new conforming
  footprint kind needs its curved surface in `_solids`).
  `polar_segments` N > 0 replaces the footprint by fem `polar_footprint` (swept_meshing "polar" section; module header
  rules): the ring radii are resolved once into the sizing (`polar_sizing`: estimate and mesher read them, exact
  counts, `has_estimated_counts` False), the axis is always z through the window centre (a sliding_interface
  validates against `sizing.polar_centre` / `polar_segments`), only centred circles / z cylinders and window-filling
  boxes conform (`polar_unfollowed`: a validate warning), x / y PML, periodic x / y and boundary_layers raise. Code
  reading the swept footprint as triangle-mesher output (time estimate, GUI texts, em3d port rules) checks
  `sizing.polar_segments` too; off swept tetrahedra the value is ignored (a validate warning).
- Boundary layers (MeshSpec.boundary_layers, `meshing.boundary_layer_sizing` refusals, `TriangleSizing.boundary_layers`):
  `triangle_meshing._layered` turns them into fem LayerChainRequests (outer faces by segment tag, objects by an offset
  containment test at segment midpoints, mirror hi faces from the lo image); swept prisms get them through the
  footprint (x / y faces and objects; z faces use face_sizes). The estimate adds `boundary_layer_triangles` (2 x rows
  x side length / h per side) and the thinnest layer as the smallest size: a change to the row rule changes both.
  `mesh_refinement` scales `first` by the level factor like every size.
- Estimate sequence: one `estimates.estimate_model` per spec (parameters and geometry once, used meshes, estimate_memory
  with parts per mesh / physics, `fitted_memory_estimate` -> plain roles; the run-time stages on first call) feeds
  validate (`estimates=`), build, api.check / `_specs_time_estimate` and the GUI (cached per revision and budget);
  `with_meshes(built)` reruns the memory stages on built meshes. A stage that raised is kept as a `StageError`
  (MESH_ESTIMATE_ERRORS: the message; anything else `internal`: `internal_error_text`, and the GUI's
  `report_internal` gets the traceback): readers report it, never re-run the stage to find it, and a new consumer
  takes a ModelEstimates instead of a try / except around its own estimate calls.
- Memory estimate (`meshing.estimate_memory`; parts per mesh: `_mesh_memory`): MESH_ESTIMATE_ERRORS are model errors
  reported at their node (check_memory then stays silent), any other exception (in the estimate or its fit) an
  internal-error Issue at ('meshes',). Three budget checks: validate `check_memory` (`memory_verdict`: issues at ('mesh', the largest part);
  80 % warnings, the 8 GiB host warning without a host budget), `_sweep_value_problem` (each sweep value, at
  ('study',)) and study_adaptation `_memory_problem` (each next level, stops the refinement). All judge
  `fitted_memory_estimate` (an over-budget study default resolves without its study: solvers sub file "Model path")
  through `backend_memory` at `schema.memory_check_level`: a new budget check does the same.
  Budgets: builder = `gpu_memory.budget_bytes()` minus the pool bytes of other live sessions and
  `host_memory.available_bytes()`; GUI = the worker's last MemoryStatus; CLI check / show = host RAM; api.check only
  its arguments.
- Overridable refusals (`core.model_check`, root rule): `solver_defaults.model_check`, read by
  `schema.model_check_level`; validation reports one with `schema.refusal_issue`, the builder hangs one `ModelCheck` per
  build on every mesh's domain (solvers and features: `model_check_of(domain).refuse`). A second evaluation of a model
  already judged (estimates, the build after its validation) passes `reported_elsewhere()`, never STRICT: it would undo
  the override. A function without a build or domain takes `model_check=SCRIPT_STRICT`. A refusal that validation and build both judge: `definition_helpers.build_refusal_issues` (the error;
  nothing once overridden, so the build's warning is the only one).
- Soft range of a Param (`soft_min` / `soft_max` inside `min` / `max`, the default inside, `soft_consequence`): the one
  way to refuse a computable value by default. `check_value` / `resolve_values` judge the hard limits only; validation
  judges numbers and parameter expressions (`_check_soft_range`), the builder what validation cannot (x, y, state and t
  expressions, values followed by a reused sweep build): its `_check_range` calls that pass `model_check`, once per
  text. A constant is not judged at the build again, so it is reported once. GUI: `FormContext.problem` / `readback` / `soft_mark`.
- No refusal on estimated element counts: a memory or solver-size refusal is an error only on built element meshes
  (`meshing.awaits_built_mesh`); before, validate reports it as a warning with `Issue.awaits_mesh`, so the GUIs let
  Compute through. A type's validate callback just returns its size error: `_Validator._awaiting_mesh` asks it again on
  `with_smallest_counts` and downgrades what vanishes (its text may vary with the counts in digits only, and it reads
  the counts from `vctx.mesh` / `vctx.meshes`). The judgement on the built counts follows in builder `_build` (every
  sweep value, sector and level goes through it), api.check and, over the budget, study_adaptation `_next_level`: a
  caller of validate that acts on an awaits_mesh warning must mesh (`built_mesh_estimates`, kept for the domain stage)
  and validate again. Refused on estimated counts: only a mesh that cannot be built (MAX_MESH_CELLS; its arrays alone
  above the available RAM, `mesh_memory_problem`, checked again in `element_mesh`) and adaptation `max_cells`.
- Memory estimate parts: `core.memory_estimate.MemoryEstimate` (its docstring and `device_peak` / `external_peak`);
  estimator rules: root "Physics definitions" ("Estimates mirror the solver"). A feature whose arrays depend on a
  solver setting (em_fdtd_3d spectra on the stepper's spectrum_precision) sets `FeatureType.memory_estimate_context`
  and reads the physics' MemoryContext (`context.solvers`), never a raw node setting; its physics type needs a
  memory_estimate (`_mesh_memory` builds the context there and raises otherwise). Session reads cache no pixel-sized
  device arrays (a polar display image is gathered on the host), so they book nothing; post-solve field updates do
  (DiffusionSystem flux: `diffusion_system_estimate(flux=, dissipation=)`).
- Build: every step runs under `builder._issue_at(path)`, so an exception becomes ModelError with one Issue at that
  step's node (a solver: ('solver', node), on Automatic its physics; `runner.prepare`: ('model',)), and under
  `ledger.track(owner)` (nesting raises; untracked bytes land in 'other (untracked)'): a new step gets both.
- Build memory: the ledger's `peak_bytes` (pool reserved minus used at the start) relies on `build_session` emptying
  the pool first and no `free_all_blocks` during the build. The record (`Session.build_memory`, BuildFailed /
  StudyFailed `.build_memory`, summary.json) is CPU data only, so it travels with an exception without its frames.
  Build, run and outside-pool records are judged by `builder.estimate_verdict` ('over' / 'unaccounted'); a cpu build
  against the range up to all host items (`_memory_record`: its trace holds them too), so only an array no item lists
  and that exceeds the unbuilt and library-held host items (a SuperLU factor) is seen there. Free pool
  blocks stranded beside earlier open Results hide temporaries from the high-water marks (`estimate_gap` takes the
  nearest point of [measured, measured + unseen]): a run beside open Results reads low (adaptation_tensor_strip_heater
  second run: build peak -61 %, alone -12 %), so judge estimators on a fresh process.
- Session lifetime: `Session.close()` / `study.release_session` (docstrings); the Simulation it clears is dead. The
  leak warning compares process-wide pool counters, so a later live session reads as a leak (api `Results.close`
  skips the check then).
- GPU OOM = `gpu_memory.is_out_of_memory` (cupy pool or a CUDA library allocation failure; host MemoryError is
  ordinary), never a type or text match of its own. Build: Issue at the failing step (outside one ('model',)), memory
  released before BuildFailed / StudyFailed (`out_of_memory=True`); run_study closes the session that ran out. A
  handler that turns failures into NaN / warnings re-raises it (study series, live fields), except
  `Session.derived_values` (NaN and a warning: the run's results stay).
- Conformal boundaries (root "Physics definitions"; honouring types, cut geometry: core sub file "Cut geometry"):
  one host `boundary_locator.geometry_locator(ctx)` per build, also during create (`BuildContext.conformal_locator_of`:
  2D FDTD conformal pole weights). It tests float64 points by the build-mask
  rules (`geometry.rasterize`; 3D `geometry.contains_points_3d`, where a new 3D kind or prism option goes), so a
  centre within float32 rounding of an edge may disagree with the build mask: callers fall back to the staircase
  link. Conformal self-test cases run with conformal_boundaries on only and tolerances below the staircase errors, so
  a silent staircase fallback fails: keep it so in new cases.
- Subpixel smoothing (averaging and ownership: em sub file "Subpixel smoothing"):
  `subpixel_geometry.interface_geometry` runs once per mesh in a 'subpixel geometry' ledger stage after 'materials'
  (issues at ('solvers',)). `subpixel_memory_estimate` is rough (bounding-box perimeters), within the ledger
  tolerance only because the arrays are small. The build is backend neutral (`array_module_of` the coarse index /
  `domain.xp`, host work by `to_host`): a new array op there must exist in numpy and cupy alike (no `cp.` names, no
  cupy-only kernels).
- Static materials: `geometry.material_paint_order` / `paint_material_index` is the one painting order (later
  materials win whole cells, a selection containing 'all' only fills uncovered cells) for builder, preview,
  validation, meshing estimates and the symmetry check: never a local order. Only properties the material sets are
  written (unset arrays keep the MaterialGrid defaults); which arrays a set property writes:
  `builder.merged_property_params` / `owned_property_writes`, shared with `Simulation.add_material` (its script
  differences are in its docstring; script names and defaults follow the model: `waveform`, EM point `current`
  1e-3 A). Code asking which property writes an array (eps_xx / _yy / _zz win over eps_r) uses `schema.array_owner`.
- An `optional_material_schema` array exists only when triggered (schema comment): a solver reading one checks
  `materials.property_names()` first.
- A material value of state names or t becomes a DynamicMaterialUpdate '<material>.<property>'
  (`builder._dynamic_update`), ahead of the time updates and user couplings. CPU code asking "is this property
  dynamic" (estimates, refactorisation choices) uses `definition_helpers.dynamic_material_values` /
  `material_follows_state`, never its own name test.
- Feature values of t (Param `time_dependent`): the apply hands them to `BuildContext.follow_time` (docstring: when
  the setter runs; `definition_helpers.uses_time` tells the apply). A setter is cheap and incremental (a source adds
  the change to its applied array; a face value updates in place: `DiffusionPhysicsBase.set_face_value`,
  `FluidPhysics.set_face_value`), never re-allocates per step and is not re-called for an equal value.
- resonance_monitor: a new time-stepped physics with a point probe declares a `ResonanceProbe`
  (`definition_resonance`) instead of copying the feature (numerics: core sub file "Resonance finder").
- periodic_condition and infinite_elements on element meshes: a type builds its FeatureType with the factories of
  `definition_periodic` / `definition_infinite` (texts and type rules as hooks; physics-neutral, contract
  shared_features_physics_neutral), never a copy. Parameter names, choices and order are model JSON: one factory
  change reaches every type using it. `apply_periodic_conditions` resolves over the registered type's Params and
  runs at create (after the mirror faces, before anything that reads ties or copy factors), so the feature's own
  apply is None; the solver takes `add_periodic_condition(PeriodicCondition)` / `set_infinite_elements(...)`.
  `periodic_conditions(ctx, physics_spec)` is the one build-time list of a physics' conditions (the force feature
  reads sector copies from it).
- bem_exterior: `definition_bem_exterior` holds what the types share (name, max_boundary_dofs Param, one-open-boundary
  and opposite-plane rules, memory / build-time items, solve sentence; same contract); the potential and the magnetic
  module each build their own FeatureType (medium, face rules, texts) on it.
- force_calculation (body force / torque totals, `definition_force`): a type passes its stress-field reader
  (solver -> (flux, intensity): electric (D, E), magnetic (B, H)), a `stress_gaps` reader when it has unmeshed thin
  gaps (bound at the first evaluation, after every feature was applied) and texts to `force_feature_type`, wraps its
  scalar_outputs with `with_force_scalars(own, dims)` and appends `force_scalars_help(dims)`, never a copy. Its
  runtime `ForceTotal` reports the scalars itself: `solver_hooks.ScalarFeature.feature_scalars(solver)`, merged by
  `Session._physics_scalars` into the solver's `scalars()` (the one scalar read), so a new feature total needs no
  edit of the solver classes. Types running in 2D and 3D (dims None) set `PhysicsType.scalar_outputs_dimensions`
  (their scalar_outputs then gets dimensions=, through `schema.physics_scalar_outputs`, the only caller; without it
  the force names raise), so planar 2D declares force_x / _y, torque_z only and ForceTotal reports the same
  (declared_force_suffixes of the model's dimensions). Mirror planes, sector copies and the
  infinite-element layer are resolved at apply (build errors where geometry decides; validation repeats them on
  bounding boxes / shared objects). A body crossing both cuts of a translation is an overridable refusal: the cut faces
  leave the surface (`_leave_out_cut`), the force is one period's, the torque NaN (`ForceTotal.per_period`).
- electrostatics_bem has no field beside a body to take a stress from: it uses `force_feature_type` (stress_fields None)
  for the Params, names and shared validation and replaces apply by its own ScalarFeature (`physics/potential/
  forces_bem.py`); a change of those rules reaches it, a change of `ForceTotal` / `_apply` does not.
- Time-stepped force types (`force_feature_type(transient=True)`: magnetic_fields_transient / _3d,
  magnetic_fields_h_transient / _3d, electric_currents_transient): the runtime is a `ForceSeries`, registered at apply through the solver's
  `add_step_recorder` (a new time-stepped type needs that hook: record(solver) after each step whose fields are
  published, clear() in reset_records); one stress evaluation per every_n_steps-th record, scalars from the latest
  record or evaluated on read once per (n_steps, time). Its memory_estimate takes the context (the type needs its
  own memory_estimate); the type adds `force_time_items` to its time estimate. A solver whose items partly live in
  a turning rotor frame exposes `rotor_frame()` -> (rotor mask per item, to_lab, name): `ForceTotal` turns a body
  whose stress items are all in it to the lab (before moment_about) and refuses one split across the frames.
- BuildContext masks: the cached ones (`object_window_mask`, `object_box_mask`, `perimeter_mask` / `_weights`) are
  shared across features: never write into them (cupy has no read-only flag); `domain_mask` is fresh. Object-perimeter
  fluxes (heat_flux, convection, radiation, current_density, ...) take
  `definition_helpers.perimeter_flux_weights(ctx, solver, objects)` (adds the (r, z) / polar face scales), never
  `ctx.perimeter_weights` alone; `geometry.perimeter_weights` weights each exposed face by |normal| (curved edges
  within ~2 %, rectangles exact; the raw staircase is +27 % on circles). 3D Cartesian tensor meshes (`BoxMasks`): the
  perimeter is the union's voxel faces on its bounding box + 1 cell, `perimeter_weights` a `BoxValues` (area / cell
  volume, |normal| from a [1, 2, 1]-smoothed gradient summed over the neighbouring surface cells as in 2D and read
  at the face, half a cell out: at the cell centre a curved surface's normal tilts away from the face axis, a voxel
  sphere of r = 6 cells then ~5 % short; the 2D rule reads at the centre, ~0.2 / R short with R in cells), staircase kept on thin
  cells and right-angle edges so boxes on cell faces are exact); a consumer reads it on its box (`DiffusionPhysicsBase.add_boundary_flux`,
  `HeatPhysics._weighted_cells`), never via a window-sized array. 3D sectors refuse it (metric face areas).
- An object outline ends where the object continues: a source on the outline carries nothing on a model mirror plane.
  Rectangular perimeters count every window side as covered; the edge tags / object faces of element meshes include
  them, so a new outline source there takes `fem.object_surfaces.object_facets` (`make_apply_inward_flux`;
  `CurrentSourceHost` of the AC / transient currents drops them itself).
- Session reads: Session checks arguments, picks the mesh view and delegates to `session.access` (root "Meshes per
  physics"); a cross-mesh read asks the SOURCE view's access (`values_on_window(target, ...)`, `values_at(points)`).
  `Session.values_at(physics, field, points)` is the public point read on the physics' own mesh (tensor: Cartesian 2D
  windows only, clamped to the window centres; tetrahedra: (n, 3) renderer samples, NaN outside, no cross-mesh).
- Display reduction (`viz.display_reduce`; viz never imports model): `display_field` (live frames, the canvas,
  snapshot display images) reduces the window plane on the run backend before the host copy (TensorAccess caches the
  AxisPlans per (max_pixels, axes); their device index arrays are made once per array module). The pixel count is
  `display_shape` (per axis one pixel per finest cell, never fewer than the cells, both axes shrunk by one factor),
  the mode `default_reduction(FieldInfo)` (SIGNED_REDUCTION / UNSIGNED_REDUCTION: change the default there, never
  per caller). Only fmax / fmin / take / add / where go to cupy (cupy's ufunc.reduceat is add-only: no
  `np.maximum.reduceat` on device arrays), no host read inside a reduction (selftest display_reduction's fake array
  module); its device temporaries stay within `reduction_temporaries` (booked by meshing `_display_read_elements`
  in the 'snapshot cut fetch' phase; 'mean' takes 3-4 x the plane and is not booked: only on request). Triangle
  rasters: the centre sample plus the display nodes binned per pixel (host; 'mean' weighted by the node areas);
  tetrahedra: the sample lattice (no max_pixels); polar / spherical: the containing-cell image plus the cells binned
  per pixel by their drawing-plane centres (host, `_mapped_bins`; 'mean' weighted by dr r_c d_angle).
- Analysis values vs display images: peak / mean values are display data (profiles, readouts and derived values of
  them would be envelopes). `Session.stored_field` is the one snapshot read: window cells within _SNAPSHOT_PIXELS,
  else the cell under each pixel centre (`TensorAccess._sample_indices` / `_nearest_cells`, bit-identical to every
  earlier save: never change that rule) with the display_field image in `FieldData.display` (absent when nothing is
  reduced). Display paths go through `field_data.display_data` (the image, else the values if they are not
  peak / mean reduced), analysis paths through `analysis_data` (raises on a peak / mean FieldData, drops the image);
  a new FieldData producer or reader picks one of the two, never `.values` of whatever arrives. Live frames are
  display data only. The snapshot byte budget (`study._field_bytes`) and results.npz carry the image (io sub file).
- Derived values over the unfolded model: every access kind reduces the drawn selection plus its images over the
  mirror faces it touches through `FieldAccess._mirror_images` (one rule; core sub file "Mirror planes"): an image
  equal to the drawn part reuses its sum (even integrands cost nothing), mean = unfolded integral / (2^k drawn
  measure). Every field read there needs a parity (renderer FieldInfo, else the type's state_fields entry; none:
  ValueError), so a new field read by mirrored derived values declares `FieldInfo.parity`.
- Ring angle of a derived value (`Session._ring_angle`; mean / integral / mode_volume, `RING_WEIGHTED_OPERATIONS`): the
  ring_angle of the axisymmetric physics whose fields the expression reads (no field read: every one on the mesh).
  Orders differ only for an `ORDER_SPLIT_READERS` pair (`azimuthal_order_issues`: an info, both read one physics
  through such a feature and share no coupling); a value whose angle is then ambiguous is judged by
  `definition_helpers.ring_angle_conflict`, the one rule of Session (raises: NaN + warning) and validate (error at the
  derived value). A new feature that lets orders differ joins ORDER_SPLIT_READERS only if no field passes between the
  orders (one-way reads).
- 3D field access: every 3D read (cuts, `segment_profile`, `volume`, snapshot cuts) slices planes from
  `TensorAccess._plane_source` (the renderer's `device_plane`, else ONE `device_field` volume per read, shared inside
  `Session.shared_plane_reads`), never a device_field per plane; host volumes come one z plane at a time. A closed /
  loaded Results has no `field(plane=)`, only `snapshot_field(..., plane=)` (nearest `StudySpec.stored_cuts` plane).
- `FieldInfo.requires_study` fields stay in `output_fields`: code listing readable fields filters through
  `Session.available_fields`; reading one outside its study raises ValueError (derived values: NaN + warning).
- An error raised only because an optional package / program is missing on this machine (gmsh, nvmath-python,
  MUMPS / PARDISO) sets `Issue.missing_package`: selftest examples_validate lists such files as not checked instead of
  failing; the model stays valid elsewhere. `schema.solver_backend` 'auto' resolves 'gpu' on cupy alone until a
  thread asked `gpu_available` (worker start, api `_apply_backend`), then on the driver's answer.
- Validation never raises (a callback exception becomes an 'internal error in <owner>' Issue). A type's validate runs
  after the generic checks (unknown keys, visible param values, 'ref' / 'names' targets, selection kind / object_kinds
  / counts, `requires_uniform_mesh`): do not repeat them; ValidationContext helpers return None / [] for problems
  reported elsewhere. Model-wide material checks run once (`definition_helpers.reports_model_checks`; EM: the first
  physics of family 'em'); domain size is reported at ('geometry',). Messages name the offending value (`short_repr`)
  and the valid alternatives. Material properties per present type are judged in `check_materials`, the one place:
  user-set ones no present type reads warn (`_check_unread_properties`; library-merged ones are never "unread"), and
  a property a present type declares in `PhysicsType.ignored_material_properties` (another type reads it, this one
  runs without it) is a warning saying what the type computes instead, naming the library material when merged from one
  (`_check_ignored_properties`, selected materials only): a type that silently drops a property that changes the
  physics declares it there instead of a check of its own. Checks see the base parameter values only; `_check_sweep` re-runs parameters, geometry,
  domain size, `estimate_mesh` and (with a budget) `estimate_memory` per sweep value.
- Worker (`worker.py`; GUI side: gui sub file): the only thread touching cupy or a Session in the GUI process; events
  carry CPU data; Progress / LiveFrame / LiveResults / MemoryStatus are `take_latest` slots, the rest queued. Each job
  ends with exactly one final event (Built / BuildFailed, StudyFinished / StudyFailed; a run may first emit Built /
  BuildFailed per sweep value). LiveResults timeseries above 4000 samples are min / max per bin
  (`decimation_stride` > 1): never FFT them. A `call(fn)` made for an older session (`Built.session_serial`) fails.
  A new study sets its summary `tick_unit` (default 'step').
- Progress stages: every study run creates one `study._StageProgress(emit, names)` (only the stages this run has) and
  hands `stage_emit(name)` to each stage as its `emit`; a new study type or stage does the same, else the bar restarts
  at 0 per stage. A stage emits its own fraction 0..1 (solve counts: `_count_progress`; fixed points:
  `_fixed_point_fraction`, never decreasing); messages name the physics (`_physics_text`). Progress wall times and
  rates (and first-item 'all N about' estimates) start and read `study.run_clock()` (a pause in
  `RunControl.checkpoint` left out), never time.perf_counter(); summary wall_time stays the wall clock.
- `run_study` (docstring: never raises, which session it returns): a sweep closes the previous value's session
  first, a failed last value its own (`session_live` False); a non-OOM failure of a single run keeps its session.
  Failed sweep values are listed in the sweep table `failed` (status stays 'completed'; api 'partial', CLI exit 1);
  a feature result a value cannot produce is left out with one warning per key (`_feature_results`), and a stationary
  loop that does not converge stays 'completed' (`fixed_point`, sweep table `converged`). Loops that stop on a cancel
  between items test `control.checkpoint_cancelled(service)`.
- Study loops of several builds (sweep values, parameter sets, parity sectors, refinement levels, estimation
  points) build and run each item through `study._build_and_run` (release, build, StudyStarted once, run;
  failures as `_RunFailure` text, an OOM closes its session at once, a non-OOM failed run's stays live for the caller)
  inside one
  `study._collect_baseline` per study (a full collect, then gc frozen: the per-item releases are COLLECT_WHEN_LIVE;
  never nested); sweep tables (plain and sector sweeps) go through `study._SweepTable` (rows, `failed`, `builds`,
  no-value StudyFailed, a failed last value's cleanup). A new loop or table column uses them, never a copy.
- Stationary fixed point (`solve_stationary`, also the background step of frequency_domain / mode / eigen studies;
  rules in its docstring and the fixed-point param helps): with a loop-back coupling the loop never converges in
  sweep 1 (`_has_loop_back`: that sweep solved with slots from before the solve, so a stale fixed point showed a
  change of ~0: slug_flow_graetz returned the previous value's T every second sweep value); a non-finite change raises
  (NaN compares False and would run all max_iterations). Warm starts: `solver_hooks.WarmStartSolver`. A sweep within
  tolerance ends the loop only if no relaxed / mixed material value (`judged_at_convergence`) is far from the one its
  fields ask for (`_worst_mismatch`): a value wrong by decades can leave the primary fields unchanged. A new kind of
  loop-back update whose target can become insensitive to it must set that flag.
- Reused sweep builds (`SweepSpec.reuse_build`, `sweep_reuse.py`): `reuse_issues` lists what refuses it (validate
  `_check_sweep` reports them at their node paths, `_run_sweep` fails a refused spec through `_fail_sweep_setup`);
  what follows the sweep is a `Param.follows_parameters` feature value / physics setting of parameters only, or a
  material value `_material_follows` accepts (every type reading it non-EM and the property `state_dependent`, none of
  its arrays in the `CouplingType.kept_material_arrays` of an enabled coupling acting on the material, else a
  `refusal_issue`, which `_run_sweep` answers with one build per value when overridden: the
  "materials_changed of an array it reads re-solves" contract, coupling sub file). The first build gets
  `live_parameters` (builder.build keyword: a custom build callback must accept and pass `**options`, as api's
  `_BuildRecorder`); a flagged value's apply (a setting's: the create) sets its build value, then calls
  `BuildContext.follow_parameters` (mechanics `follow_load` / `follow_held_values`), which registers a
  `ParameterFollower` only for a live raw value on a `solver_hooks.RerunSolver`; a material value is repainted by
  `builder._follow_material`. Followers keep host data only. The session is kept only when every physics is a
  RerunSolver (`non_rerun_physics`, else an info line and one build per value) and every following value a live
  parameter reaches got a follower (`unfollowed_values`, matched by its raw spec dict: an apply skipping
  follow_parameters on some grid kind / study gets a warning and one build per value) and no material repaint would
  overwrite a design region (`design_repaints`, likewise): per later value
  `Session.set_sweep_value` + `reset_run_records` (take kept snapshots before), then `_run_built`; a failed run drops
  it (the next value builds anew); table `builds` counts builds. Feature values / settings are not range-checked per
  value (material values are, by their Param): flag only unbounded params, or check the bounds in the setter (EME
  wavelength, AC frequency > 0, doping >= 0: a ValueError fails that value). `estimate_overheads` prices the one
  build, `estimate_time` still every value's run. A repainted operator coefficient re-assembles and sets the solver up
  inside the run (a multigrid re-setup reaches the build peak): memory estimators book their run re-assembly phases
  when `definition_helpers.material_follows_sweep` says so (potential, heat; others still only for state-following
  materials). The build sees only the value spec (`sweep_value_spec`: study.sweep None), so an estimator asking
  whether a sweep reuses its build reads `definition_helpers.reused_sweep` (the value spec's
  `StudySpec.reused_sweep`, a plain attribute that is never saved), never `study.sweep`.
- Conservation checks (`conservation.py`; summary.json 'conservation', api.run_pipeline `_conservation`): run after
  every finished run on the live session (`solver_hooks.ConservationSolver`) and the host result dicts (each sweep
  value). A balance residual is imbalance / gross throughput (sum of the per-cell / per-face / per-carrier
  magnitudes, never of the net totals: a flow through the model nets to roundoff); CHECKS holds every threshold (a new
  check is a CHECKS entry, an unknown name or a negative residual raises; a NaN / inf residual, e.g. of a non-finite S
  matrix, is a failed check, never compared: NaN passes every `>`); fail_above turns completed / partial
  runs 'failed', so a fail threshold stays far above solver precision and is None where a legitimate configuration
  exceeds it (resonance_q_positive: PML artefacts; mode_fraction_passivity: monitors inside a resonator). A
  configuration a check cannot judge returns {check, skipped: reason}, never a guessed residual; a check that raises is
  skipped too, with a run warning (a kept array its solver dropped: the check is dead, not passed). Result checks key on
  result content (`s_matrix_*` extras, normalised xy `fraction_*` series, a `q_factor` column, the terminal current /
  charge column), so a new result reusing those names is checked too. Solver balances cover the last build only (a
  sweep that builds per value: its last value; open: per-value hook records need the sweep table and api plumbing).
- Time-dependent start: `_run_time_dependent` has no t0 pass of its own; couplings that must reach their target's
  initial state opt in to the runner's initial transfer (`CouplingTerm(initial_transfer=True)`, coupling sub file
  "Runner and couplings"), run by the first `advance` of a run, so reused sweep builds (clock reset) and scripts get it
  too. Its t0 snapshot is recorded before that pass (the targets' unstarted state).
- Study catalogue: `study.register` registers time_dependent, stationary, frequency_domain and mode_analysis, then the
  `study_*.py` modules in registry order; which physics types run a study is `PhysicsType.supported_studies`
  (api_reference per type), what a study does its `StudyType.description` and the module docstrings. frequency_domain
  scans wavelengths, frequency_response frequencies in Hz. Optomechanics: `em.definition_common.eigen_solved` tells
  the FDFD estimator / resonance_table which FDFD physics is eigen-solved (one no optomechanical_coupling names runs as
  background, yet `_check_background_study` still refuses readers of it: its type lists the study); the solid field
  om_integrand exists in both `OPTOMECHANICAL_STUDIES` (FieldInfo.requires_study takes a tuple: readers go through
  `required_studies` / `available_in`, never compare the raw value), filled by the shared mechanical stage.
- Quantum noise (`study_quantum_noise`): the optomechanics stages through the public helpers of
  `study_optomechanics` (`optomechanical_roles`, `coupled_optical_modes`, `solve_optical_stage`,
  `solve_mechanical_stage`, `MODE_COUNT_PARAMS`: a change there changes both studies; a coupling whose resonance was not
  found has a table with 'absent' True and nan rows, skip it when you choose a coupling; an `OpticalLoadSolver`
  gets the solved light before its own eigen solve; a cavity_drive refuses a coupling table with 'dispersive' False), then one handler per quantum
  feature kind (`_QUANTUM_STAGES`, `(kind, handler(QuantumRun, records))`, run order) or a solver-filled kind
  (`SOLVER_FILLED_KINDS`). Quantum features attach `definition_quantum.QuantumFeatureRecord`s to the solver's
  `quantum_features` list (`attach`); a record kind no stage handles is a validation error and a run refusal, never
  skipped. Optical physics of the study: spec side `definition_quantum.quantum_optical_physics`, run side
  `record_optical_physics` (one rule; `eigen_solved` reads the spec one). Rates cross into `quantum_seam` in rad/s, Hz
  only via `hz_to_rad` / `rad_to_hz`; `open_sol.quantum` is imported by `quantum_seam` alone, which physics imports
  inside functions only (import contracts `quantum_importers`, `physics_quantum_seam_lazy`).
  Without quantum features the run equals optomechanics (selftest `quantum_noise_optomechanics_parity`).
  The mechanical_bath stage runs first: later stages read `run.mechanical_modes` (`definition_quantum.bath_modes`
  dicts = the `MechanicalModeData` fields, g0 rad/s, NaN without a coupling row), never the solid's tables again.
  Then cavity_drive (sets `run.drive`, appends `COOLING_COLUMNS` to the bath tables), quantum_readout (fills
  `run.readouts`: feature name -> `ReadoutData`), feedback_cooling (reads a readout by name),
  microwave_optical_transducer (reads `run.drive` at the main detuning and the solid's `electromechanical_couplings`;
  only bathed modes take part; the circuit does not act back on the cooling / readout numbers), parametric_source last.
  A source's numbers are computed once (`_parametric_numbers`, cached in `run.parametric`): a quantum_readout named in
  a source's `readout` is filled from them by the readout stage (not put in `run.readouts`, needs no drive), the
  source result by its own stage. The source reuses `_drive_optical_mode` (idler: its number and the idler_* value
  names), never a copy. Staged records are cleared (result, notes) at run start: no stale result survives.
  A bathed mode is just the one nearest the solid's target_frequency: under a standing (mirror-plane) whispering-
  gallery wave a wine-glass mode has g0 = 0 by symmetry, and every cooling / readout / feedback number of it is empty
  (the drive warns: `_uncoupled_mode_notes`). Disk models and self-tests aim target_frequency at the breathing mode and
  check `g0_share` = 1.
- Quantum seam units / frames: the unit table in the `quantum_seam` header (records rad/s, `open_sol.quantum` Hz,
  one conversion each way). Detuning Delta = omega_L - omega_c (negative = red = cooling) everywhere; drive input
  covariances are in the input-carrier frame, readout angles from the port's output carrier. `readout_spectra` works
  without mechanics (shot noise / filtered squeezing). `OpticalModeData.channel_rates` is the one port split (drive
  port at kappa_external, other ports, internal loss = rest); a negative rest raises. Sources (`parametric_squeezing`,
  `kerr_squeezing`): the pump chain P -> |alpha_p|^2 -> gain -> sigma is in the header (sigma = sqrt(P / P_1) exactly;
  threshold_power = P_1 sigma_th^2); chi2 angles are in the gain frame (0 amplified, 90 deg squeezed), Kerr angles
  from the output carrier; pair channels are named 'signal:<port>' / 'idler:<port>'.
- Drive / readout / feedback relations (one drive per study, readout and feedback need it, couplings on its optical
  mode, coupled solids need a bath) are validated in `_drive_relation_issues` on resolved values, the source relations
  in `_parametric_relation_issues` (no cavity_drive on a source's resonance or on its coupling's pump resonance, one
  source per readout, no feedback from a source's readout); the per-feature rules stay in the feature validates. An
  empty feedback readout is the only readout of the drive (a source's readouts never count), as
  `_solve_feedback_cooling` resolves it from `run.readouts`: change both together. Conservation reads any 'xy' result with `uncertainty_margin`
  (`quantum_uncertainty`, `quantum_commutator` checks): a new quantum result that carries them is checked for free.
- Optimization study (`study_optimization`): any physics satisfying `AdjointSolver` joins (FDFD, EME, NLFD and the
  diffusion physics through `core.fv_adjoint.DiffusionDesignMixin`); its `eps_sensitivity().cell_gradients` names the
  material arrays the regions write (heat k_xx / k_yy, potential sigma_dc_* / eps_dc_*), whatever the property. A new
  adjoint physics sets `objective_unit` (the log / label unit of J). Robust runs solve 3 scenarios per evaluation, the
  nominal one last; time_counts 'scenarios' multiplies `definition_helpers.optimization_evaluations`, so recipes never
  multiply it themselves. `material_cost` (DesignRegion.cost_terms) enters J and its gradient in the study, never in a
  physics' eps_sensitivity. Density vectors are split by `region_slices()` (n_variables per region).
- `PulsedDesignSolver` (em_fdtd_3d): the study's auto_shutoff / max_duration and a checkpoint go to
  `configure_design_pulses` for the run (checkpoint removed at its end). A cancel can then come inside an evaluation:
  `_DesignProblem.restore_last` puts the last solved densities back. Such a solver follows its own regions only;
  another physics' design region on its mesh is refused.
- `DesignFollowingSolver` (em_eme_3d): takes dJ/d eps only where the design lies; the study hands it the regions other
  physics write on its mesh (`follow_design`) before the first solve.
- Minimum width / gap (`_LengthScalePhase`; settings on the study, for every design region alike): a separate MMA phase
  after the last L-BFGS-B stage, then check, clean-up only if the check fails, and one more solve
  (`evaluate_finished`: nominal design, also in a robust run, so its J is not the robust J). With both lengths 0 the
  phase object is never made. A new design_region type gets it by having a planar `map.layout`; one with other settings
  names for beta / filter_radius needs its own case in `_length_issues`.
- Volume limit (setting volume_limit, `model/volume_limit.py`): MMA (`constrained_ascent`, also the loop of the length
  phase) replaces L-BFGS-B, which takes bounds only, in every stage; without a limit no `VolumeLimit` is made and the
  L-BFGS-B path runs unchanged. The fill is the volume-weighted projected density at the nominal threshold. It is off
  by default and compliance alone never asks for less material: `design_issues` of the solids warns without a limit
  or a material_cost.
- Shape parameters (`definition_shape`, feature shape_region of em_fdfd_ez / _hz, em_fdtd_3d and em_eme_3d): the table
  entries are expressions of model parameters; `_ParameterFormulas` reads the raw ones (`feature_spec.params`, not the
  resolved values) and differentiates them exactly, dependent parameters included. Only the outline follows a varied
  parameter; geometry and mesh keep its start value (warning). No minimum length phase; robust runs move the edges by
  robust_edge_shift. Another physics gets the feature with an `add_shape_region` that builds a region of
  `core.shape_map` (tensor mesh in the plane; tetrahedra would need polygon-element areas) and a FeatureType with
  `SHAPE_PARAMS`, or `shape_params(plane)` for an outline in another plane (em_eme_3d: 'zx'; `shape_outline` and
  `validate_shape` take the same plane).
- StudySpec.solved_physics ([] = the Protocol decides; only in a study with `StudyType.supports_solved_physics`): the
  physics the study solves itself; the others, also of a type listing the study, run as stationary background
  physics (allowed as coupling sources into the listed ones). Run side `study._selected_physics` into
  `_solver_roles(selected=)` / `study_optomechanics.optomechanical_roles(selected)`, validate side `_solved_by_study`
  (`_check_solved_physics`, `_check_background_study`): both must read the list alike. A type definition whose rules
  depend on the study asks `spec.study.solves(name)` (mechanics `definition_common.background_context`).
- Joint modes (`CouplingType.joint_modes`, `solver_hooks.JointModeSolver`): the only couplings allowed between two physics an
  eigenfrequency, optomechanics or quantum_noise study solves. `study.joint_order` puts the source first (its eigen solve and
  its g0 tables), `study.join_modes` right before the target's own solve hands its modes over; the runner coupling carries the
  attribute `joint_modes` too, read by `study._refuse_solution_readers`. Once joined, the source's own modes are no modes of the
  system: whatever collects modes (`QuantumRun.mechanical`) leaves out `study.joint_sources`. The coupling type's validate must
  refuse every other study. They are linear in the amplitudes: the order warning of `azimuthal_order_issues` skips them.
- Stress stiffening (`solver_hooks.PrestressSolver`): a study eigen- or harmonic-solving solids calls
  `study._solve_static_states(runner, solved, with_loads, emit)` right after its background stage (with_loads False
  only in frequency_response: its loads are the drive).
- Port sweep (`study_port_sweep`; its Protocol `PortSweepSolver` lives there): one build, one pulse per port with the
  stop rule of `study._run_harmonic_pulse` (change both together). The solver zeroes its own state between pulses, so
  the study is in `sweep_reuse.REUSE_REFUSED_STUDIES`. The physics prices its own steps over all pulses
  (em `definition_sparameters.pulse_totals_estimate`): `time_estimate._with_study_steps` knows no step count for this
  study.
- Linear buckling (`study_buckling`, `solver_hooks.BucklingSolver`): the hook solves its own static state inside
  `solve_buckling` (no `_solve_static_states` call), the eigen phases of the memory estimate are reused.
- Pull-in (`study_pull_in`, `solver_hooks.PullInSolver`): the solid's hook moves the electrostatics itself, so the
  study takes the names in the curve's `moved` out of `recorder.fixed_physics` (they were solved as background); a
  hook that re-solves a background physics per point must report it the same way. Every FEM solid has the methods;
  one without an electrostatic_transducer raises, validation says it first (mechanics `pull_in_issues`).
- Load path (`study_load_path`, `solver_hooks.LoadPathSolver`; mechanics shell and frame): equilibria over one load
  factor as `_numbered_snapshots` ('path point k', the last live); the hook solves the static state of the constant
  loads itself and reads the study's settings by name.
- Periodic steady state (`study_periodic`, `solver_hooks.PeriodicSteadyStateSolver`; the harmonic balance of
  magnetic_fields_transient and magnetic_fields_transient_3d): a study run on a type whose `steps_in_time` is True
  without stepping it; the hook starts from rest (it calls the solver's `reset_records`) and its samples are
  `_numbered_snapshots` ('sample k', the last live).
  Its `HARMONIC_CHOICES` / `SOLVER_OPTIONS` mirror physics/magnetic names (no physics import in model/): keep in step.
  A type's definition sees the study by `spec.study.type` (physics/magnetic `definition_periodic.is_periodic_study`,
  not model.definition_periodic).
- Physics drives (`solver_hooks.PhysicsDriveSolver`, frequency_response; brillouin_scattering): after the background
  stage and the static states, before `reset_frequency_response`, stage 'Optical drives' (only when a solved physics
  has drives) calls `bind_physics_drives(runner.physics, progress)`: the hook through which a feature of a solved
  physics reads a background physics' solution (root "Physics definitions"). The hook must leave the background
  physics' state as it is (extra solves through `solve_moved_beam`, which touches no solution, monitor or counter),
  since snapshots and results read it afterwards. The solve flow lists the step for the features in
  `definition_helpers.PHYSICS_DRIVE_FEATURES`: a new drive feature joins it.
- Modal nonlinearity (`solver_hooks.ModalNonlinearitySolver`, eigenfrequency): stage 'Nonlinear mode coefficients'
  runs after the resonance snapshots of a completed solve, only when a solved physics has `duffing_features`; the hook
  must leave the shown resonance and solution as they are (mechanics sub file "Duffing models of the modes"). Its
  solve-flow step follows `definition_helpers.MODAL_NONLINEARITY_FEATURES`.
- Background studies (`StudyType.background_study` 'stationary'): validate accepts a physics supporting the study or
  its background_study, needs >= 1 supporting the study itself and refuses an enabled coupling / material property
  reading a solved physics (`_check_background_study`, remedy `StudyType.feedback_alternative`; exceptions
  `coupled_points` and `solution_feedback`, below). A new one starts from `_solver_roles` (solved = solvers satisfying
  its Protocol; the rest must have dt_limit inf) and `_background_stage`. frequency_domain: a time-stepped background
  physics must have `attach_harmonic` (em_fdtd_*: `_run_harmonic_pulse` steps only those, never `runner.advance`,
  which would step the background too).
- frequency_domain sweep_method 'reduced': `_solve_wavelengths` starts every harmonic physics' reduced basis
  (`ReducedWavelengthSolver`, PhysicsType.wavelength_sweep_methods; validate also refuses element meshes) before the
  line-block plans and finishes it in the same finally (summary wavelength_sweep); the coupled wavelength scan refuses
  it (materials change per wavelength).
- Coupled wavelength scan (`StudyType.coupled_points`, frequency_domain only): `_run_coupled_wavelengths` is chosen when
  a runner coupling or DMU reads a harmonic / pulsed physics; validate turns the reader errors into one info only when
  every physics lists the background study or runs on one of its `PhysicsType.coupled_wavelength_grids` (em_fdfd_3d on
  tetrahedra, which has no stationary study); else the errors name the physics that cannot join (em_modes, FDTD).
  Nothing is reset between wavelengths (list order = scan direction); a harmonic solver needs a settable `omega`
  property (FDFD, BOR, EME).
- Derived series (`_SnapshotRecorder(series_axis=)`: time_dependent, frequency_domain): summary `derived_series` lives
  in summary.json, not results.npz; a sweep table keeps one per value. `_SweepTable.append` (every sweep loop)
  emits `SweepValueDone(..., sweep_table_copy(table))` after every value, also a failed one.
- StudySpec.stored_fields [] (the default) stores every `session.available_fields()` entry in each snapshot
  (`_stored_field_keys`): a new renderer field must be readable after every study solve its `requires_study` allows,
  else every default run of that type fails at its first snapshot.
- GUI run features (`FeatureType.gui_run_studies`, `schema.with_gui_run_features`): only a GUI Compute adds them, so
  a headless run of the same spec has no such result; the tuple must mirror the feature's validate rule, else a GUI
  Compute fails at a feature the tree does not show.
- Snapshot solutions (`RunControl.keep_solutions`: GUI worker on, `api.run` / CLI / self-tests off): which solution a
  snapshot keeps per physics is `_SnapshotRecorder._solutions`, how it is read back `Session.snapshot_field` /
  `restored_snapshot`. A new study that selects a kept solution (modes, resonances, harmonic frequencies, channels)
  passes `selections` to `record` and selects through `study._select`; one that re-solves a physics after a snapshot
  must not put it in `recorder.fixed_physics`. Solutions never leave the session: code copying snapshots out of it
  (kept sweep snapshots, parity-sector merges, adaptation `keep_levels`) drops them.
- frequency_response: setting `snapshots` ('all' / 'last' / 'none') gates only the recorder; solver-side per-frequency
  records (harmonic probes, reaction tables, ports, mode projections) never depend on it, so a new per-frequency
  output belongs in the solver's records. A ReducedSweepSolver's `publish_frequency_response()` runs after every sweep
  with a solved frequency (also a cancel), before the 'last' snapshot.
- Solution feedback (`StudyType.solution_feedback`): only a study whose own solve ends in ONE operating point may set
  it (never one with many solved states: wavelengths, modes, resonances); couplings reading its solved physics may then
  write background physics (validate info; solved -> solved and material readers stay errors). Run side generic in
  study.py: `_feedback_couplings` (never a DMU), `_background_stage(feedback=)` (`solve_stationary(inputs=solved)`:
  the solved physics are not stepped, their couplings land in schedule[0], applied before every sweep, unrelaxed),
  then `_feedback_rounds` after the study's first solve. The monitor's copies are the run item
  `meshing._feedback_copy_count` (a change of its members updates it). A SlotSum mixing solved and background sources
  is a feedback coupling: its background contributor then also only refreshes before each background sweep.
- Snapshot list rebuilds: summaries carry `live_snapshot` (the `Snapshot.live` index, None = the last); code rebuilding
  a snapshot list (sectors, refinement levels, a failed last sweep value) recomputes or clears it.
- Parity sectors (`study_sectors.py`, study setting `study._PARITY_SECTORS_PARAM`, validate `_with_parity_sectors`):
  `run_study` dispatches to `run_parity_sectors` before the sweep test; the merge assumes a linear model (enabled
  couplings: a warning). The model's own sign combination runs last, so the live session, summary fields and plain
  feature results are the last sector's (api `Results._state_spec` unfolds with it); combined values are in summary
  `parity_sectors` (`_merged_summary`, `_field_sector_rule`). The GUI unfold box uses the user spec: wrong only when
  physics disagree on a face sign.
- Mesh refinement levels (`study_adaptation.py`, next meshes `mesh_refinement.py`; loop, stop rule and mesh rules in
  their docstrings): level 0 is the user's spec, so its failure fails the study; a later level's failure runs the
  previous level again (its session was closed before the failed build, so the GPU never holds two levels) and ends
  with that run's summary and live session (none if the rerun fails too). 'adaptive'
  turns a tensor mesh nonuniform and adds `snap_refinements`, so object faces stay cell edges (else grading moves
  lattice-aligned interfaces off them); a mesh that must stay uniform raises, which stops the loop as 'failed'.
  Indicator window shapes come from the level's `estimate_mesh`, never the Session; level records count the built
  elements of element meshes (`_built_counts`: their estimate is a size integral). Indicators: the solver's
  `solver_hooks.ErrorIndicatorSolver` hook (grep `def error_indicator`; triangles: fem sub file "Error indicators"),
  else `core.error_indicators` on `PhysicsType.indicator_fields`. Known gap: an FDFD TFSF plane wave's outline jump
  is flagged as error. 3D 'adaptive': gmsh tetrahedra get new size points per level (gmsh3d turns many into one
  background view); builtin tetrahedra and tensor meshes get axis bands (`builtin_cell_parts` sums the elements' eta^2
  per grid cell; a cylindrical sector: r and z only); swept prisms are refused (`mesh_refinement.adaptive_mesh_problem`,
  the one rule of validate and `_setup`). A band refines whole slabs, so with its margin of 2 cells a coarse 3D grid
  (< ~15 cells per axis) grows by more than `growth` even for one marked cell. A 3D tensor heat / diffusion physics has
  no indicator (warning, it does not steer). Stop rule: the target and /
  or `AdaptationSpec.delta_s` (max |delta S| between levels of every `solver_hooks.ScatteringSolver`, frequencies
  matched; ignored with a warning when level 0 has no S matrices); rows carry delta_s and indicator_total (raw eta^2
  sum of the level, before the per-physics scaling).
- Parameter estimation (`study_estimation.py`; run-free parts `estimation.py`): `resolve_estimation` is the one rule
  set; validate imports it inside `_check_estimation`, so only estimation models depend on it in the selftest cache.
  Each evaluation is a spec copy with the estimated parameters as numbers, built and run like a sweep value (parity
  sectors: `_run_sectors` + `_merge_runs`; targets read the combined values). Not yet: re-evaluating parameters that
  only derived values read on one session. Study records of these studies (summary 'convergence', 'estimation')
  reach summary.json through api `_STUDY_SUMMARY_KEYS`, as every study-specific record: a new one is added there.
- Parameter study (`StudySpec.parameter_study`: samples, corners, grid or list of several parameters; loop
  `study_sampling.py`, run-free parts `parameter_study.py`, plain-number sampling and statistics `sampling.py`):
  `resolve_parameter_study` is the one rule set of validate and the run. The nominal value of a varied parameter is its
  value in the model; its expression is replaced per run (`study.parameter_set_spec`), so a varied parameter that is an
  expression of another varied one loses that link (a warning). Correlations are those of the normal scores behind the
  parameters (Gaussian copula), and 'k sigma' is a normal score too: `Marginal.values` is the only place where a score
  becomes a value. Runs that failed or did not converge stay in the table, enter no statistic and count as outside the
  limits (`yield_record`, which also reports the yield without them); the nominal run is in the table only. Warm
  starts come from the nominal run, never from the previous sample, and nothing is extrapolated between sets. Only
  derived values are kept per run, and per-run records stay O(1): a study can have thousands of runs. The run-time
  estimate prices every run as the base model (`time_estimate.repeated_runs`); app runs drop the study.
- Surrogates of a parameter study (`surrogate.py` the regression on scaled numbers, `surrogate_study.py` one regression
  per derived value in parameter units, `surrogate_search.py` the ask / tell optimisation; no model run in any of them,
  runs through `api.optimize_parameters`): three coordinate systems meet, so a value crosses only through
  `Surrogate.scaled` (parameters -> about [0, 1]) and `_Output.modelled` / `limits` / `physical` (result -> its
  standardised value or logarithm). `extrapolated` tests the range of the runs behind that result, not the search box.
  The trend is integrated out, so whatever needs y^T Q y or Q y takes `_whitened_fit`, never R^-1 y minus a trend (its
  cancellation swamps results the trend fits exactly). Yield and Sobol indices need the distributions and refuse a
  poor Q^2; the search does not (its first fits are poor by nature) and hides the fit warnings. Imputed values of
  failed and pending runs live only in the extended processes of one proposal, never in the kept runs.
- Run-time estimate rules (`time_estimate.py`, ops and pricing: core sub file "Run-time estimate"; recipe rules: root
  "Physics definitions"): `PhysicsType.time_estimate(settings, mesh, TimeContext)` counts the physics' own work and
  asks its roles through `context.solver_work(role, ...)`: each op is priced once, by the module doing the work (host
  matrix set-up between an assembly and its factor, such as free-dof restrictions or complex casts, is an item of
  that module: no factor curve holds it). A complex operator goes to a role as value_bytes 16 (`SolverWork.complex`),
  never as a hand-made factor_scale. Work without a recipe is listed as not estimated, never 0 s; a 'guess' count is
  a named `*_GUESS` module constant to calibrate. Shared counts come from their helpers, never re-derived:
  `definition_helpers.eigen_search_counts` / `frequency_sweep_counts` / `reduced_sweep_time_items` /
  `reduced_sweep_memory_items` (eigenfrequency / frequency_response), `scalar_harmonic_build_items` /
  `harmonic_frequency_items` (fem.harmonic systems on triangles), `coupling_target` / `material_follows_state`
  (re-solves on change, counted 'bounded'), `TimeContext.static_solves` (stationary fixed point: the loop graph of
  `fixed_point_physics` holds the couplings and the state-dependent material values, a value reading a physics'
  field feeding every physics as study._stationary_roles' DynamicMaterialUpdate; a field law, `field_laws.py`, only
  its own physics and never through its own field). Items counted from another module's code (those
  helpers from fem.dofs / elements / assembly / harmonic, `snapshot_read_items` from fem.sampling's PointLocator)
  change with that code.
  `estimate_overheads` (build and output) stays outside estimate_time, so time_check and study totals never include
  it; calibrate its guesses from the selftest time split. Its output part also prices every run's post-study
  results (`definition_resonance.resonance_fit_items`: one resonance fit per monitor and run, also for reused builds,
  priced on the profile's measured 'resonance_fit' curve), which the summary measures as `results_seconds` ("CLI time split"). Its build part is one generic item per owner of the memory
  items ('build of <owner>', `meshing.memory_item_owner`: a stage per kept / host item, passes over their bytes), so a
  host item a physics allocates only in the study is still priced as build work there (a lead when the ledger's stage
  seconds of that step disagree). Heavy physics work at build that no counter times (dense view factors, ray tests) is
  priced by `PhysicsType.build_time_estimate`. Counter-timed study work done at build (a factorisation in
  finalize) reaches time_check as `seconds_at_build` (counters at `solvers_at_study_start`); api
  `_study_work_at_build` moves it out of the build seconds, else the 'study' rest group is short by that work.
- Build estimate of meshes (`mesh_build_items`, `build_time_text`): its labels keep the "mesh '<name>': " prefix,
  which `build_time_text` sums into that mesh's 'domain' stage (the "Build estimate: ..." log line) and the solve
  flow places; no other build item may start with it (the owner items start with 'build of '). A tensor mesh is one
  generic stage (no arrays); the element-mesh constants are UNCALIBRATED; `triangulate(log=)` logs the mesher split
  to calibrate them. Unswept tetrahedra have no item yet.
- Solve flow (`solve_flow.py`; layout and placing rules in its module docstring): estimate item labels, role
  recipes' `work.counter(...)` paths and the builder's `ledger.track` owner names are its interface. A new label
  prefix needs a rule in `_Builder._memory_step` / `_time_step` and in `meshing.memory_item_owner`, a new or renamed
  owner one in `_ledger_step`, a new
  study type its steps in `_study_steps` with the solver job classes each runs (else a generic step with a note).
  Costs sit where they happen: a physics has one set-up box in the build (key 'physics:<name>', kind 'setup': the
  ledger stages of its solvers, itself, its features and its finalize; its and its jobs' 'kept' items; its processor
  memory, which no item dates), the physics and each of its jobs a work box in the rows of the study step they work in
  (study memory, run time, timers; keys 'work:<physics>', 'solver:<physics>:<role>'), so nothing of the study is
  booked at a build box. A box's memory figures are one basis, estimated and measured alike (`FlowStep.pool_bytes` /
  `factor_bytes` against `measured_pool_bytes` / `reported_factor_bytes`: the arrays at the step's peak = kept +
  study-long + its largest phase, the factors beside them), never a sum over phases or over graphics card and
  processor; the totals' peak row is the sum of its part rows in every column. Unmatched items land in the red
  'Unplaced estimate items' step, never dropped. Its measured build / output groups also read the 'domain' owner,
  `builder.CHECK_MESHING_STAGE` and the run summary's wall_time / build_seconds_total / build_stage_seconds_total /
  study_seconds: renaming one edits `place_measured_overheads` too. Times are one basis, the whole run: a repeated
  study (sweep values, sectors, evaluations) shows every pass summed, estimated (whole-study estimates matched to the
  one-pass items by their '<pass>: ' prefix, `place_repeats`) and measured (time_check passes, every build), each
  pass a part; never one pass beside a sum, never 'run' for one pass (the user's run is the whole sweep). A measured value shown is one a counter recorded for exactly what its row
  names: in the items table only the held-from-the-build block sum (the step's ledger stages), the sums of the run
  phases the study measured (summary phase_memory) and the whole-model rows (`SolveFlow.model_memory`: the study's
  pool high-water mark, the cuDSS factors), never split over steps or items by a guess. A solver job's box shows what the
  job holds and the work done with it, the physics' work box the physics' own arrays and work (assembly, right-hand sides,
  field updates), so a reader connects a big array to its computation. Solver memory: an estimator tags what a solver
  job holds with `core.memory_estimate.solver_item(role, ...)`; place_memory books it at the job's box. A run phase is
  measured whole, so it is never split over boxes: a phase in which exactly one job has items sits whole at that job's
  work box (the physics' own arrays of the phase labelled with the physics), any other phase at the physics' work box
  (job items labelled with their job), and the measured phase record follows it. A job's 'kept' items are allocated in its physics' build stages, so they
  sit in the physics' set-up box (label with the job's tag), where the ledger measures them with the physics. Solver time: placed by `TimeItem.role`
  (set by `TimeContext.solver_work` on every item of the role's recipe), else by a role seconds counter, never by a
  count counter (heat's assembly is counted by the role's factorisations but is the physics' work). A job's item with
  no job box stays at the physics' work box with the "solver '<role>': " tag, as memory items do. Untagged memory
  estimators (solid mechanics, elastic_waves) still book everything at the physics' boxes; a tag may follow the
  prefixes of the physics' own parts (nlfd: "channel <name>: solver 'linear': ...", `_SOLVER_TAG`). Phase names of the same work are one
  constant (`direct_estimates.CUDSS_SOLVE_PHASE` / `CUDSS_REFACTOR_PHASE`), never a local spelling; a job's memory and
  time items name what they act on in the same words (multigrid hierarchy, line-block, mixed-precision CG). Summary external_memory comes from cuDSS's plan memory estimates (`cudss_factor._track_external`), so it is
  'reported', never 'measured'; so are the whole-run factor rows, from each physics' solver counters
  (`solve_flow._CUDSS_PERMANENT_COUNTERS`: a new cuDSS runtime's permanent-bytes counter joins that tuple), shown
  only on a step booking no phase-bound factors (those report the same counters).
- Solve flow placement details: a measured build group is per step, each step's 'build' items against the ledger stage
  seconds `_ledger_step` booked there (`builder.CHECK_MESHING_STAGE` at the mesh of a one-mesh model), a set-up box less
  its physics' counter-timed work at build (time_check group `seconds_at_build`, per 'solvers / <physics> / ...' group;
  the totals' Build row subtracts the whole `seconds_at_build`, which the Study row counts). Model-wide study memory
  ('model: ' run / phase items) never sits in the Materials box: phase items at the Results step, run items at the
  couplings box (else the model step). Subpixel / conformal items naming a physics ("... '<physics>' ...":
  `subpixel_geometry`, `boundary_locator`) go to that physics' set-up box, where its stages allocate them; only the
  interface geometry stays in Materials. A study step's `FlowStage.at_work` lists every box working in it, those of its
  job classes placed in an earlier step included (Flush, Feedback rounds re-run solves): the live run marks those
  (`flow_story.running_boxes`); a step no box works in (snapshots, quantum noise algebra) marks none, its banner only.
  Background physics follow the study's own rule (`_is_background`: optomechanics / quantum_noise by role,
  `_optomechanical_solved`, as `study_optomechanics.optomechanical_roles`); a frequency-domain study with a coupling
  reading a solved physics has no background stage (`_harmonic_readers`: the coupled wavelength scan). Repeated-pass
  labels are one format on both sides ('<p> = <v>: <sector>': `time_estimate._sector_runs` = merged time_check runs).
- Solve flow boxes: a box is a place where something is done or held, so the couplings box exists only for a model
  with coupling nodes (`_Builder.build_tail`: what the study follows); without it the run set-up's ledger stages
  (runner prepare, build temporaries freed, untracked) go to the model step, as the rest of the build. A study step
  has no box either: it is a `FlowStage` (title, explanation, the study's facts on the first) naming the physics
  work / solver job boxes at work in it, and the work box carries its name (subtitle, first sentence of its
  explanation); a step with no such box (Flush, Resonance snapshots) shows in the overview only. A set-up box says
  what is done in it (`FlowStep.actions`, `_Builder.place_set_up_actions`: solvers chosen, physics placed on its
  mesh, features applied), never the solve steps of the study: what the build already fixes or computes for a
  solve is the estimator's `SolveMethod.set_up` sentence (em_fdfd_3d: finalize builds no matrix), and a physics
  without one gets the generic "may already assemble here" line. The measured study time no solver timer covers (time_check group 'study') is no step's: with one
  physics it shows at that physics' work box (`FlowStep.study_rest`), else in the overview (`SolveFlow.study_rest`).
- Solve methods (`core.solve_method`; drawn by the solve flow as the steps table and the "in memory at the same
  time" grid of a physics' study boxes): a memory estimator returns the steps of its solve with its estimate
  (`MemoryEstimate.from_items(methods=)`), built from the same resolved values as its items, so the texts and
  lifetimes mirror the solver's branches like the bytes do. A step names the memory items it creates by their exact
  estimator labels (take them from the item tuples, never retype a label; `from_items` raises on a label it does
  not book) and its run-time items by the recipe's label constant (`arpack_shift_invert.APPLICATIONS_ITEM`, ...: a
  missing one is a flow note). Every item of the physics belongs to a step: what no step names shows under "in no
  step of the list". Step texts are for a user who knows the mesh, the materials and the physics but not the
  numerics: a title in their words, one or two short sentences on what happens to the model with its numbers
  (unknowns, matrix, candidates), no theory. Method names (Krylov-Schur, LDL^T, ...) go in the title's brackets and
  are explained once, in a sentence or two, in `solve_method.TERMS` (the step lists the keys). The steps of a solver job are worded once, in
  `solvers.solve_steps` (direct, pcg, banded, line-block, shift-invert, nedelec_krylov, frequency sweeps): an
  estimator puts them between its own steps and never rewrites them. A run-time item the recipe prices only in
  some runs (plans, transfers) goes in `MethodStep.also_work` (no note when absent). An estimate combined from
  parts takes its method by `MemoryEstimate.with_methods`. Memory a feature books is no step's (a physics method
  cannot name it): the flow lists it apart (`FlowMethod.feature_memory`), and only the physics' own unnamed items
  (`stepless_memory`) mean a step list to complete. Declared for every physics type x study the example models
  use (each physics sub file names its builders); still without one, so on the plain item tables (the set-up box's
  generic "may already assemble here" line): optimization studies of heat / potential, em_fdtd_bor, em_fdfd_bor
  eigenfrequency and the FEM BOR resonance search, line_block FDFD / BOR solves, magnetic_fields_transient (2D),
  electric_currents_ac, heat_fluid, the PDE types (coefficient / general / weak form), moving_mesh,
  pressure_acoustics_transient / _bem / _bem_3d, thermoviscous_acoustics, ray_acoustics(_3d), shell, plate, beam,
  frame, nonlinear_solid(_3d), the couplings. A wrapper that adds study-specific items to a base estimate
  (`combine`) keeps the base's method: replace it (`with_methods`) when the study runs another solve.
- Solve flow teaching (what the browser's reading path shows per step): `MethodStep` / `SolveMethod` / `Term` carry
  `equation` (TeX subset of the `core.solve_method` docstring; it has no `*`: a complex conjugate is `\bar{..}`, listed
  in the symbols), `symbols` ((TeX symbol, meaning) pairs: every symbol of the equation a reader cannot guess) and `diagram` (an `app_state.flow_diagrams` spec; numbers only the physics
  knows go in its params, written from the same resolved values as the texts). The model-level boxes get theirs in
  solve_flow (`_MODEL_TEACHING`, `_mesh_teaching`, `_ELEMENT_MATERIALS_TEACHING`), a physics' governing equation is
  its `SolveMethod.equation` (shown in its set-up card). A diagram draws with `SolveFlow.context_of(box)`
  (`mesh_context` / `physics_context`; keys in the flow_diagrams docstring): add a key there and in the docstring,
  never let a diagram reach into the spec. Gate: `python -m open_sol selftest solve_flow_teaching` (no GPU, ~15 s:
  one example per kind of model, `_representatives`; a failure names example, physics, step and field).
- Measured run phases: `study.measured_phase(session, physics, phase)` wraps a hook call (each phase_start returns
  the pool's cached blocks: keep it off per-step / per-solve loops) and records it under the phase name its estimator
  books, a `core.memory_estimate.*_PHASE` constant both sides import (eigen solve: the solve hooks of
  `_numbered_snapshots` in eigenfrequency and mode analysis; select resonance: each select). An estimator naming that
  phase books only the arrays of that call; a measured phase no estimate item names shows as a solve flow note.
  Optomechanics is not wrapped (its mechanical solve also evaluates the g0 tables).
- Memory issues (`validate.check_memory`, the sweep value check, `_host_memory_text`) name the solve flow's owners:
  `meshing.memory_by_owner` of `estimate.peak_items()` / `host_items` (owner = `memory_item_owner`: the physics,
  feature or model prefix, with a job's `solver_item` tag "physics '<p>': solver '<role>'"). Judge and list from that
  one estimate; a second count of the model's memory in an issue drifts from the chart. The generic build-time items
  of `time_estimate.estimate_overheads` are one per such owner ('build of <owner>', `BUILD_OWNER_PREFIX`); the solve
  flow books them at the box of that owner's memory items (a job's: its physics' set-up box).

## Apps (`ModelSpec.app`)
- `model/app.py` is the one rule set (validation `app_issues` at node ('app',), input values, run spec, page grid);
  it stays light (expressions / schema / spec at module level: the GUI thread calls it). Reading a run's outputs is
  `app_outputs.collect_app_outputs(session, directory)`, on the session's thread only, returning a host dict with
  PNG file paths (no bytes, no arrays): api.run_app, api.app_page and gui.app_form all go through it, never their own
  field / result fetch.
- A run of an app is `app_run_spec`: the input parameters become numbers (dependants follow) and the sweep is dropped;
  the user's model is never changed. The app is post-processing: `app_state.document.results_inputs` leaves it out.
- References to the app follow renames in `spec.py` (`rename_parameter`, `rename_physics`, `rename_derived_value`,
  `rename_derived_curve`, `rename_result_key`, through `_app_outputs`): a new rename of a parameter, physics, derived
  value, derived curve or feature must update app inputs / output sources too (a parameter rename also the layout
  input items: `_rename_layout_inputs`).
- Value outputs read `session.derived_values()` (every derived value, NaN on failure): a NaN becomes an error entry,
  never a silent value; front ends report `errors` (CLI exit 1).
- Layout: `model/app_layout.py` is the one parse of `AppSpec.layout` into LayoutNodes (`app_layout`; null = the
  flat app, which both renderers draw as before). Renderers never read the layout JSON: gui.app_form walks
  `app_layout(app).all_items()`, viz.app_page gets `layout_plain` through `app.app_page_data`; a new item kind is a
  `_Parser.node` branch, a `_node_json` entry, `LAYOUT_HELP` text and one branch in each renderer. Layout issues sit
  at node ('app',) (the GUI tree has no app node) and name the item by its file location (`app.layout[0].items[1]`).
  Unplaced inputs / outputs go to the default area with an info issue, never dropped.
- Input controls: `input_control` / `input_widget` (automatic: 'combo' with choices, else 'number'; never a guessed
  checkbox, so flat apps keep their meaning). Combo / checkbox values are enforced in `app_values` (`snap_choice`)
  and are that input's page grid; `app_grid` refuses an invalid layout or control before any run.
- Layout edits (`edit_layout`, `place_node`) change a copy and check nothing: the caller re-parses the result
  (`app_layout`) and refuses it when invalid (the Qt editor does), so a saved layout is always valid.

## Registry, templates, describe
- A loop over `spec.physics` that skips unregistered types (validate reports them) takes
  `schema.known_physics(spec, registry)` -> (PhysicsSpec, PhysicsType).
- Templates: list them by `templates.template_entries(registry)`, build one by `template_model(entry)` /
  `make_template(key)` (they check the factory's return), never `entry.factory()`.
- `describe()` is deterministic (sorted sets, declared order, floats '%.6g', ASCII, no addresses / timestamps). Its
  hand-written tables are checked (`_table_problems` names the one a new key misses); a new nested spec dataclass
  also goes in `spec._NESTED_FIELDS` (unchecked; load reads it too). Help texts: each rule lives in one topic, others
  carry a one-line pointer; lead-ins shared by every physics / feature / coupling / study entry live once in the spec
  notes 'Physics, couplings and study'; keep repeated help texts identical word for word, so consecutive params share
  one entry and the full reference prints a long text once under '## Shared help texts'.
- An exact topic prints what api_reference.md holds; everything else (names, typing errors, words) goes through
  `describe_search.look_up`, which indexes the reference dict of `describe._reference`, so a new kind of entry there
  is found only after an `_add_*` line in `describe_search._entries`. `SYNONYMS` holds only words no text has.

## Import contracts
- `import_contracts.CONTRACTS`: pattern and scope rules in its comments. A stale exception or importer pattern fails
  the check: delete it with the code it excused. Imports by `importlib.import_module` are invisible to it. The parsed
  import records are kept in `open_sol/__pycache__/import_records.pickle` (per file mtime and size).
