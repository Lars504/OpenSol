# open_sol: structure and conventions

Read sections 1 and 2 whole; of section 3 the parts whose heading names what you touch (`grep '^#'`).
Rules that concern one folder are in its `sub_structure_conventions.md` (below: "sub file"): read those of the folders
you work in, there too by heading. A name in quotes after a file is a heading or the first words of a bullet: grep it.
These files hold cross-file rules, reasons and traps, as they are now: no changelog, nothing that a docstring, help
text or comment already says at the place where one would look.

## 1. Folders

One line per module: `structure_index.md` (generated; its Contents gives the line range of each folder). Every folder
below has a sub file; that of `open_sol/` itself covers `api/` and the CLI, that of `physics/em/` also `em/solvers/`.

- `open_sol/simulation.py`: `Simulation`, the scripting API. `open_sol/__main__.py`: the CLI over `api/`.
- `open_sol/api/`: headless entry points: run, check, describe, selftest, Results, apps, fab layouts, circuits.
- The reference of every type, setting, result, file format and command is a command, not a file (CPU only, seconds):
  `python -m open_sol describe` lists the topics, `describe WORDS` searches, `describe examples WORDS` the example
  models, `describe TOPIC` shows one topic (one over 20 kB as one line per part; `--full`: all of it),
  `describe TOPIC.NAME` one part, `describe TOPIC TOPIC` each. It finds the Python tools for scripts too:
  `describe KerrResonator`, `describe open_sol.circuit`. To grep the whole text, `describe --update-reference` writes
  `open_sol/api_reference.md`: a local copy outside git, current only when just written.
- `open_sol/core/`: constants (import, never redefine), grids and Domains, MaterialGrid, backends and kernel twins,
  memory, tensor-mesh diffusion, design regions, mirror planes, electrical circuits. Its sub file also for: a kernel, a
  host sync, device memory, mirror planes, polar or 3D tensor grids, run-time operations.
- `open_sol/solvers/`: linear, eigen and stepper runtimes behind the solver roles. Its sub file also for: factors,
  back ends, precision, a new role.
- `open_sol/fem/`: triangle, tetrahedron and line meshes, elements, assembly, FEM systems, boundary elements. Its sub
  file also for: any physics on element meshes.
- `open_sol/coupling/`: runner, coupling protocol, source slots, all coupling types (`definitions_*.py`). Its sub file
  also for: anything one physics hands to another.
- `open_sol/model/`: spec, schema and registry, geometry, validation, meshing, builder, Session, studies, estimates,
  solve flow, self-test machinery. Its sub file is long; also for: a study, a sweep, reads of a Session,
  mesh options, validation rules.
- `open_sol/materials/`: library materials, one file each.
- `open_sol/physics/<package>/`, one per family:
  - `em` (2D FDTD, FDFD, modes, body of revolution, conical, sphere), `em3d`, `eme`, `nlfd` (nonlinear FDFD)
  - `heat`, `potential` (electric currents, electrostatics), `magnetic`, `semiconductor`, `particles`
  - `mechanics` (solids, beams, frames, plates, shells), `membrane`, `acoustics` (also elastic waves), `fluid`,
    `superfluid` (helium films)
  - `moisture`, `migration` (electromigration), `species` (dissolved substances), `pde` (equations typed by the user),
    `ale` (moving meshes)
- On plain numbers, without a mesh: `open_sol/quantum/`, `circuit/` (coupled modes, combs, S-parameter networks),
  `thin_film/`, `rcwa/`, `plane_wave/` (bands of photonic crystals on a grid of cells), `quantum_well/`, `laser/`,
  `photonic_link/` (optical data links), `photonic_circuit/` (saved circuits on the last two and `circuit/`).
- `open_sol/io/`: model files, run directories, fab files. `open_sol/viz/`: figures and HTML pages.
- The GUI: `open_sol/app_state/` holds its state, rules and texts, `open_sol/web/` the local server and the page in the
  browser (`python -m open_sol.web`).
- `open_sol/mesh_study/`: the CLI mesh-study. `open_sol/method_compare/`: `compare`, the solver choices of one step
  of a model against each other (time, memory, results). `open_sol/times_report/`: the times of all runs of a
  self-test, `times`, where they went, and the run history (first, previous, current run of every model).
- `examples/`: model files and scripts, indexed by `examples/README.md`; no sub file.
- `tools_profilers/`: developer scripts for the few questions that `run --timing`, `compare` and `times` cannot answer;
  its README.md says which tool answers what. They call private functions of open_sol that no self-test checks: grep
  there after you change a signature. open_sol never imports them (they are not in the pip package).
- `experiments/`: the user's private models, not in the repository; no self-test reads them.

## 2. Read always

- Fail loudly: raise or warn, never a silent fallback. A model that could still be computed is refused through
  `core.model_check` (its header; validation: `schema.refusal_issue`), so that the user can override the refusal.
  A plain exception only where nothing can be computed. A result that is only approximate warns (`ModelCheck.warn`).
- An exception class with its own `__init__` or attributes has `core.picklable_error.PicklableError` as its first base:
  a worker process that raises one that cannot be pickled hangs its pool (selftest `picklable_errors`).
- A refusal whose only reason is too little free memory raises `core.memory_shortage.MemoryRefusedError` (a ValueError;
  a validation Issue: its `memory`) with the MemoryShortage: scripts try such a run again, a plain ValueError reads as a
  bad design. Raised inside `except`, another error does not count as a memory failure; `raise ... from` one does.
- Study names, mesh kinds, faces and mirror signs come from their constants, never as literals, self-tests included:
  `model.schema.*_STUDY`, `core.constants.TENSOR_MESH / TRIANGLE_MESH / TETRAHEDRON_MESH / FACES / FACES_3D`,
  `core.mirror.MIRROR_SIGNS`. Literals stay for physics and feature type names, texts, and the modules kept free of
  package imports (`solvers.roles`, `core.time_estimate`).
- "Not a tensor mesh" is `kind in FREE_MESH_KINDS`, never `== TRIANGLE_MESH`. A rule for optical plus vibration modes
  tests `in schema.OPTOMECHANICAL_STUDIES`, never `== OPTOMECHANICS_STUDY`.
- Two runs of a model give the same digits: nothing a result depends on (a stop, a sample, a criterion) may follow the
  wall time or the length of a chunk sized by it, and random starts are seeded: the few scipy eigsh / eigs
  calls left (one value, no vector; they show one copy of a degenerate eigenvalue: solvers' sub file) take
  `**solvers.arpack_shift_invert.arpack_start(n, start)`.
- A new allocation changes the memory estimate, a new amount of work the run-time estimate, in the same edit
  ("Estimates mirror the solver").
- Code must run on Python 3.11: no 3.12-only syntax, library function or argument, and no `slice` as a dataclass
  default, dict key or `lru_cache` argument (unhashable before 3.12).
- cupy, scipy and every optional package are imported as "Import rules" says: open_sol must import without them.
- A new, moved or removed module or a changed first docstring sentence outdates `structure_index.md`: write it with
  `python -m open_sol describe --update-index` (in the repository root), never by hand; self-test
  structure_index_current fails while it differs. Every module starts with a docstring whose first sentence says what
  it holds. Help texts, registry entries and library values need no generated file.
- A gotcha that a user can meet belongs in a help text or a validation message, not in these files.
- Texts state tolerances and settings as they are: no 'not yet run' or 'first estimate'.
- `ruff check --select F open_sol tools_profilers examples` stays clean; a false F821 or a re-export (F401) gets a
  `# noqa: <code> (reason)`.

### Arrays, coordinates
- Per-cell state: float32 (`DTYPE`) arrays of the run backend, shape `(nx, ny)`, index `[i, j]` with i along x, SI
  units, the full grid with the PML ring (window origin `(ox, oy)`). Renderer fields, Session fields and FieldData are
  window-shaped. Array dataclasses: `frozen=True, eq=False`.
- Code shared by both backends takes `xp` from `domain.xp` or `core.backend.array_module_of`, never `cp`.
- Exceptions to float32: a 'half_storage' stepper stores scaled float16, which only its own kernels may touch (core sub
  file "Half storage"); a 'double' stepper steps float64, and code adding to its fields takes the engine's dtype (em
  sub file "Stepper precision"). Its initial values come from `eval_field(..., dtype=)`, which then evaluates in float64
  too. Renderers and results return float32 physical values always: a small difference on a large background is an
  output of its own, subtracted before the cast.
- Material values and nonuniform widths are float32 even in a float64 solve, so they differ from the spec by up to 6e-8
  relative. An exact check (1e-9) uses float32-representable inputs or the values the model reports.
- A numpy scalar in text for another program goes through `float(value)` or `.tolist()`: numpy 2 prints
  'np.float64(0.25)'.
- Cell positions come from `Domain.cell_widths / cell_edges / cell_centers` (float64, read-only). Yee stencils use
  `physics.em.yee_grid.grid_cell_widths(grid)`: the kernels run on the float32 width, not on the requested one.
- On a polar or spherical domain x is r - radius_min and y an angle: areas and volumes come from `core.metric`, never
  from products of widths. Model geometry stays in the drawing plane; `geometry.DomainMap` maps it to the cells.
  Components keep the names _x / _y.
- `pos_to_cell*` clamps to the window. An edge coordinate belongs to the upper cell, so a span
  `[cell(lo), cell(hi) + 1)` that ends on a cell edge takes one extra cell. Rectangles and polygons test cell centres
  half-open, circles and ellipses closed.
- `coordinate_grids()` are zero-stride views, and cupy does not protect them: never write into them. PML cells take the
  nearest window centre, so masks and x / y expressions continue into the PML (`clamp_to_physical=False`: window only).
- `Domain.size_x/y` are the requested sizes, `physical_extent()` is the meshed window. `Domain.dx` is the smallest
  cell of a graded grid.
- `npml_sides` is padding, not only PML: an EM mirror face pads one ghost cell. Code that sizes CPML layers reads the
  bc type, never the count. A boundary_config must carry `npml_sides`.
- Mirror planes come from bc settings and from features: code lists them by `mirror_faces(spec[, physics])`, displays
  unfold over `unfold_faces(spec, physics)`. Results count the unfolded structure, so a new signed field declares
  `FieldInfo.parity`, and a new total of a mirror-even quantity takes `touch_factor`. Derived values never take it:
  they already sum the signed images. A new result kind of parity sectors gets a rule in `combine_sector_result`, and a
  far-field result keeps its complex amplitude for it (core sub file "Mirror planes").
- `geometry.resolve_geometry` returns array copies ('<array>[i,j]') besides the objects of the spec: code that lists
  objects skips them (`geometry.is_array_copy`).
- dt only from `core.grid.courant_time_step` (3D: `grid3d.courant_time_step_3d`), where `courant` is a fraction of
  the CFL limit; uniform counts and edges only from `core.grid.uniform_cell_count` / `edges_from_widths`.
- Shown fields are reduced per pixel only by `viz.display_reduce` (block maximum), never by keeping one cell of a
  block. Analysis (derived values, exports) never reads such an image: model sub file "Analysis values vs display
  images".

## 3. By topic

### Import rules (`model/import_contracts.py`)
- `CONTRACTS` holds every rule with its text: before an import between packages, grep it for both. A new layer or
  exception is an edit there.
- cupy at module level only in `core.backend`; others `from ..core.backend import cp / cupyx_sparse / cupyx_ndimage`.
  scipy, nvmath, klayout, kfactory and gdsfactory only inside functions; mumps, pydiso and threadpoolctl only in
  functions of `solvers.host_direct`.
- core imports only core (`CONTRACTS` lists the exceptions), solvers only solvers and core, fem never model, physics or
  coupling. `physics/<package>` never imports the model runtime (meshing, builder, study, session, validate): a rule
  that both need goes to core or `model.definition_helpers`. `open_sol.materials` only inside functions there, since it
  imports physics.em.
- Other physics packages import physics.em and acoustics imports mechanics, never the reverse.
- Cycles are broken by an import inside a function: keep it there.
- `get_registry()` runs every `register`: physics packages in name order, then `coupling/definitions_*.py`, found by
  their names. A physics `register` sees only the packages before it, so whatever needs the types of another package
  registers from a `coupling/definitions_*.py`.

### Code flow (`simulation.py`, `api/`, `model/builder.py`, `model/study*.py`)
- Scripts: `Simulation(...)` is one 2D FDTD physics, `Simulation.multiphysics(domains)` the general form.
- Models: ModelSpec -> `validate` (CPU, Issues at GUI node paths) -> `build` -> Session -> the `run` of the StudyType.
- The build runs in this order: parameters, geometry, one Domain per used mesh, static materials, solver runtimes, per
  physics `create` and its features' `apply`, dynamic materials, `finalize`, couplings, `runner.prepare`.
- `run_study` builds once per sweep value (once in all with `SweepSpec.reuse_build`), refinement level or parameter set.
- Harmonic, mode and resonance studies first bring the physics without the study's hook to a stationary state and apply
  their couplings once (per point where `StudyType.coupled_points` holds). They store one Snapshot per point and leave
  one solution live.
- `api.run` does all this on the calling thread. File formats: `describe('results')`.

### Meshes per physics
- `spec.mesh_of(physics)` is the mesh of a physics; `spec.mesh` is only the first one, for scripts and self-tests.
  `vctx.mesh` in a validate callback is that of the physics, None on a kind the type does not run on.
- create and apply get the context of their own mesh: `ctx.domain` is the domain of the physics, `sim.domain` the
  first one. A result callback never assumes the first mesh either.
- A feature that names another physics needs it on the same mesh, unless `FeatureType.located_refs` says it reads by
  point location. Couplings: coupling sub file "Couplings across meshes".
- Types, features and solvers run on the kinds in their `grids`. An element domain has no window, cell centres or box
  masks: branch on `domain.grid_kind` before `physical_window`, `cell_centers` or `object_box_mask`.
- On element meshes boundary selections are faces (`ctx.boundary_faces`) and points are located
  (`ctx.point_position`), never nodes. Every state() array and source slot is per element, `(n_elements,)`, so
  materials and couplings work unchanged (`field_dofs(name)`: their P0 DofMap). The renderer hands the Session its nodal
  field by `fem_field(component)`.
- A type with one solver class per mesh kind keeps one name: its create branches on `ctx.domain.grid_kind`. Rules that
  all kinds share are functions of its tensor `solver.py`, never copies.
- A new mesh kind or window map is a new subclass in `model/field_access*.py` and `model/build_masks.py`, never a
  `grid_kind` branch in Session or BuildContext.
- Swept meshes (`MeshSpec.sweep_axis` 'z') are neither builtin nor gmsh tetrahedra: test `sizing.sweep_axis` before
  `sizing.mesher` (model sub file "Swept prism layers").

### 1D models
- `DomainSpec.size_y` None is a 1D model: a 2D Domain one cell across, so 2D code runs unchanged. Test
  `spec.dimensions`, `DomainMap.line` or `Coordinates.line`, never ny == 1. Outer faces: `spec.outer_faces`.

### 3D models
- `DomainSpec.size_z` set is a 3D model: `Domain3D`, arrays `(nx, ny, nz)`, accessors return three entries. Shared code
  unpacks `[:2]` or tests `domain.dimensions`, never the shape of an array.
- z cells are graded too: take `cell_widths()` or `grid.dz_arr`, never one dz.
- `FACES` stays the 2D tuple; `FACES_3D` adds z_lo and z_hi (entities of a model: `spec.outer_faces(spec)`).
- z is a field coordinate only in 3D, but the name is reserved in every model.
- `PhysicsType.dimensions` says where a type runs. One whose vocabulary changes in 3D is a type of its own (`*_3d`).
- A build never allocates full-grid float temporaries: materials are painted per z slab, masks come from the 3D helpers
  of BuildContext, and `eval_field` of z gives a `BoxValues` that is undefined outside its box (core sub file "3D
  contracts").
- Object shapes at a height come only from `geometry` (tapered and tilted prisms). `cad_solid`, `sheet` and cylindrical
  sectors break the usual point and box tests: model sub file "CAD solids and sheets", "Cylindrical".

### Solver contract
- A solver implements `core.solver_base.PhysicsSolver` and `renderer()`. The keys of `state()` are public; an unknown
  slot raises.
- A quasi-static solver (dt_limit inf) writes its step as `solver_base.quasi_static_step`, never a copy. A
  time-stepping one declares `long_step`, else the runner refuses every step above dt_limit.
- A quasi-static solver that solves at every step (`solves_every_step`, no dirty check) starts step(t, dt) with
  `start_is_solved`, else the start of a run solves and samples t0 twice.
- A time-stepping solver that computes its initial state does so in `solve_start(t)` (repeatable until the first step,
  which calls it itself if nobody did): the runner calls it where the snapshot at t0 or another physics reads it.
- A time-stepping solver whose step(t, dt) works at any dt sets `variable_time_step` and `set_time_step` (stages of a
  time-dependent run): factors of the old step are dropped or cached per dt, and a multistep history restarts where the
  step grows too much (`time_stepping.bdf_history`). A solver that cannot says why in `time_step_refusal`, its type in
  `PhysicsType.fixed_time_step` (shown by validate).
- A solver that splits step(t, dt) into accepted steps of its own calls `on_accepted_step(t)` after each but the last
  (`SubStepLoop` does), with its fields at t: the values over time (`model.run_extremes`) miss a peak between otherwise.
- After a slot injection or `materials_changed` of an array it reads, a solver must solve again and count it:
  couplings skip transfers whose source has not moved.
- Studies reach solvers only by the Protocols of `model/solver_hooks.py` (`isinstance`, never `hasattr`); a new hook is
  added there. A solver variant needs the hooks of every study its type lists, unless validate refuses that study.
- Snapshot solutions: a solver whose state a study changes between snapshots implements `SolutionStateSolver`, else
  the GUI shows only the stored fields of earlier snapshots. A new renderer input that a study changes joins its
  `solution_state`.
- A solver with a cheap balance of its own (power, heat, charge) implements `ConservationSolver`. A changed operator,
  source or loss must keep the balance exact, or every run warns or fails (`model.conservation`).
- A quasi-static solver reports `work_counters()`: cumulative counts, on the runtime of its role if it has one, else
  on the physics, never on both.
- A new iterative loop records its convergence in `core.iteration_log` from values already on the host (core sub file
  "Iteration log").
- State that warm-starts a nonlinear loop is cleared when its set of cells or elements changes.
- Mixing, least-squares and Krylov coefficients of a fixed point on conjugated fields are real: the map is only
  real-linear.
- scipy `csr + csr` drops entries that sum to zero, so the pattern depends on the values. An operator whose factor or
  plan is refreshed in place is summed by `fem.assembly.pattern_sum` (shifted pencils:
  `solvers.arpack_shift_invert.pattern_combination`), never by `+`.

### Solver roles (`PhysicsType.solver_roles`)
- The build makes the runtimes, and create takes them from `ctx.solvers(name)`; it never builds one. A solver knob is
  never a physics setting: a new type declares a role, a shared one of `definition_helpers` where it fits.
- Everybody reads the type and values of a role from the one resolution `schema.resolved_solvers` (`vctx.solvers`,
  `context.solvers`), never the raw settings of a node. A model that needs other values adds a solver node
  (self-tests: `selftest_helpers.with_exact_cg`).
- A host SuperLU factor goes through `SparseDirectSolver`, or a direct `splu` runs inside
  `host_direct.limited_blas_threads(sparse_direct.SUPERLU_BLAS_THREADS)` and solves by `sparse_direct.superlu_solve`:
  with threaded BLAS it is 3x slower on an idle machine, 50 to 300x on a loaded one.
- 'auto' may become PARDISO or MUMPS: code that branches on `runtime.back_end`, or on the `factorization` of an eigen
  solver, calls `hint_unknowns(n)` (eigen: `hint_unknowns(n, symmetric=...)`) first.
- Refactor one pencil at many frequencies by `SparseDirectSolver.pencil` and `factorize_pencil`, never by building
  A(omega) on the host for `factorize_host`: its host checks cost more than the factorisation (250 of 370 ms).

### Physics definitions
- Polarisations are named by the out-of-plane field (`ez`, `hz`), never TE / TM. Same-named material properties of
  several types are one property: kind, unit, bounds and flags must agree.
- A type that runs without a property that changes the physics and that another type reads lists it in
  `PhysicsType.ignored_material_properties`, so validation warns. A property whose unset default is an assumption (no
  loss, vacuum, a hole) gets an `UnsetValue` in `PhysicsType.unset_values`.
- A material property whose meaning changes gets a new name; the old one goes into
  `PhysicsType.removed_material_properties` with what to write instead, so an old model fails with that text.
- Build order is not solve order: a feature never reads another physics' solution in its apply. It reads by a study
  hook after that physics is solved (`PhysicsDriveSolver`, `BiasedSolver`); charged_particle_tracing reads lazily
  and checks a digest of its sources. Such a read is no coupling.
- Source slot writers: `CouplingType.writes` declares them. A slot has one overwriting writer, or several contributors
  of one kind at one cadence. A new coupling into a slot that is already written is a contributor (coupling sub file
  "Additive source slots"). Its create takes `after_source_step` from `index_terms.after_source_step(ctx, spec, every)`,
  never a stride test of its own.
- A coupling that writes material arrays instead of a slot writes on its own mesh under a mask, tells only its target's
  `materials_changed`, and names the optional arrays it writes in `CouplingType.target_material_arrays`: they are then
  allocated whether or not a material sets them.
- Axisymmetric (r, z) is the setting `geometry`, only by the helpers of `definition_helpers` (`geometry_param`,
  `is_axisymmetric`, `axisymmetric_issues`). Weights take `core.metric.ring_angle`, never a literal 2 pi: rings of
  azimuthal order m != 0 carry pi. Two physics may differ in order only as an `ORDER_SPLIT_READERS` pair.
- A symmetry option that changes what the drawn plane means is a space (`schema.SPACES`), not a free setting.
- Subpixel smoothing and conformal boundaries are model-wide (`solver_defaults`), honoured by flags of the PhysicsType,
  never physics settings. The averaged eps never enters the MaterialGrid, so every consumer of a face or cell eps reads
  the averaged values (em sub file "Subpixel smoothing"). Conformal cell masks stay the staircase; only the operator
  links at the wall change, limited so that the smallest cut never sets dt.
- Values of time t: a feature param gets `Param.time_dependent` only with an incremental setter in its apply
  (`BuildContext.follow_time`), and `follows_parameters` only with `follow_parameters`. They are taken at the start of
  the step, so implicit steps lag by one; the loads of FEM solids are taken at its end.
- The name of a `threshold_switch` stands in feature values and material properties like a parameter. What is flagged
  as above can be switched without further code; an apply that reads such a value once is refused by the builder (model
  sub file "Threshold switches").
- A time-domain drive with a waveform takes `physics/magnetic/waveforms.Waveform` and the Params of
  `definition_waveforms`; tables of harmonics and the stop at a periodic steady state take `harmonic_analysis` and the
  hook `SteadyStateStopSolver`. Never a copy.
- `state_dependent` on a material property promises that the solver reads the whole array again on `materials_changed`.
- `min` / `max` of a Param bound what can be computed, `soft_min` / `soft_max` with `soft_consequence` what is
  trusted.
- A feature result puts what may make it wrong in 'warnings' and mere information in 'notes'; the study logs them, so a
  result callback logs nothing.
- Names: magnitudes `<name>_abs`; resonance tables resonance_number, frequency, frequency_imag (Hz, > 0 decays),
  q_factor; modes n_eff, n_eff_imag; `mode_number` counts from 1; body forces `body_force` with f_x / f_y and slots
  body_force_x / _y; probes `component`. Fields are scoped by physics: u is a velocity in laminar_flow, a displacement
  in solid_mechanics.

#### Texts of definitions
- `help` and `description` are for agents and API contract: units, signs, axes, typical values, gotchas; ASCII only.
  Leave out unit, default, range and choices, which describe prints. Unit '1' is dimensionless, '' non-numeric; write
  'W/(m K)', never '*'. A unit that depends on the space goes in `Param.space_units`.
- `tip`, `choice_labels`, `summary` and `mesh_method` are for a first-time user, an engineering undergraduate: what a
  setting does and when to change it, by the labels of the GUI. No abbreviations, formulas or snake_case; a method's
  name only where the user meets it elsewhere, with a few words on what it does. Short. Labels appear in both.

#### Estimates mirror the solver (`memory_estimate`, `time_estimate`)
- Every physics type, every feature that allocates and every solver type has its estimators. They read the resolved
  values by the solver's own resolvers (0 = auto included), never raw settings.
- Memory: count the arrays the code holds together, sizes from stencils and dtypes, never fitted to measured bytes,
  without the MaterialGrid arrays. A deviation ('over', 'unaccounted' of `builder.estimate_verdict`) is a lead on the
  solver, not a constant to tune.
- What is allocated after `finalize` is a run item, or a transient item of its phase if it is freed again. Phases never
  overlap, the largest counts. Memory sized to what is free is booked at its smallest size plus a `RoomSized`.
- Outside the pools: a cuDSS factor is an external item (`definition_helpers.cudss_external`), a MUMPS or PARDISO factor
  a host item (`host_direct.factor_host_bytes`, `solver_host_bytes`).
- Whoever reads the mesh, memory or time estimates of a spec takes one `estimates.estimate_model`, never a copy of its
  steps. Card and processor bytes are never added up.
- What a solver job holds is labelled `memory_estimate.solver_item(role, ...)`. The memory and time items of a job name
  their object in the same words, a phase by one shared constant: the solve flow matches them.
- Time: operation counts, never seconds, from the code and not fitted to counters (core sub file "Run-time estimate";
  model sub file "Run-time estimate rules").
- An estimator that declares its solve steps (`MemoryEstimate.methods`) changes them with the solver: branches,
  lifetimes, items, equations (model sub file "Solve methods").

#### Self-tests and examples (`selftests*.py`)
- Every physics type, feature, solver role and mesh kind is covered, as lightly as possible, each case once on its
  natural backend. Each type and solver runtime has one cpu and one gpu run; a `*_cpu_gpu` parity case counts as both,
  and a case it wraps is not registered again unless it has variants. A backend variant only where no other case runs
  on that backend.
- An example is a self-test only with an accurate analytic reference (a derived value or an analytic curve). It runs on
  its own `solver_defaults.backend`: 'gpu' where it needs one.
- An example file has one entity (parameter, object, feature, derived value) per line, a longer one over a few lines of
  at most 120 characters: `api.save` writes this form (`model.json_text`); never json.dumps with indent.
- At module level a selftests module imports no physics and no scipy: they go inside the checks. Definitions import
  their cases inside the selftest loader.
- Records, relative errors and skips come from `model.selftest_helpers`, never a local copy.
- `check` gets live Results and reads only `status`, `summary()`, `field`, `snapshot_field`, `volume`, `result`,
  `sector_result` and `sweep_field`. `summary()['derived']` holds only the `derived_values` of the spec, so a scalar
  output is declared there first.
- A run stores only its final state: a check of intermediate snapshots sets output_interval or n_snapshots.
- Never rebind a module-level constant later in the file: the cases above it read the new value too.
- A case of 5 s or more is `heavy`. Another tolerance per backend or precision is a `SelfTestCase.variants` entry.
- Selftest reuse (`model.selftest_cache`): a passed case is skipped while the code it ran is unchanged. The tracer does
  not see shared plumbing (`UNTRACKED_PATHS`), data files and subprocesses: after such an edit tell the user to run
  `selftest --reset`. A new plumbing file joins that list.
- Selftest reuse and shared code: a cache of meshes or factors kept across runs hides code from the tracer, so it lives
  inside one `run_study` (`meshing.element_meshes_kept`), and a disk cache is off in self-tests. Plumbing that every
  build runs must not call into a module of one model kind, or every case depends on it.

### GPU memory and session lifetime
- Only the GPU-owning thread (the worker, or the caller of `api.run`) calls GPU functions; the GUI thread only
  `gpu_memory.format_bytes` and `estimate_range_text`.
- The pool has a budget and raises OutOfMemoryError above it. Release by `gpu_memory.release_all` between jobs and
  `release_cached_blocks` in a run before sizing to the free memory, or after a build whose freed chunks are smaller
  than what follows (cupy never merges freed chunks). Never a bare `free_all_blocks`, never in a step loop.
- Factors of cuDSS, MUMPS and PARDISO live outside every pool and ledger: the holder calls `release()` before dropping
  one, or passes it as `previous=` to the next factorisation.
- A failed or cancelled solve releases the factors made for it before the exception leaves (`except BaseException`:
  release, raise; `try` / `finally` for a local one), and a fallback starts after the `except` block. Only a factor kept
  for a later solve stays. A rejected line block also releases its solver: the bound operator is as large as the factor.
- cupyx casts a real matrix to complex128 on every product with a complex operand: real matrices go through
  `solvers.device_matrices.device_matrix`, never up as complex.
- The peak decides: arrays it does not read stay on the host or are dropped before it, and a host-only result is
  computed on the host. Parking an array changes the estimates in the same edit.
- Reduced precision only where it is checked: a complex64 Krylov basis needs a float64 polish of its Ritz values
  (solvers sub file "arpack_shift_invert"). Accumulators, cancelling sums and gradients stay float64. Another precision
  variant first needs a measured gain on a large model (solvers sub file "Tried and dropped").
- Lossless or lossy is read from the values of an operator, never from its dtype: a gauge makes a lossless one complex.
- A traceback keeps the arrays of its frames alive: inside `except` record only text and release after the block; an
  exception that is kept goes through `gpu_memory.drop_exception_frames`.

### Performance
- Hot loops: no host sync, no allocation; preallocate, update in place, fuse kernels. A sync that must stay is listed in
  the core sub file "Accepted host syncs".
- Allocate where needed: pole arrays on their bounding box, optional accumulators once enabled, build temporaries in the
  caches of BuildContext.
- Nonuniform spacing and CPML kappa are folded into the 1D `inv_dx` / `inv_dy` arrays: kernels never branch on
  uniformity.
- RawKernel scalars are numpy scalars of the declared C type: a Python number silently corrupts them. Bool arrays are
  `const bool*`.
- A kernel that a cpu-capable physics launches is a `core.kernels` twin; write its numpy form in the same edit.
- Full reductions in a hot loop: `solvers.pcg.device_vector_dot` or `core.kernels.axis_first_reduce`. A
  `cp.ReductionKernel` over a whole array runs on one thread block, about 8x slower.
- Host numpy over elements x points: no broadcast `np.matmul` of 2x2 or 3x3 matrices and no `np.linalg.det / inv` on
  such stacks (one call per matrix, no BLAS): write the components out or use one GEMM. No `np.add.at`: bincount by
  `fem.assembly.scatter_local` or `fem.fixed_pattern.scatter_add / scatter_rows`.
- bincount costs its whole index window: element chunks whose dofs span the mesh use `FixedPatternCsr.add_elements`.
- Point location dominates reads on element meshes: use `TriangleDomain.located` / `TetrahedronDomain.locate` with one
  read-only points array that you keep, never a new array per component. Point sets that never repeat take
  `point_locator()` (fem sub file "Domain, sampling, transfers").
- Steppers bound by launches replay CUDA graphs (`core.step_graphs.StepGraphCache`, pcg `capture_blocks`; core sub
  file "Step graphs"). A graph keeps the pointers and scalars of its capture: arrays are rewritten in place or are in
  the key, scalars are fixed for the engine's life or in the key.
- Inside a captured block: no host sync, no allocation (cupy copies overlapping operands: `a[:, 0] = a[:, 1]`), no
  profiler timer, no scalar that changes per step unless a device counter reads it from a table
  (`core.step_tables.StepTable`, `core.monitors.FieldProbeRows`).
- cupy refuses cuSPARSE calls in a capture: use the CSR kernels of `solvers.pcg` (`DeviceCsrProduct`). Below about 1e6
  unknowns they are faster than a cupyx product anyway.

### Generated output and git
- A folder that a tool writes into is named `out/` or ends in `_out/`, which git ignores.
- Files kept between runs go below `core.local_data.local_data_folder(name)`, never into AppData, the home folder or a
  temporary folder.
- `.gitignore` is public: names of private folders go into `.git/info/exclude`.
