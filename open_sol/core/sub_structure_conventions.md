# open_sol/core — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Equations, protocols and formats
are in the module headers; here is only what spans files, and the traps. Array and coordinate rules: root file.

## Backends (`backend`)
- `gpu_available()` is a driver query: worker thread only. `cupy_installed()` is safe on the GUI thread.
- The run backend lives on the Domain (`domain.backend`, `domain.xp`). `domain.use_backend` runs right after
  `make_domain`, before any array exists.
- Host copies come from `to_host` / `host_copy`, device syncs from `domain.backend.synchronize()`.
- Never `xp.copyto(..., where=None)`: cupy reads it as no mask, numpy as False, so nothing is written. Branch on None.
- Every physics type declares 'cpu' (`PhysicsType.backends`; validate checks it); a coupling runs on the cpu once both
  partners do. Gpu only: the half_storage steppers and the cusolver_qr / cuDSS back ends (SolverType `backend_misfit`).
- A new explicit engine on the cpu: every kernel a twin, every array module from the Domain or an input, `xp=` into the
  objects that allocate (fields, CPML, sources, monitors), a refusal of what stays gpu only, and a
  `selftests_backend.backend_parity_case` around its analytic cases.

## Accepted host syncs (the root rule: none per step in hot loops)
A new accepted sync joins this list.
- Study: the Courant check and the material range checks of the build; one `synchronize()` per study chunk and one at
  the end of each run; the conservation checks after the run.
- DiffusionSystem: one CG read at the start and one per check interval; one per `refresh_diagonal` / `refresh_capacity`
  / `refresh_held_values`; one per radiation term and steady re-linearisation.
- EM, frequency domain: the rhs / solution transfer of a SuperLU solve, one HarmonicModeMonitor transfer and the four
  power-balance scalars per solve; one grid-row transfer per port mode re-solve.
- EM, FDTD: a mode-port recalibration after the first step; the E_z ohmic-box refresh per change of sigma_e; the
  coefficient layout checks and the uploads of parked materials per coefficient rebuild; one geometry upload per
  subpixel refresh.
- em_fdtd_3d `SpectrumStore` 'mixed': one event wait per fold on the block copy queued a fold earlier; it only throttles
  the host. One wait and one transfer per result read.
- elastic_waves with parked materials: the host coefficient rebuild.
- nedelec_krylov: one per GMRES iteration, one per restart; a host coarse factor adds its round trip per V-cycle.
- plane_wave: two scalar reads per Bloch vector (`set_k`); `gap_design` one density upload per trial.
- spectral_gap: one read of the edges and one of the gradient per soft gap (the optimiser runs on the host).
- laminar_flow, fluid_flow_3d: the velocity check per lattice check interval (>= 100 steps); reads per lattice, force
  and porous-face refresh.
- Probe tables: `monitors.park_probe_rows` right after the per-chunk sync of the time loops; a HarmonicProbeRecord every
  HARMONIC_PARK_VALUES values.
- Mechanics: per Newton iteration of a device tangent the displacement up, the force down and one operator norm; per
  assembly with the 3D brick multigrid its power-iteration dots (never inside a V-cycle).
- Forces: `body_totals.body_totals` one per body and call: call it per solve, never per inner iteration.

## GPU memory (`gpu_memory`, `host_memory`, `memory_estimate`)
- `set_budget()` runs before every job. When it raises, the job fails and never runs without a pool limit: spilling into
  shared memory on Windows is 10-100x slower.
- `memory_status()` is a driver query: at most about one per second.
- Code that sizes itself to the free memory at run time (line_block chunks, eigen batches) asks
  `pool_room_bytes(release_cached=True)`, not budget minus pool used: the budget never sees cuDSS factors.
- Its estimate books the smallest size that runs, plus a `memory_estimate.RoomSized` whose `units` rule is the solver's:
  a change of the solver's sizing rule changes its RoomSized in the same edit.
- A release in the middle of a run goes through `release_cached_blocks()`, never `free_all_blocks()`, which would hide
  the earlier peak from the run memory measurement and from open phase measurements (`phase_start`).
- An estimator that names a phase the studies measure (EIGEN_SOLVE_PHASE, ...) books exactly the arrays of that hook
  call.
- Outside the pool: the cusolver_qr workspace, every cuDSS factor (gpu_external), MUMPS / PARDISO factors (host memory
  that neither numpy nor tracemalloc sees). They need their own estimate items.
- A new factor item counts its fill (`direct_estimates.mesh_factor_entries`, `factor_count.box_dissection_entries` /
  `grid_factor_entries`): no growth law with a fitted coefficient. Turn a counted triangle into SuperLU's bytes
  with `superlu_host_bytes` (both triangles, the kept operator copies, its work and growing arrays), entries = all
  stored ones, not those per row; coupled fields: `direct_estimates.joined_entries`.
- Host bytes that live only in a part's own eigen search go to `MemoryEstimate.from_items(host_search_labels=...)`: the
  searches of several physics run one after another, so `combine` counts the largest. Kept modes are not among them.
- core cannot price a cuDSS factor: the caller of `diffusion_system_estimate` adds
  `fem.diffusion.cudss_diffusion_estimate(input_copy=False)`.
- There is no run-memory record on the cpu: tracing would slow the run. The build is traced (tracemalloc), and the
  builder must `stop()` its ledger in a finally.
- `MaterialGrid.park(names)` makes material arrays host numpy:
  - A parking solver takes its list from `model.definition_helpers.parkable_material_arrays`, never from a copy of the
    rule. The rule excludes meshes with readers that expect device arrays.
  - Write by `assign` / `assign_window`, read by `device_array(name, index)`. `getattr(materials, name)` in a kernel or
    xp expression breaks on a parked array: cupy says 'non-scalar numpy.ndarray cannot be used for fill'.
  - A reader in ANOTHER physics that never registers the array escapes the rule: it checks `materials.parked` itself
    (example: `reference_index` of the EM).

## Kernel twins (`kernels`)
- A cupy kernel that a cpu-capable path launches is a `twin` / `raw_twin` / `real_raw_twin`, never an `if on_cpu`
  branch. A numba loop without a cupy kernel is a `host_twin`, never a local try / except around njit; modules that may
  not import core.kernels at module level call it inside the function.
- Host twin contract:
  - The same positional arguments as the cupy call; a raw twin gets the args tuple, grid and block are ignored.
  - Outputs are written IN PLACE (`out[...] =`, `+=`), never rebound: they are often views.
  - The same dtypes (float64 where the CUDA body uses double), branch rules and broadcasting.
  - A reduction returns a 0-d array. Scalars arrive as numpy scalars: `int(...)` before slicing.
- Numpy twins of precision variants lift float32 materials first (`astype(out.dtype, copy=False)`): numpy 1.x keeps
  float32 array x float64 scalar at float32.
- numba is optional and only for per-step or per-iteration kernels. A typing failure falls back to numpy for good with
  one warning, so each numba twin gets a cpu case `<...>_numba` (`selftest_helpers.numba_twin_result`).
- numba traps:
  - `@njit(parallel=True)` types every branch: every array a twin indexes has the dimensions of the loop, even when it
    is never read (placeholders (1, 1, 1)).
  - The prange index is uint64, and mixing it with a signed int gives float64, which fails as an index. Rebind it first:
    `for prange_i in numba.prange(n): i = np.int64(prange_i)`.
  - `cache=True` keys a closure by its pickled cells: never another numba dispatcher in a cell, or every process
    recompiles (symptom: rising N in `<name>-<line>.py311.N.nbc`). Publish the helper as a module global
    (`fluid.lattice._numba_step_helpers`).
- Precision variants: scalars are numpy scalars of the field dtype. cupy casts Elementwise scalars to T, so a float32 dt
  silently rounds a double step; a RawKernel reads wrong bytes. Float32 material inputs are cast explicitly, and
  float32-only intrinsics (__fmul_rn) need an `#if REAL_IS_DOUBLE` branch.
- A rule that takes the numba twin only once numba is loaded ('numba' in sys.modules) makes the digits depend on what ran
  before: round such a twin in the order of its numpy version where it costs nothing (`host_direct._scale_numba`).

## Child programs (`child_process`)
- Child programs start through `child_process.start_process`, which ends them with this process and, on Windows, ends the
  interpreter behind a venv's launcher too.

## Half storage (`half_storage`)
- float16 arrays (fields of em_fdtd_3d and elastic_waves, populations of laminar_flow) are written only by own kernels:
  RawKernels through `storage_preamble`, ElementwiseKernels through `STORED_ACCESS` on `half_bits(array)`.
- cupy's own float16 kernels (astype, copyto, arithmetic or fills INTO float16) fail at ptxas on some CUDA / cupy pairs
  ("Unresolved extern function '_ZN6__halfC1Ef'"). Bit operations on the uint16 view are fine: zero fill, a bool mask, a
  sign flip by xor 0x8000. Reading float16 into float32 works so far.

## Graded meshes (`mesh`)
- `model.meshing._graded_axis_cell_bound` bounds the same cell profile as MeshConfig: change both together.
- Every segment between snap nodes (rectangle edges, band faces) holds whole cells, never a short last cell: it would
  set dx_min, hence dt.
- `_rescale_segment` tapers by distance, not by cell index: by index, fine cells far from a node went negative.
- Near a snap node, neighbour ratios can exceed max_ratio by about 3 / n^2 in a segment of n cells. An object that is
  not a whole number of target cells gets dx_min up to 0.7 / n (relative) below the target, so a self-test that pins
  dx_min sizes its box in whole target cells.
- dx_base matters only inside `outer_core(axis)`, but PML cells still grow up to it; an edge cell coarser than it (outer
  grading, custom edges) sets the width of its layer.
- Exact edges come from `window_edges(axis)`: sums of the float32 widths drift by 1e-7.
- The sigma grading of the CPML takes one cell size for all sides (`yee_grid.cpml_grading_cell_size`: dx_base or the
  coarsest outermost PML cell): beside a finely meshed window edge the PML absorbs less.
- `ghost_faces` (EM mirrors) copy the width of the edge cell exactly: a mirror image needs equal widths.

## Grid transfers (`grid_transfer`)
- Build them by `model.mesh_transfer.make_transfer`, which takes the fem transfers for element meshes (those: Cartesian
  windows only).
- Only WINDOW cells of the source are read. 'conservative' leaves target padding 0; 'interpolate' extends the edge
  values and does not know the seam of an angle wrap.
- Real arrays only. `apply` allocates per call: fine at the coupling cadence, not per step.
- `MaterialGrid(n)` with ny None is the per-element grid of an element mesh: check the domain's `grid_kind` before
  reading `materials.nx / ny` as a cell grid.

## Mirror planes (`mirror`, numpy only)
- Mirror planes of a model: EM bc 'symmetric' / 'antisymmetric', elastic_waves bc 'symmetric', and enabled
  `MIRROR_FEATURES`. magnetic_insulation and perfect_magnetic_conductor never are: they also stand for a far boundary or
  ideal iron.
- A new mirror feature validates by `definition_helpers.mirror_feature_issues` and `own_mirror_face_conflicts`.
- A feature named symmetry / antisymmetry joins `MIRROR_FEATURES`, or its type states in `UNMIRRORED_SYMMETRY_TYPES` why
  its results count the drawn part only. Registration raises otherwise (`mirror_table_problem`).
- A face that a physics does not set itself unfolds even, so its own condition there must be insulated
  (`mirror_face_issues` warns). `FACE_FEATURE_SIGNS` types take the sign of their own face feature.
- Totals take `mirror_faces`, displays `unfold_faces`. The latter adds the rotation axis of `AXIS_UNFOLD_TYPES`, which
  ring weights already count: it must never double a total.
- One mirror sign stands for the rotation by pi about the axis only while no field mixes in-plane and azimuthal vector
  parts, so the BOR EM types never join `AXIS_UNFOLD_TYPES`. A new type there needs the right parity on every renderer
  field.
- A signed field needs `FieldInfo.parity`, else `unfold_field` raises. The `staggered` samples are exact only for odd
  components.
- `FieldInfo.on_request` marks a field that only recombines stored ones: snapshots leave it out.
- Feature totals of a mirror-even quantity over a selection, line, plane or box take `touch_factor`. An integrand of
  either parity (derived values) never does: it sums the signed images (`FieldAccess._mirror_images`).
- Parity sectors: the drawn source alone is the MEAN of the unfolded sector fields, only for linear signed components. A
  quadratic total is mean / 2^k, only over regions symmetric about every plane (never a line off a plane).
  `combine_sector_result` holds the rule per result kind. Study loop: model sub file "Parity sectors".

## Forces (`maxwell_stress`, `body_totals`)
- Pass `vacuum` explicitly (MU0 for (H, B), EPS0 for (E, D)); there is no default.
- A change of the face scheme keeps the total of a body equal to the vacuum stress over its outer faces.
- An item without field (inside an ideal conductor or a held electrode) ties with vacuum and halves the force: pass a
  `measure` that is large inside the body.
- Sums per index on the device go through `maxwell_stress._sum_by_index` (cupyx.scatter_add), never `xp.bincount`, which
  syncs per call.
- Order of a total: `body_totals`, `unfold_totals`, `sector_totals` (a rotational sector), `moment_about`. Never move
  the moment before unfolding: the image rule assumes the model origin.
- The ring angle is passed in, never a literal 2 pi.
- A selected body (model.definition_force) takes the surface path (`mesh_surface` / `grid_surface`, `surface_totals`):
  densities depend on the vacuum measure and miss body torques of magnets and anisotropic material. Densities stay for
  couplings that need a force per item.
- Unmeshed thin gaps go to both schemes by `set_gaps`, else each side reads the element across the gap.

## Field lines (`field_lines`, host numpy)
- One tracer for every field-line user. The particle pusher (physics/particles/tracer.py) is another engine that shares
  the Dormand-Prince tableau: change it for both.
- A gpu caller copies the field down once per evaluation, never per stage: samplers hold host arrays.
- A new sampler keeps `valid` False outside the region and in stop regions. Weak fields end lines by `field_floor`, not
  by the sampler.
- Do not replace the bisection at line ends by a plain shrink factor: each line end then costs many accepted steps, each
  a full stage set over all running lines.
- `inception_scales` assumes that K rises with the field scale.
- Gas models are objects with `coefficients(|E|)`. Expression models live with their definition: core has no
  expressions.

## Cut geometry (`cut_cells`, host numpy)
- Only links between cells whose centre tests differ are located: a cut that no centre sees stays a staircase, and
  features thinner than 1 / EDGE_SAMPLES of a segment vanish.
- `free_areas` takes the row axis from the caller: rows across the steeper boundary (as `rectangle_inside_fractions`).
- Polar windows: callers pass logical coordinates and map them inside `inside(x, y)`. Links across an angle_wrap seam
  are never cut.
- Which types honour `solver_defaults.conformal_boundaries`: grep `conformal_boundaries=True`. Details per type: em3d
  and em sub files, fluid sub file, "DiffusionSystem" below; the locator: model sub file "Conformal boundaries".
- FDFD cut-cell weights must keep the operator symmetric. `HarmonicSystem.pec_cells` holds the fixed cells only.

## Coordinate metric (`metric`, numpy only)
- On a polar Domain widths, edges, centres, masks and `pos_to_cell` stay logical: x = r - radius_min [m], y = angle -
  angle_min [rad]. `Domain.dx` and `grid.dt` mix units and mean nothing in 2D. On a 3D sector `grid.dt` is right.
- Polar plus the axisymmetric flag of the physics is spherical (r, theta).
- `angle_wrap` has two meanings. DiffusionSystem reads `wrap_sign`. EM reads only "faces joined"; its phase is bloch_ky
  = the azimuthal order m [1/rad], F(phi + span) = F(phi) e^{-j m span}.
- Curvature enters only through areas and volumes (`window_metric`, `window_metric_3d`). Kernels get 1D `Separable`
  factors, never a metric per cell.
- `PhysicsSolver.coordinate_grids` agrees with `PhysicsType.coordinate_grids`, except EMPhysics3D, which runs polar in
  scripts only.
- Object perimeter fluxes on polar windows weigh their faces by `definition_helpers.perimeter_flux_weights`.
- A renderer with vector components that runs on polar grids sets `renderer.polar_field_infos` as its field_infos.

## 3D contracts (`grid3d`, `domain3d`, MaterialGrid)
- Flat index `(i * ny + j) * nz + k`: kernels get k-stride 1, j-stride nz, i-stride ny nz.
- A 3D boundary config adds `npml_sides['z_lo' / 'z_hi']` and keeps `differences()`: the 2D EM BoundaryConfig has no z
  counts, and missing ones read as 0.
- Refinement bands along z refine whole layers, never the xy profile.
- Write materials by `MaterialGrid.assign_window`, not by a full-grid `assign`; z-dependent values one plane at a time.
- A `BoxValues` is undefined outside its box: add it by `add_masked_to` / `copy_masked_to` (or
  `DiffusionSystem.add_masked`), hand it on by `DiffusionSystem.window_values`.
- `MaterialRegion.mask` is None in 3D unless a state-dependent property needs it.
- BuildContext in 3D: `object_box_mask` and `region_window_mask`; `perimeter_mask / perimeter_weights` are 2D only. z
  intervals of prisms are half-open, spheres closed.
- Renderers of 3D physics give `device_field(component)` as the (wx, wy, wz) window, and optionally
  `device_plane(component, axis, index_window)`, which avoids building a derived 3D field.

## Harmonic probe record (`harmonic_probe`)
- Frequency-domain FEM solvers record point phasors through `HarmonicProbeRecord`, series built elsewhere through
  `phasor_series`: `two_wave_fit` / `pole_fit` find them by the series names. The FDFD probe (abscissa wavelength) is
  separate.
- Values may become host numbers at any record: never rely on device arrays in `_rows`.

## Power balance of driven solves (`power_balance`)
- A `frequency_response` solver mixes in `DrivenPowerRecords`, makes a new `DrivenPowerBalance` in
  `reset_frequency_response` and adds one balance per solve from products it has; no second solve.
- Take losses from the imaginary parts of the operator alone. The work of the loads runs over every dof, held ones too,
  and the held values add their reaction A x - f; leaving a term out fails correct models.
- A reduced model may carry the frequency loads itself: put them back for the balance.

## Probe tables (`monitors`)
- `n_rows` counts every row, `device_rows` only those since the last park: read samples through `column_values`, never
  by absolute index in `_samples`.
- Never park between a record and its `stamp` / `rewrite_last_row`: that row is lost. Study and `Simulation.run` park; a
  script that steps solvers itself does not.
- A step that is taken again (`PhysicsSolver.restore_step`) drops its samples by `rewind_probes`: a record that lives
  outside `monitors` needs its own way back, or the solver refuses in `repeat_refusal`.
- FieldProbeRows is gpu only. Engines on the cpu record per probe, and so does `replace_same_time`.

## Resonance finder (`resonance`, host numpy; the shared table row: `model.definition_resonance`)
- The analysis runs only in `ResonanceMonitor.result(waveforms, unit, dt)`: dt is passed then, because a physics may fix
  its step at finalize.
- `sample_delay_steps` per component: 0.5 for the EM H fields, 0 where a probe stamps its own times.
- `result` never raises for a short run (the study computes every result at its end): failures go to 'note'.
- Its decimation is not the DFT `sample_interval`, and the first n_taps samples go to the filter: low-Q modes decay
  there.
- The low pass also runs without decimation: strong out-of-band modes would set the model order of the pencil.
- `fit_residual` counts every pole of the least-squares fit, also those dropped from the table, over the filtered
  samples with their transition band: small does not mean complete. Points below AMPLITUDE_FLOOR of the strongest rms
  never warn (nodal lines).
- `pencil_pair` is the one place both pencils run; the fit and the profile curve 'resonance_fit' share it. A change of
  the pencil sizes or of the SVD keeps `analysis_flops` in step and is judged by the self-tests em_resonance_*.
- Not adopted: right vectors from an eigh of R^H R (squares the 1e-6 order threshold), a randomised or FFT-Hankel SVD
  (accuracy depends on the gap at the threshold).
- Memory of the probe traces: the physics estimator calls `point_trace_items`; a feature estimator does not see the
  study duration.

## Band gap model (`spectral_gap`)
- Temperatures are relative to `scale` (middle of the gap at build); bounds and z are changes from the origin.
- Its prediction holds only for the bands and Bloch vectors kept: judge each step by true bands (`accept`), and rebuild
  or `correct` the model there.

## Run-time estimate (`time_estimate` pure Python, `time_profile`)
Ops:
- Elementwise bytes are the distinct bytes of all launches together. A loop that reads the same small arrays again is a
  multiplicity of single-launch ops.
- A kernel bound by arithmetic also counts `flops`. scipy Bessel functions are a `BesselFunctions` op, never flops.
  complex64 DenseFlops count 8 n^3 real flops.
- Work bound by one of two limits is one `Slowest` op of both, never their sum.
- 'host_stream' includes allocation and page faults of a fresh array: 14x slower than a copy into a warm one.
- A new op needs its curve in `run_profile`. An engine that switches to another primitive needs its own curve; another
  operator or fill is the caller's `scale`, never an extra curve.
- One-block `cp.ReductionKernel`s are underpriced: the 'dot' curve times the multi-block dot.
- Beyond its last point a host direct curve goes on as a n + b n^p, p counted from the elimination order
  (`_DISSECTION_GROWTH`, `_MINIMUM_DEGREE_GROWTH`), never by the slope of its last points: a new curve takes a prefix of
  HOST_DIRECT_CURVE_PREFIXES.
- Several vectors solved in one call are `HostSolve(rhs=all, together=k)`: the '_x4' / '_x16' curves.
- Host direct curves come from the cpu profile only: `profile --backend gpu` alone leaves those items not estimated.

Profiles:
- An edit of time_profile.py, resonance.py, sparse_direct.py, cudss_factor.py or host_direct.py (`_TIMED_SOURCES`) makes
  every user profile again. Code that is no benchmark lives elsewhere.
- Progress texts are the keys of `task_seconds`: renaming one drops its previous time.

- The price of a unit is good to `PRICE_BAND` (quick or outdated profile: `ROUGH_PRICE_BAND`) either way: seconds_low /
  seconds_high hold it already, never widen them again.

Recipes:
- An engine that gives another kernel a numba twin widens `numba_items` in its `explicit_step_estimate`.
- A new DiffusionSystem type passes its `held` HeldValues to `diffusion_time_estimate`, a transient one its largest
  `diffusivity`, else CG is priced at the cold steady guess.
- refresh_diagonal / refresh_capacity factorise: their role counter counts them as assemblies.
- An item without `seconds_counter` belongs to study_seconds minus every counted group, so the timer of a role must not
  sit inside the timer of another group.
- Work counters are cumulative over a Session and never reset: a rerun is measured as end minus
  `solvers_at_study_start`.
- A per-step item without a counter is assumed to run every step: a physics that solves only after a change books it
  only when an input can change (em_fdfd `re_solves_per_step`, kind 'bounded').

## Step graphs (`step_graphs`, `step_tables`; capture rules: root "Performance")
- A new launch-bound stepper builds a `StepGraphCache`, never its own capture loop. The engine owns the keys and what
  `kept` holds.
- An engine that frees an array which a graph may hold first calls `drop_kept`: a graph replayed on a freed pointer is
  silent.
- The `stacklevel` 5 of its warning assumes one engine method between the caller and `run`. Reassign `label` when the
  name of the solver changes after create.
- Values that change per step come from a `StepTable`: `count_launch` exactly once per step, `advance_host` outside any
  capture, `prepare` before the step. A row function must vectorise over the times.
- Its times are the sequential float64 sum t + dt, so that they equal the engine clock bit for bit: never n * dt.

## Damped iteration (`damped_iteration`)
- The one loop driver of nonlinear DiffusionSystem physics. Its knobs are physics settings, never a solver role.
- When `run` returns False, the caller appends `last_warning` to its `runtime_warnings`.
- Anderson mixes states linearly: mix a quantity that stays valid under it (magnetics mixes ln nu, not nu). A `scale`
  array must not change in place during a run.
- A Picard loop on a coefficient keeps that state in the physics, not in the material array, which holds the parameters
  of the curve.

## Iteration log (`iteration_log`; GUI Iterations tab, summary.json iteration_history)
- Fetch `active_log()` ONCE per solve and test `is not None` before each `add`. `record(stream, ...)` is for single
  points, never inside a GPU loop.
- Record only values already on the host, at existing residual reads, never by an extra `float()` or `.get()`.
- A stream key names a loop and role ('<physics>/<role>'), never a solve or a value: more than MAX_STREAMS keys raise.
- A new solve starts when x does not grow. A loop that restarts its count inside one solve continues x
  (`first_iteration`).
- Texts are for a first-time user. A value whose stop level differs from the drawn tolerance (a squared residual) is
  converted first.

## Run times (`run_times`; summary.json run_times, the measured times of the solve flow)
- A new piece of work that can take long opens a `span` under the step key of its box, else its time goes to the span
  around it or to 'not covered'. Keys only by the functions of the module: a key that is no box raises.
- Self time: never add the seconds of a span to a counter-timed total that contains it.
- Never a span per tick with `sync=True`; `queued=True` there, and a phase name never holds a value or an index.
- Parts of a fast step (H update, sources, ...) are `step_part` spans: nothing below level 'split', and the only span
  allowed in the block of a step graph. The graphs are off at 'split' (`StepGraphCache.enabled`), so a choice that
  changes a result by a digit (tabled source values) never depends on `enabled`, only on the backend.
- The setting `timing` changes no result: what level 'split' does otherwise is the same kernels, waited for.
- What costs a system call per span (processor time, time in waits) is taken above 'basic' only: `_charge` of 'basic'
  reads one clock.
- Function tables (`function_times`): never cProfile. From Python 3.12 on it takes the calls of every thread, and the
  returns of a watching or GUI thread close functions of the computing one. The hook sees one thread, and its own cost
  is `cost_seconds`, not time of a function; `mismatch_seconds` not None: the table does not add up to the clock.
- Readers of a record are tested on `model.selftests_run_times.example_runs`; a changed record passes `check` and bumps
  `VERSION`.

## DiffusionSystem (`fv_diffusion`, `fv_diffusion_3d`, `fv_diffusion_fused`; heat, potential, magnetic)
Owner and settings:
- A plain attribute on a physics never reaches the system: a new setting is a `_forwarded` property of
  `DiffusionPhysicsBase`.
- Post-processing reads the last assembly and raises while `operator_dirty`. A physics whose shown flux is not the
  system's overrides `_indicator_flux`.
- CG iterates in place on `unknown`: during the solve it holds u - u_fix, so a solver wrapper or callback never reads
  the system's unknown or fields derived from it.
- Never put held values [u] into b: against rows scaled by eps0 the tolerance then stops CG after a few iterations.
- A script constructor keeps max_iter = 5000; only the model's 0 is automatic.

A new operator term:
- It goes into both assembly paths, `build_laplacian` and `fv_diffusion_fused`, or `_fused_pattern` refuses it.
- An off-diagonal term also goes into `_off_diagonal_slots`, `off_diagonal_product` and `crossing_outflow`, else the
  refreshes, balances and `full_operator` silently drop it (self-test diffusion_fused_reassembly).
- A diagonal term that is neither loss nor capacity (the azimuthal one) is added before the copy of the conduction
  diagonal, else the refreshes lose it.
- A term that depends on c needs its partial in `fv_adjoint` (next section).
- A new input of the anchor labelling needs its bit in `_anchor_code`, else the cached signature skips the check.
- Face conductances take `held=`: held cells are ideal conductors, and their faces take the free half cell. Assembly,
  flux and dissipation all pass it. Half-cell lengths come from `link_lengths` / `outer_length`, never from `length`.
- The phi wrap is a value of its own (`wrap_conductance`) beside the interior conductances: every consumer handles it.
  An antiperiodic loop anchors its region, a periodic one keeps the constant mode.

Life of an assembly:
- `_release_assembly` drops the old assembly first. A new kept array joins it and `_keep_assembly`; nothing else inside
  `assemble` reads the previous assembly.
- A_eff is overwritten in place by A_solve and never kept: nothing in `assemble` reads it after the elimination. Later
  readers take the kept face terms, or `full_operator()`, never per step.
- A new array in `assemble`, or one that lives longer, changes `memory_estimate._assembly_stage_bytes` in the same edit.
  Arrays a caller holds through `system.assemble` are `caller_arrays=`; a run that re-assembles is `refactorizes=`.
- The matrix, the CG vectors and the diagonal share one precision: rounding the diagonal and off-diagonals apart breaks
  the zero row sums, a false sink that the low modes amplify by kappa (float32: percents of error in iron). pcg 'mixed'
  saves no memory here and its CSR path is Jacobi only, so Automatic stays double multigrid.

Refreshes:
- `refresh_diagonal`, `refresh_capacity`, `update_face_value` and `refresh_held_values` return False when they cannot
  act; the caller then assembles. Call `update_face_value` before `set_fixed`: it refuses a dirty operator.
- `update_face_value` is right only because the assembly puts no c_xy flux through outer faces: if you add one, it must
  refuse or renew that part.
- A new in-place change of the matrix or rhs bumps `operator_revision`, else `restore_solution` restores a wrong face
  rhs.
- Extra solves of other values on the live assembly go between `value_state` and `restore_value_state`. A new array that
  a value refresh, `build_rhs` or `solve` writes joins `value_state`.
- `assemble(check_anchors=False)` only when neither the pattern c > 0 nor held cells or faces changed. k(T) and sigma(T)
  call `mark_coefficients_changed` instead.
- On the gpu with PCG the anchor check is read at the next `solve()`: a floating region raises there, not in `assemble`.
- Whether c_xy is nonzero is read only when `cross_term_dirty` is set: a script that writes the xy array in place calls
  `materials_changed`.

Options:
- c_xy: never drop its diagonal part, or rows act as an exchange with u = 0. On graded cells it is definite only for
  c_xy^2 < c_xx c_yy x 4 r / (1 + r)^2 per axis (r = neighbour width ratio).
- Axis faces (r = 0, theta = 0 / pi) have zero conductance: any condition there is void, and anchors come from face
  conductance > 0, never from the kind of the condition. (r, z) totals are whole rings.
- `azimuthal_order` m: the axis cell's flux_at_centres is half its value, because it averages in the zero axis face.
- Cut cells: held edges by `locate_held_edges` right after `set_fixed`; insulated walls are located by the next
  assembly. The volume fractions scale `cell_area`, so point sources added before the first assembly keep the geometric
  area.
- Perimeter terms at cut cells: `add_boundary_flux(outline=True)` and `add_surface_loss` are totals. `set_diagonal_loss`
  on the same cells drops the surface loss.
- Accuracy next to a curved insulated wall is first order (a few % two cells out), held edges are second order. Better
  needs unknowns in the slivers; face-centroid interpolation would make the matrix unsymmetric.
- `set_half_cell_ratios` and `set_coordinate_stretch` are reset by prepare: the owner binds them again. Volumes stay
  physical under a stretch, so sources, capacity and losses in stretched cells are the owner's to refuse.
- 3D: `system.metric` is None (`metric_3d`); `dissipation_density` and `flux_jump_indicator` are 2D only. A drive inside
  cells (remanence, coils) uses the `face_drive_*_3d` helpers.

## Design regions and the diffusion adjoint (`design_density`, `length_scale`, `mma`, `shape_map`, `fv_adjoint`)
Shared map:
- EM (eps, penalty 1) and diffusion (conductivity, SIMP) share `DesignMap`: a change of the map changes
  `density_gradient`, `eta_gradient` and `fill_gradient` alike, its exact transposes (self-tests
  em_fdfd_design_chain_rule, optimization_eta_gradient, diffusion_adjoint_gradient).
- Filter and fill fraction weigh planar areas unless the owner passes `cell_volumes`: an (r, z) physics passes its ring
  volumes.
- Size density vectors by `n_variables` and dJ/d value arrays by `n_cells`; they differ for extruded designs. The chain
  rule of the map sums over the columns.
- A 2D `DesignRegion` with `extrude_axis` has one variable per row or column (`DesignMap.strips`); its layout has a
  `strip_axis`, along which lengths, kernel and resolution do not count.
- `DesignRegion.mixture` (EM, two materials with poles) writes its arrays itself; `bounds` is then the only valid pair
  of numbers, and dJ/d value arrives as `cell_gradients[MIXTURE_GRADIENT]`, per cell of share.
- `region.plane` gives the grid axes of a planar design in the order of the layout ((0, 1) xy, (2, 0) zx). Whatever maps
  layout axes to model axes reads it; the fab export takes xy only.
- `map.layout_density(density)` is the only definition of the drawn shape. `map.layout` None means free 3D densities: no
  lengths, no outline, no export.

Lengths and binary designs:
- The length-scale constraint alone guarantees nothing; `measure_lengths` does, within one design cell.
- The study sets `region.mirrors`, so that half a gap at a mirror plane counts twice.
- `DesignMap.set_binary`: those very densities bypass filter and projection, so their density gradient has no meaning.
- `mma.MovingAsymptotes`: scale objective and constraints to O(1).

Shape designs:
- `region.density` holds the positions of the parameters between their bounds: code that means densities asks
  `region.has_outline` first.
- A method called on `region.map` exists on both DesignMap and ShapeMap. Fabrication scenarios go through
  `region.set_scenario`, never `map.projection_eta`.
- Shares and derivatives read the same `_pieces`. J has a kink where an axis-parallel edge lies on a grid line.
- "Has an objective" tests `OBJECTIVE_FEATURE_TYPES`, "has a design" `DESIGN_FEATURE_TYPES`. "Has a design variable"
  (study, layout export) also names `POLING_FEATURE`, which writes no material array and may share cells with a
  design region.

Adjoint:
- `coefficient_gradients` needs the partial of every c-dependent term, or the owner refuses the adjoint for it
  (`_design_refusal`, `_require_design_window`).
- Adjoint solves write into kept buffers: CUDA graphs key on the solution pointer, so a fresh vector would capture a new
  graph per call. They count in the solver's record.

## Time stepping (`time_stepping`, `sub_steps`; numpy only)
- The one home of the implicit schemes. semiconductor/transient.py keeps a copy of the formulas: change both.
- StepController holds no arrays. Drop your history points before a restart (`previous_step` None); a restart is
  backward Euler.
- Exactly one of judge / accept / reject / newton_failed / discard follows each propose.
- A step that lands on a breakpoint restarts by itself. An event inside a step is `discard()`, then propose with the
  crossing time as a breakpoint, never accept plus `mark_restart`.
- `SubStepLoop` is the one sub-step loop of the implicit field solvers: a solver supplies hooks, never a copy, and a
  change of the attempt order goes into the loop.
- Adaptive steps run on the dt ladder (time_step / 2^k) of `start_controller`: the factor caches keyed on c0 / dt need
  it.
- Never move a step end by a rounding error to meet a corner: every such dt is a new factorisation. The step keeps its
  length and evaluates its drives on the corner, so `time` of an attempt may differ from start + dt by rounding.

## External circuits (`circuit*`; protocols: headers of circuit.py and circuit_mna.py)
Netlist:
- Engines see only the flat Netlist: new data goes on the Element (appended with a default), never into a second pass
  over the text. The kind of an element is stored, never read from its name ('X1.R2' is an R).
- Compare kinds with NONLINEAR_KINDS, TRANSISTOR_KINDS, BRANCH_KINDS, MODEL_DEVICES, never with letters.
- `Netlist.n_unknowns` equals the size of its CircuitSystem: estimates read it.
- Readers of an instance's intrinsic terminals go through `series_resistances(model)`.
- `element.value` may be negative when the user overrides the refusal. Only the validation of the feature passes the
  model's `model_check`; every other parse passes `reported_elsewhere()`.
- S has three forms: `source is None` is voltage-controlled, a `SwitchControl` is set from outside by a threshold switch
  of the model (`CircuitSystem.set_controls`, between steps only), else time-controlled. `event_switches` names those
  whose states are not known before the run. A stepper outside `SubStepLoop` asks `take_restart` before its first step
  or refuses the outside control.
- `circuit_sources` imports nothing of the package.
- A C with `tuning` has the value NaN until `FieldCircuit.tune` replaces the element. New elements of a held circuit go
  in through `FieldCircuit.replace_elements`, which keeps the other Element objects (they are found by identity).

Field coupling (`FieldCircuit`):
- A physics that owns a circuit calls `operator_changed()` after every rebuild of its matrix, else the port responses
  are stale. `operator_changed(key)` only with a key that identifies the operator completely; a change of material or
  geometry takes the form without key.
- Results of `circuit_solve` may be cupy: read them by `backend.to_host`. Devices are matched by `.name` = feature name.
- Never add the devices as bordered rows: the factor of the field and its reuse stay untouched (Schur complement).
- `commit()` every accepted step, `discard()` a rejected one. A field solver keeps `snapshot()` in its solution_state
  and restores it with the field, else `reset()`. Never write committed arrays in place: snapshots share them.
- A field that starts from DC calls `start_operating_point` wherever it restarts: `reset` clears it.
- Callers without stage coefficients ignore events and breakpoints: a voltage-controlled switch then flips one step
  late, and PWM corners are met only by chance.
- `port_flux_error` needs `set_port_start` after a reset.
- A harmonic physics says so by `analyses=` of `physics/circuit_feature.external_circuit_feature`, so that nonlinear
  devices are refused at validation, not in the run. Transient physics also register `circuit_probe_feature` and
  `circuit_step_params`.
- Derived values do not see the transient series of `result_table()`; they read `series(quantity)` through the feature
  `circuit_probe`. A new recorded quantity goes into CircuitRecord.
- A caller that closes the circuit rows itself (harmonic balance, periodic steady state) publishes by `set_periodic` /
  `set_periodic_samples`. A new element kind also joins the time forms (`time_form`, `element_waveforms`, ...).

Engine (`circuit_mna`):
- Histories, rates, currents of C and local errors all live in the ELEMENT charges y: a new element with charge adds
  entries of y, never a history of its own.
- Pass `previous_step` of the StepController on as it is: None means restart.
- Voltage-controlled switches never flip inside Newton: the caller handles `switch_event()` (end: commit flips; inside:
  discard and land on event.time; start: discard and `flip_switches`).
- Known gap: a control voltage that jumps off a corner through a field port has no right limit.

Breakpoints and lines:
- Ideal edges are left-continuous: a step that lands on one evaluates the source at its end time (old level) and
  restarts after it. The stage time must equal the landing time bit for bit (`circuit_transient._step_to`).
- Windows of breakpoints that meet hold each corner once: call them from the current time, never from a time nudged past
  a corner. A new source with corners keeps this: a lost corner is a missing restart, not an error message.
- `CircuitSystem.breakpoints` over a whole run costs O(corners) per call: cache `corners` in windows. Never cache
  `breakpoints` over a commit: arrivals through transmission lines are known only from committed steps.
- With T elements a driver caps its step at `step_limit`, or at `capped_step` when its steps end on whole time_steps.
- With T elements restart after each jump of the field's own drives: `dt_previous` None is how the lines learn of it.
- A circuit with devices and a line has no periodic steady state.
- An ideal edge straight across a capacitor cannot meet an error tolerance and raises at min_step by design.
- A change of the layout of the device charges keeps `Solution.device_currents` aligned with `element_charge_names`.

Self-tests and export:
- Behaviour of devices, netlist, sources and stepping is checked by `selftests_circuit` (cases mna_*).
- `lumped_subckt` multiplies matrices per length only on an explicit `per_length=True, length=`: never infer it.
- An open-circuit resistance matrix goes in as 'node' with `resistance`, never inverted to conductances: the inverse can
  have negative branches.
- Pass `model_check_of(solver.domain)`, so that an override also writes non-passive matrices.
- `CoupledLines`: a length is solved by its even and odd halves, never by cosh / sinh of the whole, which overflow. A
  subcircuit holds one frequency.

## Circuit devices (`circuit_devices`, numpy only)
- Pass the `junctions` of the previous evaluation of the same instance as `limit_from`. An iterate with any `limited` is
  not converged, and histories come only from an unlimited evaluation.
- Code that rebuilds a limited junction keeps untouched values bit for bit (`np.where` on the mask of the limiter), else
  round-off reads as `limited` and Newton never converges.
- A new model parameter is a row of `MODEL_PARAMETERS`; cards and help read that table.

## Superconducting films (`superconducting_film`)
- The one place of the London and sheet formulas: field solvers take `london_stiffness` and `film_surface_impedance`,
  never a copy.
- 'one_side' and 'both_sides' differ once d ~ lambda: a sheet of zero thickness inside the field is 'both_sides', a wall
  'one_side'.

## S-parameters (`sparameters`, `touchstone`)
- A port solver writes its result through `sparameter_result`, never under keys of its own: `Results.sparameters`, the
  circuit package and the Touchstone files read only these entries.
- 'power' data (mode amplitudes) are never renormalised: `touchstone.renormalize` is for 'power_wave' only. The 50 ohm
  in the file is nominal.
- Port names, modes and planes survive a file only through the comment lines of `touchstone_comments`.
- Runs with one excited port leave the other columns NaN with `measured` False; scripts join them by `merge_columns`.
- Port sweeps go through `sparameters_from_waves`: checks are numbers beside the matrix, never a correction such as
  symmetrising.
- Never merge phases of both kinds: port sweeps refer them to the port planes, single-column runs to the source line
  (`phase_reference`).

## Film scene (`film_scene`)
- `FilmScene` is the contract between the film solvers and every picture. A new field joins the class, `check`,
  `to_arrays` and `from_arrays`, else it is lost in results.npz.
- Snapshots store the change of the thickness as float32: a wave of 1e-15 m would vanish in a thickness of 1e-8 m.
- `FilmCorner.rise` is some 100 times the wave of the film beside it: it never fits the scale of a wave.
- `vortex_energies` drop to 0 at the outer edge, some 100 depths of a trap below it: colours start at `bottom` and end a
  few depths above.
- The energy map is some 10 % off in depth: heights in a picture come from the map alone, numbers from the trap table.
- Say a time held by `holding_text(trap)`: it names the friction and the heat that is left out.
- `wave_direction` '' is no statement, not "standing".
