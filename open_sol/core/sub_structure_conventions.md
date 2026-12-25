# open_sol/core — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of core modules only; general array /
coordinate rules stay in the root file.

## Backends (`backend`)
- Without cupy, `cp` / `cupyx_sparse` / `cupyx_ndimage` are stand-ins (module docstring): module-level kernel
  definitions still import, `isinstance(x, cp.ndarray)` is False, any other call raises `BackendUnavailable`.
  `gpu_available()` is a driver query (worker thread only); `cupy_installed()` is GUI-thread safe.
- The run backend lives on the Domain (`domain.backend`, `domain.xp`, from its MaterialGrid); the builder calls
  `domain.use_backend(schema.solver_backend(spec))` right after `make_domain`, before any array exists. Host copies
  come from `to_host` / `host_copy`, device syncs from `domain.backend.synchronize()` (nothing on the cpu).
- Never `xp.copyto(..., where=None)`: cupy reads it as no mask, numpy as False (nothing written); branch on a None
  mask (MaterialGrid.assign / assign_window).
- Every physics type declares 'cpu' (`PhysicsType.backends`, enforced by validate); a coupling runs on the cpu once
  both partner types declare it. gpu only: the half_storage steppers and the cusolver_qr / cuDSS back ends (their
  SolverType `backend_misfit`). Engines on the cpu record probes per FieldProbe (`FieldProbeRows` is gpu only), and
  `replace_same_time` stays on that per-probe path (FDTD never uses it).

## GPU memory (`gpu_memory`, `host_memory`, `memory_estimate`)
- `set_budget()` runs before every job (worker: after `release_session`; `api.run`: at start); when it raises the job
  fails (Issue at ('model',)), never runs without a pool limit (the Windows sysmem fallback is 10-100x slower).
  `budget_device_info()` reuses its memory query: one per run. Pool counters are process-wide
  (`BuildSummary.session_gpu_bytes` is one build's share); `memory_status()` is a driver query: <= ~1 Hz.
- Sizing to the free memory at run time (line_block chunks, eigen batches) asks `pool_room_bytes(release_cached=True)`,
  not budget - pool used: the budget never sees outside-pool memory (cuDSS factors of other physics). Its estimate item
  books the smallest size that runs (the budget check) and a `memory_estimate.RoomSized` entry (unit bytes, max units,
  the solver's room fraction, items a batch replaces) whose `units` rule is the solver's: the run check compares
  `MemoryEstimate.at_room(budget)` (builder `gpu_run_at_budget`), so a change to a solver's sizing rule changes its
  RoomSized in the same commit. A mid-run release
  of the pool's cached blocks goes through `release_cached_blocks()` (also inside pool_room_bytes), never a bare
  `free_all_blocks()`: it keeps the reserved high water that the run memory measurement (`pool_high_water_bytes`)
  and the open phase measurements (`phase_start` / `phase_end`, model.study.measured_phase) read. Between jobs: `release_all` (gc + cuFFT plan cache, cleared only when non-empty: cupy's `clear()` of an
  empty cache is a full `gc.collect`).
- Outside the cupy pool: the cusolver_qr workspace (`direct_estimates.check_solver_size`), every cuDSS factor (its own
  plan estimate `direct_estimates.factor_device_bytes`; estimated as MemoryEstimate gpu_external) and MUMPS / PARDISO
  factors (host memory outside numpy, guarded against HOST_FRACTION of `host_memory.available_bytes()`, no guard when
  None): numpy-based checks (`owned_bytes(backend='cpu')`, the cpu MemoryLedger's tracemalloc) do not see them.
  `Simulation.memory_report` counts a shared array for its first owner and lists CPU factorisations
  (`host_factor_bytes`) separately; the model path reports those only in the study log.
- cpu backend: `MemoryLedger(backend='cpu')` traces numpy bytes with tracemalloc (the builder `stop()`s it in a
  finally) against the same gpu_steady / gpu_build_peak estimate, up to all host items on top; there
  is no run-memory record on the cpu (tracing would slow the run).
  `memory_estimate.diffusion_system_estimate` books the host factors of its `direct` options (all
  heuristics uncalibrated: refit from summary.json host_direct_lu_entries / host_direct_peak_bytes); a cuDSS 'linear'
  back end is the caller's `fem.diffusion.cudss_diffusion_estimate(input_copy=False)` (core may not import
  solvers.cudss_factor).
- `MaterialGrid.park(names)` (em3d / acoustics sub files "Parked material arrays"): parked arrays are host numpy;
  `assign` / `assign_window` write them there and `device_array(name, index)` uploads (a view when not parked). Code
  reading a MaterialGrid array as a device array (`getattr(materials, name)` into a kernel or xp expression) breaks on
  a parked one: a parking solver's rule excludes the meshes where such readers run. A reader in ANOTHER physics that
  never registers the array escapes that rule: it checks `materials.parked` itself (heat's finalize re-records n0
  from eps after em finalize parked it: `record_reference_index` skips parked eps, `reference_index` refuses them;
  cupy reports a numpy value written into a device array as 'non-scalar numpy.ndarray cannot be used for fill').
  The rule is shared: `model.definition_helpers.parkable_material_arrays` (a new parking type calls it, never a copy).
- `release_all`'s full `gc.collect` walks every tracked object (~25 ms): a study loop of several builds
  (`study._collect_baseline`: sweeps, parity sectors, refinement levels, estimation) freezes the gc after its first
  release (`freeze_collect_baseline` / `thaw_collect_baseline`), never undoing a freeze of its caller (selftest_cache
  freezes for the whole selftest).

## Accepted host syncs (the root rule: none per step in hot loops)
A new accepted sync joins this list.
- Study: the build's Courant check; one `domain.backend.synchronize()` per study chunk and one at the end of each run
  (`study_seconds`); the builder's material range checks (model sub file, Schema).
- DiffusionSystem (heat, potential): CG reads one at the start (||b|| and ||r0|| together) and one per check
  interval (`solvers.pcg` CG_CHECK_INTERVAL / MULTIGRID_CHECK_INTERVAL; the gpu anchor-code comparison of a
  re-assembly is read right before it); one per `refresh_diagonal` / `refresh_capacity` (pinned / anchor cells
  unchanged) and `refresh_held_values` (held count); one per radiation term and per steady radiation
  re-linearisation (its convergence test).
- EM: the FDFD solve (scipy_splu: one rhs / solution transfer each); one HarmonicModeMonitor transfer per solve; one
  grid-row transfer per FDFD port mode re-solve (per reassembly) and per FDTD mode-port recalibration after the first
  step (material drift check, re-solve above `mode_ports._RESOLVE_DRIFT`); the E_z ohmic-box refresh per
  `materials_changed` of sigma_e; the 2D FDTD coefficient layout checks (sigma_e == 0 at the first E rebuild after a
  sigma_e change, mu_r / sigma_m uniform per H rebuild, none once per cell; parked arrays: their x-row block uploads
  per rebuild); em_fdtd_3d: the chunk uploads of parked material arrays per index rebuild, one face kind's geometry
  upload per subpixel refresh; elastic_waves with parked materials: the host coefficient rebuild (downloads, uploads)
  per rebuild (build, a new runner dt); the power-balance terms of every driven FDFD solve
  (`fdfd_power_balance`, four scalars).
- Run end: the conservation checks (`model.conservation`, after the study): solver balances and result tables.
- nedelec_krylov (em_fdfd_3d driven solves): one per GMRES iteration (Hessenberg column + norm) and one per restart
  (the true residual norm); a host-direct coarse factor adds its V-cycle round trip (cuDSS solves on the device).
- laminar_flow, fluid_flow_3d: the velocity check once per lattice check interval (>= 100 steps); fluid_flow_3d also
  one per lattice refresh / new dt (fluid counts, viscosity range, face density layers) and per force refresh of a
  steady march (uniform force test). laminar_flow models (fluid.solver_models): the clamp counter rides the
  velocity-check read; one read per lattice refresh (one-fluid check), per add_porous_medium (value ranges) and per
  face refresh with a porous medium (cells near pressure faces).
- em_fdtd_3d spectrum_precision mixed (`em3d.monitors3d.SpectrumStore`): per fold (every SPECTRUM_BLOCK_SAMPLES
  samples of a store) one event wait on the async block copy queued a fold earlier (complete unless the host ran a
  whole block of samples ahead: it throttles the host, the device keeps its queue); per result read one event wait
  and one block transfer.
- Probe tables: `monitors.park_probe_rows` right after the time loops' per-chunk sync (study `_run_time_dependent`,
  `_run_harmonic_pulse`; `Simulation.run` per chunk), one transfer per table holding >= PROBE_PARK_ROWS rows; a HarmonicProbeRecord's stacked
  transfer every HARMONIC_PARK_VALUES device values (between frequency solves).
- Mechanics: per Newton iteration of a device tangent (fem.elasticity3d.TangentAssembler3D(device=True)) the
  displacement up / force down and the operator norm of `CudssFactorization.refactorize_device_values` (its scatter
  sums are cupyx.scatter_add, never cupy.bincount, which syncs on max(x) per call); per assembly with the
  solid_mechanics_3d multigrid preconditioner (`multigrid3d.BrickMultigrid.build`) the power-iteration dots of every
  level and the coarsest probe reads (never inside a V-cycle).
- Forces: `body_totals.body_totals` one stacked transfer per body per call (call it per solve / reported step, never
  per inner iteration).

## Kernel twins (`kernels`)
- A cupy kernel that a cpu-capable path launches is a `twin` / `raw_twin` / `real_raw_twin` (dispatch on the first
  array argument: cupy -> the kernel, numpy -> the host twin), never a hand-rolled `X_host if on_cpu else X` branch.
  Names are '<package>.<kernel>' (a duplicate raises); the twin keeps the old kernel name so call sites never change.
- Host twin contract: the same positional arguments as the cupy call (Elementwise: inputs then outputs; Raw: the args
  tuple, grid / block ignored), outputs written IN PLACE (`out[...] =`, `+=`: outputs are often box / line views,
  never rebind them), the same dtypes (float64 where the cuda body uses double; numpy keeps float32 for float32 arrays
  with numpy / Python scalars), the same branch rules (periodic wraps, own faces) and broadcasting (1D spacings per row
  / column). Reductions return a 0-d numpy array (callers take float()). Twins may allocate per call; numpy scalars of
  the GPU path work unchanged (`int(...)` them before slicing). A wrong twin shows as an analytic-case or parity
  failure of the CPU-vs-GPU self-tests (`selftests_backend`).
- numba (optional, never required): only for per-step / per-iteration kernels (grep `numba=`), built lazily at the
  first host call; a build failure or a numba typing / dispatch error falls back to numpy for good with one warning,
  any other exception re-raises (in-place outputs may be partly written). Host-only numba loops without a cupy kernel
  are `host_twin(name, numpy_form, numba_factory)`, never a hand-rolled try / except around njit; modules that may not
  import core.kernels at module level (pcg, host_direct, fixed_pattern) call it inside the function.
- numba traps: `@njit(parallel=True)` types every branch, so every array a numba twin indexes has the loop's
  dimensionality even when unread (placeholders (1, 1, 1)). The prange index is uint64: a conditional mixing it with a
  signed int (`j if c else i`, `0 if c else i + 1`) unifies to float64 and fails as an index (the twin then falls back
  to numpy), so every numba twin rebinds it at the loop top: `for prange_i in numba.prange(n): i = np.int64(prange_i)`.
  Variant flags are closure constants of the factory; a Python wrapper may unpack / reshape the args (absent arrays ->
  same-type dummies). `cache=True` keys a closure by its pickled cell values: never another numba dispatcher in a cell
  (it pickles with a per-process uuid, so every process recompiles; symptom: `<name>-<line>.py311.N.nbc` in
  `__pycache__` with N rising run after run): publish the helper as a module global
  (`fluid.lattice._numba_step_helpers`). Each numba twin gets a CPU case `<...>_numba`
  (`selftest_helpers.numba_twin_result`).
- Precision variants (2D FDTD 'double', mechanics kernels3d / multigrid3d): `real_raw_twin` compiles a RealRawKernel
  per dtype of args[dtype_argument] (intrinsics such as __fmul_rn need an `#if REAL_IS_DOUBLE` branch);
  ElementwiseKernels take the field dtype as a type placeholder (T / F) and cast float32 material inputs explicitly.
  Their scalars are numpy scalars of the field dtype (cupy casts Elementwise scalars to T, so a float32 dt silently
  rounds the step; a RawKernel reads the wrong bytes). Numpy twins lift float32 material arrays to the output dtype
  first (`astype(out.dtype, copy=False)`: under numpy 1.x value-based casting float32 array x float64 scalar stays
  float32).
- A new explicit engine on the cpu: every kernel a twin, every array module from the Domain / an input, `xp=` into the
  objects that allocate (fields, CPML, sources, monitors), `PhysicsType.backends = ('gpu', 'cpu')`, refuse what stays
  gpu-only (half_storage: explicit_kernels backend_misfit), a `selftests_backend.backend_parity_case` wrapping its
  analytic cases.

## Half storage (`half_storage`)
- float16 arrays (em_fdtd_3d / elastic_waves fields, laminar_flow populations) are touched only by own kernels:
  RawKernels through `storage_preamble` (FLOAD / FSTORE), ElementwiseKernels with a T placeholder through
  `STORED_ACCESS` called with `half_bits(array)` (the uint16 view). cupy's own float16 kernels (astype / copyto /
  arithmetic / fills INTO float16) fail at ptxas on some CUDA / cupy pairs ("Unresolved extern function
  '_ZN6__halfC1Ef'"); bit-level ops on the uint16 view are fine (zero fill, `*= bool mask`, sign flip by xor 0x8000).
  Reading float16 into float32 by cupy (astype, `(float)` in a kernel) still works there (convert those readers too if
  one fails).

## Graded meshes (`mesh`)
- Graded grids are rectilinear: a refinement fills whole columns / rows (3D: also z layers, same march). Refinements
  keep their target and the ramps (growth 2 - 1/r per cell) lie outside them; `meshing._graded_axis_cell_bound`
  bounds the same profile piecewise (overlapping refinements count once): change both together.
- Rectangle edges and band snap faces are snap nodes (exact cell edges, so masks see no staircase); each segment between
  them is rounded to whole cells and rescaled to its length (never a short last cell: it would set dx_min, hence dt),
  the correction tapered toward the snap nodes by distance (over a quarter of the segment length, never by cell index:
  fine cells far from a node then went negative; every factor stays >= 1/3, a non-positive width raises): adjacent
  ratios there can exceed max_ratio by ~3/n^2 for an n-cell segment, and an object spanning no whole number of target cells gets dx_min up to ~0.7 / n (relative) below target,
  so a self-test pinning dx_min sizes its box in whole target cells (e.g. heat_3d_graded_z_robin).
- Outer grading (`outer_dx`, `outer_ratio`; model side: model sub file, Meshing): outside `outer_core(axis)` cells grow
  from the refinement edge straight to outer_dx, so dx_base matters only inside the core, while PML cells still grade
  toward dx_base (they shrink beside outer cells). `window_edges(axis)` = float64 edges with snaps and ends exact (the
  float32 widths drift ~1e-7 relative): code needing exact edges reads it (the builtin tetrahedron mesher).
- Padding: PML cells grow outward from the window edge cell by the axis ratio up to pml_dx (default dx_base), but the
  CPML sigma grading assumes dx_base cells, so a long ramp (finely meshed edge) absorbs somewhat less. `ghost_faces`
  (an EM mirror's ghost cells, passed by Domain.from_mesh and model.meshing) copy the edge cell's width exactly: a
  mirror image needs equal widths across the plane.

## Grid transfers (`grid_transfer`)
- Built through `model.mesh_transfer.make_transfer` (a tetrahedron mesh on either side: `TetrahedronTransfer`, 3D
  Cartesian tensor grids only; else a triangle mesh: `TriangleTransfer`, 2D Cartesian only; fem sub file); edges are the Domains' full-grid edges in one frame (window lower corner = 0) and only source WINDOW cells are
  read. 'conservative' keeps the window integral exactly in the float64 `host_matrices` (the applied float32 ones to
  ~1e-7 relative) and leaves target padding 0; 'interpolate' extends the edge values into padding and has no
  angle-wrap seam handling.
- Real arrays only (complex raises). `apply` allocates its products per call (fine at the coupling cadence; not
  timed: a time needs a device sync). Estimate: `memory_estimate.grid_transfer_estimate`.
- `MaterialGrid(n)` (ny None) is the 1D per-element grid of a triangle mesh: code taking `materials.nx / ny` as a cell
  grid checks the domain's `grid_kind`.

## Mirror planes (`mirror`, numpy only)
- Model mirror planes = the EM bc_<face> 'symmetric' / 'antisymmetric' faces, elastic_waves bc 'symmetric'
  (`EVEN_ONLY_BC_TYPES`: no odd face, so sector_specs refuses it) plus the faces of the enabled `MIRROR_FEATURES`: the
  `symmetry` feature of every non-EM type (its natural even face; magnetostatics_3d -1), membrane / pressure_acoustics,
  electrostatics_bem (image panels; V = 0 on the odd plane) and the 3D vector-potential magnetic types
  (magnetic_fields_ac_3d / _transient_3d: symmetry n x H = 0, antisymmetry
  n x A = 0; their validation refuses parity sectors) also `antisymmetry` (-1). magnetic_insulation /
  perfect_magnetic_conductor never are (far boundary, face next to ideal iron). A new mirror feature validates
  through `definition_helpers.mirror_feature_issues` (Cartesian domain, not the axisymmetric axis, EM partners mirror
  the face) and `own_mirror_face_conflicts` (no other face feature of the type there). Per physics
  (`mirror_faces(spec, physics)`) a face the physics does not set itself unfolds even, so its own face there must be
  insulated (`definition_helpers.mirror_face_issues` warns), except the `FACE_FEATURE_SIGNS` types, signed by their own
  face feature on the plane.
- Totals take `mirror_faces`, displays (`unfold_field` callers) `unfold_faces`: it adds the x_lo rotation axis of an
  axisymmetric `AXIS_UNFOLD_TYPES` physics with that type's sign, which ring weights already count, so it never
  doubles a total (`TURNING_FRAME_TYPES`: x (-1)^m, m a plain number). The true image at phi = pi is a rotation by pi
  about the axis, which one mirror sign reproduces only when no field mixes in-plane and azimuthal vector parts: +1 for scalar / (r, z) vector types, -1 for the A_phi
  magnetic types and the H formulation (J_phi); never the BOR EM types (E_phi beside E_r / E_z). A new axis type needs every renderer field's
  parity right under its sign.
- `FieldInfo.on_request`: a renderer field derived from others when it is read; an empty `stored_fields` leaves it out
  of the snapshots (named there, it is stored), every other reader sees it like any field. Set it on fields that only
  recombine stored ones.
- `FieldInfo.parity` names a renderer field's image rule (`image_sign`; '' = even when unsigned, else unknown:
  `unfold_field` raises); `staggered` = axes of hi-face samples (plane value 0 when odd, else the nearest sample: exact
  only for odd staggered components); `plane_signs` (`plane_signs_text`) replaces the face signs for one field (the
  nlfd channels, nlfd sub file). Fields are never mirrored twice: `FieldData.unfolded` (parity-sector snapshots are
  stored unfolded; results_io saves it).
- A feature total of a mirror-even quantity over a selection, line, plane or box touching a plane goes through
  `touch_factor` (2 per touched face; callers: grep `touch_factor`; heat reports no feature totals). An integrand of
  either parity (derived values: integral, mean, mode_volume, max / min) never takes it: it sums the 2^k signed images
  of the touched faces (`model.field_access` `FieldAccess._mirror_images`: fields times `image_sign`, coordinates
  reflected), so an odd one gives 0.
- Parity sectors: `sector_specs` = 2^k spec copies (MIRROR_FEATURES swapped and split per face by
  `_swap_mirror_features`; a type without features of both signs (heat and the other symmetry-only types) raises,
  reported by study validation
  `_parity_sector_issues`). The drawn source alone = the mean of the unfolded sector fields (linear signed components
  only) and mean / 2^k of quadratic totals over regions / surfaces symmetric about every plane (never a line off a
  plane); `combine_sector_result` holds the rule per feature result kind (None = not combined). Study loop:
  `model.study_sectors` (model sub file "Parity sectors").

## Forces (`maxwell_stress` xp-generic, `body_totals`)
- One Maxwell-stress face scheme for magnetic (H, B; vacuum MU0: physics/magnetic/magnetoelastic) and electric
  (E, D; vacuum EPS0) forces: callers pass `vacuum` explicitly (keyword, no default). The face rule keeps body totals
  = the vacuum stress over the body's outer faces; a change must keep that. Field-free items (E = D = 0 inside an
  ideal conductor / held electrode) have vacuum measure 0 and tie with vacuum (half the force): pass `measure`
  (large inside the body) there.
- Per-item sums of face values on a mesh go through `maxwell_stress._sum_by_index` (numpy bincount, cupy
  cupyx.scatter_add), never `xp.bincount`: cupy's bincount syncs on min / max of the indices per call.
- Every force / torque total (Lorentz J x B, Maxwell-stress densities, any 2D or 3D layout) goes through
  `body_totals`: totals about the model origin as 3-vectors (2D padded: planar (F_x, F_y, 0) / (0, 0, M_z) per unit
  depth, axisymmetric (0, 0, ring_angle F_z) with the ring angle passed in, never 2 pi literal), `reached_planes` with
  the body's touched faces, `unfold_totals`, then `moment_about` for another reference point (never before
  unfolding: the image rule assumes the origin). Scalar names `<body>_<suffix>` of `force_suffixes(dims,
  axisymmetric)` (`totals_scalars`).
- Body force totals of a selected body (model.definition_force) take the surface path (`SurfaceFaces` from
  `mesh_surface` / `grid_surface`, `surface_totals`): the stress of the item beside each outer face of the body, so
  the result never depends on the vacuum measure or on what lies inside (held electrodes, magnets, anisotropic
  material whose density carries a body torque), and the moment is the true surface integral r x (T . S). Densities
  (`mesh_force` / `grid_force` + `body_totals`) stay for couplings that need f per item. Built once on the host per
  body (static selection); each evaluation gathers the surface items' values only (one device-to-host copy).
  Unmeshed thin gaps (touching parts, the flux single-valued, the tangential intensity free to jump) are handed to
  both schemes by `set_gaps(mesh faces, constants)` (`StressFaces`, `SurfaceFaces`): each side takes the gap's own
  stress (`gap_side_fields`), never the element across the gap; per-item reads go through `read_items`. A body
  on a rotational sector cut joins its copies by `sector_totals` (after `unfold_totals`, before `moment_about`).

## Field lines (`field_lines`, host numpy)
- One tracer for every field-line user (breakdown integrals): `trace_field_lines` over a FieldSampler (`dimensions` +
  `sampler(points) -> (field, valid)`, module header). The charged-particle pusher (physics/particles/tracer.py) is a
  separate engine (Lorentz force, not field lines) sharing the Dormand-Prince pair (`DORMAND_PRINCE_A` / `_ERROR`:
  change both users together) and the element samplers. Samplers hold host arrays: a gpu
  caller copies the field down once per evaluation, never per stage. Tensor windows: `GridSampler` (cell-centre
  components, stop cells left out of the interpolation: held electrodes carry E = 0); element meshes:
  `fem.field_samplers.LagrangeGradientSampler` (core never imports fem). A new sampler keeps `valid` False outside
  the region and in stop regions; weak fields end lines by `field_floor`, not by the sampler.
- Line ends: a blocked step becomes a ceiling that later steps bisect, so a line ends within 2 min_step of the edge in
  ~log2 iterations; do not replace it by a plain shrink factor (that costs ~2 log4 accepted steps per line end, each
  a full stage set over all running lines). Steps <= JUMP_STEPS x min_step waive the field-change criterion, so field
  jumps at material interfaces never stall a line.
- `IonizationPaths` integrates alpha and eta per segment with the logarithmic mean (exact for exponential variation)
  and clips (alpha - eta) per segment, so K counts only where alpha > eta; inception scales assume K rises with the
  scale (log bisection). Gas models are objects with `coefficients(|E|) -> (alpha, eta)` (non-negative, finite:
  refused otherwise); expression models live with their definition (core has no expressions).

## Cut geometry (`cut_cells`, host numpy)
- Everything works on a membership test inside(x, y) -> bool of float64 host arrays (2D names wrap the
  any-dimension `segment_*` / `rectangle_free_areas`: em_fdtd_3d's conformal PEC passes 3D points). Callers locate only
  links between cells whose centre tests differ: a cut no centre sees stays staircased; features thinner than
  1 / EDGE_SAMPLES of a segment vanish. `free_areas` takes the row axis from the caller: pick it by the face fractions
  (rows across the steeper boundary), as `rectangle_inside_fractions` and physics/em/conformal_pec do.
- Polar / spherical windows: callers pass logical coordinates (x = r - radius_min, y an angle) and map them in
  inside(x, y) (boundary_locator with a DomainMap); fractions are shares of the logical link / face / cell (areas
  O(dr / r) off the metric weighting inside a cut cell); `outline_pieces(..., radius_min=)` returns the local physical
  frame. Links / faces across an angle_wrap seam are never cut (staircased).
- Honouring types of `solver_defaults.conformal_boundaries`: grep `conformal_boundaries=True` in the definitions
  (`schema.conformal_boundaries_physics` adds `conformal_dimensions` / `conformal_coordinates`); per type: em3d sub file
  (Dey-Mittra H faces), em sub file "Conformal poles" and FDFD / em_modes pec_domain (the FDFD weights keep the operator
  symmetric; `HarmonicSystem.pec_cells` = the fixed cells only), fluid sub file (Bouzidi), DiffusionSystem below. The
  locator: model sub file "Conformal boundaries".

## Coordinate metric (`metric`, numpy only)
- On a polar Domain (`Coordinates`) widths, edges, centres, masks and `pos_to_cell` stay logical (x = r - radius_min
  [m], y = angle - angle_min [rad]); `Domain.dx` / `grid.dt` mix units and mean nothing in 2D. Polar + the physics'
  axisymmetric flag = spherical (r, theta).
- `angle_wrap` (planar (r, phi) only): DiffusionSystem (real) reads `wrap_sign` (u beyond y_hi = wrap_sign x u at
  y_lo); EM physics (polar FDFD, em_fdtd_3d sectors) read it only as "faces joined": their phase is bloch_ky = the
  azimuthal order m [1/rad], F(phi + span) = F(phi) e^{-j m span} (antiperiodic C_N sector: m = N / 2).
- `Coordinates.line` (1D models) keeps the ordinary metric on a one-cell-wide window, so operators need nothing;
  consumers read `line` only for units / labels (`label()`, potential `flux_unit` per m^2 on a slab).
- `window_metric` / `window_metric_3d` is the one FV geometry: curvature enters only through areas and volumes
  (uniform sources exact, source-free radial profiles second order). Kernels gain 1D `Separable` factors, never
  per-cell metrics.
- `PhysicsSolver.coordinate_grids` (checked by `Simulation.add_physics`) agrees with `PhysicsType.coordinate_grids`
  except FDFDPhysics and EMPhysics3D, polar in scripts only (em sub file "Polar (r, phi) grids", em3d sub file
  "Cylindrical sectors"). `to_cartesian` / `from_cartesian` map logical positions to the drawing plane and back.
  Object-perimeter fluxes on 2D polar windows weight faces by `x_face_volume_ratios` / `y_face_volume_ratios`
  (`definition_helpers.perimeter_flux_weights`).
- 3D: a polar Domain3D is a cylindrical (r, phi, z) sector (`WindowMetric3D`; the 3D DiffusionSystem, em_fdtd_3d
  through `yee_radii`). Unlike 2D its `grid.dt` is meaningful (innermost arc as the phi width); a first cell face at
  r < 0 (radius_min below the x_lo padding) raises.
- Components stay in the grid frame: `renderer.polar_field_infos` relabels _x / _y / _xx / _yy as radial / angular;
  a polar-ready renderer with such components sets it as its instance field_infos (potential does).

## 3D contracts (`grid3d`, `domain3d`, MaterialGrid)
- `Domain3D` has the 2D Domain's accessors per axis (3-tuples), `plane_extent(axis)` for a cut, no rect_mask /
  circle_mask (scripting is 2D); `Domain3D.uniform` pads from `npml_sides`, else `boundary_config.npml_sides` (both
  given must agree, as em3d's `solver_boundary_config_3d` demands). Flat index `(i * ny + j) * nz + k`: kernels get k-stride 1, j-stride nz, i-stride
  ny nz.
- z cells (`meshing._z_cells`): graded meshes march z like x / y (`add_refinement_band('z', ...)` per object
  z_extent + margin; a band refines whole z layers, never the xy profiles). z PML counts come from
  `boundary_config.npml_sides['z_lo' / 'z_hi']` (missing = 0: the 2D EM BoundaryConfig gives none, so a 3D boundary
  config adds them and keeps `differences()`).
- Materials: `MaterialGrid.assign_window` (prefer it over full-grid `assign` in 3D); x, y dependent values are
  (wx, wy, 1) arrays, z-dependent ones are written one z plane at a time. A `BoxValues` is undefined outside its box:
  accumulating consumers add it on the box only (`add_masked_to` / `copy_masked_to`; `DiffusionSystem.add_masked` /
  `copy_masked`), consumers handing window arrays to a system take `DiffusionSystem.window_values`.
  `MaterialRegion.mask` is None in 3D unless a state-dependent property needs it (its DynamicMaterialUpdate).
- BuildContext 3D: `object_box_mask` (cached, read-only), never `object_window_mask` (raises); `region_window_mask`
  over `region_mask`; `perimeter_mask / perimeter_weights` are 2D only. Prism z intervals are half-open with float32
  compares, spheres closed.
- Renderers of 3D physics: `device_field(component)` = the (wx, wy, wz) window array (a view where possible); an
  optional `device_plane(component, axis, index_window)` avoids materialising derived 3D fields (reads: model sub file
  "3D field access"). `Session.evaluate` 'integral' is a true volume integral in 3D.

## Harmonic probe record (`harmonic_probe`, numpy + core.backend)
- Frequency-domain FEM solvers record point phasors through `HarmonicProbeRecord` / `harmonic_probe_result` (series
  `<c>_re/_im/_abs/_phase` vs Frequency [Hz]), so `two_wave_fit` / `pole_fit` read them all alike; series built
  elsewhere use `phasor_series`. The FDFD HarmonicProbe (wavelength abscissa) stays separate.
- Device 0-d values go to the host (complex128 numbers) every HARMONIC_PARK_VALUES: a recorder may pass cupy 0-d
  values without a sync, but never relies on them staying device arrays in `_rows`.

## Probe tables (`monitors`)
- gpu `ProbeRows` (FieldProbeRows, acoustics ProbeRecorder) park their device rows on a host table at study chunk
  boundaries (`park_probe_rows`, a weak registry of live tables): `n_rows` counts every row, the device counter and
  `device_rows` only those since the last park, the same device table and launch stay (step graphs keep their
  pointers). Code reading samples goes through `column_values`, never `_samples` rows by absolute index; a park
  between a record and its `stamp` / `rewrite_last_row` would lose that row (never inside a step). Scripts park in
  `Simulation.run` (chunks of at most PROBE_PARK_ROWS ticks; a script stepping solvers itself does not). Per-probe FieldProbe buffers (cpu
  engines, probes no table took over) never park. Estimate: `definition_resonance.point_trace_items`.

## Resonance finder (`resonance`, host numpy; the shared row is `model.definition_resonance`)
- The analysis runs only in `ResonanceMonitor.result(waveforms, unit, dt)` (cached per (traces, start, dt, unit)): dt is
  passed then because a physics may fix its step only at finalize (elastic_waves). `sample_delay_steps` per component
  (EM H: 0.5; probes stamping their own times, AcousticProbe velocities: 0).
- Its decimation is NOT the DFT `sample_interval`: the trace is mixed to the band centre, anti-alias filtered and
  decimated on the host (module docstring); the first n_taps samples after the start go to the filter, so low-Q modes
  decay there. Without decimation (a band wider than ~1/16 of the step rate) a low pass stopping at 3x the band
  half-width still runs, so strong out-of-band modes do not set the pencil's model order.
- `result` never raises for a short run (the study end computes every table result, `_feature_results`): failures go
  to the 'note' extra with empty rows.
- Cost: the two complex QR + SVD pencils dominate (O(L^3) each, N <= MAX_SAMPLES 2000; with an N/2 check pencil
  the Bragg band example paid ~0.45 s per fit), once per run: a 10-value sweep pays it 10x as output time
  (`results_seconds`). The poles come from N/3; the consistency
  re-fit that sets each pole's `error` runs at N/5 (`check_pencil`; N/2 only when the model order needs it, as all
  pencils did before: ~3x the fit time). `pencil_pair` is the one place both pencils run: harmonic_inversion and the
  profile benchmark `fit_benchmark` (curve 'resonance_fit' over n_samples, so the output estimate's `ResonanceFit`
  op is measured, not flop-guessed: LAPACK QR / gesdd at n ~ 700 run several times the 64 x 64 'host_gemm' rate, which
  over-priced Bragg's 10 fits ~10x). resonance.py is a timed source: an edit outdates the stored profiles. A change
  of pencil sizes or of the SVD keeps `analysis_flops` (the fallback without the curve and the channel ratio of
  stacked probes) in step and is judged by em_resonance_harmonic_inversion
  / em_resonance_joint_fit / em_resonance_nodal_line (Q up to 5000, absent-mode rejection). Not adopted: right
  vectors from an eigh of R^H R (squares the 1e-6 order threshold to 1e-12) or a randomized / FFT-Hankel truncated
  SVD (vector accuracy depends on the gap at the threshold).
- Memory: `analysis_host_bytes` (host temporaries of one analysis); the growable probe traces are counted by the
  physics estimator through `model.definition_resonance.point_trace_items` (a FeatureType estimator does not see the
  study duration). The row's apply hands each point to the physics' `add_probe` as a one-object selection, so
  add_probe keeps its single-object rule.

## Run-time estimate (`time_estimate` pure Python, `time_profile`)
- Ops carry sizes only; `price` maps each to its profile curve (the op docstrings name them). An Elementwise op's bytes
  are the distinct bytes all its launches move (launches stream distinct arrays, priced at the rate of their total:
  the curve repeats one cache-hot call); a loop re-reading the same small arrays is a multiplicity of single-launch
  ops, not launches. A kernel bound by arithmetic also counts `flops` (gpu 'arith_float<bits>'; ignored on the cpu);
  scipy Bessel functions are a `BesselFunctions` op ('bessel', both backends), never flops; complex64
  DenseFlops count 8 n^3 real flops. A new op needs its curve in run_profile (or prices from an existing one); a
  profile lacking a curve moves the item to not_estimated. Work bound by one of two limits (PARDISO: rows or flops)
  is one `Slowest` op of both pricings, never their sum.
- 'host_stream' times a numpy expression into a fresh array (allocation and page faults included, ~6 GB/s above a few
  MB), the rate of host numpy code; a copy into a warm array ran ~14x faster, so a HostStream constant fitted before
  this curve changed was divided by that ratio (the mesher's in model.time_estimate).
- Each benchmark times the kind of call the engines make (gpu 'dot' = pcg's multi-block `device_vector_dot`; the study
  max-abs checks and harmonic FDTD energies reduce axis-first, ~1.5x that curve at 1e6 values; 'fused' = an
  ElementwiseKernel / numpy expression twins; cuDSS = `sparse_direct.cudss_factorization` as the engines call it): an
  engine switching to another primitive needs its own curve. Real operators and other fills are the caller's `scale`
  (`direct_estimates.cudss_2d_ops`), never extra curves.
- Host direct curves (SuperLU 'host_lu_' / 'host_solve_', PARDISO 'pardiso_': HOST_DIRECT_CURVE_PREFIXES) are measured
  by the cpu profile only; `with_host_curves` adds them to a gpu profile from the stored cpu file when it loads
  (load_profile, model.time_estimate.stored_profile), so `profile --backend gpu` alone leaves host direct items not
  estimated until the cpu profile exists.
- PARDISO curves (`_pardiso_curves`, pydiso installed): 'pardiso_analysis' / 'pardiso_refactor' /
  'pardiso_solve' _2d, _2d_complex, _3d on the shifted Laplacians through `host_direct_factorization` (thread cap and
  thread rule included); HostLU / HostSolve with library 'pardiso' price on them (HostLU.analysis_share: the share of
  factorisations that analyse), SuperLU's curves when the profile has none; the cpu `library_versions` carry pydiso, so
  installing it outdates the stored profile.
- `code_hash` covers time_profile.py and `_TIMED_SOURCES` (solvers/sparse_direct.py, cudss_factor.py, host_direct.py): any edit there
  forces every user to re-profile, so code that is not a benchmark lives elsewhere (the direct solvers' size, memory
  and time rules: `solvers.direct_estimates`; DiffusionDirectSolver: `solvers.diffusion_direct`; the outdated-profile
  fallback is `model.time_estimate.stored_profile`). Progress texts key `task_seconds`: renaming one drops its
  previous time.
- Shared recipes: `explicit_step_estimate` (an engine giving another kernel a numba twin widens its `numba_items`
  predicate) and `diffusion_time_estimate` (a new DiffusionSystem type passes its `held` HeldValues; a
  refresh_diagonal / refresh_capacity factorises, so the role counter counts it as an assembly: `iterations=` on a
  transient books one per solve of every step; a transient type passes its largest `diffusivity`, else CG is priced at
  the cold steady guess of 10 iterations per axis cell).
- `time_check` groups items by `seconds_counter`; an item without one joins 'study' = study_seconds minus every counted
  group, so a role timer must not also sit inside another group's timer (mechanics 3D eigenfrequency clears its eigen
  items' seconds counter: the PCG timer already holds them).
- Solver work counters are cumulative over a Session's life, never reset: a rerun of a kept sweep build (summary
  'rerun', `Session.reruns`) is measured as end minus `solvers_at_study_start`. A per-step item without a counter is
  measured by 'ticks' (`with_steps`), which assumes it runs every step: a physics that solves only after an input
  changed books per-step items only when one can change (em_fdfd `re_solves_per_step`, kind 'bounded').

## Step graphs (`step_graphs`; capture rules: root "Performance")
- The CUDA graph cache of every launch-bound stepper (em_fdtd_ez / _hz `_fixed_block`, em_fdtd_3d, laminar_flow,
  elastic_waves `_run_fixed`): a new stepper builds a `StepGraphCache`, never its own capture loop. The engine owns
  the keys and what `kept` holds; the cache owns the eager first run per key, the capture at the second use, the
  clear at max_entries and the failed-capture rule (warn once, `enabled` False for good: engines expose it as
  `use_step_graphs`, `n_captured` as `n_step_graphs`). Its warning stacklevel 5 assumes one engine method between
  the caller and `run`; a label that can change after the cache is built is reassigned (laminar_flow: at finalize,
  the runner names solvers after create). An engine freeing an array a graph may hold drops those entries first
  (`drop_kept(predicate on kept)`: laminar_flow `_drop_cell_arrays`); a graph replayed on a freed pointer is silent.
- Per-step values inside a graph come from a `step_tables.StepTable` (2D FDTD sources and line DFT times; acoustics
  keeps its own pulse tables): rows of fixed identity read at the device `step_index`, advanced by `count_launch`
  exactly once per step (inside the graph or eager) and mirrored by `advance_host` outside any capture; `prepare`
  refills when the window runs out, n_step does not follow or the host clock moved (restore_solution). The window's
  times are the sequential float64 sum t + dt (`np.add.accumulate`), so a row's times equal the engine clock's bit
  for bit; a row function must vectorise over the times (the waveforms of `sources` do).

## Damped iteration (`damped_iteration`)
- The one loop driver of nonlinear DiffusionSystem physics (potential electrolyte Newton, magnetic B-H Picard /
  Anderson); its knobs are physics settings, never a solver role. A caller whose run returns False (unconverged, the
  damped state kept) appends `last_warning` to its `runtime_warnings`; its `work_counters` merge the loop's only once
  the loop ran.
- Anderson mixes states linearly: the state must stay meaningful under linear combinations (magnetics mixes ln nu, not
  nu), and a `scale` array must not change in place during one run (the weighted history rows are kept by identity).
- A Picard on a coefficient (magnetostatics B-H nu) keeps the state in the physics, not in a material array (that holds
  the curve's parameters): the assembly reads the state array, `propose` assembles, solves and returns nu(|B|).

## Iteration log (`iteration_log`; GUI Iterations tab, summary.json iteration_history)
- Off unless a log is active on the thread (the GUI worker per job, `run_study` per api / CLI run): a loop fetches
  `active_log()` ONCE per solve and tests `is not None` before each `add`; module-level `record(stream, ...)` is for
  one-off points (a fixed-point iteration, an objective), never inside a per-iteration GPU loop.
- Record only values already on the host: a GPU loop adds at its existing residual reads (pcg `check_interval`,
  LOBPCG's convergence read), never a `float()` / `.get()` of its own. `add` raises TypeError for anything but a
  Python / numpy scalar (a cupy 0-d array would hide a sync).
- A stream key names a loop and role (`'<physics>/<role>'`, `'study/fixed_point'`), never a solve or a value:
  more than MAX_STREAMS keys raise. A new solve of a stream starts when x does not grow, so a loop that restarts its
  count inside one solve (fallback re-iteration, restarts, a second precision phase) continues x
  (`first_iteration` offsets in pcg / block_eigen) instead of starting again at 0.
- Texts are for a first-time user: `task` in plain words (what is solved), `method` the side note, `quantity` names
  the formula; a value whose stop level differs from the drawn tolerance (a squared residual) is converted first.

## DiffusionSystem (`fv_diffusion`, used by heat, potential and magnetic)
- `DiffusionPhysicsBase` forwards settings and the convergence record to the system (`_forwarded`): plain attributes on
  a physics never reach it, so a new setting is a forwarded property there. The model path injects the build's
  'linear' solver (`linear_solver=`: its precision wins, its counters are the summary 'solvers' role record; neither
  the system nor DiffusionPhysicsBase has work_counters).
- Post-processing (`flux_at_centres`, `dissipation_density`, `flux_jump_indicator`) reads the last assembly's cache
  and raises while `operator_dirty` (`heat_flux_magnitude` re-assembles first; potential reads right after a solve).
  A physics whose shown flux is not the system's (potential driven terminals, magnetic H with remanence, the AC
  phasor) overrides `_indicator_flux`. With c_xy a Neumann face's flow is the total normal flux, so
  `axis_flux_at_centres` takes the boundary cell's cross part off it (E = axis flux / c stays right at walls).
- Two assembly paths: the first assembly and every wrap / c_xy / cut-cell case through `build_laplacian`, re-assemblies
  on the kept plain pattern through `fv_diffusion_fused` (selftest diffusion_fused_reassembly). A new operator term
  goes into both paths or makes `_fused_pattern` refuse it; `_keep_assembly` stores what both keep.
- One assembly at a time: every full assembly starts with `_release_assembly` (operators, assembly vectors, the
  binding of any linear solver with `release_operator`: duck-typed, so a wrapper unbinds its own), keeping only what
  the anchor shortcut compares (assembled c, C/dt: dropped right after the anchor check, `_release_compared_terms`,
  so the solver setup never holds two coefficient sets) and the anchor code. A new kept assembly array joins both
  `_release_assembly` and `_keep_assembly`; nothing may read the previous assembly inside assemble except those. The
  `LaplacianPattern` assembly maps: where `_fused_pattern` holds, one at a time (slot_positions through the gather,
  turned in place into entry_rows by `take_entry_rows`, released after the elimination, rebuilt transiently on
  access: full_operator); systems re-assembling through build_laplacian keep both (kept again, `keep_assembly_maps`,
  once a fused pattern stops being one: no rebuild sync per step; estimate: `conformal=`, cross_term, wrap). A run
  that re-assembles or refreshes (k(T), radiation) books its re-assembly temporaries and multigrid re-setup as run
  phases (`diffusion_system_estimate(refactorizes=)`).
- One CSR value array per assembly: build_laplacian's A_eff values are eliminated IN PLACE into A_solve's (A_eff u_fix
  is read first), so nothing in assemble may read A_eff after the elimination, and A_eff is never kept (`assembled`
  marks a kept assembly). Its readers take the kept face terms: `_off_diagonal_product` (A_eff u_fix on free rows:
  refresh_diagonal / refresh_held_values), `fv_diffusion_3d.crossing_outflow` (fixed_region_outflow, balance_terms) and
  the transient `full_operator()` (thermal noise, parity checks; a dense slot array + slot_positions pass, so never per
  step). A new off-diagonal operator term goes into `fv_diffusion_3d._off_diagonal_slots`, `off_diagonal_product` and
  `crossing_outflow` too, else those three silently drop it (selftest diffusion_fused_reassembly checks them against
  A_solve / rhs_offset). A direct or banded linear solver (`ignores_preconditioner`) gets no Jacobi diagonal
  (`_keeps_inverse_diagonal`).
- Memory of an assembly follows `memory_estimate._assembly_stage_bytes` (what each stage of assemble holds, in the
  order it allocates): assemble deletes every window temporary at its last read and nothing but `fixed` reaches
  `_factorize_solver`, so a new array in assemble (or one living longer) changes that stage list in the same edit.
  The first assembly runs before the solver holds anything: the estimate compares its largest stage (the anchor
  check) with the kept total instead of adding it, and books a multigrid setup above that total. Arrays a caller
  holds through `system.assemble` (magnetic c = nu / r) live through the solver setup too: `caller_arrays=`. The
  in-place refreshes rewrite the Jacobi diagonal in place and hand over the new C/dt before they factorize, so a
  re-setup there holds no more than the build's.
- Precision (why the system dtype, not float32 storage, follows the linear solver): A_solve, the CG vectors and the
  conduction diagonal must share the solve precision, since rounding a Laplacian's diagonal and off-diagonals apart
  breaks its exact zero row sums: a spurious sink of ~eps a_ii per row, amplified by kappa in the low modes (the
  'single' failures: float32 CG floor ~1e-6, iron |B| errors of percents in magnetostatics). Rounding coefficients
  consistently (g to float32, then the diagonal as their float64 sum) perturbs only the physics by ~eps32 (the
  material arrays are float32 already), with no kappa factor: float32 operator storage beside a float64 CG, built as
  pcg 'mixed2' and dropped (correct, but no gain: solvers sub file "Tried and dropped"). pcg 'mixed' is no memory
  saving here (the float64 A_solve stays for the residual, plus its float32 copy: its kept arrays exceed the first
  assembly's peak, which is the same at every precision) and its CSR path is Jacobi only, so the gpu Automatic stays
  double multigrid (its hierarchy is float32).
- c_xy cross term (2D Cartesian only): never drop its diagonal part (row sums would act as a spurious exchange with
  u = 0 at window / region corners). Definite on graded cells only for c_xy^2 < c_xx c_yy x 4 r / (1 + r)^2 per axis
  (r = neighbour width ratio), stricter than the continuum bound. Whether c_xy is nonzero is decided (one sync) only
  when `cross_term_dirty` is set (heat / potential `materials_changed` of the xy array): a script writing the xy array
  in place must call `materials_changed` too.
- CG solves for u - u_fix, so b holds only [c u] drives: never put held values [u] into b (against eps0-scaled rows the
  tolerance then stops CG after a few iterations). It iterates in place on `unknown` (no solution vector): during
  `linear_solver.solve` the unknown holds w = u - u_fix, so a solver wrapper or callback never reads the system's
  unknown (or fields derived from it) inside the solve. Script constructors keep max_iter = 5000; the model's 0 = auto
  (`pcg.resolve_max_iterations`, Jacobi needs ~10 iterations per cell of the longest window axis; 'multigrid' needs
  nothing from the system).
- Anchors: `assemble(check_anchors=False)` only for a caller that changed coefficient values but not which c are > 0,
  nor held cells or faces (the magnetic B-H iterations after a loop's first); k(T) / sigma(T) call
  `mark_coefficients_changed` instead (one pattern test, the full check only when a cell moved). On the gpu with a
  PCGSolver the check is read at the next `solve()`, so a floating region raises from that solve, not from `assemble`.
  A new input of the labelling needs its bit in the `_anchor_code` (else the cached signature skips the relabel).
- In-place refreshes instead of a full assembly (each returns False when it cannot, and the caller assembles):
  `refresh_diagonal` / `refresh_capacity` (losses or C/dt), `update_face_value` (a face value of t; relies on outer
  faces carrying no c_xy flux), `refresh_held_values` (set_fixed alone on cells already held). Combine update_face_value
  before the set_fixed calls (it refuses once the operator is dirty). 2D and 3D alike. Each successful refresh, like an
  assembly, bumps `operator_revision`: `restore_solution` restores the face rhs and marks only on the revision its state
  was taken on, else dirties the operator (a new in-place mutation of A / rhs bumps it too).
- Extra solves of other values on the live assembly (potential terminal_matrix) bracket them with `value_state` /
  `restore_value_state`: exact device copies, no arithmetic undo of the refreshes (rhs_drive drifts by ulps per
  update), counters and the linear solver's last-solve record (`SOLVE_RECORD`) included. A new array that a value
  refresh, build_rhs or solve writes joins value_state, else restoring leaves it at the extra solve's values.
- Held cells are ideal (c -> inf): a held-free face takes the free half cell through `held=` of
  `fv_diffusion_3d.face_conductances` / `face_lower_shares`, which assembly, flux and dissipation all pass: a new
  consumer of face conductances passes it too. A k = 0 / sigma_dc = 0 held cell still anchors its neighbours.
- Cut cells (2D, solver_defaults.conformal_boundaries): held edges by `core.cut_cells.locate_held_edges` right after
  `set_fixed` of a region with a drawn outline (heat add_fixed_temperature, potential add_fixed_potential `inside=`,
  from definition_helpers `held_outline`); insulated walls located by the next assembly (`_set_insulated_wall_locator`)
  and again whenever its conducting cells change (k(T) / sigma(T): walls follow drawn material outlines only, a
  material switching as a whole). Their volume fractions scale `cell_area`: point sources added before the first
  assembly keep the geometric area; `dissipation_density` divides by `geometric_cell_area`, `flux_at_centres` by the
  full face areas.
- Cut-cell perimeter terms (same option; definition_helpers `outline_pieces_of`): flux features call
  `add_boundary_flux(weights, value, outline=True)` with weights = owner sums of piece length (x the piece's ring
  factor) / geometric volume, kept as totals when volume fractions change. Convection: `add_surface_loss` (totals
  [c], kept out of the rescale; `set_diagonal_loss` on the same cells would drop them: no caller combines the two).
  Accuracy: perimeter terms and apertures are first order in the cell rings next to a curved insulated wall (dipole
  tails a few % of the rise two cells out), exact totals beyond ~5 cells; held cut-cell edges are second order. A
  second-order Neumann wall needs unknowns in the slivers (a true cut-cell FV); Johansen-Colella face-centroid
  interpolation would make the operator nonsymmetric (PCG).
- Geometry = the window metric (`core.metric`): an axis face (r = 0, theta = 0 / pi) has zero conductance and rhs, so
  any BC there is void and anchors come from face conductance > 0, never from the BC kind. (r, z) totals
  (`fixed_region_outflow`, `face_inward_flux`) are whole-ring [c u m]; densities keep their units. Area factors stay
  separable 1D (`FaceGeometry`), never full-window arrays.
- Half-cell ratios (`set_half_cell_ratios(axis, lower, upper)`, an owner opt-in after prepare; the 2D magnetostatic
  psi form and set_coordinate_stretch below): scale each cell's half lengths per axis (`FaceGeometry.half_length`;
  read link widths through `link_lengths` / `outer_length`, never `length` directly). Both assembly paths apply them (the fused factors carry
  6 ratio blocks of ones when unset, offsets 18 -> 24), so systems that do not opt in stay bit-identical. Refused
  with c_xy, held walls, apertures and the insulated-wall test (NotImplementedError); prepare resets them.
- Coordinate stretch (`set_coordinate_stretch(half_ratios, area_factors)`, 2D planar (x, y) only, once per prepare;
  the tensor infinite-element layer, `fem.infinite_elements.TensorLayerStretch`): replaces `metric` by one whose face
  areas carry per-row / per-column factors and sets the half-cell ratios on top, so every face formula (both
  assembly paths, fluxes, dissipation, energies from `face_conductances`) sees the stretch. Volumes stay physical:
  `metric.x_face_volume_ratios` no longer cancels the transverse parts (cut cells are refused beside it), and any
  source / capacity / loss in the stretched cells is the owner's to refuse. Prepare drops it (the owner re-binds).
- Azimuthal order (`azimuthal_order=m`, axisymmetric (r, z) only): `azimuthal_diagonal` enters the operator diagonal
  BEFORE the conduction-diagonal copy, so the refreshes keep it; it is the axis rule (u_m -> 0 at r = 0, no BC) and
  anchors every c_xx > 0 cell. u = r_c (m = 1) is exact on any r widths, r_c^2 (m = 2) on uniform dr; the axis cell's
  flux_at_centres averages in the zero axis face (half the value).
- Phi wrap (`wrap_sign`): `wrap_conductance` is a separate value beside the in-window `face_conductances`, so every
  consumer handles it (flux, dissipation, `face_flow_energy_3d(wrap_conductance=)`, fixed_region_outflow: an
  antiperiodic pair's rows sum to 2 g; the anchor
  check's `_join_wrapped_regions`: an antiperiodic loop anchors its region, a periodic one keeps the constant mode).
- 3D (`domain.dimensions`): `system.metric` stays None (`metric_3d`); `dissipation_density` / `flux_jump_indicator`
  are 2D only (potential runs 3D only on tetrahedra). Face drives (a cell vector w whose physical flux is -c (grad u -
  w): magnetostatics_3d remanence and coils) are the `face_drive_*_3d` helpers of `fv_diffusion_3d`.

## Design regions and the diffusion adjoint (`design_density`, `fv_adjoint`)
- `design_density` (host map + run-backend writes) is shared by the EM (FDFD, EME, NLFD: eps, penalty 1) and the
  diffusion physics (conductivity / eps_dc, SIMP penalty): a change of the map or its chain rule reaches both, and
  `DesignMap.density_gradient`, `eta_gradient`, `fill_gradient` stay the exact transposes (self-tests
  em_fdfd_design_chain_rule, optimization_eta_gradient, diffusion_adjoint_gradient). Bounds keep the EM names
  eps_min / eps_max inside the map; results name them by `DesignRegion.bound_names`. Filter and fill fraction weigh
  planar cell areas unless the owner passes `cell_volumes` (an (r, z) diffusion physics: its ring volumes); a
  `CellObjective` re-reads the system's current `cell_area` (cut-cell fractions) before every evaluation.
- `ElementDesignRegion` / `DesignMap.from_points` are the unstructured twins (per-element MaterialGrid, em_fdfd_3d on
  tetrahedra): the filter pairs come from `point_filter_entries` (scipy cKDTree, ~24 B per pair), the box is one
  element index range and `overlaps` only compares element regions (TypeError against a grid region).
- `TensorDesignRegion3D` is the Domain3D twin (em_fdtd_3d, em_eme_3d): parts = the model's cropped 3D object masks,
  union, window cells only. Its `gather` takes anything whose `[region.box]` gives the box values, so a 3D gradient
  never needs a full-grid array. `DesignMap.value_codes` numbers the distinct values of a map (cells of one code are
  always equal). `region.plane` = the grid axes of a planar design's mask in the layout's order ((0, 1): xy, columns
  along z; em_eme_3d (2, 0): zx, columns along y): whatever maps layout axes to model axes (mirrors, positions in
  messages, the result entry `plane`, the fab export, which takes xy only) reads it.
- Densities versus cells: a region has `n_variables` densities (what an optimizer changes) and `n_cells` material
  values; they differ for `DesignMap.extruded` (one density per column on any 3D mesh: a tensor grid passes its
  own edges, an unstructured one `column_edges`). Size density vectors by n_variables, dJ/d value arrays by n_cells;
  the map's chain rule sums over the columns, so a 3D adjoint only delivers dJ/d value per cell.
- A planar map (2D, extruded) carries `map.layout` (`design_layout.DesignLayout`: plane cells, filter, images); None =
  free 3D densities, which have no lengths, outline or export. `map.layout_density(density)` = (values, threshold) is
  the only definition of the drawn shape: check, clean-up, result entry `layout` and fab export all read it.
- Length scales (`length_scale`; equations in its header): `LengthScaleConstraint.evaluate(map, density)` gives values
  (<= 0 satisfied) and exact gradients at the map's present beta / eta; `measure_lengths` / `cleaned_design` never look
  at the constraint. The constraint alone guarantees nothing; the check does, within its `resolution` (one design cell:
  a length passes from the requested one minus a cell). `region.mirrors` (the study sets it) makes half a gap at a
  mirror plane count twice.
- A cleaned design is `DesignMap.set_binary`: those very densities bypass filter and projection (compared by value),
  so their density gradient has no meaning and `eta_gradient` is NaN; every other density vector maps as before.
- `mma.MovingAsymptotes`: scale objective and constraints to O(1) (elastic cost 1000); gradients come from the
  caller, so it takes shape parameters as well as densities.
- Shape designs (`shape_map`): `ShapeRegion` / `ShapeRegion3D` extend the density regions, their `map` is a `ShapeMap`
  (outline parameters -> exact area share of each cell -> value). `region.density` then holds the parameters' positions
  between their bounds (`n_variables` of them), `map.layout` is None and `region.has_outline` True: code that means
  densities (filter, projection, lengths, clean-up) asks `has_outline` first. A new method the regions, the study or
  `DesignIndex3D` call on `region.map` is needed on both map classes. Fabrication scenarios go through
  `region.set_scenario` (densities: eta; outlines: `map.edge_offset`), never through `map.projection_eta`.
- `shape_map` gradients are closed form over the pieces of the outline between grid lines (`vertex_gradient`), so shares
  and derivatives must keep reading the same `_pieces`. J has a kink only where an axis-parallel edge lies on a grid
  line (mean of both slopes there). The number of corners never changes, and an outline that is no simple polygon
  raises: no quiet even-odd area. Self-tests shape_cell_shares, shape_outline_chain.
- `DESIGN_FEATURE_TYPES` (design_density) lists the feature types with design variables: a test for "has a design" uses
  it, a test for a density setting names design_region. `POLING_FEATURE` (poling_design) is not in it: that region
  writes no material array (`array_names` ()) and may lie on the cells of a design region, so a test for "has a
  design variable" (the study, the layout export) names both.
- `fv_adjoint.coefficient_gradients` differentiates the face conductances through `face_lower_shares` (dg/dc_l = g
  s_l / c_l): every new c-dependent operator term (a diagonal in c, a new face formula, the azimuthal diagonal, 3D
  faces) needs its partial there, or the owner refuses the adjoint for it (`_design_refusal`, `_require_design_window`).
  It reads the last assembly (`face_conductances`, `face_terms`, `assembled_c_*`, `held_mask()`), so it raises while
  the operator is dirty; a Robin / Dirichlet face's partial reads the current `bcs` (update_face_value keeps them).
- The adjoint solves on the forward `linear_solver` (A_solve is symmetric) into kept buffers: pcg CUDA graphs key on the
  solution pointer, so a fresh vector per call would capture a new graph each time. Adjoint solves count in the solver's
  n_solves / last_* record.

## Time stepping (`time_stepping`, numpy only)
- One home of the implicit schemes of field and circuit solvers: every stage solves F(x) + c Q(x) + h = 0 (module
  header: BE, variable BDF2, TR-BDF2 with gamma = 2 - sqrt 2). `bdf_coefficients` is the magnetic transient solvers'
  (c0, w_n, w_previous) and accepts only `BDF_SCHEMES`; `TIME_SCHEMES` adds 'tr_bdf2' (stage helpers `tr_stage` /
  `tr_bdf2_stage`). semiconductor/transient.py keeps its own copy of the same formulas (scheme names 'bdf1' / 'bdf2' /
  'tr_bdf2').
- `StepController` holds no arrays: the caller keeps its history points and drops those before a restart (`restart`
  True = previous_step None: the step is backward Euler and the LTE history starts over; `steps_since_restart` says
  how many points are usable for `bdf_local_error`). Exactly one of judge / accept / reject / newton_failed / discard
  follows each propose (a second propose raises). A landing on a breakpoint restarts by itself; an event inside a step
  (switch crossing) is discard() + propose with the crossing time as a breakpoint, never an accept followed by
  mark_restart. min_step raises only for a proposal shrunk by rejections / Newton failures, not for a landing or
  BDF2-ratio-capped step.
- `sub_steps.SubStepLoop` is the one sub-step loop of the implicit field solvers (electric_currents_transient, the 2D /
  3D A and H magnetic transients; `FieldNotConverged`, MAX_STEP_ATTEMPTS / MAX_EVENT_RETAKES and the step-setting checks
  `check_time_tolerance` / `check_step_control` live there):
  a solver supplies hooks (`_attempt`, `_discard`, `_accept`, `_sub_step_*`), never a copy of the loop (a solver whose
  steps can end only at certain times moves or refuses the corners in `_sub_step_breakpoints`, the switch crossings in
  `_sub_step_event` and the shorter retakes in `_sub_step_failed`: the 3D sliding interface; one that runs the loop
  without a circuit too sets `long_step = SUB_STEPS`), and a change
  of the attempt order goes into the loop for all of them. `start_controller` builds every adaptive controller on the
  dt ladder (time_step / 2^k), which the solvers' c0 / dt factor caches rely on. A step to t_end with a corner within
  rounding of it keeps its length to t_end and only evaluates its drives on the corner: never move the step end by a
  rounding error (every such dt is a new factorisation). `time` of an attempt may so differ from start + dt by rounding.

## External circuits (`circuit`, `circuit_netlist`, `circuit_mna`, `circuit_transient`)
- Parser and MNA are separate: `circuit_netlist` (numpy only, imports circuit_sources and circuit_devices) turns text
  into a FLAT Netlist (subckt instances expanded, `.param` substituted, `.model` cards validated by `make_model` and
  attached to each D / S / M / Q / J Element as `model`); `circuit` re-exports parse_netlist, Element, Netlist,
  ELEMENT_KINDS, BRANCH_KINDS, GROUND_NAMES, NONLINEAR_KINDS so `core.circuit` imports keep working. Engines never
  see .subckt / .param / .model text: everything they need is on the Element (new data goes there, not into a second
  pass over the text). Element stays backward compatible: new fields are appended with defaults (positional order
  name, kind, nodes, value, source, device, control, controller, model, model_name, ic, delay).
- `Netlist.n_unknowns` equals the size of its CircuitSystem (internal nodes of series resistances and the two port
  currents of each T included: estimates read it). A device model's series resistance is a row of
  `circuit_devices.DEVICE_SERIES`; every reader of an instance's intrinsic terminals goes through
  `series_resistances(model)`. An element kind with a .model is in NONLINEAR_KINDS and MODEL_DEVICES, one whose result
  voltage runs from its first to its third terminal in TRANSISTOR_KINDS: compare with these, never with letters.
- Transmission lines (T, `circuit_lines`, equations in its header): two branch currents per line behind all others, not
  in BRANCH_KINDS (F / H cannot name them; `index('T1')` and the result row are port a). In time a line has no entry in
  the element charges and no stage coefficient: its past is `DelayLines` (in CircuitSystem.snapshot) and each stage gets
  the arriving waves as numbers. So (1) no step may exceed the shortest delay (ValueError in stage): a driver caps its
  largest step at `CircuitSystem.step_limit`, one whose steps end on whole time_steps with `capped_step`
  (sub_steps.start_controller does it for every field solver); (2) the arrivals of jumps are breakpoints that exist only
  once the steps after the jump are committed: never cache `breakpoints` over a commit (`corners` may be cached);
  (3) a step taken with dt_previous None marks a corner of the waves, which is how jumps of the field's own drives reach
  the lines: restart after each. `time_form` raises with lines, so a circuit with devices and a line has no periodic
  steady state (definition_periodic.circuit_issues); a linear one closes exactly per order (harmonic_operator).
- Element kinds are stored, never re-derived from the name: a flattened name starts with the instance ('X1.R2', kind
  'R'). Flattened names / internal nodes join with '.'; K / F / H references inside a subckt are prefixed at parse time
  (written locally), at the top level they may name flattened elements ('X1.L1'). An X line is a subckt instance when
  its last plain token names a .subckt (so a subckt shadows a field feature of the same name), else a field device.
  Every .subckt is flattened once even when unused (errors in a dead subckt still raise).
- `parse_netlist(model_check=)`: the policy of its overridable refusals (negative R / L / C, non-passive K set, PWM
  fmod >= freq / 2: `SourceSpec.check_sampling`). A negative element's value reaches the engines as it is, but a K line
  on a negative L stays an error (M = k sqrt(La Lb)): code reading `element.value` must not assume > 0. Only the feature's validation
  passes the model's; every other parse of a model's netlist passes `reported_elsewhere()`. Scripts: a
  `ModelCheck('warning')`.
- S has two forms on one Element: voltage-controlled (`control` = node pair, `source` None) or time-controlled
  (`source` = PULSE / PWM SourceSpec, on while value > SWITCH_ON_LEVEL, `control` ()); an engine branches on
  `source is None`. A switch waveform that never crosses the level raises at parse.
- FieldCircuit (`circuit`) is a thin coupling on `circuit_mna.CircuitSystem` (its `system`): stationary = operating
  point (DC values, L shorted / C open / K ignored, D / S / M / Q / J by Newton + continuation), harmonic = AC phasors
  of a LINEAR netlist (D / S / M / Q / J raise in solve_harmonic: no operating point to linearise at), transient = stage
  solves.
  IC= of C / L seeds only the transient state (SPICE UIC, `CircuitSystem.reset`), never stationary / harmonic. A
  field starting from DC calls `start_operating_point(physics, host, rhs, time)` instead (CircuitSystem.start: the
  operating point at the sources' transient values at `time`, committed with the port projections of the returned
  field solution; IC= raises); it resets first, and `reset()` / a reset snapshot clear it (`operating_start`, which
  also stops `_anchor` from moving the start), so the field calls it again wherever it restarts. K
  elements live in `Netlist.couplings`, not in `elements` (no result row); F / H name a branch element (V L X E H),
  resolved case-insensitively at parse time. The field devices enter as V = Z I + V0 from a Schur complement on the
  field's own factor (one extra field solve per device and operator), never as bordered rows: the field factor and its
  recycling stay untouched. Nonlinear field devices (drift_diffusion) use port_form 'admittance' instead: the port
  arguments of every CircuitSystem solve are then (Y, I0) of I = Y V + I0, and the physics iterates
  `FieldCircuit.solve_ports` itself (no circuit_ports / circuit_solve / response cache; harmonic at `system.operating`,
  so nonlinear netlists work; voltage-controlled switches have no start probe there). A physics owning a circuit
  must call `operator_changed()` after every rebuild of its matrix
  (else stale responses) and implement `circuit_ports(host)` / `circuit_solve(rhs)` (results may be cupy: read through
  `backend.to_host`); device targets are matched by `.name` = the feature name. `operator_changed(key)` with a hashable
  key that fully identifies the operator (dt ladder: (c0 / dt, angle)) keeps up to `FieldCircuit.response_cache_size`
  (default RESPONSE_CACHE_SIZE = 4; a physics with a longer cycle of operators raises it) operators' responses
  (estimates: `response_cache_bytes(unknowns, ports, value_bytes, entries)`); without a key every entry is
  forgotten (one live entry, the old behaviour); a material / geometry rebuild must use the key-less form.
- FieldCircuit transient contract: `solve_transient(..., coefficients=None)` is backward Euler with c = 1 / dt to the
  caller's `time` from the committed state (a restart each step: the old companion model's equations, rounding may
  differ); upgraded callers pass `stage_coefficients(scheme, dt, dt_previous, stage, start=t)` and `time` = its stage
  time. The step must start at the committed circuit time (RuntimeError otherwise; before the first commit the reset
  state moves to the field's start): commit() every accepted step, discard() a rejected one; a field solver keeps
  `snapshot()` in its solution_state and `restore()`s it with the field state (else reset()). snapshot shares the
  committed points (CircuitSystem.snapshot / restore): never write committed arrays in place. A non-converged stage raises
  CircuitNotConverged (shrink dt). Default callers ignore events and breakpoints: a voltage-controlled switch then
  flips at commit() (one-step lag) and PWM / PULSE corners fall on step ends only by chance. Port flux linkages for
  the LTE: `port_flux_error` needs the reset state's projections (`set_port_start(column . x_start)`) and weighs with
  voltage_scale / c per port by default; `step_error` = max(error_norm, port_flux_error). `result_table()` puts the
  transient series (times, current_<element>, voltage_<node>) beside the element rows (model.analytic samples only
  arrays of the row count: derived values do not see them there); `series(quantity)` (`circuit_quantity`: V(n),
  V(a, b), I(element)) is the one series read, behind the `circuit_probe` feature's 'timeseries' result
  (physics/circuit_feature), which derived values and analytic curves read. Both come from `history` (one record per
  committed step, sub-steps included, no reset-state row): a new recorded quantity goes into CircuitRecord.
- A caller that closes the circuit rows itself (the magnetic harmonic balance) takes `CircuitSystem.harmonic_operator
  (omega)` -> (G + j omega C, S) of a linear switch-free netlist (residual N x + S s - E V on the port rows
  `port_rows`; harmonic() solves N x = -S s with V = Z I + V0 there) and the source order `CircuitSystem.sources`;
  `harmonic(..., sources=)` / `HarmonicResult.sources` carry phasors other than the AC values (element_values reads
  them). It publishes with `FieldCircuit.set_periodic(results, period, n_samples)`: history = one synthesised period
  (t = 0 .. period, both ends, iterations 0), last_kind 'periodic', `_last_values` at t = period (kept by snapshot:
  a periodic state has no single solve to recompute them from).
- A caller that discretises a whole period in time with D / S / M / Q / J itself (physics.magnetic.periodic_circuit)
  takes the time forms of `CircuitSystem` (`time_form`, `source_waveforms`, `timed_states`, `switch_conductance`,
  `device_samples`, `element_charges`, `element_waveforms`): batched over times, no transient state read or changed; a
  new element kind must be added there too. It publishes with `FieldCircuit.set_periodic_samples` (any increasing times
  from 0 to the period; its `means` go into result_table() as they are).
- The shared FeatureType is `physics/circuit_feature.external_circuit_feature` (core cannot import model.schema).
  Every physics passes `analyses=` (core.circuit.ANALYSES it runs, or a callable of its resolved settings such as
  `frequency_analyses` of electric_currents_ac): a harmonic analysis refuses D / S / M / Q / J at validation, so a new
  harmonic physics must say so there, not rely on solve_harmonic raising mid-run. No PULSE / PWM resolution warning:
  every transient stepper with a circuit lands on each corner. Transient physics register `circuit_probe_feature(grids)` beside it. `circuit_step_params()` (adaptive_time_step, time_tolerance) are the
  shared step-control settings of a transient physics with a circuit; the physics keeps its own time_step /
  time_scheme. The netlist help lists `.model` parameters from MODEL_PARAMETERS (a new parameter needs no help edit)
  and is assembled with str.replace, not str.format (it shows a literal `{name}`).
- `circuit_mna.CircuitSystem` is the charge / flux-form engine (dense float64, module header: unknown order, stage
  protocol, events) under FieldCircuit and the standalone analyses. Rules for callers: (1) Q is never stored, only the
  ELEMENT charges y (Q = P y): histories, rates (dy/dt of the stage scheme), element currents of C and device charges
  and the local error all live in y, so a new charge-carrying element adds y entries, never a separate history. (2)
  Every solve is pending until commit(); a field Newton loop calls stage() again with new (Z, V0) and the pending stage
  is replaced (warm start from it), a rejected / retaken step is discard() and leaves no trace. dt_previous None on
  stage_coefficients means restart (backward Euler, LTE history cut): pass the StepController's `previous_step` as is.
  (3) Switch states are frozen per step (time-controlled: waveform at the step middle, crossings are breakpoints); a
  voltage-controlled crossing is reported by switch_event() and handled by the caller (end: commit flips; inside:
  discard + land on event.time; start: discard + flip_switches), never flipped inside Newton. The crossing time is a
  linear interpolation between the control at t0 and at the step end. The committed x at t0 is the LEFT limit of an
  ideal edge there, so when t0 is within event_fraction dt of a source / timed-switch corner, or has no committed
  step (reset / start), switch_event takes t0's control from the start probe (`_start_values`: one backward-Euler
  solve over event_fraction dt, charges kept, field ports holding their committed currents: right for inductive
  devices, an approximation for others): a control an edge pushes past its threshold reports 'start'. Without it
  the crossing would land 'inside' every retake until the retake limit. A control jumping off a corner (a field
  port's V0) still has no right-limit evaluation. (4) error_norm maps the y
  error through the last Jacobian (dx = J^-1 c P err) onto V / A tolerances: stiff rows are filtered, so a charge error
  on a node held by a source costs nothing. (5) A singular matrix raises ValueError (structural: floating node, V / L
  loop at DC) even inside a stage; non-convergence returns converged False (the caller shrinks dt), operating_point
  raises after plain Newton, gmin stepping and source stepping.
- `circuit_transient` (operating_point / ac_sweep / simulate_transient -> TransientResult; netlists without X, which
  raise: they need a field) is the reference driver of that protocol with a StepController; a field-coupled stepper
  follows the same order (propose -> stage(s) -> Newton failure / switch_event / judge -> commit, restart after
  flips). Its traps: (1) dt handed to the system is `_step_to(system.time, t_new)`, so the stage time equals the
  controller's landing time bit-exactly (an ideal edge is left-continuous: one ulp late reads the new level).
  (2) Breakpoints are cached in windows and only the first is passed to propose: CircuitSystem.breakpoints over the
  whole run costs O(corners) per call and raises beyond 1e6 carrier periods. (3) The first step from the initial
  state is accepted unjudged and followed by a restart (absorbs 'rest' / 'ic' states the sources do not hold); any
  later charge jump (ideal edge or switch directly across a C, ideal current edge into an L) cannot meet an error
  tolerance and raises at min_step by design (hint: rise time / series R). (4) IC= with initial other than 'ic'
  raises (never ignored). (5) Recorded device terminal currents are `Solution.device_currents` raveled in group order
  + `rates[n_linear_charges:]`, aligned with the 'q(<device>.<terminal>)' entries of `element_charge_names`: a change
  of the device-charge layout in circuit_mna must keep that alignment.
- Source waveforms and SPICE numbers live in `circuit_sources` (SourceSpec, parse_source, parse_value; circuit
  re-exports them): it imports nothing of the package, so netlist / device / MNA modules import from it, never the
  reverse. SourceSpec checks itself on construction (not only in the parser). Ideal PULSE / PWM edges (tr / tf = 0)
  are left-continuous jumps: a step that lands on a breakpoint must evaluate the source at its end time (old level)
  and the stepper restart after it. breakpoints(t0, t1) takes both ends within rounding (`time_tolerance`, a function of
  the end alone), and `circuit_mna._level_crossings` (timed switches) uses the same rule: windows that meet hold every
  corner once, so call it from the current time, never from a time nudged past a corner. A new corner source must keep
  that partition: a corner lost at a window end is a missing restart (BDF2 across a kink), not an error message.

- Engine self-tests: `selftests_circuit` (cases mna_* registered in model.selftests_analytic;
  tolerances listed at its top): a change of device / netlist / source / stepping behaviour updates its checks.
- Export (`circuit_export.lumped_subckt`, layout in its header): takes plain arrays + port names, never physics objects
  or result tables; a caller holding a matrix table unpacks it. Per-length matrices (2D planar impedance / capacitance /
  conductance per metre) are multiplied only by an explicit `per_length=True, length=` (a length without per_length
  raises): never infer per-length from units or mesh kind inside core. The text is for the core netlist parser: it
  writes `.subckt <name> <pins>` / `.ends <name>`, H elements naming 0 V V sense sources and K naming the L of the same
  subckt (circuit_netlist resolves those inside the instance). 'node' subckts end with the pin `ref` (connect to '0' for
  ground / infinity); ports named '0', 'gnd' or 'ref' raise. An open-circuit resistance matrix goes in as 'node' with
  `resistance` (series chains to `ref`), never inverted to a conductance matrix: its inverse can have negative branches
  though the network is passive. Non-passive matrices are written (negative elements, |K| > 1) once its `model_check=`
  is overridden: pass `model_check_of(solver.domain)`. `rename_subckt` swaps only the `.subckt` / `.ends` name of such
  text (the run-directory clash rule of model.definition_helpers.run_export) and raises on any other layout.
- `foster_network.FosterNetwork`: sum_k g_k g_k^T (1 - exp(-t / tau_k)), passive for any gains; the export holds
  positive R and C and controlled sources only. Pin names go through `circuit_export.port_tokens`; the inner nodes
  start with `_`.
- `transmission_lines.CoupledLines`: per-length matrices (f, n, n) in, modes / Z_c / S of a length / ladder out.
  Functions of Z Y go through the modes (`_function`); a length is solved by its even and odd halves, never by cosh /
  sinh of the whole (they overflow on a lossy line). A subcircuit holds one frequency: no fit over frequency.

## Circuit devices (`circuit_devices`, numpy only, no MNA)
- Evaluators return terminal currents INTO the device and terminal charges (both sum to zero) with their Jacobians
  over terminal voltages; the MNA engine stamps them like any element and owns everything else (internal nodes of
  the series resistances DEVICE_SERIES, gmin stepping, switch event location, Q history). Signs and polarity: module
  docstring.
- Limiting is a round trip: pass the previous evaluation's `junctions` of the same instance as `limit_from` (None on
  a first iterate). The result is already linearised back to the actual voltages, so the engine never sees the
  limited point; but an iterate with any `limited` is not converged, and Q histories / accepted states come only from
  an unlimited evaluation. Code that rebuilds a limited junction keeps untouched values bit-exact (`np.where` on the
  limiter's mask), else round-off reads as `limited` and Newton never converges.
- Models only via `make_model` (validated namedtuple, temperature-free at `T_NOMINAL`); a new parameter is a row of
  `MODEL_PARAMETERS` (the netlist `.model` cards and help read that table).

## Superconducting films (`superconducting_film`, plain numbers; scipy inside one function)
- The one place of the London / sheet formulas: field solvers take `london_stiffness`, `film_surface_impedance` from
  here (exp(+j omega t): an inductive sigma has Im < 0), never a copy. Temperature reaches a model file as an
  expression of parameters or heat_T on a depth, not as a solver setting.
- 'one_side' (H = 0 behind the film) and 'both_sides' (equal E on both faces) differ once d ~ lambda: a zero-thickness
  sheet inside the field is 'both_sides', a wall 'one_side'.
- `current_inductance` and `resonator_shift` are first order in (I / I_2)^2 and d L / L; no material constants anywhere.

## S-parameters (`sparameters`, numpy only; Touchstone text in `touchstone`)
- One format for every port solver (module header): SParameters (frequency ascending [Hz], S (f, n, n), port names,
  mode numbers, reference-plane texts, normalisation 'power' (optical mode amplitudes) or 'power_wave' (RF references),
  measured columns). A solver result carries it through `sparameter_result` (also the em_fdfd_3d touchstone feature,
  which adds z / y): api `Results.sparameters` / `network`, the circuit package and the run directory's Touchstone file
  read only these entries, so a new port solver writes them through `sparameter_result`, never its own keys.
- 'power' data are written to Touchstone at the nominal 50 ohm with a comment saying so (`touchstone_comments`, read
  back by `from_touchstone`): never renormalise them (`touchstone.renormalize` is for 'power_wave' only). Port names,
  modes and planes survive a file round trip only through those comment lines (a foreign file reads as ports '1'..'n').
- Single-column runs (one mode_source, a named source_port) leave the other columns NaN with `measured` False;
  Touchstone needs a complete matrix (`touchstone_of` raises, `sparameter_result` gives export_note instead of a file).
  Only the body-of-revolution mode ports know no other way: scripts run one spec per excited port and join the columns
  by `merge_columns` (same frequencies to 1e-12, same ports / modes / planes; a column measured twice raises rather than
  averaging).
- A solver that reads the incoming and outgoing waves at every port in every excitation (the port sweeps of
  em_fdtd_3d, em_fdtd_ez / _hz, em_fdfd_ez / _hz: em sub file "Port sweeps") hands them to
  `sparameters_from_waves`: S = B A^-1 per frequency, a frequency kept only when valid in every run, checks as numbers
  beside the matrix (never a correction such as symmetrising). Its phases are at the port planes; the single-column
  runs' are referred to the source line: `phase_reference` says which, never merge the two kinds.
- Frequencies outside an FDTD source spectrum (NaN fractions) are dropped by `mode_monitor_column`, counted in the
  source text; a NaN in a measured column of an SParameters raises.

## Film scene (film_scene)
- `FilmScene` is the contract between the film solvers and every picture of a film (print figures, page): plain numpy arrays,
  SI, no solver and no drawing; it checks its shapes when made. A new field joins the class, its checks and
  `to_arrays` / `from_arrays`, else it is lost in results.npz.
- Stored states in time keep the change of the thickness as float32 (a wave of 1e-15 m on 1e-8 m would vanish in the
  thickness itself); `from_arrays` gives the thickness back as float64.
- `FilmCorner.rise` is the mean rise of the round surface, per wave, in the unit and phase of `eta`: the solver's change of the
  cross-section over the length of the arc, some 100 times the film beside it, so it never fits the scale of a wave.
- `vortex_energies` drops to 0 at the outer edge, some 100 times the depth of a trap below it: colours start at `bottom`
  (the deepest trap) and end a few depths above. `energy_of(trap)` is the map of its sense: there are two where a current
  round a hole tells the senses apart. `traps` with `number` 0 are read off that map only: estimates,
  no time held. The map is some 10 % off in depth, so heights in a picture come from the map alone, numbers from the table.
  Say a time held with `holding_text(trap)`: it names the friction and, with `light_heating_left_out`, the missing heat.
- `wave_direction` needs a `middle`: the axis, or a planar film about as wide as long. Elsewhere it says 'standing' when eta
  has one phase and otherwise nothing: '' is no statement, not "standing".
