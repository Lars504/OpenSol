# open_sol/physics/acoustics — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Cross-file rules only: staggering, slip walls, CPML,
coefficients, time step, axisymmetric and half_storage rules, sources and probes are in the solver.py / kernels.py /
sources.py docstrings and kernel comments and the elastic_waves help texts (definition.py); pressure_acoustics in the
solver_harmonic_fem.py header and the fem sub file "Complex scalar harmonic systems" / "Reduced sweeps";
pressure_acoustics_transient in the solver_transient_fem.py header.

## elastic_waves (`AcousticPhysics`)
- Step graphs (gpu): cached launches (`_launch_arguments`, the ProbeRecorder's, a source's `table_launches`) replay as
  CUDA graphs keyed by the tuples' ids, so every array they hold is rewritten in place, never reassigned (material
  rebuilds, `restore_solution` likewise); a per-step scalar (the heating triple) stays outside the cache and splits
  the run. `advance` and `_advance_block` (the multi-step `advance_ticks` runner hand-off, coupling sub file "Runner
  hand-off") build the same launch list in the same order: a new launch goes into both, a new eager one also stops
  `_quiet_steps`. A source's table values are its eager `inject_*` values: change both together.
- Mirrors that change in the same edit: each CUDA kernel and its `_*_host` numpy twin (the numba twins read their args
  through `_velocity_arguments` / `_stress_arguments`; velocity, stress and the c16 / c26 `monoclinic_stress` have one,
  and the time recipe prices numba launches: a per-step kernel without one is several times slower than its price); the kernel's coefficient precedence and
  `definition._material_moduli`; `kernels.stability_stiffness` and `definition.stability_stiffness` /
  `piezo_stiffening`; the axisymmetric dt factor and `definition._cell_weights`.
- Coefficient storage (`AcousticPhysics._set_storage`, mirrored by the memory estimate through `material_sets`): va_x /
  va_y exist only while a cell has acoustic_damping (None: the '_lossless' velocity kernels imply va from vb != 0), and
  c22 IS the c11 array while no cell sets c11 / c22. `_choose_storage` decides from the values at every
  `_update_time_step` (build time), `materials_changed` only upgrades (no sync). A new reader of va / c22 checks the
  layout (`va_x is None`, `c22 is c11`; the coefficients kernel writes neither then), and a new cached launch holding
  c22 is dropped with `_launch_cache` / `_pulse_tables` when the layout changes. The rigid keep mask is bool.
- Parked material arrays (model path, gpu: `definition._parked_material_arrays` under the shared rule, core sub file
  `MaterialGrid.park`): the ten coefficient inputs, gruneisen unless a heat_pulse_source reads it every step, the
  photoelastic / piezo arrays unless a coupling reads the physics; never c16 / c26 (monoclinic stress kernel). A
  coupling into the physics stops the parking unless its type is in `definition._SLOT_COUPLINGS_IN` (slot-only
  writers: photoacoustic keeps gruneisen, piezo the piezo arrays); a new coupling type into elastic_waves that writes
  source slots only joins it with the arrays its slot readers take on the device. Arrays a coupling reads every
  transfer (photoelastic, piezo) stay resident: a re-upload per transfer would save a few % of a peak set by the
  FDFD factor / the coupled buffers. The
  first `_update_time_step` (in create) parks them right after its device coefficient build, before its temporaries,
  and the fields are allocated only after it, so the build peak never holds parked arrays, fields and step
  temporaries together. Every later rebuild (finalize, add_rigid, a new runner dt, materials_changed) runs the numpy
  twin on host copies and writes the device coefficients in place (`_rebuild_on_host`: host seconds on large grids,
  so never per step); `_choose_storage` reads host copies, `_update_time_step` uploads rho. A device reader of a parked
  array raises through `require_device_materials` (heating slot, heat pulse, piezo slots / bound charge, acousto-optic
  transforms): a new reader of an acoustics MaterialGrid array calls it (or reads `device_array`) and the rule keeps
  the array for its case. The estimate books the parked arrays (host items, build peak before the fields: meshing
  leaves them out). Parked coefficients are the numpy twin's (the cpu backend's), so elastic_waves_cpu_gpu also grades
  the parked gpu path against the unparked cpu one.
- Adjoint pairs (energy conservation; their checks fail otherwise): the monoclinic corner / cell means
  (elastic_monoclinic_plane_waves Q = inf), the axisymmetric velocity / stress updates (ring-volume energy), the piezo
  stress / bound charge (coupling/selftests_piezo piezo_stiffened_bar_resonance Q = inf).
- No `domain_requirements`: absorbing layers lie inside the window, so elastic_waves never conflicts with an EM boundary
  config. Its dt exists only after the build: check.json dt_estimate / MeshEstimate.dt leave it out; validation logs
  `definition.estimated_time_step` (also read by fluid's validation).
- Mirror planes: s = +1 on every plane (no odd face: v_t = 0, s_nn = 0 would need samples on the lo face). A 'rigid'
  face on a model mirror face is the even mirror; bc 'symmetric' is the same slip wall that also makes the face a
  model mirror plane (`own_mirror_faces` reads the value; `_solver_faces` hands the solver 'rigid', so `_pins` and
  couplings never see 'symmetric'); `mirror_feature_issues` does not treat it as an EM partner. Renderer parities: v
  polar staggered, sxy axial_z staggered, normal / hoop stresses, pressure, strains 'scalar' (not 'even', so other
  physics' parity sectors can combine them). The (r, z) axis unfold is exact: v_r / s_rz are 0 on the axis.
  elastic_wave_speeds run p_wave_mirror is the only check of bc 'symmetric'.
- CPML profiles (`cpml.py`): a row takes the lo or hi layer's d0 by its index (< n_lo), never by its position: an
  axisymmetric axis side (n_lo = 0) lets the hi layer reach past the midpoint.

## pressure_acoustics boundaries
- sound_soft / antisymmetry (p = 0) hold the whole face, PML sides included (`face_entities`): a window-only hold left
  the PML strips beside it open. Pressure / impedance stay on the window part (`_window_face_entities`): their values
  are not stretched in the PML.

## Solve methods (model sub file "Solve methods")
- elastic_waves `_time_loop_method` (time loop, worded as em's `fdtd_solve_methods`) and pressure_acoustics
  `_sweep_method` (assemble, combine, `solve_steps.frequency_sweep_steps`, fields) are built inside the memory
  estimators from the item tuples. A new item, source kind or coupling slot joins a step; a run-time label the steps
  name is a module constant used by the recipe too (`TIME_STEP_ITEM`, `_LOADS_ITEM`, ...). The shared harmonic build /
  per-frequency labels are read from the definition_helpers recipe functions themselves (`_host_item_labels`), so a
  change there that adds or reorders items (bookkeeping first) changes that function.
- The pressure_acoustics assembly runs at finalize, yet its time items sit in the study box: the 'assemble' step names
  them (text: done once, when the model is built). The 'linear' job's factor, solver copies and pencil terms carry
  `solver_item('linear', ...)`.
- pressure_acoustics_bem_3d `_solve_method` (assemble, `solve_steps.dense_lu_solve_steps`, fields) is built inside its
  memory estimator from the same labels; one frequency's steps.

## pressure_acoustics mirror planes (`symmetry` sound hard, `antisymmetry` sound soft)
- `_create` passes `mirror_faces(spec, name)` to `set_mirror_faces` before the features apply. The solver drops object
  entities lying on a plane from boundaries and surface monitors (a cut object's window-edge outline is inside the
  unfolded object: `TriangleMesh` edge tags count window-boundary edges as outline; line entities on a plane too, so a
  sheet source there is not modelled) and `_mirror_factors` makes surface results those of the unfolded surface: x 2
  measure per reached plane, x (1 + s) on the p integrand (riding on the loads and the p_b quadrature rows,
  `integrand_factors`); entities on the plane count once. Point sources are not rescaled (the parity-sector
  convention: a source plus its images). Probe and surface results carry sector_rule 'linear'. Only check of
  `_mirror_factors`: pressure_acoustics_duct_mirror.

## pressure_acoustics device memory (cuDSS, gpu)
- A rebuild (`_build_system`: materials_changed, a new feature after a solve) or a prepare goes through
  `_release_system` first: the old factor released (outside the pool), its reduced model cleared, the publish maps
  dropped. A new cache keyed to the system is dropped there too, never left to the gc.
- Device publish: one fused kernel (`_centroid_state_kernel`, gpu only: device values exist only after a cuDSS solve;
  the host route `_centroid_values` must give the same state) writes the float32 fields; p_b is uploaded per publish,
  not kept. Between frequencies the pool holds only the DevicePencil terms, the plan's rhs buffer and row scale, the
  int32 ids / publish maps and the element state (fem.harmonic drops the kept device values before each
  factorisation); a solve adds its vectors (cudss_mixed: the GMRES-IR basis, 26 complex vectors: the largest transient).
- Estimates by term dtype (`definition_harmonic._pencil_terms`): K, M complex only with a PML, C only with an
  impedance; a cuDSS / MUMPS / PARDISO factor of neither is real (two real rhs per solve), host SuperLU always complex.

## pressure_acoustics thermoviscous losses (`thermoviscous.py`)
- Every loss feature (narrow_region, thermoviscous_boundary_layer, fluid_attenuation) is a fixed matrix X_k (unit
  stiffness / mass of its member elements, edge tangential stiffness / mass of its walls) times a complex c_k(omega),
  added per frequency through `HarmonicSystemBase.frequency_terms` (`AcousticHarmonicSystem(3D)`), never assembled into
  K / M: the pencil stays real without PML / impedance, the factor turns complex (`_pencil_terms` books it). The X_k
  sit inside K's pattern only because their members are active fluid entities: a new loss on entities outside the
  active elements would leave the pattern (the host route, a slower factorisation) and must be refused instead.
- `LossOperators` keeps each X_k twice: full numbering (background products `full_product`, the -X p_b load of the
  scattered-field form) and restricted to the system numbering on one aligned pattern (values combined per frequency).
  It is rebuilt with the system (`_build_system` after `assemble`: it reads `global_ids`).
- Members are grouped per distinct (rho, c) of their fluid elements (the coefficients depend on rho nonlinearly): a
  region spanning n materials costs n terms. Boundary-layer wall pieces with no active element on either side (an
  obstacle standing on the floor) are dropped in `loss_terms`; pieces inside a PML raise.
- Every loss feature counts in `definition_harmonic._loss_term_count`: the memory items, the run-time recipe and the
  solve method (the sum g_k(omega) L_k in the system, the effective rho_e / K_e and the boundary-layer row in the
  governing equations) all read it.
- Mode damping of a plate in gas: vibrating_boundary (normal velocity psi) + thermoviscous_boundary_layer on the same
  outline, resistance = Re of the psi-weighted surface_pressure, top - bottom (experiments/basiri2019 e9). Thin rims
  (thickness < delta_v) are outside the boundary-layer assumption.
- Reduced sweeps refuse losses (validation and `plan_frequency_response`): the coefficients are not polynomial in
  omega. The displayed v_* of a narrow region is the cross-section mean j grad p / (omega rho_eff).
- The boundary layer's tangential Laplacian is the physics hook `_wall_stiffness` / `_wall_mass` (the base raises):
  triangles `fem.assembly.assemble_edge_stiffness` (exact central difference along the edge), tetrahedra
  `fem.assembly3d.assemble_face_stiffness_3d` (surface gradient by the inverse face metric, one per affine face).

## pressure_acoustics_transient (`solver_transient_fem.py`, `definition_transient.py`, `signals.py`)
- A separate type, not a time_dependent mode of pressure_acoustics: its solver must not satisfy the frequency-response
  Protocols, so it shares only the material schema / Params and module-level helpers (`point_function`), never the
  AcousticHarmonicBase class. Equations, schemes and the energy identity: solver_transient_fem header.
- Everything runs on the active dofs (dofs of window, non-obstacle elements), held dofs included: they follow the
  Newmark kinematics from the signal's exact first / second derivatives (`Signal.evaluate`), which is what keeps the
  `acoustic_energy_balance` identity exact (their reaction work is tallied). Replacing that by exact signal values for
  v / a breaks the identity.
- The state field 'p' (element centroids) is published on read (`state()`), not per step. v_* integrate p in time
  (`_integral`), so they assume the fluid at rest at t = 0.
- Device steps (`transient_device.py`, gpu backend): `_device_stepper` is the only predicate. Explicit: always;
  newmark: only while the factor of the step matrix is a cuDSS one, so Automatic (host SuperLU: `TRANSIENT_LINEAR_ROLE`
  has no `auto_back_ends`) steps on the host and `back_end` cudss on the device. A structure coupling steps on the
  host. `_newmark_step` / `_explicit_step` stay as that route, the cpu backend's and the reference: a term added to
  one route goes into the other's kernels too (selftest pressure_acoustics_transient_cpu_gpu compares both). The
  estimates' twin of the predicate is `definition_transient._device_steps`. `_device_steps_allowed` False is the
  private switch back to the host steps (self-tests, `profiler_solver_acoustic_transient.py`); it is read at the build
  too (who samples the probes).
- State ownership: after a device step the host vectors named in `_stale` are out of date. Every reader of `_p`, `_v`,
  `_a`, `_p_prev`, `_integral`, the tallies ('tallies') or `_load_now` / `_reaction` ('sources') calls
  `_host_state(names)` first; whatever assigns them calls `_adopt_host_state()` before; `_build` drops the stepper, so
  a caller that keeps the state reads it before the build (`_rebuild_keeping_state`).
- A stepper is built for one build and one step size: a new dt (sub-steps against whole steps too) uploads the operator
  again, and newmark factorises again. Alternating step sizes are therefore slow, not wrong. The explicit pressure
  arrays swap roles per step (`_current`, in the graph key).
- Rows needing more than the bulk formula are the stepper's special dofs (compact arrays): held, loaded, damped,
  newmark also the free rows coupled to a driven held dof. The held-value lift A_fc p_c is one signal entry per driven
  group and row, which holds only while the dofs of a held group share one value (a spatially varying signal amplitude
  would need its own values there).
- Probes on the gpu backend are columns of one `PressureProbeRows` table from the build on, for host steps too
  (`append_host` parks the device rows first, so a run may change route); `_initialize` restarts the table, all probes
  together.
- Runner hand-off `advance_ticks`: ticks without sub-steps go to the scheme in one call. `add_structure_coupling` sets
  the instance's `advance_ticks` to None: the solid shows and records its state per tick after the fluid's step, so the
  fluid may not run a chunk ahead.
- The structure coupling reads the acoustics' host arrays and `_load` directly: safe only because a coupled fluid never
  has a stepper.
- reset_records restarts from the initial condition at t = 0 (a reused sweep build must not continue the previous
  wave). A material change mid-run rebuilds and carries the state on the full numbering; the balance is then skipped.
- Explicit: P1 only (row-sum lumping of P2 gives non-positive vertex masses); the Gershgorin dt is conservative (an
  equilateral mesh reaches ~0.7 h / c x courant). The time estimate guesses dt as 0.7 (triangles) / 0.35 (Kuhn
  tetrahedra) x h_min / c_max (`_EXPLICIT_CFL_SHAPE`, uncalibrated).
- Tetrahedra (`solver_transient_fem3d.py`): `PressureAcousticsTransientPhysics3D` subclasses the 2D class and only
  overrides the mesh hooks listed in the solver_transient_fem header (dof maps, window, K / M assembly, face entities
  and their mass / load, centroid basis and gradients, point location). Anything added to the 2D class that touches
  edges, `lagrange_values` or `mesh.pml_faces` directly must go through a hook, or 3D breaks silently. No time-domain
  PML or sponge on either mesh (refused: a PML in time needs auxiliary fields); axisymmetric is 2D only. v_z is the
  only 3D-only field (`THREE_D_ONLY_FIELDS`).

## pressure_acoustics structure_coupling (`structure_coupling.py`, `coupled_pencil.py`, `definition_coupling.py`)
- Two-way acoustic-structure interaction is a pressure_acoustics feature, not a coupling type: the two physics share no
  arrays per tick, they share one monolithic factor per frequency. Equations, weights (solid whole rings 2 pi r, fluid
  per radian r) and the symmetrisation: structure_coupling header.
- Acoustics imports mechanics, never the reverse: the solid only has the class attribute `harmonic_coupling` (checked
  in its solve_frequency_response) and the public `harmonic_parts()`. Binding happens in the acoustics'
  reset_frequency_response (every reset precedes the first solve of any physics) from the simulation's live physics
  mapping captured at apply (`ctx.sim.physics`), not through the PhysicsDriveSolver stage ('Optical drives').
- Whichever physics the study calls first solves; each side takes its part once (`_take`), so a repeated frequency
  re-solves and a solid outside the solved physics still lets the fluid solve. The binding outlives the study (a later
  frequency_response of the solid alone is still coupled; the solid's eigenfrequency study is not affected).
- The selected domains become rigid obstacles of the fluid (and count as such in the material warning); an element
  both fluid (rho, sound_speed) and stiff outside the selection raises. The factor (|diag|^-1/2 equilibrated) runs on
  the acoustics' 'linear' runtime and is dropped with the coupled pencil in publish_frequency_response and at bind.
- `StructureCoupling._takes_pencil` is the only switch between the two routes: cuDSS and MUMPS / PARDISO refactorise
  `coupled_pencil.CoupledPencil` (terms on one union pattern, built once per assembly of the two sides), host SuperLU
  and cusolver_qr factor `_host_matrix` per frequency. The two must stay the same matrix (selftest
  pressure_acoustics_coupled_pencil): a new term of either side goes into both.
- What a new operator part needs in the pencil: a fixed factor of 1 / 1j (role CONSTANT) or -omega^2 (MASS), else role
  TERM, a fixed matrix with any c(omega), added as `extra`; a fluid part whose values change with omega comes through
  the system's `frequency_terms` (one pattern at every omega, inside K's: RuntimeError otherwise). A frequency load is
  rhs only. `StructureCoupling` rebuilds the pencil by identity of the solid parts, the interface block and the
  fluid's HarmonicPencil; a prestressed solid sums a new operator object per call, so `_solid_parts` compares values.
- Estimates are bounded: the time estimate books the monolithic factor and pencil / host-matrix work (3 x (2D) / 4 x
  (3D) the full-mesh scalar dofs) in place of the fluid's, the feature books its back end's factor and the pencil or
  the host copies; the solid still books its own factorisations and the fluid its own factor memory (not made when
  coupled).
- Tetrahedra (`structure_coupling3d.py`): the mixin `TetrahedronInterface` replaces `_checked_solid` (a
  solid_mechanics_3d on the same mesh; piezoelectric, elastic PML and Bloch axes refused) and `_interface_matrix`
  (interface = mesh faces between a member and an active fluid element, the face-local P1 / P2 trace of both sides
  from the one full-mesh numbering, rows 3 d + c); it comes first in the MRO of `StructureCoupling3D` /
  `TransientStructureCoupling3D`, everything else is the 2D code with w = 1. `n_interface_edges` counts faces there.
  The 3D solid's hooks mirror solver_fem: `harmonic_coupling` / `transient_coupling` class attributes,
  `harmonic_parts()`, `show_dynamic_state()`; a coupled frequency keeps its solution in `_unpublished_solution` (the
  solid's HarmonicSystem never saw it).

## pressure_acoustics_transient structure_coupling (`structure_coupling_transient.py`, `definition_transient.py`)
- The time-domain twin of the feature above: same name, same params (`definition_coupling.SOLID_PHYSICS_PARAMS`) and
  checks (`validate_coupling` with the study type), plus solid_drive / signal. One monolithic Newmark system of [u; p]
  (unsymmetric: M has the -S^T block); equations and the stability argument: structure_coupling_transient header.
  `TransientStructureCoupling` subclasses `StructureCoupling` for the interface matrix and the obstacle bookkeeping;
  the hook attribute name is the class attribute `hook` (`harmonic_coupling` / `transient_coupling`). A subclass
  method never reuses a base attribute name (the base's instance `_factor` shadowed a `_factor()` method: hence
  `_newmark_factor`).
- Binding happens in the acoustics' finalize (before any step). Stepping is time-based (`advance_to(t)`): whichever
  physics the study steps first advances the coupled state to t in sub-steps of the acoustics' dt_limit, the other's
  step only publishes (the solid at its step: `show_dynamic_state`, residual M_s a + K_s u + w S p - f for the
  reactions; the flush step(t, inf) publishes without advancing).
- The solid's loads and prescribed displacements are amplitudes x the feature's signal; without solid_drive they must be
  zero (raise). Refused (raise at build): mechanical loss factor, viscoelastic terms, complex operators (PML), the mixed
  u-p formulation, column maps. The acoustic_energy_balance is skipped (`_balance_broken`), the scheme must be newmark.
- A solid with structural dynamics settings: its step() hands over to the coupling first and
  `DynamicSolid._check_transient_coupling` raises on what the coupled Newmark step does not carry (generalized_alpha,
  Rayleigh damping, static_equilibrium start, initial_values, values of t); `_validate_structure_coupling` reports
  the same through mechanics `definition_dynamics.transient_coupling_refusals` (keep the two lists in step). A
  newmark / quasi_static solid is stepped by the coupling alone.
- reset_records resets the coupling (rebuilt at the next step from the acoustics' initial condition; the solid starts
  at rest). A GUI snapshot restore does not restore the coupled solid state.

## pressure_acoustics_bem (`bem2d.py`, `solver_bem.py`, `definition_bem.py`)
- A separate physics type (2D planar exterior Helmholtz only), not a pressure_acoustics feature: kernels, jump terms,
  Burton-Miller alpha = -j / k (exp(+j omega t) conjugate of i / k) and the self-term subtraction are in the bem2d
  header. Normals point out of the bodies (flipped toward the fluid by the body element centroid), q = dp/dn along them.
- The mesh only carries the outlines (every edge between a body element and a non-body element, chords of the P2
  curved edge, panels_per_edge each) and the display (P0 at the fluid centroids). The window is no boundary: a body
  touching the mesh's outer edge raises (open outline); probes and points outside the mesh are fluid.
- Dense per frequency on the Domain's xp: assembly chunked by CHUNK_VALUES, near pairs (within NEAR_FACTOR panel
  lengths) re-integrated with a composite rule, the self panel analytic. Memory and time grow as n_panels^2 /
  n_panels^3: the estimates count the bodies' outline edges on the built mesh (TriangleMeshEstimate.outline_edges; edges
  between touching bodies twice), before it their bounding-box perimeters / dx_min (no bound: the mesher's outline edges
  are shorter than dx).
- The kernels are unfused array operations (no CUDA / numba twin): the estimates count the complex arrays each
  operation reads and writes and the arrays a chunk holds at once (`_KERNEL_ARRAYS`), with CHUNK_VALUES capped by the
  matrix itself.
- Only the direct sweep (the operator is not a polynomial pencil in omega). field_output False keeps probes only (the
  element field costs n_elements x n_panels kernel sums per shown frequency).

## pressure_acoustics_bem_3d (`surface3d.py`, `bem3d.py`, `bem3d_field.py`, `solver_bem3d.py`, `definition_bem3d.py`)
- A separate type from the 2D one (tetrahedra only; vocabulary: panel_refinement, far_field plane); it reuses
  bem2d.KINDS / boundary_coefficients and solver_bem's FIELD_INFOS / STATE_NAMES, so a new body kind or field goes into
  the 2D files first. Formulation, sign conventions and the singular / near-singular treatment: bem3d header.
- Panels: every face between a body element and a non-body element, split 4^panel_refinement times on the P2 face map
  (surface3d; geometry_order 1 keeps flat faces), normals away from the body element. A body face on the window's
  outer boundary raises (open surface). Probes / points outside the mesh are fluid; the window is no boundary.
- The volume mesh only carries the surface, but every tetrahedron is curved and checked (fem curved3d): gmsh can
  leave a sliver inside a sphere with all four nodes on it, whose bent surface edges fold it (det J ratio -6 at air
  6 cm / sphere 2.5 cm on the 0.1 m sphere; 8 cm gives >= 0.75). A sphere case picks its sizes by that ratio.
- pair_sums_kernel (CUDA, numba, numpy: change together) returns the combined blocks (s D - alpha H, S + alpha K') of
  (target, panel) pairs, not the four kernels, with no point-sized temporaries; influence_rows adds the near pairs. Its
  arrays must be C-contiguous (numpy `nonzero` returns strided views). `_kernel_sums` is only the numpy twin's body.
- The dense matrix is assembled row-chunked straight into one n x n array (CHUNK_VALUES pairs per block) and handed to
  the 'linear' role (SolverRole operator 'dense', solver type dense_lu, solvers sub file "dense_lu"): double factors it
  in place (peak 16 n^2 bytes), mixed (opt-in) keeps it beside a complex64 factor (24 n^2), so the caller may not read
  the matrix after `solve`. The assembly and the dense solve are two memory phases of the estimate, and
  assembly_seconds excludes the solve (the role's factor_seconds / solve_seconds).
- Off-surface values: `bem3d.field_values` (float64) for probes and the cpu backend; `bem3d_field.element_field`
  only for the element field on the gpu (float32 far panels, near pairs in float64; precision argument in its header).
  The solver holds it against field_values at _FIELD_SAMPLES centroids: beyond _FIELD_TOLERANCE of the peak it warns,
  counts field_double_fallbacks and takes float64 (deep subwavelength bodies, whose panel sums cancel). The kernel and
  its numpy twin change together; the kernel relies on --fmad=false and must not be fused into another program.
- `_solve_method` / `_field_items` read the run backend by solver_backend(context.spec): a MemoryContext has no backend.
- The far field is about the area-weighted panel centroid (result extra reference_point): its phase changes with the
  reference, magnitudes do not. FarFieldRecord.result takes option frequency_index (default the last).
- The hypersingular self term is the Hadamard finite part of the flat panel (bem3d._laplace_parts); the panel diameter
  must stay << wavelength (work counter min_panels_per_wavelength; ~6 or more).

## ray_acoustics_3d (`ray_trace3d.py`, `solver_rays3d.py`, `definition_rays3d.py`)
- Energies in J and J/m^3 (2D: per metre of depth). Ledger, receivers (spheres, chord E l / (c V)) and the
  energy_decay record follow the 2D rules; the trace formulas are in the ray_trace3d header.
- Walls are triangles (fluid/non-fluid faces, the window, wall / open_boundary faces inside the fluid as thin
  two-sided walls), optionally split on the P2 face (surface_refinement). Thin walls count twice in the decay record's
  surface area (both sides absorb).
- Acceleration: a uniform grid (about GRID_TARGET_PER_WALL cells per wall, cell >= the median wall edge, at most
  GRID_MAX_CELLS) listing each wall in every cell its bounding box touches, as compressed int32 lists (start, walls);
  traverse_kernel (CUDA, numba, numpy: change together, same tests and candidate order) walks each ray cell by cell
  (Amanatides-Woo) and accepts a hit only up to the current cell's exit. A crowded cell costs only the rays that visit
  it. A ray still in the grid after sum(shape) + 3 steps comes back as wall -2 and raises (a traversal bug, not
  physics); LAUNCH_TESTS bounds one launch's worst-case tests (display timeout).
- Time estimate items (2D and 3D) are per bounce of ALL rays: an op priced for one ray pays a launch latency per ray.
  Two counts (`definition_rays.bounce_counts`): the loop rounds follow the direction with the most wall hits (the
  loop ends with its last ray), the work summed over the rounds the mean free path.
  Window sizes in the estimates come from model.geometry.domain_size(_z): the spec's own may be parameter names.
- Receiver accuracy: the chord-weighted Fibonacci directions integrate a ball far better than hit counting: ~100 rays
  through a receiver (N R^2 / (4 d^2)) give ~1 % (measured over random directions), 800 give ~0.1 %; size image-source
  checks by that, not by Monte Carlo statistics. A receiver's arrival windows (d +- R) merge into one cluster beyond
  ~4 m in a 6 x 4 x 3 m room, so image checks use early arrivals and short durations.
- Directions: a Fibonacci sphere (deterministic specular parts); diffuse reflections draw from
  xp.random.RandomState(seed) (cpu and gpu differ). air attenuation x c x duration > 600 raises (exp overflow of the
  room-energy difference array).

## ray_acoustics (`ray_trace.py`, `solver_rays.py`, `definition_rays.py`)
- Energy rays, no phase; per metre of depth (J/m, J/m^3). The trace and its receiver / ledger formulas: ray_trace
  header. One trace per step() (stationary study: a sink, traced once); a repeated step re-traces the same rays
  (seeded draws), so results do not accumulate across calls.
- Walls are edges between a fluid and a non-fluid element (obstacles, a PML ring) or the mesh's outer edge, plus
  wall / open_boundary edges inside the fluid (thin two-sided walls: reflection uses n either way). Properties: the
  obstacle's on its outline, the settings' on the window edge, then wall / open_boundary features in order. Collinear
  touching straight edges of one property merge (a rectangle room is 4 segments): the per-bounce cost is rays x
  segments, so a fine mesh does not slow the trace, but curved outlines and many obstacles do (no acceleration grid).
- A ray skips the wall it just left; a corner hit picks one of the two walls (parameter slack), the other follows at
  a tiny distance. A ray finding no wall ahead is booked as leaked (counter leaked_rays): a gap, not physics.
- Receivers count chords at their midpoint time: arrivals spread over 2 R / c; the evenly spaced fan makes the direct
  and specular parts deterministic (no noise), diffuse reflections use xp.random.RandomState(seed) (cpu and gpu
  differ). The exposure map samples a ray subset (field_rays) on a square grid read at the element centroids.

## thermoviscous_acoustics (`solver_thermoviscous.py`, `definition_thermoviscous.py`; pencil in fem/thermoviscous.py)
- One HarmonicSystem(S0, None, empty mass, free, terms=(FrequencyTerm(S1, j omega),), scale_terms=(SchurScaleTerm(B at
  the pressure rows),)) on the 'linear' runtime: hint_unknowns before the first factor, the factor released
  (cudss_factor.release_factor) before every rebuild, at prepare and at publish_frequency_response. Direct sweeps only
  (the reduced sweeps refuse frequency terms). Never a bare splu / .solve, never chained CSR `+` (pattern_sum /
  embedded).
- Held values: the union of every feature's holds, the later value wins a component held twice, ports first (walls
  win the port corners). Port = traction -p0 n + tangential v held 0, never a held p (the P1 p is the continuity
  multiplier). Slip / symmetry / port edges must be straight and axis-aligned (held components): oblique or curved
  ones raise. Axisymmetric: v_r = 0 held on the x_lo axis edges, features on x_lo refused.
- gamma = 1 or kappa = 0 drops T (two-field v-p, compressibility 1 / (rho c^2)) and refuses isothermal walls; never
  divide by gamma - 1. mu > 0 required (inviscid: use pressure_acoustics).
- Every window element must be fluid (rho, sound_speed > 0): solid walls are the fluid's outline, not domains.
- Display: kept full-mesh P2 (v, T) and P1 (p) maps (geometry order 2), values scattered by global_ids; state p_* per
  element (P1 centroid mean); probe record components p, v_x, v_y, T (units fixed per component in the definition's
  result). Probes and the memory / time estimates are bounded (whole mesh fluid, T on), uncalibrated.

## Couplings (types in coupling/definitions_acoustics.py / definitions_piezo.py, transforms in couplings.py)
- Cadence: acoustics_em_acousto_optic inherits the FDFD's every k (after_source_step False), so it transfers on ticks
  k-1, 2k-1, ... and the FDFD re-solves on the strain of its own tick (stroboscopic). em_acoustics_photoacoustic
  transfers only after an FDFD re-solve (n_solves); tick 0's acoustic step runs before the first transfer (no heating
  in [0, dt]). The piezo electric_field slots apply at the transfer (they are the electrostatics' live E arrays), so
  stresses recorded by probes inside that tick's `advance` lack its dE; velocities do not.

## Not built / open
- elastic_waves: torsional (v_phi) waves, stretched-r CPML for the hoop terms, transversely isotropic hoop stiffness;
  half_storage with coupled slots (needs a scale from the coupling or a runtime rescale), piezo, c16 / c26 (the
  accumulator adds stored-unit rates), measured speed-up; outer traction-free faces (use vacuum cells); CPML alpha /
  kappa (CPML stability in strongly anisotropic media unchecked, Becache 2003); pyroelectric / thermal-strain charge,
  axisymmetric piezo; acousto-optic moving-boundary term, anti-plane (yz / xz) index change, xy on EM types without
  eps_xy, out-of-plane strain of thermoelastic stress; library fluid sound speeds (water / air: set sound_speed). Piezo
  kernels and the volume scatter have cpu twins but no cpu-vs-gpu parity case.
- pressure_acoustics: eigenfrequency study, m > 0, Bloch / periodic faces, interior zero-thickness rigid sheets
  (need doubled dofs). The full linearised Navier-Stokes (p, v, T unknowns) is the separate thermoviscous_acoustics
  type (its own open items below), not a pressure_acoustics feature.
- pressure_acoustics_transient: a time-domain PML or sponge (only rho c impedance absorbs; refused on both meshes),
  explicit P2 on tetrahedra (needs mass-lumped P2 + bubble), symmetry /
  antisymmetry features (core.mirror MIRROR_FEATURES), thermoviscous losses (frequency-dependent: need auxiliary
  fields), spatially varying signal amplitudes, an initial pressure rate, couplings (no slots), a cuDSS Automatic back
  end (newmark steps on the device only with an explicit one), device steps of a structure-coupled system.
- structure_coupling: a piezoelectric solid_mechanics_3d, several solids or couplings per physics, m >= 1, the mixed u-p
  solid, reduced sweeps of the monolithic pencil, a coupled power- / energy-balance conservation record, a calibrated
  estimate (the solid's own factor items are still booked); in time also the explicit scheme, solid damping (Rayleigh
  or loss), a solid initial state, a staggered (partitioned) variant, restoring the coupled state from a snapshot.
- pressure_acoustics_bem (2D) / pressure_acoustics_bem_3d: higher-order panels, a fast multipole or H-matrix (dense
  only: 3D memory 16-24 n^2 bytes), interior or half-space problems (a ground plane by image kernels), coupling to
  pressure_acoustics FEM or to a solid, reduced sweeps; a 2D far-field output. Axisymmetric (r, z) BEM: refused (ring
  kernels need elliptic integrals per azimuthal order and their own singular treatment, not cheap next to the full 3D
  body); open surfaces (zero-thickness screens) in 3D.
- ray_acoustics / ray_acoustics_3d: frequency bands (absorption per octave), source directivity and time signals,
  beam / cone tracing or image-source hybrids, edge diffraction, transmission through thin walls, room-acoustic
  parameters (T30, C80, D50) from the Schroeder curve, a time-dependent study; 2D: an acceleration grid for many walls;
  3D: an adaptive (BVH / octree) structure for very uneven wall sizes.
- thermoviscous_acoustics: PML, background field, tetrahedra, m > 0, reduced sweeps, eigenfrequency, impedance walls,
  prescribed T != 0, oblique / curved slip and ports, surface / dissipation monitors, a device publish kernel, an
  anisotropic wall-layer mesher, solve-flow methods, a coupling to pressure_acoustics.
- elastic_waves on triangles (decision: not built). The stepper has no linear solve, so cuDSS has no role; triangles
  would pay only for curved traction-free surfaces / interfaces (staircase Rayleigh / whispering-gallery modes), whose
  eigenfrequencies / harmonic response already run conforming in solid_mechanics. Cheapest route if a gate case
  appears: explicit P1 FEM on `fem/elasticity.py` (row-sum lumped mass, one SpMV per step, dt by power iteration); P2
  needs mass-lumped P2 + bubble (row-sum P2 lumping gives zero / negative vertex masses); also missing then: absorbing
  layer on unstructured meshes, point-located sources / probes, per-element slots, axisymmetric / monoclinic variants.
  DG only for strong-contrast fluid-solid interfaces.
