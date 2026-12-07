# open_sol/physics/fluid — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Laminar flow gotchas. The lattice scheme, face rules,
store modes, strides and twin rules: `lattice.py` comments; units, march, step graphs and checks: `solver.py` constants
and docstrings; settings: their help texts.

## FluidPhysics (`solver.py`, kernels in `lattice.py`)
- Interpolated walls (Bouzidi, `bouzidi.py`, conformal_boundaries): not mass-conserving, and the steady result depends
  weakly on tau (halfway + TRT 3/16 does not); outer faces keep their rules.
- A march from rest with one pressure face is slow (decay length 2 L: ~280k steps for 100 cells, ~1 ms / step on cpu):
  models with known flow start by initial_velocity; otherwise relaxation_time ~2 cuts steps ~3x (halfway walls only:
  the Bouzidi steady state moves with tau).
- The float32 steady state is biased: per-step rounding (~1e-7 of u) acts as a source the slowest decay integrates, up
  to ~eps32 x decay steps (falling_film u_surface at 10 / 20 / 40 cells: ~1.4e-5 / 4e-5 / 2.3e-4, growing ~(H/dx)^2,
  unchanged by a longer march); reference tolerances below that cannot pass.
- Steady march: a change at the float32 noise floor ends it (two floor checks in a row); a change that grows past
  NOISE_FLOOR_GROWTH x the first one is not floor (an unsteady flow ends unconverged with a warning, not "converged").
- `_rescale_populations` (dt change, e.g. a T-dependent viscosity moving nu_max) keeps only the equilibrium part: the
  viscous non-equilibrium populations restart from 0. Open: a TRT-aware rescale of the symmetric neq part by
  (dt_new tau+_new) / (dt_old tau+_old) (half_storage-aware).
- Device lattice (gpu): per-cell relaxation rates exist only for several fluid viscosities, per-cell lattice forces
  only while a force is present and not (steady) uniform on the fluid (stride 0 reads the 1-element arrays), the saved
  velocity only in a steady march (the transient health check passes the macros as saved), and the float64 kinematic
  viscosity is rebuilt in place from the materials at a refresh / a new dt with several viscosities (one viscosity: a
  host double, `_uniform_viscosity`, so a varying transient runner step costs no window work or sync). Code that frees
  one of these goes through `_drop_cell_arrays` (step graphs hold their pointers); the cpu keeps them all (host twins:
  one numba signature). Equilibrium populations (dt rescale, initial flow) are stored one direction at a time
  (`_store_equilibrium`), never as a (9, window) stack: a run-time dt change sits on the full lattice.
  `definition._memory_estimate` books the same conditions (gpu rates / forces as run items: allocated by the first
  step; `_REFRESH_TEMPORARY_FLOATS` in the build and as a run phase).
- Transient: the published velocity lags the probe time by ~half a lattice step (`selftests_time.py` tolerances).
- Symmetry feature = the slip face (kind 'slip' in `_FACE_FEATURE_KINDS`) as a model mirror plane; slip is the exact
  even mirror of the lattice (halfway bounce-back where the mirrored upstream cell is solid). Corner diagonals beside a
  slip face take the other face's rule (two slip faces: the double mirror), so a face-rule change touches the corner
  rule. A parabolic inlet run ending on a slip face takes the half parabola of its image (`_parabolic_shape`). The
  pressure faces' TRT shear term reads neighbours beyond a slip face as their mirror image (`neighbour_velocity`, all
  three twins): its one-sided fallback at the plane biased the whole face column ~0.14 / N (u_max of the half
  poiseuille_channel_pressure 7e-3 at 20 cells). Not mirror-exact: Bouzidi links of a solid touching the plane, a wall
  moving normal to the plane. Validation: another
  face feature or a periodic pair on the plane errors, another physics' plane where the flow face is not slip warns,
  a body force along a plane normal warns (its image is the opposite force). Session integrals of u normal to a plane
  are odd: their unfolded value is 0, not the doubled half. Covered by examples/fluid/poiseuille_channel_pressure.

- Solve method (`definition._flow_method`): built from `_march_plan`, which the time estimate shares (check intervals,
  step limit, expected march steps, lattice dt), and named by `LATTICE_STEP_ITEM`: a change to the march or the
  transient step changes the plan, never a copy in either place.

## fluid_flow_3d (`definition3d.py`, `solver3d.py`, kernels in `lattice3d.py`)
- A separate type (the 3D face vocabulary: wall velocity (u_x, u_y, u_z), periodic z), registered from
  `definition.register` (definition3d imports definition: the shared material Params `FLUID_MATERIAL_PROPERTIES`, never
  a copy). Kernel layout and face rules: the `lattice3d` comments; the numpy twin `_step_host` mirrors the kernel
  arithmetic (a face-rule change edits both). Edge links crossing two faces take the face of lowest `FACE_RANK`
  (wall, velocity, pressure, slip; two slip faces: bounce-back), unlike the 2D corner rule.
- Velocities live in two buffers that swap with the populations: a step reads the previous velocity (pressure faces:
  the neighbours' velocity for the TRT shear term, race free) and writes the other. Every step stores all macros (no
  store modes); publishing is a separate `to_physical_3d` launch.
- Not built (stated in the type description): AA / in-place streaming, half_storage populations, Bouzidi walls, step
  graphs, a numba twin (cpu = numpy twin: small models only), a parabolic inlet profile (an expression of x, y, z
  instead), a symmetry (mirror plane) feature, outputs in a PML ring, fluid_heat_convection in 3D.
- Wall velocities are not functions of t (one value of t per face would need three follow_time components).
- Local relaxation (turbulence_model): `step_kernel_3d(code)` compiles one kernel per closure (`TURBULENCE` /
  `LOCAL_RELAXATION` macros; numpy twin `_step_host(code)`). tau+ per cell and step from |Pi_neq| (Guo-corrected) in
  closed form, magic 3/16 per cell, clamped to model_params[1:3] with a device counter read at the velocity checks
  (`_counters[2]`, one warning). `_omega_effective` is the previous step's rate: the pressure faces' shear term and the
  `effective_viscosity` output read it (lagged one step). Honest labels: les_smagorinsky is LES only when transient on
  an eddy-resolving mesh (a steady march = a strain-dependent viscosity, validation info); mixing_length is an algebraic
  RANS closure without van Driest damping / wall functions (wall distance: host scipy EDT at each lattice refresh,
  inlet / pressure faces open, slip mirrors, periodic wraps).
- viscosity_model (non-Newtonian, `VISCOSITY_MODEL` macro, exclusive with a closure: `step_kernel_3d` raises on
  both): two fixed-point passes per step from `_omega_effective` (not a closed form: |S| depends on tau), constants in
  model_params[3:6] rebuilt per dt (`_viscosity_model_params`). The material viscosity is the power-law cap / Carreau
  mu0 / Bingham mu_p and sets dt_lbm and the automatic step limit, so shear thinning marches slower than that limit
  assumes (set max_steps; the selftests do). One fluid only (`_check_one_fluid`: the constants are scalars, no per-cell
  density in the kernel).
- multiphase 'phase_field' (`phase_field3d.py`, vectorised array code, no kernel twin): per lattice step the surface
  tension force and (viscosity contrast) the per-cell TRT rates are rebuilt from the phase before the launch, and the
  phase is advanced by the new velocity after it (face fluxes: zero through wall / slip faces and solids, so sum(phi)
  is conserved exactly; inlet / pressure faces advect the edge phase). The kernel always gets the per-cell force
  `_phase_force` (body forces of `_refresh_forces` + mu grad phi). Density-matched on purpose: the lattice momentum
  has one density (`_fluid_density`, the one fluid material), so a density ratio would only be a body-force hack;
  a real ratio needs a pressure-based (velocity-form) collision, the open item with a fused phase kernel. Transient
  only (solver and validation raise / error); no closure or viscosity model with it. Contact angle: ghost values
  phi + cos(theta) 4/W phi (1 - phi) on wall faces, the D3Q19-weighted mean over fluid neighbours on solid cells
  (stair-stepped; no analytic self-test yet: a sessile-drop cap height is the next one). `phase` and the phase-
  interpolated `effective_viscosity` are render-only outputs.
- porous_medium (`POROUS` kernel macro, key `step_kernel_3d(t, v, porous)`, twin name suffix `_p1`): Guo-Zhao in
  the step itself (implicit velocity u = v / (c0 + sqrt(c0^2 + c1 |v|)), total force eps G - (D + E |u|) u, 1/eps on
  the second-order equilibrium and forcing terms; numpy twin `porous_macros_host`). Per-cell (D, E, eps) in
  `_porous`, rebuilt by `_refresh_porous` at each new dt / lattice refresh from (K, eps, c_F) (K = inf = open cell,
  so open and porous cells share one kernel). Every kernel variant takes the `porous` argument (1-element placeholder
  otherwise). No local relaxation or phase field with it (kernel factory, solver and validation all refuse). The
  pressure output is the lattice eps p; equilibrium starts (initial_velocity, dt rescale) ignore eps (a short
  transient). Open: anisotropic K, a porous heat model.
- Shared march rules: `solver.steady_march_steps` / `decay_per_check` / `march_steps_estimate` and the 2D march logic
  (`_march_to_steady` is the same loop); estimates: `definition3d.march_plan_3d`, `lattice_memory_3d`,
  `time_estimate_3d` (the later 3D variants reuse them with their own extra arrays).

## compressible_flow (`definition_compressible.py`, `compressible.py`)
- A separate finite-volume solver (not lattice Boltzmann): one gas (uniform heat_capacity_ratio, gas_constant,
  viscosity: material properties; `viscosity` is the shared fluid Param), 2D or 3D, uniform square / cubic cells,
  time-dependent studies only. Mach range: shock-capturing at any Mach; below ~0.3 use laminar_flow / fluid_flow_3d
  (acoustic CFL + HLLC dissipation, no low-Mach preconditioning; validation info when the plain-number initial /
  inflow states stay below LOW_MACH_INFO). The LBM types are valid only below lattice Mach ~0.2 (MACH_WARNING).
- The runner's dt is the CFL step of the initial state (`dt_limit`, fixed by the runner at prepare); every `step`
  sub-cycles to the current CFL step and ends with `_stable_dt` (the health check: NaN / rho or p <= 0 raises).
- Only the HLLC flux is a kernel twin (`hllc_flux`, one call per axis sweep and stage); reconstruction, ghosts,
  viscous fluxes and divergence are vectorised array code (many launches and temporaries: the memory estimate books
  ~10 n_vars + 20 floats per cell as a transient). A fused per-axis RawKernel is the open speed-up.
- Ghost layers: two per side, nearest layer on both sides first (a one-cell axis, e.g. a 1D tube, mirrors through the
  other side's ghost), axis by axis over the full extent (corners). Interior solids: first-order states (mirror of the
  gas cell) at their faces, no-slip mirror for the viscous normal derivative, zero tangential derivatives on the face,
  solid cells hold a quiet reference state (rho 1, u 0, p 1) masked out of the update.
- 2D models keep a u_z field of zeros (the output field list is static for both dimensions).

## Convection (`convection.py`)
- When the stationary Picard loop of fluid_heat_convection converges (held walls vs only the inflow face holding T,
  whose axial-mode gain is ~20 in parallel_plate_uniform_flux_nusselt) and the time_dependent alternative: the
  coupling description (`coupling/definitions_fluid.py`).

## Self-tests
- The gpu store modes, strides and step graphs are covered only by the fluid_cpu_gpu parities (`selftests_backend.py`).

## Triangles / cuDSS: decision (nothing implemented)
- LBM stays on the uniform tensor lattice (`grids = (TENSOR_MESH,)`): no unstructured LBM (loses exact streaming,
  adds numerical viscosity; Bouzidi already gives curved walls), no linear solve, so no cuDSS role. A steady flow on
  triangles would be a separate float64 FEM path (Taylor-Hood P2 / P1, Picard or Newton, one LU per iteration on one
  pattern: cuDSS plan reuse), worth it only for a steady model whose march time or float32 bias the LBM cannot meet;
  transient flow stays LBM.
