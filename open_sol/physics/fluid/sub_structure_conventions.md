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
- Interpolated walls (conformal_boundaries, `BOUZIDI` kernel macro, twin name suffix `_b1`; any closure / porous /
  phase-field variant): `bouzidi.wall_links_3d` builds per wall cell (a fluid cell with an in-window solid source on
  some link) a row of 18 fractions at each lattice refresh (cached on the host mask + periodic spans; host bisection,
  `segment_crossings`). The step kernel takes `wall_row` / `wall_fraction` as its last two arguments (placeholders when
  halfway). Outer faces keep their face rules; only interior solid cells are Bouzidi walls. Momentum exchange
  (`wall_force_3d`, one thread per row, reads `_populations[1]` = the latest step's input and recomputes the pulled
  wall value): halfway walls build a fraction-1/2 table lazily on the first `scalars()` call. The force uses the
  shifted populations g (gauge: the reference pressure drops out on closed surfaces; a solid touching a non-periodic
  outer face gets a different constant than with f). In a steady state the force equals the body force on the fluid
  cells exactly (the self-tests check this): a quick sanity test of a run. `_force_ready` is False after an
  equilibrium store (start, dt rescale) until a step has run (`scalars()` is empty then; the session raises).
- Not built (stated in the type description): AA / in-place streaming, half_storage populations, step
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
- k_epsilon (`rans3d.py`, raw twin `fluid.ke_update`, step kernel `TURBULENCE 3`: tau+ += 3 nu_t from the turbulence
  field argument, which carries the lattice nu_t instead of l^2): one ke_update launch before every lattice step writes
  nu_t, k / eps (double buffers `_ke_k`, `_ke_eps`) and the per-cell force `_ke_force` (body forces + wall shear
  -u_tau^2 U_par / |U_par| on wall-face cells). The lattice step gets wall faces as slip (`_update_face_values`
  rewrites the device kinds; `_ke_face_kind` keeps the walls for ke_update): the momentum balance of the wall function
  is exact (drag = rho u_tau^2 per area), so the first cell follows the log law by construction and the self-test
  grades the next cells. Steady: local pseudo time step; `_march_to_steady` runs a mixing-length stage (mode 0,
  `_mixing_length_sq` also built for k_epsilon) then initializes k / eps from its equilibrium (mode 2) and marches the
  transport (mode 1); snapshots carry k / eps. `_check_tau_offset` only warns for k_epsilon (high-Re molecular tau+
  below the limit: the kernel clamp counts the cells without enough nu_t). Transient (URANS, `_urans`): mode 3
  (`KE_MODE_URANS`) from `set_initial_turbulence` (required: the step raises, validation errors; no mixing-length
  stage, `_mixing_length_sq` is a placeholder and needs no wall). It advances 1 / `_ke_substeps` lattice steps per
  launch, point-implicit (positive at any step), and atomicMax-es the largest coefficient sum into `_counters[3]`.
  `_velocity_change` resets the sub-step count from it, so a growing eddy diffusivity is followed one check interval
  late (one warning). k / eps are lattice values of `_ke_dt` and are rescaled in `_prepare_lattice` when the lattice
  dt changes (k ~ dt^2, eps ~ dt^3); p[15] of `_ke_params` carries the sub-step (`_write_ke_params`: ke_params
  zeroes it). Render-only `turbulent_kinetic_energy` / `turbulent_dissipation` (`turbulence_window`). Not built: wall
  functions on interior solids, moving walls, velocity inlets (no inlet k / eps), k-omega / SST, low-Re damping; the
  ke twin is not in the parity self-test (the log-law case marches too long for the cpu twin).
- viscosity_model (non-Newtonian, `VISCOSITY_MODEL` macro, exclusive with a closure: `step_kernel_3d` raises on
  both): two fixed-point passes per step from `_omega_effective` (not a closed form: |S| depends on tau), constants in
  model_params[3:6] rebuilt per dt (`_viscosity_model_params`). The material viscosity is the power-law cap / Carreau
  mu0 / Bingham mu_p and sets dt_lbm and the automatic step limit, so shear thinning marches slower than that limit
  assumes (set max_steps; the selftests do). One fluid only (`_check_one_fluid`: the constants are scalars, no per-cell
  density in the kernel).
- multiphase 'phase_field': three raw twins per lattice step in `phase_field3d.py` (`phase_extend`: wetting values
  on solid cells; `phase_derivatives`: isotropic D3Q19 gradient + Laplacian, out-of-window links clamp into the window
  and take the wetting value when they cross a wall face; `phase_advance`: conservative face fluxes into
  `_phase_spare`, then swapped; zero through wall / slip faces and solids, so sum(phi) is conserved exactly; inlet /
  pressure faces advect the edge phase) around the step kernel's `MULTIPHASE` variant (twin suffix `_m1`, args
  `phase`, `phase_derivatives`). The step computes per cell rho = phi + (1 - phi) r, the TRT rates of the dynamic
  viscosity linear in phi over rho, mu_phi, the forces (external + mu_phi grad phi + rho g - p* c_s^2 grad rho) / rho
  and the viscous correction -(1 - omega+/2)(1 - r) Pi . grad phi / rho (velocity-based, Fakhari 2017: the
  populations carry p* = p / (rho c_s^2), so `_deviation` is p*, the published pressure uses `_phase_density()` and
  so do equilibrium starts). Lattice constants in model_params[6:14] (`_multiphase_params`, rebuilt per dt;
  `N_MODEL_PARAMS` = 16). Every kernel variant takes the two phase arguments (1-element placeholders otherwise). No
  pressure faces with a density ratio (raise in `_update_face_values`); gravity only with a phase field (raise / error
  otherwise: one fluid uses a body force). Transient only; no closure, viscosity model or porous medium with it.
  Contact angle: ghost value phi + cos(theta) 4/W phi (1 - phi) (sessile-drop self-test). The density ratio is
  stable in the self-tests at 1e-3 with TRT (no MRT); expect larger spurious currents than density-matched runs.
  `phase` and the phase-interpolated `effective_viscosity` are render-only outputs.
- porous_medium (`POROUS` kernel macro, key `step_kernel_3d(t, v, porous)`, twin name suffix `_p1`): Guo-Zhao in
  the step itself (implicit velocity u = v / (c0 + sqrt(c0^2 + c1 |v|)), total force eps G - (D + E |u|) u, 1/eps on
  the second-order equilibrium and forcing terms; numpy twin `porous_macros_host`). Diagonal anisotropic K: per-cell
  (D_x, D_y, D_z, E, eps) (`N_POROUS_VALUES`) in `_porous`, rebuilt by `_refresh_porous` at each new dt / lattice
  refresh from (K_x, K_y, K_z, eps, c_F) (K = inf = open cell, so open and porous cells share one kernel; E uses the
  geometric-mean K); the implicit |u| takes `POROUS_NEWTON_PASSES` Newton passes from the closed form of the mean drag
  (exact at once when isotropic or without Forchheimer). Every kernel variant takes the `porous` argument (1-element placeholder
  otherwise). With les_smagorinsky / mixing_length the eddy viscosity enters the lattice (Brinkman) stress only and
  the Darcy drag keeps the molecular D; with a viscosity model the drag is scaled by nu_eff / nu_base of the previous
  step's rate (`face_omega`; the rate of this step needs u). The closures' |Pi_neq| uses the Guo-Zhao 1/eps terms
  (`non_equilibrium_moment(..., inv_eps, P)`). No k_epsilon (no porous k / eps sources) or phase field with it
  (kernel factory, solver and validation all refuse). The
  pressure output is the lattice eps p; equilibrium starts (initial_velocity, dt rescale) ignore eps (a short
  transient). Open: a rotated (full) permeability tensor, a porous heat model.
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
- Gravity (settings gravity_x / _y / _z) is well-balanced only through three pieces that must stay consistent: the
  reconstruction of rho and p about each cell's local isothermal equilibrium (face base q e^{+-b}, b = g dx rho / (2 p);
  minmod on the deviations), the source S = 2 p sinh(b) / dx (exactly the flux difference of that equilibrium, not
  rho g), and hydrostatic ghosts at wall / slip / isothermal faces along the gravity axis. Changing one (e.g. the
  limiter on rho / p, or a plain rho g source) breaks the hydrostatic selftest at ~1e-4 Mach. Only isothermal
  equilibria are exact (others second order); inflow / outflow / pressure faces along gravity are not balanced and
  periodic faces along it are refused (solver and validation).
- isothermal_wall: the wall temperature enters only the conductive flux (ghost T = 2 T_w - T overridden in
  `_subtract_viscous`); the Riemann flux and the ghost density / pressure stay the adiabatic mirror, and the ghost
  tangential velocity is 2 U - u (moving wall). No isothermal interior solids (they stay adiabatic).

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
