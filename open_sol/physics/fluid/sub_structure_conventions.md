# open_sol/physics/fluid — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Laminar flow gotchas. The lattice scheme, face rules,
store modes, strides and twin rules: `lattice.py` comments; units, march, step graphs and checks: `solver.py` constants
and docstrings; settings: their help texts.

## FluidPhysics (`solver.py`, kernels in `lattice.py`)
- Interpolated walls (Bouzidi, `bouzidi.py`, conformal_boundaries): not mass-conserving, and the steady result depends
  weakly on tau (halfway + TRT 3/16 does not); outer faces keep their rules. The wall slip s dx^2 d2u/dn2 is second
  order, but s depends on the wall fraction (and tau) and changes sign with it (-5/16 .. 3/16 at relaxation_time 1), so
  test each grid against the bound; an observed order from two coarse grids can come out near 1.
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

- Solve method (`definition.lattice_flow_method`, for laminar_flow and fluid_flow_3d): built from `_march_plan` /
  `march_plan_3d`, which the time estimates share (check intervals, step limit, expected march steps, lattice dt),
  and named by `LATTICE_STEP_ITEM` / `LATTICE_3D_STEP_ITEM`: a change to the march or the transient step changes the
  plan, never a copy in either place. It mirrors the solver branches (k_epsilon's two marches or URANS sub-steps:
  their launches are the time estimates' `launches`; closures, viscosity models, porous media, phase field), and
  `flow_equations` writes the governing equations from the same settings: a new closure, viscosity law or flow model
  adds its row there (`flow_equations` raises on an unknown model).
- Time estimate on the cpu: only the plain Newtonian 2D step has a numba twin; every other step is priced by
  `definition.numpy_twin_step` from counted numpy calls (`_MODEL_STEP_NUMPY_CALLS`, ...; in 3D `_STEP_TWIN`, ... with
  bytes per cell). Changing a twin changes its count. k_epsilon marches twice: the count doubles, not the launches.

## laminar_flow two fluids (multiphase 'phase_field': `definition_phase.py`, `solver_phase.py`, `phase_field.py`, `lattice_phase.py`)
- The 2D port of the 3D phase field (same model, constants and rules; see the fluid_flow_3d bullet below), built
  beside the shared step: `TwoPhaseFluidPhysics` subclasses `FluidPhysics` (definition._create_flow picks it when
  multiphase is 'phase_field'), and its step kernel `lbm_phase_step` is its own twin compiled from
  `lattice.STEP_HELPERS_SOURCE` (the device face rules) + its global; the numpy twin reuses `lattice._face_link_values`
  / `_padded` / `_shifted`. So a face-rule change in lattice.py reaches it automatically, but a change of the bulk
  gather / collision of `lbm_trt_step` must be mirrored in `lattice_phase` (both twins) by hand.
- Four launches per lattice step (extend, derivatives, step, advance); the phase swaps buffers like the populations, so
  step graphs run even step counts only and their key holds the ids of all four argument sets (kept[1] = the flat
  forward arguments: `_drop_cell_arrays` finds freed force arrays there).
- `_deviation` holds p* = p / (rho c_s^2): every SI conversion of the pressure (publish, initial flow) goes through
  `_phase_density()`, never `_mass_density` alone (the kernel's publish multiplies `mass_density` = rho1 by rho(phi)).
- Refused (validation error and solver raise): steady march, several fluid materials, every pressure face (the
  pressure rule rebuilds the neighbours' velocity from populations and the external force only, missing their phase
  forces: lifting it needs a per-cell total-acceleration array written race-free), conformal_boundaries (no wetting
  rule on Bouzidi links), half_storage; gravity without the phase field. No numba twin (cpu = numpy twins). Per-cell
  rates are not kept (`prepare` drops them; the memory estimate books none).
- Contact angle on wall faces and stair-stepped solids only; slip / symmetry faces are the exact mirror for the phase
  (zero-gradient clamp), so half-drop models on a symmetry face are exact. MAX_MOBILITY 1/4 (2D explicit limit).

## laminar_flow models (turbulence / viscosity model / porous_medium: `definition_models.py`, `solver_models.py`, `lattice_models.py`)
- The 2D port of fluid_flow_3d's closures, GNF models and Guo-Zhao porous medium (same settings, constants, closed
  forms and refusals: `definition_models.model_issues` calls definition3d's `_turbulence_issues` / `_porous_issues`
  lazily, definition3d imports definition). `FluidModelPhysics` subclasses `FluidPhysics` (definition._create_flow
  picks it by `uses_models`); its `lbm_model_step` is its own twin compiled from `lattice.STEP_HELPERS_SOURCE` + its
  global, and the numpy twin duplicates the base bulk gather (`_gather_host`) and reuses lattice3d's
  `_local_rates_host`. A change of the bulk gather / collision of `lbm_trt_step` must be mirrored here by hand (as in
  `lattice_phase`); a change of lattice3d's rate or porous arithmetic must be mirrored in both twins here.
- Single precision only, no numba twin (cpu = numpy twin, ~900 numpy calls per step). Not combinable with
  multiphase 'phase_field' (validation error), nor a closure / viscosity model with porous_medium (kernel factory,
  solver and validation refuse).
- The step reads the base arguments unchanged; the extras follow (`_step_arguments`). `_counters` (4 uint32) holds the
  three velocity-check maxima and the clamp count: one 16-byte read per check, one warning per march.
- k_epsilon runs rans3d.ke_update on a one-cell-deep 3D box (wz = 1, face kinds = the 2D ones + slip on z, velocity
  `_ke_velocity` (3, wx, wy) with u_z = 0): the lattice macros `_lattice_x` / `_lattice_y` are views of
  `_ke_velocity[0]` / `[1]`, the step's force arguments are `_ke_force` (body + wall-function force, stride 1), and the
  step's wall faces are written as slip in place (the wall function carries the wall stress). One ke_update before
  every lattice step at STORE_LATTICE, so step graphs keep both launches. Pressure faces rebuild the neighbour
  velocity with the previous step's wall-function force (steady state unaffected). Steady only, walls at rest, no
  velocity inlets; interior solids stay no-slip.
- Wall distance (mixing_length, k_epsilon): cKDTree over sampled wall points (`_wall_points`: Bouzidi fractions on
  interpolated links, 1/2 on halfway links, half-cell samples on wall faces, slip faces mirrored, periodic copies at
  +- the period), rebuilt with the lattice.
- Porous cells within POROUS_PRESSURE_ROWS of a pressure face raise (`_check_porous_faces`, one host read per face
  refresh): the face rule rebuilds the neighbour velocity as m - G / 2 without the porous drag. The published pressure
  is eps p (Guo-Zhao), u the superficial velocity.
- `effective_viscosity_window` lives on FluidPhysics (the materials' viscosity) so the renderer's
  `effective_viscosity` output works for every laminar_flow; FluidModelPhysics returns the local one from
  `_omega_effective`.

## fluid_flow_3d (`definition3d.py`, `solver3d.py`, kernels in `lattice3d.py`)
- A separate type (the 3D face vocabulary: wall velocity (u_x, u_y, u_z), periodic z), registered from
  `definition.register` (definition3d imports definition: the shared material Params `FLUID_MATERIAL_PROPERTIES`, never
  a copy). Kernel layout and face rules: the `lattice3d` comments; the numpy twin `_step_host` mirrors the kernel
  arithmetic (a face-rule change edits both). Edge links crossing two faces take the face of lowest `FACE_RANK`
  (wall, velocity, pressure, slip; two slip faces: bounce-back), unlike the 2D corner rule.
- The numpy twins gather through index maps (`_build_pull_map`: which population each link takes, plus lists for moving
  walls, pressure faces and Bouzidi links; `phase_field3d._build_phase_map`), so on the cpu the face rules are applied
  when a map is built, not per step. `kept_host_map` keeps one map per living fluid mask array and compares the mask
  and the face kinds by value each step: in-place rewrites are safe, but anything else a map comes to depend on must
  join its key. Face values, wall rows and fractions are read every step and are not in the key. The collision runs in
  place on blocks of cells (on `g_out` itself when no cell is solid): a per-cell term of the step must slice its array
  to the block.
- Velocities live in two buffers that swap with the populations: a step reads the previous velocity (pressure faces:
  the neighbours' velocity for the TRT shear term, race free) and writes the other. Store modes (`store_mode`, last
  kernel argument): in a run of steps (`_run_steps`) only the last writes every macro (STORE_LATTICE); the ones before
  it write the velocity of the two cell layers next to each pressure face (STORE_BOUNDARY), so between the steps of a
  run `_velocities` is stale elsewhere and `_deviation` everywhere. A kernel that reads the macros between two steps
  joins `_macros_every_step` (k-epsilon, phase field); a wider pressure-face stencil widens the layers in the kernel.
  The local relaxation rate `_omega_effective` is written every step. The numpy twin stores all macros.
- `advance_ticks` runs whole chunks between health checks as one run each; probes and couplings bring back one run per
  tick. The SI fields are lazy: `_lattice_advanced` marks them due and the read of `fields` publishes
  (`to_physical_3d`, `to_physical_two_phase_3d` with a phase field, whose density is computed in the kernel). Inside
  the solver read `_fields` for shapes, force slots and restores; a change of the lattice state's scales or densities
  outside a step publishes first (`_refresh_lattice`).
- half_storage (stepper precision, opt-in, gpu): populations fp16 x `lattice.POPULATION_SCALE`, decoded and encoded by
  the POP_LOAD / POP_STORE of `lattice3d.population_storage` in the step and the wall-force kernel, written on the host
  side by `store_populations`; everything else float32. Transient Newtonian one-phase flow only (validation,
  `_check_precision`, `add_porous_medium` and `step_kernel_3d` refuse the rest): the closures and viscosity models read
  |Pi_neq|, a small difference that rounding noise biases upwards. Rounding moves mass by <= 2^-11 of each stored
  population per step without a correction: a random walk in an evolving flow, possibly a slow drift of the mean
  density (the gauge pressure) in a nearly steady flow without a pressure face.
- Interpolated walls (conformal_boundaries, `BOUZIDI` kernel macro, twin name suffix `_b1`; any closure / porous /
  phase-field variant): `bouzidi.wall_links_3d` builds per wall cell (a fluid cell with an in-window solid source on
  some link) a row of 18 fractions at each lattice refresh (cached on the host mask + periodic spans; host bisection,
  `segment_crossings`). The step kernel takes `wall_row` / `wall_fraction` before `store_mode` (placeholders when
  halfway). Outer faces keep their face rules; only interior solid cells are Bouzidi walls. Momentum exchange
  (`WALL_FORCE_KERNELS_3D`, one thread per row, reads `_populations[1]` = the latest step's input and recomputes the
  pulled
  wall value): halfway walls build a fraction-1/2 table lazily on the first `scalars()` call. The force uses the
  shifted populations g (gauge: the reference pressure drops out on closed surfaces; a solid touching a non-periodic
  outer face gets a different constant than with f). In a steady state the force equals the body force on the fluid
  cells exactly (the self-tests check this): a quick sanity test of a run. `_force_ready` is False after an
  equilibrium store (start, dt rescale) until a step has run (`scalars()` is empty then; the session raises).
- Not built (stated in the type description): AA / in-place streaming, step graphs, a numba twin (cpu = numpy twin:
  small models only), a parabolic inlet profile (an expression of x, y, z
  instead), a symmetry (mirror plane) feature, outputs in a PML ring, fluid_heat_convection in 3D
  (heat in 3D flows: fluid_heat_fluid_velocity into heat_fluid, buoyancy back through heat_flow_buoyancy; both in
  coupling/).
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
  is exact (drag = rho u_tau^2 per area), so the first cell follows the log law by construction and the 2D
  self-test grades the next cells. Steady: local pseudo time step; `_march_to_steady` runs a mixing-length stage (mode 0,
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

## compressible_flow (`definition_compressible.py`, `compressible.py`, `compressible_kernels.py`)
- A separate finite-volume solver (not lattice Boltzmann): one gas (uniform heat_capacity_ratio, gas_constant,
  viscosity: material properties; `viscosity` is the shared fluid Param), 2D or 3D, uniform square / cubic cells,
  time-dependent studies only. Mach range: shock-capturing at any Mach; below ~0.3 use laminar_flow / fluid_flow_3d
  (acoustic CFL + HLLC dissipation, no low-Mach preconditioning; validation info when the plain-number initial /
  inflow states stay below LOW_MACH_INFO). The LBM types are valid only below lattice Mach ~0.2 (MACH_WARNING).
- The runner's dt is the CFL step of the initial state (`dt_limit`, fixed by the runner at prepare); every `step`
  sub-cycles when that dt is more than `SUBSTEP_SLACK` over the current CFL step (without the slack any growth of the
  wave speed, even rounding, doubles the steps) and ends with `_stable_dt` (the health check: NaN / rho or p <= 0
  raises). The limit sums over the swept axes only, in `_time_estimate` too.
- `compressible_kernels.gas_kernels(ndim, viscous, gravity)`: raw twins, three launches per Runge-Kutta stage
  (primitives with ghosts, face fluxes, update; nothing allocated), one for the step limit (`gas_limits`, per-block
  partials combined on the host: the one read per runner step), one for the SI fields. Every combination of faces,
  solids, viscosity and gravity runs on them; the host twins are the array formulation, so an edit of the scheme
  changes both (`compressible_fused_kernels` compares them variant by variant). Their float constants and the face
  table (`gas_parameters`, offsets `_PARAM` = the PARAM_* macros) are built in `_refresh_gas`: a new constant goes
  there; a set_* face call after finalize marks the table stale and the next `step` rebuilds it.
- Conservation: a face flux is computed once into the scratch `_fluxes` and read by both its cells. Never evaluate it
  per cell (fma contraction would make the two copies differ). `hllc_flux` (the elementwise kernel) and the fused
  flux kernel share `_HLLC_SOURCE`.
- The SI fields are lazy: `fields` / `state()` publish when a step ran since the last read; probes read every runner
  step. Internal code that needs only the grid shape reads `_fields` (no launch). Readers call `fields` / `state()`
  again after each step; an array kept across a step holds the older state.
- A one-cell periodic axis is not swept (`_trivial_axes`: both faces see one state pair, the sweep adds exactly 0) but
  keeps its ghosts (the other sweeps' transverse viscous gradients read them); the estimates skip it too
  (`_swept_axes`). Small grids (self-tests of ~100 cells) are launch-bound on the gpu: run them on the cpu backend.
- The ghosts of `_gas_padded` count as gas on every face, periodic ones too: a solid cell on a periodic face is seen
  from the other side as gas at the quiet reference state (keep solids off periodic faces).
- Time estimate: the initial state is sampled at the cell centres (expressions of the position included); the star
  states of its jumps (`_wave_rates`) give the sub-steps per runner step. `_step_ops` / `_output_ops` count the bytes
  and flops of the kernels (gpu) and the numpy calls of their twins (cpu, `_AXIS_CALLS`, ...): an edit of a kernel
  changes them. Memory: only the cpu backend has per-sweep temporaries.
- Ghost layers: two per side, nearest layer on both sides first (a one-cell axis, e.g. a 1D tube, mirrors through the
  other side's ghost), axis by axis over the full extent (corners). The kernel writes all of them in one launch: each
  ghost walks that order backwards to its window cell and applies the face rules it crossed on the way out, so a new
  face kind needs its source layer and its rule in both `gas_primitives` and `_fill_ghosts`. Interior solids:
  first-order states (mirror of the gas cell) at their faces, no-slip mirror for the viscous normal derivative, zero
  tangential derivatives on the face, solid cells hold a quiet reference state (rho 1, u 0, p 1) masked out of the
  update.
- 2D models keep a u_z field of zeros (the output field list is static for both dimensions).
- Gravity (settings gravity_x / _y / _z) is well-balanced only through three pieces that must stay consistent: the
  reconstruction of rho and p about each cell's local isothermal equilibrium (face base q e^{+-b}, b = g dx rho / (2 p);
  minmod on the deviations), the source S = 2 p sinh(b) / dx (exactly the flux difference of that equilibrium, not
  rho g), and hydrostatic ghosts at wall / slip / isothermal faces along the gravity axis. Changing one (e.g. the
  limiter on rho / p, or a plain rho g source) breaks the hydrostatic selftest at ~1e-4 Mach. Only isothermal
  equilibria are exact (others second order); inflow / outflow / pressure faces along gravity are not balanced and
  periodic faces along it are refused (solver and validation).
- isothermal_wall: the wall temperature enters only the conductive flux (ghost T = 2 T_w - T overridden in
  `gas_fluxes` / `_subtract_viscous`); the Riemann flux and the ghost density / pressure stay the adiabatic mirror, and
  the ghost tangential velocity is 2 U - u (moving wall). No isothermal interior solids (they stay adiabatic).

## Convection (`convection.py`)
- When the stationary Picard loop of fluid_heat_convection converges (held walls vs only the inflow face holding T,
  whose axial-mode gain is ~20 in parallel_plate_uniform_flux_nusselt) and the time_dependent alternative: the
  coupling description (`coupling/definitions_fluid.py`).

## Self-tests
- The gpu store modes, strides and step graphs of the 2D solver are covered only by the fluid_cpu_gpu parities
  (`selftests_backend.py`); the 3D store modes and half_storage by `selftests3d_storage.py`.
- A case listed in a module's `_PARITY_NAMES` (compressible: `_SOD_NAME`) runs only inside that module's `*_cpu_gpu` case,
  whose cpu and gpu runs are graded by the case's own check; it has no name of its own on the command line.
- The 3D duct, power-law channel and k-epsilon log law are covered by `examples/fluid` (`square_duct_flow_3d`,
  `power_law_channel_3d`, `k_epsilon_channel_3d`), not by a self-test.
- The closure and viscosity-model channels stop at `_MODEL_MARCH_STOP` (1e-4): the error is the mesh's, ~1 / H^2, and
  the march grows as H^2.

## Triangles / cuDSS: decision (nothing implemented)
- LBM stays on the uniform tensor lattice (`grids = (TENSOR_MESH,)`): no unstructured LBM (loses exact streaming,
  adds numerical viscosity; Bouzidi already gives curved walls), no linear solve, so no cuDSS role. A steady flow on
  triangles would be a separate float64 FEM path (Taylor-Hood P2 / P1, Picard or Newton, one LU per iteration on one
  pattern: cuDSS plan reuse), worth it only for a steady model whose march time or float32 bias the LBM cannot meet;
  transient flow stays LBM.
