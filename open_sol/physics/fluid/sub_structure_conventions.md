# open_sol/physics/fluid — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Lattice schemes, face rules, store modes
and strides are in the comments of `lattice.py` / `lattice3d.py`; the models in the module headers; settings and what is
not built in the type descriptions. Root file: structure_conventions.md.

## Which edit goes where
- A kernel edit goes into every twin in one edit: `lattice.py` has three (cupy raw kernel, numpy `_step_host`, numba),
  all other steps two (no numba).
- Face rules of 2D: `lattice_phase` and `lattice_models` compile `lattice.STEP_HELPERS_SOURCE`, and their numpy twins
  use `_face_link_values`, so a face-rule edit in `lattice.py` reaches them.
- The bulk gather and collision of `lbm_trt_step` do not: mirror an edit by hand in `lattice_phase` and
  `lattice_models`, both twins each.
- The local rates and the porous arithmetic of `lattice3d` are written again in `lattice_models`: mirror an edit there,
  in the kernel and in `porous_macros_host_2d` (its numpy twin reuses `_local_rates_host`).
- `definition3d` imports `definition` (the shared `FLUID_MATERIAL_PROPERTIES`, never a copy), so 2D code imports the 3D
  checks inside functions.
- A change to the steady march or the transient step changes the plan (`definition._march_plan`,
  `definition3d.march_plan_3d`), never a copy: time estimate, memory estimate and solve method all read it.
  `lattice_flow_method` and `flow_equations` must mirror the solver's branches; `flow_equations` raises on an unknown
  model.
- A changed numpy twin changes its counted calls: `_MODEL_STEP_NUMPY_CALLS`, `_PHASE_*`, `KE_UPDATE_NUMPY_CALLS` in
  `definition.py`, `_STEP_TWIN` and the like in `definition3d.py`, `_AXIS_WORK` and the like in
  `definition_compressible.py`. Else the run-time estimate is off without a sign.

## Accuracy and marches (solver.py, solver3d.py, bouzidi.py)
- Interpolated walls (Bouzidi, `bouzidi.py`, conformal_boundaries): not mass-conserving, and the steady result depends
  weakly on tau (halfway walls with TRT 3/16 do not). Outer faces keep their rules.
- The wall slip of Bouzidi walls is second order, but its factor depends on the wall fraction and changes sign with it
  (-5/16 .. 3/16 at relaxation_time 1). Test each grid against the bound: an observed order from two coarse grids can
  come out near 1.
- The float32 steady state is biased: rounding acts as a source that the slowest decay integrates, growing as (H / dx)^2
  (falling film: ~1.4e-5 / 4e-5 / 2.3e-4 at 10 / 20 / 40 cells). A longer march does not help; a reference tolerance
  below that cannot pass. Stepper precision double removes it (channels: the error is the tolerance, down to ~1e-13).
- A march from rest with one pressure face is slow (~280k steps for 100 cells). Start models with a known flow by
  initial_velocity. Otherwise relaxation_time ~2 needs ~3 times fewer steps, but with halfway walls only: the Bouzidi
  steady state moves with tau.
- The material viscosity sets dt_lbm and the automatic step limit. A shear-thinning fluid marches slower than that limit
  assumes: set max_steps.
- A change of the lattice time step (`_rescale_populations`) restarts the viscous non-equilibrium populations from 0.
  Open: rescale their symmetric part by (dt_new tau_new) / (dt_old tau_old).
- Transient: the published velocity lags the probe time by about half a lattice step.
- Quick test of a steady 3D run: without outer walls the force on the interior solids equals the body force on the fluid
  cells. The force (`wall_force_3d`) is taken from the shifted populations, so a solid that touches a non-periodic outer
  face carries another constant than with the full pressure.
- `solid_force_*` is a whole-window total: with model mirror planes that of all interior solids of the unfolded model
  (`_mirrored_force`), also of solids off the planes. Links across the slip plane onto the image of a solid are no wall
  rows; `mirrored_wall_links_3d` adds them (2 to 7 % of a coarse half model). A new scalar output needs the same factor.

## Precision (`FluidPhysics.dtype`, `FluidPhysics3D.dtype`)
- Everything on the lattice has the solver's dtype: populations, macros, rates, forces, applied forces, phase, wall
  fractions, porous arrays, model constants and every scalar handed to a kernel (`self.dtype(...)`). `DTYPE` stays only
  for the published SI fields, the coupled forces and the `*_window` outputs of the renderers.
- CUDA sources keep their float literals and function names (`4.5f`, `sqrtf`) and write `real_t` / `bits_t`; the twin is
  made with `float_literals=True`, and the double variant gets them rewritten (`core.kernels.double_literals`, which
  raises on a float function it does not know). `float` in such a source means a published field, nothing else.
  Elementwise kernels: `T` for lattice values, `float32` for coupled forces and published fields.
- numpy twins take dtypes and weight tables from their arrays (`populations.dtype`). `np.float32(...)` is allowed there
  only for values float32 holds exactly (0.5, 3.0), not for 1/3 or a weight.
- The velocity checks compare float bits: uint32 in single, uint64 in double (`MAXIMA_DTYPES`). Where a uint32 counter
  shares the host read, the maxima are a view of the first `_maxima_words` words.
- A march that stopped at rounding noise ends at `STALL_CHANGE[dtype]`. Measured noise in double: 1e-16 .. 1.5e-14 of
  the peak per check.
- Turbulence closures are single only (`refuse_turbulence_precision`, `_turbulence_issues`): `rans3d.ke_update` has a
  float source. Everything they allocate may assume float32.

## Device arrays (solver.py, solver_models.py, solver_phase.py)
- On the gpu per-cell rates, forces and saved velocities exist only while something needs them (stride 0 reads 1-element
  arrays); the cpu keeps them all, because the numba twin has one signature. Free one only through `_drop_cell_arrays`:
  step graphs hold its pointer. kept[1] of a graph must hold the flat forward arguments.
- The phase field swaps its buffers like the populations: its step graphs run even step counts only, and their key holds
  the ids of all four argument sets.
- Store equilibrium populations one direction at a time (`_store_equilibrium`), never as a (9, window) stack: a new time
  step happens on the full lattice.
- `definition._memory_estimate` books the same conditions (`_REFRESH_TEMPORARY_FLOATS`, rates and forces as run items):
  change both.
- With k_epsilon in 2D, `_lattice_x` / `_lattice_y` are views of `_ke_velocity`, and the kinds on the device are not
  `self.faces`: walls are uploaded as slip, because the wall function carries the stress. 3D does the same
  (`_ke_face_kind` keeps the walls).

## Slip and symmetry faces
- The symmetry feature is the slip face used as a model mirror plane; slip is the exact even mirror of the lattice.
- Corner diagonals beside a slip face take the other face's rule in 2D, and the face of lowest `FACE_RANK` in 3D. A
  face-rule change touches this corner rule.
- The TRT shear term of the pressure faces reads neighbours beyond a slip face as mirror images (`neighbour_velocity`,
  every twin). A one-sided fallback at the plane biased the whole face by ~0.14 / N.
- Not mirror-exact: Bouzidi links of a solid that touches the plane, and a wall that moves normal to it.
- Session integrals of u normal to a mirror plane are odd: their unfolded value is 0, not twice the half.

## Two fluids (definition_phase.py, solver_phase.py, phase_field.py, lattice_phase.py; 3D: phase_field3d.py)
- 2D and 3D share model, constants and rules, but not `MAX_MOBILITY` (1/4 and 1/6).
- `_deviation` holds p* = p / (rho c_s^2). Every conversion to or from SI pressure uses the density of the phase
  (`_phase_density()`, or rho(phi) inside a publishing kernel), never `_mass_density` alone.
- 2D refuses every pressure face, 3D only with a density ratio. To lift it in 2D, the face rule needs the total
  acceleration of the neighbour cells (it lacks their phase forces), written race-free.
- Expect larger spurious currents with a density ratio than density-matched runs. Tested down to 1e-3 with TRT.

## Closures, viscosity, porous flow (definition_models.py, solver_models.py, lattice_models.py, rans3d.py, lattice3d.py)
- 2D k_epsilon runs `rans3d.ke_update` on a box one cell deep: an edit there changes both dimensions.
- One rate lags a step: the pressure faces' shear term, `effective_viscosity` and the porous drag of a viscosity model
  read `_omega_effective` of the previous step.
- With a closure the eddy viscosity enters the lattice (Brinkman) stress only; the Darcy drag keeps the molecular one.
- The published pressure in a porous medium is eps p, and u is the superficial velocity. Equilibrium starts ignore eps
  (a short transient).
- URANS: the number of k / eps sub-steps follows at the velocity checks, so a growing eddy viscosity is met one check
  interval late. k ~ dt^2 and eps ~ dt^3 in lattice units: a new array of this kind joins the rescale in
  `_prepare_lattice`.
- The wall function makes the first cell follow the log law by construction: grade the next cells.
- Honest labels: les_smagorinsky is LES only when transient on an eddy-resolving mesh.
- The k-epsilon update has no cpu / gpu parity self-test (the log-law case marches too long for the numpy twin).
- Open: a rotated permeability tensor, a porous heat model, wall functions on interior solids.

## fluid_flow_3d on the cpu (lattice3d.py, phase_field3d.py)
- The numpy twins gather through index maps, so the face rules are applied when a map is built, not per step.
  `kept_host_map` compares its key by value: the pull map holds the fluid mask and the face kinds, the phase map only
  the face kinds. Whatever else a map comes to depend on must join its key, else a stale map gives a silently wrong
  flow.
- The collision runs in place on blocks of cells: a per-cell term of the step must slice its array to the block.
- Every variant of the step kernel takes all arguments (1-element placeholders when unused): a new one joins every
  variant.
- `to_physical_two_phase_3d` runs every transient step, so the density is computed in the kernel.
- Wall velocities are not functions of t (one value of t per face would need three follow_time components).

## compressible_flow (definition_compressible.py, compressible.py)
- The runner's dt is the CFL step of the initial state and stays; `step` sub-cycles. Without `SUBSTEP_SLACK` any growth
  of the wave speed, even rounding, would double the steps.
- Gravity stays balanced only while three pieces agree: the reconstruction of rho and p about each cell's isothermal
  equilibrium, the source 2 p sinh(b) / dx (not rho g), and the hydrostatic ghosts at wall, slip and isothermal faces.
  Changing one, e.g. the limiter or a plain rho g, breaks the hydrostatic self-test at ~1e-4 Mach.
- Only isothermal equilibria are exact; others are second order.
- An isothermal wall sets the temperature in the conductive flux only (`_subtract_viscous`); the Riemann flux keeps the
  adiabatic mirror.
- `_trivial_axes` (one-cell periodic axes) are not swept but keep their ghosts, which the other sweeps' viscous
  gradients read. `definition_compressible._swept_axes` must name the same axes.
- The gas mask has ghost cells too (`_gas_padded`): the other side's cells beyond a periodic face, gas beyond every
  other face. A solid taken as gas is a gas at 1 Pa (`_start_from_initial_state`).
- Precision (`CompressibleFlow.dtype`): state, stages, padding, initial state and every scalar of the stepping code are
  in the stepper's dtype, scalars only as `self._real(...)`: a `DTYPE(...)` or an `sqrtf` / `fminf` there keeps float32
  accuracy without a message. `GasFields`, renderers and probes are float32 always; what must survive that is a
  difference taken before the cast (`GAUGE_FIELD`).
- A double state runs on the model's own gamma, R and viscosity (`_model_value`), not on the rounded material arrays
  (6e-8 in the speed of sound and the temperature; a column at rest balances with either, it reads neither).
- `_largest_difference` judges single precision from the model's values, not from the run: rounding noise of a gas at
  rest is no small signal, and a difference that float32 lost at the start would not be seen. A new feature or setting
  that drives the gas joins it, else its small drive is not warned about or a large one is.
- Small grids are launch-bound on the gpu: run such self-tests on the cpu. Open: one fused kernel per axis
  (reconstruction, ghosts and viscous fluxes are array code).

## Self-tests
- The gpu store modes, strides and step graphs are covered only by the fluid_cpu_gpu parities (`selftests_backend.py`).
- A case in a module's `_PARITY_NAMES` runs only inside that module's `*_cpu_gpu` case and has no name of its own on the
  command line.
- The closure and viscosity-model channels stop at `_MODEL_MARCH_STOP` (1e-4): the error is the mesh's, ~1 / H^2, and
  the march grows as H^2.

## Triangles / cuDSS: decision (nothing implemented)
- LBM stays on the uniform tensor lattice. Unstructured LBM loses exact streaming and adds numerical viscosity; Bouzidi
  already gives curved walls.
- A steady flow on triangles would be a separate float64 FEM path (Taylor-Hood P2 / P1, one LU per iteration on one
  pattern). Worth it only where march time or float32 bias fail; transient flow stays LBM.
- Fluid-structure interaction on triangles exists only for thin gaps (`physics/mechanics/plate_film.py`). A flow around
  a deforming body needs that FEM flow first.
