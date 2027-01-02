# open_sol/physics/heat — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). What a feature, setting or validation
rule does is in its help text or message in `definition.py`. The systems below: core sub file "DiffusionSystem",
"Coordinate metric"; fem sub file "Scalar diffusion", "Scalar diffusion on tetrahedra", "Interface layers". Root file:
structure_conventions.md.

## Solvers (solver.py, solver_fem.py, solver_fem3d.py)
- Three solvers share the field names, the 'volumetric_power' slot and the feature API: `HeatPhysics` (tensor meshes),
  `FEMHeatPhysics` (triangles), `FEMHeatPhysics3D` (tetrahedra).
- A change to steps, state, sources, radiation or T0 of the element solvers goes into `solver_fem.FEMHeatMixin`, for
  both. Rules that all three follow (time settings, warning texts) are functions and constants of `solver.py`, heat
  that follows the temperature is `nonlinear.py`, latent heat is `phase_change.py`.
- Values of t (temperature, heat_flux, Q, P) are taken at the step start t_n while the implicit step solves for t_n +
  dt: a first-order lag, the convention of every value of t.
- With every > 1 heat steps at its window end (coupling sub file "Trailing solvers"), so T is at the runner time. A
  window longer than time_step only warns: implicit Euler is stable.
- T and its probe samples are float32 (3e-5 K at 300 K) at any solver precision. Drive a linear model hard enough to
  stand above that.
- No frequency-domain study: modulated heating is a time_dependent run read by derived values (integral of 2 f T cos /
  sin over the last period). Other physics that need heat at one frequency use `harmonic_heat.py` (section below).
- Electrothermal feedback on tensor meshes (sigma(T) and currents_heat_joule, both staggered): the Joule heat of a step
  belongs to the temperature two steps back. The decay r per step solves r^2 (C / dt + G) = r C / dt + dP/dT; the steady
  state is not affected.
- Transient heat has no mesh-velocity term: a displacement change after the first step is refused, heat_fluid refuses
  any mesh motion (`_before_mesh_motion`).
- The solve method shown to the user mirrors `HeatPhysics.step` and its loops (`definition._with_heat_method`,
  `_noise_method`): change it with them.
- Unbounded heat is outer grading (`MeshSpec.outer_dx`, `outer_ratio`): a held far face ~1e3 times the structure away on
  a few dozen cells. The arithmetic metric needs bounded neighbour ratios, so there is no rational infinite-element
  layer.
- Automatic on the gpu takes cuDSS on element meshes and in transients on 2D tensor meshes, else pcg (1D: banded). It
  pays above ~1e5 dofs; a small steady solve pays its plan and start, and back_end 'scipy_splu' keeps it on the host.
- Open: azimuthal_order != 0 in a run (at one frequency: `HarmonicHeat`) and thermal_noise on triangles;
  multigrid pcg on P2 (its aggregation counts negative off-diagonals only); 'cudss_mixed' is not measured (kappa ~
  (L / h)^2 x the k contrast), nor cuDSS on meshes with sliver tetrahedra.

## Heat balance (`HeatPhysics.conservation_records`; tensor meshes only)
- `DiffusionSystem.balance_terms` assumes that the assembled rows sum to losses + capacity + face conductances. A new
  diagonal term in `extra_diag` that is not a loss, or an unsymmetric coupling, shows up as an imbalance.
- A transient step's source is the one `build_rhs` wrote (`rhs_source`), because couplings rewrite Q after the step.
- The latent heat of phase-change cells is booked as stored: its drive goes into `rhs_full` after `build_rhs`.

## Object surfaces (fem/object_surfaces.py, model perimeter weights)
- Conditions and records on objects act on the surface only. Element meshes have one rule for it, `object_facets` /
  `selected_facets`: facets on a mirror plane or the axis are cuts and dropped.
- An insulated cut face without a symmetry feature looks like a surface. There is no warning, only the help text,
  because it is common in ordinary models.
- 3D tensor objects: the surface is the voxel faces of the object union, whatever the neighbour conducts. A k = 0
  neighbour is no wall.
- Perimeter convection of 3D objects goes through `add_perimeter_loss` (an `add_cell_loss` on the weighted cells), not
  `add_volumetric_loss`.
- contact_layer takes the whole outline; its one-sided facets are dropped at finalize.

## Heat that follows the temperature (nonlinear.py, state_sites.py, air_convection.py, current_heating.py)
- One Newton loop (`StateSolveMixin._solve_rounds`) for every mesh, steady and transient. A loss or source q(T) is a
  `StateTerm`: a law (`linearise(T)` -> slope, loss; `advance`: the next point) on a site (reads T, writes the
  linearised loss). A new one needs a law and at most a site, never a loop of its own.
- The slope is in the matrix only where it is a loss of its own cell. What a diagonal cannot hold (radiation between
  patches, the redistribution of a current, the change of a contact resistance) goes through
  `unknowns` / `response` / `add_inflow`: few numbers z solved by GMRES on the kept factor. Lagging it instead is what
  made closed enclosures of low emissivity diverge.
- Nothing of a term may be lagged in a transient step either, its first round included: an error of first order in the
  step adds up over the steps to more than that of implicit Euler (a closed enclosure lost 2 to 3 % of its heat), and
  no temperature tolerance sees it. Where a tangent is incomplete (a falling loss, a conductivity that rises with T)
  `StateTerm.missed`, the heat the solve misses of the law, asks for another round: a new term needs it. Test new terms
  with steps that change T by less than STEP_TOLERANCE, against the heat given.
- Melting is the same loop: `_solve_load` then ends in `_solve_phase_change`, every z on top of it.
- T^4 linearised at a cold point overshoots by thousands of kelvin: `radiated_point` takes the temperature that radiates
  the linear solution's heat. Do not put Anderson mixing on top, it extrapolates to cold points.
- An unsettled loop raises, with the last change; a warning only where the rest is the rounding of the linear solver
  (`_rounding`). Whoever calls `step()` again with newer fields (the loop of `solve_stationary`, `light_rest`) sets
  `solved_again` and calls `check_settled()` at its end: an unsettled pass in between is then no error.
- Thermal runaway is judged by the eigenvalue of the map z -> F(z) (>= 1: heat grows faster than cooling) together
  with a temperature no conductor has, because an early round far from the solution may pass 1 and still settle.
- The settled loop does not write its last linearisation, so the operator stays the solved one and heat_balance can
  judge it. T <= 0 or NaN on a radiating cell raises (`check_radiating_temperature`).
- A condition with h(T) on an outer face belongs to `face_terms`: `set_face_bc` / `set_face_value` take it away, as the
  later condition wins. On tensor faces T is that of the face, on object perimeters that of the cell.
- `definition_temperature_laws.py` holds the features. sigma_dc is read from `BuildContext.material_regions`, not from
  an array: declaring it a material property of heat would make every sigma(T) model of another physics a heat model
  that rebuilds its matrix. So `FeatureType.reads_material_properties` names it.
- The steady state a transient starts from (`SteadyStart`) is step(t, inf) of the same loop. Its step comes first in
  `step`, and it may be solved several times: what it records or warns once is cleared in `reset_records`, not in
  `_clear_probes`.

## Moving heat source (moving_source.py, definition_moving_source.py)
- Its heat is the mean over the step that is being taken, unlike every other value of t (taken at the start of a step).
  `_move_sources` puts it in before the solve; it stays until the next step takes it out again (last written first).
- On tensor meshes it is part of the source of the cells; on element meshes the heat of a surface is a nodal load
  (`_spot_load`), which a new solve path has to add as `_solve_load` does.
- Every step that can be undone (`step_state` / `restore_step`) carries the record counts of the sources, else a step
  taken again counts its heat twice.
- The share of the spot that misses the body is not scaled back in: absorbed + missed = the asked energy.

## Radiation between surfaces and surface laws (surface_radiation.py, surface_law.py)
- The build of an `Enclosure` holds at most two n^2 matrices beside temporaries of a fixed size (`_BLOCK_PAIRS`,
  `_LEAF_TESTS`, `_LEAF_HITS`). `enclosure_memory` counts both, `_check_memory` refuses on the real patches before the
  first matrix, `definition_enclosure` counts the patches before the build (tensor and builtin tetrahedra: exactly).
  A new n^2 array or a new temporary per pair or ray changes these counts.
- One enclosure per solver, built at finalize from every feature. A closed enclosure anchors nothing
  (`definition._has_anchor`).
- Its patches on element meshes need a non-conducting medium, because an entity condition acts on both conducting sides.
  Validation judges a pixel preview; `mesh_patches` still raises at run start for thinner parts.
- Surface law of a coupled physics (`SurfaceLawTerm`; elements, steady): couplings exist only after finalize, so
  `awaits_surface_law` leaves the first assembly to the first step, and `_has_anchor` counts the law as an anchor.
- `superfluid.light_rest` borrows a heat physics: it attaches a law, solves, and takes it away (`detach_surface_law`),
  so T stays that under the light. HarmonicHeat has to be built after it.

## Phase change (phase_change.py; `_solve_phase_change` in solver.py and solver_fem.py)
- One loop for every mesh, `settle_phase_step`; its header derives it. A solver only hands over the step WITHOUT latent
  heat (`_CellStep`, `_ElementStep`: residual, row sums, solve with a diagonal).
- Never damp on |F|: a row that melts changes it by its whole latent heat, so a front of many rows per step stops far
  from the solution. Judge a step by the convex functional. The sweep before every Newton step is not optional either.
- The end of the loop and its warning are in heat (sum of |F| dt over the heat exchanged), which bounds the error of the
  energies. A temperature tolerance says nothing here: T hardly moves while a row melts.
- The loop is float64 on any solver precision: the matrix only gives directions, the residual comes from the kept face
  conductances. `_phase_rise` keeps the float64 T of a single-precision solve between steps.
- Tensor meshes: a solver whose linear solver adds rows beside A_solve overrides `_phase_operator` and `_solve_change`
  (heat_fluid does), else the residual is that of the wrong system. On elements `extra_operator` is in the matrix.
- A strongly compressible flow (div u far from 0) can leave steps unsettled: no functional exists, the warning covers it.
- The many small device calls can outweigh the solves: `PHASE_NEWTON_ITEM` counts them (`_PHASE_ROUND_*`,
  `_PHASE_TRIAL_*` in definition.py), `_phase_change_memory` the vectors. Change them with the loop.
- Element meshes: the enthalpy is per NODE with row-sum lumped masses, linear elements only. P2 row sums are not
  positive, so never lump them. A node shared by two features needs equal T_pc and dT.

## Heat in fluids (definition_fluid.py, solver_fluid.py, solver_fluid_fem.py)
- heat_fluid reuses heat's features and validators. A shared validator resolves settings with
  `definition.settings_params(physics_spec)`, never with heat's `_SETTINGS`: 'stabilization' would fail.
- Its operator is nonsymmetric: host SuperLU only (PCG, cuDSS, MUMPS and PARDISO ask for symmetric factors here), and
  every velocity change is a full re-assembly.
- Tensor meshes: `ConvectionDirectSolver` adds the convection rows to A_solve. It factorises at the first solve, because
  the system binds the free mask and held values only after `factorize`. heat_balance is skipped.
- Element meshes: the rows come through the `extra_operator` hook, P1 only. Their sums are 0, so they anchor nothing.
- Advective form: exact for uniform T, energy is conserved only to div u.
- Its symmetry face is a model mirror plane like heat's. A flow through that plane has no mirror image
  (`_crossing_velocity_issues` warns for plain numbers only).
- The 'velocity' slot is ONE float32 array (n_axes + 1, *cells): the components, then the flowing row (> 0.5 = fluid).
  One array, so that relaxed and Anderson-mixed loops can mix it.
- heat_fluid leaves out thermal noise, design, the thermal networks, contact_layer and thermoelectric_junction (reasons
  at `definition_fluid._EXCLUDED_FEATURES`): a new heat feature that reads the matrix or the face conductances joins
  that set.

## Contact layers (contact_layers.py, definition_contact_layers.py)
On element meshes (`FEMHeatMixin.add_contact_layer`):
- The apply only records facets. `finalize` registers every layer before the first assembly, because the sides are
  grouped on the elements that conduct after the material updates' `apply_now` (a k(T) material is not painted at
  apply).
- So nothing reads the full numbering (`system.full`, the size of `values`, P2 or copy dof ids) between the apply and
  finalize. An array in full numbering that the solver keeps is extended by the copies there, as the phase change
  `centre` / `width`.
- A layer beside an element whose k later drops to 0 raises at assembly.
- A radiating facet that meets the layer at its rim reads T on its conducting element's side (`_entity_rise`), never by
  node id: the originals may be the other block's.
- Traces and scalars are cached on the assembly map and the coefficient version.

On tensor meshes (`ContactDiffusionSystem`, the system of every HeatPhysics):
- An assembly scales the face area by r / (r + R) and then restores the true areas. Whatever rebuilds a face conductance
  from k and the geometry loses the layer: read the kept face conductances. heat_fluid's `convection_rows` do rebuild
  it, so the layer is refused there.
- The layer lies outside a held object, because the held value sits on the face. On element meshes a held outline holds
  both sides.
- `staircase_factor` compares exposed cell faces with the smoothed outline: parts that are one cell thin or stepped by
  one cell count as aligned.

On both: a resistance R(T) is read at the mean interface temperature, not at cell values. It is a term of the Newton loop
(`ContactTerm`), steady and transient. The resistances in use
and the `inflow` beside jump / R belong to `solution_state`: a flux read without the inflow is that of a lagged law.
- The next point of a face is where the law carries the flux of the linear solve (`_share`). The solved temperature as
  the point overshoots by orders of magnitude for R ~ T^-3, and a lagged R oscillates where R falls within a few kelvin.
- The change also counts the flux the law misses: a resistance that jumps can hold the interface at the jump, where T
  stands still and no law holds.
- Phonon radiation (`PhononRadiationLaw`, flux A_K (T1^4 - T2^4)) reads the two faces, not their mean. A round
  with a T <= 0 is allowed, a settled one is not (`ContactTerm.coldest`).

## Thermoelectric slot (`thermoelectric_flux` of FEMHeatMixin)
- The Peltier load int S T J . grad w takes the T from BEFORE the solve: a stationary loop converges it, a transient
  step is explicit in it. It goes into `solve(extra_load=)`, so held-face reactions include the Peltier flux.
- S T is large against V: any part of J that is not source-free against the test functions of its own solve heats. On
  quadratic elements grad T and J therefore go over at the element corners, never as means (`fem/corner_fields.py`;
  forms: header of `coupling/definitions_thermoelectric.py`).
- S(T), sigma(T) and the heat sources stay per element: with them quadratic elements converge like h^2.
- The heat_flow of a thermoelectric_junction is a reaction: meaningful on held dofs only.

## Thermal networks (`thermal_network.py`, `thermal_impedance.py`, `definition_thermal_network.py`)
- `ThermalSystem` is the one place that reads a heat solver's matrix from outside; tensor and element solvers differ
  only there.
- A source's load vector is also its temperature read-out, which makes R symmetric. A new read-out (a maximum, a point)
  is not reciprocal and stays out of the exported network.
- K/W needs the device measure: `ring_measure` (elements assemble per radian, tensor cells hold the whole ring) x depth
  (planar only) x 2 per mirror plane. 1 W covers a source and its images.
- A term of the heat operator that is nonlinear or nonsymmetric (radiation, h(T), a current, convection by a flow)
  must be refused in `validate_network` and, for scripts, in `_refuse_nonlinear`; a coupling whose heat is
  proportional to T joins `LAGGED_TRANSPORT` (Peltier, flow; a field_transfer of T back into the source:
  `_temperature_returns`). Else the network is silently that of another model.
- The error of the reduced Z(t) is judged by the change of Z(t) itself, never by the residual or the response at real
  frequencies: those read 1e-8 where Z(t) near the shortest time is off by 1e-4.
- A new storage term of the heat equation joins `ThermalSystem.capacity` and `_validate_impedance` (latent heat is left
  out).

## Heat at one frequency (`harmonic_heat.py`)
- Python only: no feature or study of the heat physics uses it. `HarmonicSolid` (factors, sinks, checks) is also the
  base of `mechanics.photothermal.VibratingSolid`, which brings its own matrices. `HarmonicHeat` takes its matrices
  from `ThermalSystem`, after the steady solve: another assembly of the heat physics makes it refuse, build a new one.
- Mirror planes: the matrices are of the DRAWN part (whole rings of (r, z)), unlike the K/W of the networks, because a
  film space has the same measure. Fields are right as they are; watts and J/K need 2 per plane. `LumpedSolid` takes
  whole-device values and divides them.
- `surface` maps corner to corner and edge middle to edge middle. A linear film on a quadratic solid is refused: its
  heat enters at the corners only and the flow is 1 % off at any mesh size.
- `boundary` matrices are recognized by identity: build one per conductance and keep it, else every solve factorizes.
- `HarmonicHeat(solver, m)`: heat that runs around the axis at order m >= 1, on the matrices of an order-0 heat physics
  plus m^2 k / r^2, unknowns on the axis removed, measure 2 pi r at every order (as a film space). Ripples of high order
  are as shallow as r / m: `messages` with the temperatures of the waves judges the elements they warm.
- `strain_load` is the thermoelastic partner (N/K) of a vibration on the same mesh: any orders of heat and solid.
- `balance` adds up to the heat by construction (its sum is the residual of the solve): it does not test the matrices.
- The film's evaporation belongs to the film. A superfluid_heat_evaporation surface law on the same face would count it
  twice: model_check refuses it.
- k'(T) theta grad T is left out: 0.6 % where T varies by 0.8 % in the solid, 6 % where it varies by 7 % (silica glass
  at 0.5 K). `messages` warns above 1 %.

## Thermal noise (`thermal_noise.py`, features thermorefractive_noise / particle_noise, study thermal_noise)
- 'line_block' in mixed precision rejects very ill-conditioned shifts (low f on an insulated region). They are solved on
  a private SparseDirectSolver and counted as rejected_shifts.
- statistics 'quantum': x coth x goes on the assembled psd in `solve_noise_monitor`, never into the operator, which the
  monitors share. Every psd series takes it; variance, contributions, band_fraction and the band warning stay classical,
  because the zero-point part diverges in the f integral.
- `model.quantum_seam` is imported inside `quantum_statistics_weight`, so classical runs never load open_sol.quantum.
- A new noise operator key has no label the memory side can form (`_noise_operator_label`): its run-time items stay
  outside the shown steps, as for particle_noise.
- The elastic counterpart is brillouin_scattering (mechanics sub file "Spontaneous Brillouin"). Its psd is per sideband
  (2 psd = the one-sided spectrum), this one is one-sided. No model combines them into a Rayleigh-Brillouin spectrum.

## Optimization study (`core.fv_adjoint.DiffusionDesignMixin`, features of `model.definition_diffusion_design`)
- HeatPhysics (2D tensor, steady) designs k_xx / k_yy; mean objectives report T, p_norm the rise.
- What the adjoint does not cover is refused in `_design_refusal` (radiation, h(T), a current, transient mode, contact
  layers): a new nonlinear or per-face term joins it. k(T) and couplings never reach it, the study refuses them.

## Self-tests
- Heat cases are discrete FV identities: source-free 1D conduction is exact on any widths, a uniformly heated slab or
  parabola only on uniform widths (graded cases keep Q = 0, or polar Q = q0 / r_c^2). A cell-centred cosine is an
  eigenvector of the insulated operator.
- Constant-valued faces cannot impose a sloped boundary: k_xy tests write a linear T into `system.unknown2d` after the
  solve, or check that a uniform box stays uniform.
- Not covered by self-tests: illumination weightings, particle_noise, values of t on triangles. The phase-change front
  on triangles is an example (`stefan_melting_front_triangles`).
