# open_sol/coupling — conventions & gotchas

Sub file of the root `structure_conventions.md`: runner, coupling protocol, E13 source slots, transfers across meshes.
Per-topic notes (transform physics, cadence, self-tests) live in the CouplingType `description` in
`coupling/definitions*.py`, the transform module's header and the partner physics' sub file.

## Runner and couplings
- Cadence: dt_sync = min `dt_limit()`; a tick steps the solvers with `tick % every == 0` over every * dt_sync, moves
  the clock (`runner.t`, `tick`: couplings see the start time of the next steps), then applies the couplings on the
  runner-owned global tick (one added mid-run stays in phase): ticks every-1, 2 every-1, ... (just before a target
  with that every steps: the window-averaged Joule terms), or with `after_source_step` ticks 0, every, ... (right after
  a source with that every steps, else its targets lag one more interval). Creates take it from
  `index_terms.after_source_step(ctx, spec, every)`, never a stride test of their own; scripts pass it
  (`standard.thermo_optic` defaults True, right for every None).
- Trailing solvers: a transient solver (finite `dt_limit`) with every > 1 steps at the END of its window (after the
  pre-step couplings of that tick, so with that window's averaged Joule power, no one-window lag); its state is then
  the runner time. Its after_source_step couplings, and a TimeDependentUpdate on it (no source fields, same every),
  run right after its step (`_after_trailing`): the update still sees the start time of its next window.
  `_covered_tick` tracks what each one has stepped; `flush()` steps the partial window, and a clock reset
  (`Session.reset_run_records`) realigns it. Any trailing solver disables the hand-off.
- Runner hand-off: with every solver at stride 1 and an empty coupling schedule (time updates and dynamic materials are
  couplings) and at least one solver with `advance_ticks(n_ticks, t, dt_sync, stop_time) -> (ticks run, t)`, each
  solver in turn takes the whole `advance` chunk (`advance_uncoupled`; the others step tick by tick, `_step_ticks`;
  a different (ticks, t) between solvers raises). It must run exactly the tick loop (step(t, dt_sync) while fewer than
  n_ticks ran and t < stop_time, t += dt_sync per tick), so outputs and stop times land on the same ticks. Solvers
  without a coupling never read each other, so the order within a chunk does not change a result.
  `study._run_harmonic_pulse` uses `advance_uncoupled` for its stride-1 solvers too. elastic_waves and em_fdtd_ez / _hz
  have it (physics/acoustics, physics/em sub files).
- Initial transfer (opt-in, a true `initial_transfer` attribute: `CouplingTerm(initial_transfer=True)` of
  heat_currents_seebeck, mechanics `coupling.StrainTerm`, the writer of heat_magnetic_curie): a staggered one
  first transfers after tick 0's steps, so its target's initial state and first step miss the source (a thermocouple
  read 0 EMF for one step). With the flag, `advance` at tick 0 (a fresh run or after `Session.reset_run_records`;
  study and scripts alike) runs `_initial_transfers` before any step: quasi-static sources solved at t
  (`step(t, inf)`: one more solve and probe sample at t0 per run), transient sources read as they stand (their
  initial condition, never stepped), then `apply_now`. One-way: no reverse coupling runs before tick 0. Opt in only
  when every transient source type holds its initial condition in `state()` before its first step (heat does; a
  transient potential solver starts lazily in its first step) and the target takes a slot before it starts; a
  contributor term refuses the flag (raise).
- Semiconductor self-heating is a pair of couplings (`definitions_semiconductor.py`): semiconductor_heat_dissipation (a
  'sum' heat contributor read from `DriftDiffusionPhysics.heat_density`, not from a state field) and
  heat_semiconductor_temperature (heat T -> slot lattice_temperature). From time_stepping 'transient' each transfer
  takes the mean heat since the last one and empties it (one reader; `every` not below the heat's). Runaway raises in
  drift_diffusion above `maximum_temperature`. frequency_response refuses the dissipation one (it reads the solved
  physics).
- Heat of inelastic work (`definitions_inelastic_heat.py`): solid_heat_inelastic_work (both nonlinear solids -> heat,
  'sum') is a CouplingTerm that overrides `transfer_value`, because these solids have no state fields; it keeps the
  work and time of its last transfer itself: a mean power per window, so the work reaches heat whole whatever the
  strides (`every` not below the heat's). Another way for the history to change than a step (a restart, a remap of the
  mesh) must tell the term.
- Carriers of nonlinear optics (`definitions_two_photon.py`): em_semiconductor_two_photon_generation takes pairs from
  the fields (`nlfd.absorption.pair_generation_density`), never from an absorbed power: that also holds linear and
  free-carrier loss and counts one pair per photon, so em_semiconductor_generation refuses a two-photon absorber.
  semiconductor_em_free_carriers is a hook coupling into `nlfd.coupled_carriers`. Three things may model the same
  carriers in the light (chi3_medium free_carriers, plasma dispersion, a material following N / P) and each excludes it:
  a new one joins its validate. The feedback monitor sees V and e_abs, not N.
- `prepare`'s stride-cost `prepare_warnings` are warned only by `Simulation.run` (the model path validates strides).
  every * dt_sync above a solver's `dt_limit` follows its `long_step` (root "Solver contract"): the warnings of the
  implicit ones (`long_step_warnings`) reach the build log and summary, except where validation gave them (heat).
  The runner never calls `solver.prepare` / `finalize` (`Simulation.finalize` does: builder, first `run`).
- `flush()` (end of every time-dependent run, also after a cancel): the other couplings, the trailing solvers' partial
  window (em_heat_joule hands a transient target that window's power alone, a steady one the merged windows), the
  final `step(t, inf)` of the quasi-static physics, then the after_source_step couplings: their quasi-static targets
  are left dirty, not re-solved (`flushed_last(coupling)`: which these are). The term of the thermal strain and swelling
  couplings (mechanics `coupling.StrainTerm`) overrides its `flush` to have its quasi-static target end on the final
  value (mechanics sub file). Couplings that read this target and stand before the term in the model hand over its state
  from before that solve; nothing solves with it afterwards.
- Coupling protocol: the attributes `add_coupling` checks (+ optional `after_source_step`, default False); a relaxed
  stationary loop-back coupling also needs `transfer_value` / `write` on it or its `terms` (model/study.py).
- Change check (`coupling_term.state_revisions`): `apply` skips a transfer while the revisions of the physics it reads
  are unchanged since the last transfer (`apply_now` / `flush` stay unconditional). Sound only because every state
  change marks the solver dirty: a new solver must re-solve and count after a slot injection or a `materials_changed`
  of an array it reads, else readers keep stale data. A transform reading more than `source_field` declares those
  `(physics, field)` pairs as `CouplingTerm(also_reads=...)` (they join source_fields, loop-back detection and the
  check); reading the target's own state also sets `CouplingType.reads_target`.
- Backends: no rule of their own (validation refuses the cpu through the partners' `PhysicsType.backends`); buffers
  and transforms follow the root "Arrays, coordinates" rule. A partner method a transform calls (acoustics
  `elastic_strain` / `bound_charge`, the EM loss protocol) is that physics' port. Parity cases: `selftests_backend.py`.
- Slots: writer rule in the root file ("Source slot writers"); a state-dependent permittivity property on a written
  eps slot is an EM validation error (`definition_common`). Whether a slot keeps the array by reference (EM
  `ez_source` / `hz_source`, elastic_waves `heating_power`: then the coupling's buffer stays live until the next
  transfer) or copies it, and when coefficients rebuild: the target solver's `inject_source` docstring.
- EM loss protocol: the comment at the top of `definitions.py`. Each `take_absorbed_power()` resets an FDTD window, so
  a reader's every equals its target's (prepare warning) and a time-stepped source has one reader
  (`CouplingType.reads_absorbed_power`: validation error; the flag also counts as a q_accum reference in
  `definition_common._q_accum_referenced`).
- Not a coupling: a study-time read of another physics' solved field that becomes a complex load and readout weight
  (brillouin_scattering: per quadrature point, extra optical solves per scan position on the optics' kept factor,
  bound once per frequency_response after the background stage) is a feature plus a study hook (root "Physics
  definitions"; model sub file "Physics drives"). Slots carry real per-cell / per-element values on the runner's
  cadence, so such a drive cannot be one.
- Extension modules: each `coupling/definitions_<topic>.py` (discovered by `definitions.register`) returns early
  without its partners; order must not matter, so a check of another module's coupling type belongs in a template or
  selftest, not in register.
- Two-way piezo (`definitions_piezo.py`): one CouplingGroup charge term -> `_CoupledResolve` -> field terms, in that
  order (no lag); a 'sum' charge contributor would leave the group (SlotSum routing) and break the order. `writes()`
  declares only the E slots (charge_density is on the source physics), so `_two_way_issues` checks that writer itself.
- A loop through a physics that reads its source outside the couplings (`definitions_space_charge.py`): the returning
  term names the field it closes the loop on in `also_reads`, else the stationary study sees no cycle and solves once; its
  transform asks the source for the state of the latest solve (`traced`), as the read is lazy.

## Registered coupling types
- Each `definitions*.py` `register` registers its types only when their partner types are registered (its docstring
  says when); `api_reference.md` lists them with endpoints, slots and cross-mesh class (`mesh_transfer=`).
- A coupling (or template) whose partners come from another physics package registers here, never in a physics
  `register`, which sees only the packages before it in name order: `definitions_mechanics.py` (solid_em_strain_optic
  to every family-'em' type, em_solid_optical_force, the optomechanics templates of
  physics/mechanics/definition_optomechanics). A physics definition keeps only couplings with fixed endpoint names
  (heat_solid_thermal_strain in physics/mechanics/definition.py).
- Heat in flows: `definitions_heat_fluid.py` (fluid_heat_fluid_velocity, laminar_flow / fluid_flow_3d ->
  heat_fluid, mesh_transfer 'field' + partner_materials: the fluid cells on the heat mesh come from the painted
  viscosity; not across tetrahedra: no `tetrahedron_transfer`) and `definitions_buoyancy.py` (heat_flow_buoyancy, heat / heat_fluid ->
  the flow's overwriting body_force_* slots, one CouplingGroup of a term per axis). Together they are a stationary
  loop-back pair; selftests in `selftests_heat_fluid.py`.
- Hook couplings (`definitions_ale.py`: the moving-mesh couplings): the transform calls a method of its target
  (set_coupled_displacement / set_mesh_displacement / set_coupled_traction) and returns None, so nothing reaches
  inject_source; `writes()` still names one pseudo slot per hook so the one-overwriting-writer rule applies. Their
  endpoints are tuples (2D and 3D solids; the coefficient / general / weak form PDEs, electrostatics,
  electric_currents, electric_currents_ac / _transient and heat as deformed-mesh targets), registered when any accepted
  type is. Into electric_currents_transient the deformation is an initial transfer (it starts on the mesh of t0).
  electrostatic_solid_force reads the solid's `solid_elements`, set by its first assembly: validation requires the
  solid listed before the electrostatics (list = step order).
- Transient loss heat (`definitions_acdc.py`): magnetic_transient_heat_loss (planar) and
  magnetic_transient_3d_heat_loss share `_create_transient_loss` (the source's `take_loss_power`, one reader per
  source physics). `_transient_loss_issues` counts the readers per coupling type, so one physics of each type
  may have its own reader. currents_transient_heat_joule reads electric_currents_transient through the same port and
  transform (`TransientLossHeatSource`), but its create first calls the source's `enable_loss_window()` (the solver
  accumulates no window without a reader); a new window-averaged source either accumulates always or is enabled the
  same way, before its first step. magnetic_h_transient_heat_loss / _3d_heat_loss (the H-formulation types, source
  field q_loss) use the same create and transform; their windows accumulate always. They keep the air_resistivity
  loss (the heat is the dissipation loss_energy counts) but zero an infinite-element layer: window integral = gain of
  loss_energy / window length / window_mirror_factor, less the layer share. Like the A types they have no
  `tetrahedron_transfer` (3D: heat on the same tetrahedra). Pinned by `selftests_acdc_heat.py` (2D wire, 3D bar: DC
  transport current, I^2 R and loss_energy / duration). magnetic_h_ac_heat_loss / magnetic_h_ac_3d_heat_loss
  (magnetic_fields_h_ac / _h_ac_3d) copy the period-averaged q_loss as currents_ac_heat_joule copies q_joule (no
  window, any number of readers).
- Surface losses of the electric-currents sources (contact_layer films, current_shells) reach the Joule couplings
  only through q_joule and the transient loss window, deposited half in each element beside a facet by the source
  physics (potential sub file "Contact layers"): the Joule couplings copy q_joule and add no surface term of their
  own. Pinned by `currents_heat_joule_contact_stack` (`selftests_acdc_heat.py`: per-block heat integrals, DC / AC /
  transient).
- AC induction heat (magnetic_heat_induction, magnetic_3d_heat_induction): q_eddy + q_magnetic plus the source's
  `surface_loss_density()` port (thin-layer / impedance-boundary loss put into the elements beside the edges / faces,
  W/m^3; None without such features): heat takes only volume sources, so surface losses are deposited in the adjacent
  element layer, its integral = the `<feature>_loss` scalars (not in eddy_loss: no double count). A new AC source
  type for these couplings must have the port (the tensor grid returns None).
- 3D Lorentz force (`definitions_magnetic3d.py`): magnetic_solid_lorentz_force_3d, magnetostatics_3d /
  magnetic_fields_ac_3d / magnetic_fields_transient_3d -> solid_mechanics_3d body_force_x / _y / _z, one CouplingGroup
  of three 'sum' terms (other body-force contributors add) with mesh_transfer 'value'. The transform
  (`physics/magnetic/couplings3d.LorentzForceDensity3D`) reads the source's `lorentz_force_density()`
  (`model.solver_hooks.LorentzForceSolver`; a source without it raises TypeError), cached per `n_solves`.

- Magneto-elastic (`definitions_magnetoelastic.py`, transforms and rules in the `physics/magnetic/magnetoelastic.py`
  header): magnetic_solid_maxwell_force / _3d ('sum' body_force_*, mesh_transfer 'value'; the total force, so a
  Lorentz coupling of the same pair is a validation error) read B / H from the `MagneticStressSolver` hook first (2 or
  3 components; magnetic_fields_ac on both meshes, magnetic_fields_transient, the 3D AC / transient types,
  magnetostatics_3d on tetrahedra), else the source's `fields` B_x / H_x (magnetostatics on both meshes,
  magnetostatics_3d on the tensor grid), else TypeError; H is always the solver's own
  constitutive H, never rebuilt from mu_dc here; the face scheme (`core.maxwell_stress`, shared with the electric
  force) is conservative (body totals = the vacuum stress over its outer faces), a change to the face rule must keep
  that. magnetic_solid_magnetostriction and
  solid_magnetic_stress_permeability are same-mesh material writers (coupling protocol objects writing MaterialGrid
  arrays under a mask, base values read at the first write, the target's materials_changed told): the solid's
  initial_stress_* arrays come from `CouplingType.target_material_arrays` (allocated by
  `meshing.optional_material_arrays` whenever such a coupling targets the type). Self-tests:
  `physics/magnetic/selftests_magnetoelastic.py` (every source type and mesh kind; a new magnetic source type needs
  its runs there). Transients: the writers follow `state_revisions` (n_steps), the Maxwell density the source's
  n_solves / (n_steps, time); a quasi-static solid re-solves at its next step and in the final flush.
- Magnetic forces on thin structures (`definitions_magnetic_structures.py`, equations and neglects in its header):
  plate, shell and membrane are 2D types whose mesh is the plan of the sheet, so only the 2D fields can feed them:
  currents_sheet_lorentz_force (K x B of the in-plane film current) and magnetic_shell_maxwell_force (the in-plane force
  of a z-invariant field x thickness). They act on different current components (J_xy, J_z), so both may sum into one
  shell; a further source of the normal force must exclude J_xy x B. The values are per area of the drawn mesh in global
  axes (the slot rule of `plate_shell_dynamics.CoupledLoads`), computed on the source mesh and moved by mesh_transfer
  'value'. A mirror plane of the structure is only valid when J x B is mirrored there (`_mirror_issues`: voltage-held or
  insulated face against the direction of B): a new source field needs its own rule. A shell with patch features does
  not lie in the drawn plane: refused by both (`_placed_issues`, `_refuse_placed`). Whether the force drives a
  frequency_response or prestresses is the shell's `constant_coupled_loads` (physics/mechanics). Self-test:
  `selftests_magnetic_structures.py`.
- Magneto-elastic law (`definitions_magnetoelastic_law.py`; law `physics/magnetic/magnetoelastic_law.py`, writers
  `physics/magnetic/magnetoelastic_writers.py`, rules in their headers): magnetic_solid_magnetoelastic and
  solid_magnetic_magnetoelastic are the two directions of ONE energy (same law values on a pair, else a
  model_check refusal in validation), static only (magnetostatics / magnetostatics_3d with a FEM solid on one mesh). Their transfer values
  are host float64 arrays (n_properties, n_masked), not dicts: the stationary loop's `_RelaxedTransfer` /
  `_LoopBackMixer` act on arrays (the older writers' dict values only work at relaxation 1 without Anderson). The
  backward writer reads its target's own B (`reads_target`, B_abs in its source_fields), so it is a loop-back in any
  physics order. Not beside the older writer of the same arrays (validation error).
- Curie (`definitions_curie.py`; law and writer `physics/magnetic/curie.py`, rules in the magnetic sub file):
  heat_magnetic_curie (heat -> the six A / scalar-potential magnetic types, same mesh, element T) is a material
  writer like the magneto-elastic law ones: host float64 (n_properties, n_items) transfer values (relaxed /
  Anderson-mixed in a stationary loop with loss -> heat couplings), the Curie arrays and `magnetization_scale`
  allocated through `target_material_arrays`.
  At most one per target and not beside another writer of mu_dc / remanence (validation error). Initial transfer: the
  built arrays hold at T_ref, and every magnetic step before the first cadenced transfer would run at them.
  `CouplingType.rewrites_materials` (set here) makes `definition_helpers.material_follows_state` true for the target,
  so its estimators count the rebuilds / refactorisations a writer causes; a new material writer should set it.
  A writer that reads arrays once (reference values, a law's stiffness) lists them in
  `CouplingType.kept_material_arrays` (Curie, magnetostriction, Villari, magneto-elastic law): a swept property setting
  one refuses `reuse_build` (`model_check` 'warning': one build per value), since a repaint reaches the solvers, not the
  writer's kept values. A writer that leaves materials without some property alone names it in
  `CouplingType.kept_arrays_property` (Curie: curie_temperature), so those are not refused.
  Self-tests: `physics/magnetic/selftests_curie.py` (registered here; cases in the magnetic sub file "Curie law").
- Thermoelectric (`definitions_thermoelectric.py`, weak forms in its header): heat_currents_seebeck (heat ->
  electric_currents 'temperature_gradient', allocates the `seebeck` array through `target_material_arrays`: no
  material property triggers it) and currents_heat_peltier (electric_currents -> heat 'thermoelectric_flux'). Both
  slots are one float32 (d, n_elements) array, so they are same-mesh only (`mesh_transfer` None; `field_dofs` would
  call them P0 scalars) and element meshes only (validation error on tensor meshes); the stationary loop relaxes /
  mixes them like any array. Peltier without Seebeck on the pair is an error (Kelvin: one S, and only the Seebeck
  coupling allocates it). The Seebeck part of J . E lives in q_joule (currents_heat_joule), the S T J flux in the
  Peltier slot: dropping either breaks the junction balance. electric_currents_transient too (explicitly staggered:
  the Peltier source is a dt-weighted S J_cond window enabled by its create, one reader per source; the Joule partner
  is currents_transient_heat_joule, picked per source type by `_validate_peltier`); not electric_currents_ac (a
  static drive has no phasor). heat_currents_seebeck is an initial transfer (runner bullet above): the currents' t0
  state and first step carry heat's start grad T; currents -> heat stays one step behind at t0.
  Self-test `selftests_thermoelectric.py` (tetrahedra: open-circuit EMF and driven Peltier / cooling totals of a
  couple, exact on P1 with held junctions on mesh planes); triangles by the examples
  `multiphysics/analytic_thermocouple_emf` and `analytic_peltier_cooler(_transient)`; tensor meshes are refused.
- Pyroelectric (`definitions_pyroelectric.py`; rules in `physics/potential/pyroelectric.py`): heat -> electrostatics /
  electric_currents_transient 'temperature_rise', one value per element, same element mesh, initial transfer (heat's
  start state is the screened state of the transient). It hands over host float64 `system.centroid_values()`, not
  `temperature_rise()` (float32 T - T0). Self-tests `selftests_pyroelectric.py` (also the piezoelectric solids).
- One-way couplings that hand values over element by element share the endpoint rules `definitions.one_mesh_issues`.
- Moisture (`definitions_moisture.py`): heat -> moisture_transport 'temperature' (absolute T per element, initial
  transfer) and moisture -> solids 'swelling_strain' (`solver.swelling_strain()` = beta C, added to alpha dT). Same
  element mesh; no piezoelectric solid. The swelling term is mechanics' `coupling.StrainTerm`, as the thermal strain;
  its initial transfer never solves the moisture (transient in every run that has one). Self-tests
  `selftests_moisture.py` and, in time, mechanics `selftests_thermal_timing.py`.
- Electromigration (`definitions_migration.py`): electric_currents -> 'electric_field' (d, n), heat ->
  'temperature_state' (T and grad T, (1 + d, n)), linear solids -> 'initial_stress' (mean normal stress, once: the
  transform returns None after the first time step). Same element mesh, initial transfers, one-way; a solid that is
  itself coupled is refused in a time_dependent study (it is read before its couplings act). `selftests_migration.py`.
- Dissolved species (`definitions_species.py`): laminar_flow -> species_transport 'velocity' (heat_fluid's
  `FluidVelocity` transform, across meshes), electrostatics / electric_currents -> 'potential' (V at the mesh nodes from
  `nodal_field()`; split nodes are refused, an element mean would lose the exact Boltzmann state) and electric_currents
  -> 'electrode_current' ((n_edges,), `electrode_profile` per electrode reaction, NaN elsewhere so that a flux feature
  beside the electrodes raises). The last two: one triangle mesh, initial transfers in time_dependent runs, one-way.
  Self-test `selftests_species.py`; examples `multiphysics/species_*`.
- solid_superfluid_motion (`definitions_superfluid_motion.py`): solid_mechanics (axisymmetric) / solid_mechanics_3d -> the film
  types of the same body, joint modes. No slot and no transfer: `create` calls `follow_solid` on the film and returns a
  `JointModes` entry whose `apply` raises; the eigen studies do the rest (`CouplingType.joint_modes`). With light both physics
  need an optomechanical_coupling to the same optical mode; `STILL_FEATURES` lists what a film on a vibrating solid may
  have (with `corner_helium`, also with light).
  One film per solid (two would each see it without the other's helium and count its modes twice).
- Superfluid films (`definitions_superfluid.py`): heat -> the superfluid film types 'temperature' ((n_points + n_edges,),
  host float64: `nodal_field()` spread over nodes and edges, NaN where nothing conducts or an interface splits the node),
  because a film lies on edges or faces, where an element mean is not its trace. One element mesh, steady. Film -> heat
  (`superfluid_heat_evaporation`): `create` hands the heat solver a law q(T) (`attach_surface_law`), the transfer itself
  only carries the chemical potential per film part; one film per heat physics. An explicit flux would not
  converge: q is exponential in T. A new coupling of this kind goes into `heat.surface_law.SURFACE_LAW_COUPLINGS`.
  `one_mesh_issues` does not fit: the axisymmetric film type has no `geometry` setting. Self-test
  `selftests_superfluid.py`.
- Electrostriction (`definitions_electrostriction.py`; law and stress convention in
  `physics/potential/electrostriction.py`): a material writer of the solid's initial_stress_* like magnetostriction,
  with array transfer values (relaxable). Every writer of initial_stress_* keeps the base values it read first, so two
  on the same elements lose one contribution: a new one goes into `_INITIAL_STRESS_WRITERS` there. Real static or
  time-stepped fields only; no ac source.
- Piezoresistive (`definitions_piezoresistive.py`; law, transform and conductivity in
  `physics/potential/piezoresistive.py`): solid_currents_piezoresistive (solid_mechanics / _3d -> electric_currents
  'resistivity_change', one float32 (6, n_elements) Voigt slot: same-mesh, element meshes only, like the
  thermoelectric slots). The transform computes Delta itself from the solid's stress_* / strain_* and the target's
  pi_11 / pi_12 / pi_44 / gauge_factor arrays (allocated through `target_material_arrays`, no trigger property), so
  the currents solver only knows "a resistivity change": it re-assembles sigma (I + Delta)^-1 and re-factorises per
  transfer. The crystal rotation is a coupling param (one wafer orientation per target); several targets of one
  solid each get their own coupling. Those arrays are read at transfer time only: a field-dependent pi changes the
  conductivity at the next solid solve, not on its own `materials_changed`. A cubic law on an axisymmetric pair is a
  model_check refusal, here and in the magneto-elastic law: validation gives only the error
  (`build_refusal_issues`), the transform / writer reports the overridden run. One-way; targets electric_currents,
  _ac (static strain, admittivity tensor) and _transient (per-axis sigma made a tensor by
  `piezoresistive.strained_conductivity`: the pi arrays are allocated only on a type whose optional schema lists them).
- Hall field (`definitions_hall.py`; law in `physics/potential/hall.py`): magnetic_currents_hall (magnetostatics,
  axisymmetric on triangles / magnetostatics_3d on tetrahedra -> electric_currents 'flux_density', float32 (3,
  n_elements) in the axes of `hall.py`), same mesh, element meshes only, one-way. The slot is stored for every
  element but acts only in hall_effect domains; each transfer re-assembles and refactorises. Planar magnetostatics
  is refused: its B lies in the drawing plane.
- Conduction through a 3D contact (`definitions_contact_conduction.py`; law, signs and the runner coupling in
  `physics/mechanics/contact_conduction.py`): solid_heat_contact / solid_currents_contact (nonlinear_solid_3d -> heat /
  electric_currents on the same tetrahedra) hand a contact_pair's points to the target as a `fem.surface_links` term.
  A hook coupling: `transfer_value` writes `target.system.set_link` and returns None, so nothing is relaxed or mixed;
  one coupling per pair and target through the pseudo slot `contact_slot`. The target's create must call
  `announce_contact_links`, else its finalize refuses a body held through the contact alone. Stationary: the solid is
  listed before the target (validated). time_dependent: `initial_transfer` hands over the drawn state (pressure 0),
  then every step uses the pressure of the previous one. The drawn clearance must not conduct in the target (checked
  on the elements beside the paired faces at each transfer).
- Stress effects in semiconductors (`definitions_semiconductor_stress.py`; laws, signs and transforms in
  `physics/semiconductor/stress_effects.py`): solid_semiconductor_stress (solid_mechanics -> drift_diffusion, one planar
  triangle mesh) is one CouplingGroup of up to three slots behind switches, so they share one crystal orientation. The
  strain is C^-1 sigma of the solid's stress outputs with its `_stiffness` of the last assembly, not the strain_*
  outputs: a misfit given as initial_stress_* counts, free thermal expansion does not. A solid whose stress is not
  C : strain (piezoelectric, nonlinear_solid) must stay refused. The material constants have no default (NaN = unset;
  validation and the transform both refuse a missing one). The group sets `initial_transfer` itself (a group has no such
  argument). A new effect is a transform class plus an entry of `_EFFECTS`. Self-test
  `selftests_semiconductor_stress.py`; not covered: a mobility tensor with an off-diagonal part, transients,
  frequency_response, mirror planes in a run.
- Inductionless MHD (`definitions_mhd.py`, model and staggered scheme in its header; solver side
  `physics/potential/mhd.py`): flow_currents_motional_emf (laminar_flow / fluid_flow_3d -> electric_currents
  'motional_drive', one float32 slot of u x B rows and B rows, (6, nx, ny) on 2D tensor meshes, (6, n_elements) on
  triangles / tetrahedra, so the force side needs no B) and currents_flow_lorentz_force (the currents'
  lorentz_force_x / _y (/ _z) -> the flow's body_force_* as 'sum' contributors: heat_flow_buoyancy overwrites the
  same slots, so the two cannot share a flow).
  2D: one tensor mesh for flow / currents / magnetostatics (`_planar_tensor_issues`), or the currents (and a planar
  magnetostatics) on one triangle mesh beside the flow's tensor grid (`_triangle_issues`: no mirror planes; both z
  circuits): the same 'field' / 'value' transfers as 3D, u_x / u_y moved, u x B built per element in
  `MotionalDriveTriangles` (MotionalDrive3D with `planar`), lorentz_force_x / _y moved back conservatively.
  Axisymmetric is refused on every path (laminar_flow has no (r, z) form). 3D: fluid_flow_3d on its
  tensor grid, electric_currents on tetrahedra, magnetostatics_3d (optional) on the currents' mesh; the EMF type is
  mesh_transfer 'field' + partner_materials (the painted viscosity > 0 masks u x B to the fluid, rho / viscosity feed
  the braking-rate check), u_x / u_y / u_z are moved separately (scalar views only) and the motional term is built
  per element in `MotionalDrive3D`; the force type is 'value' conservative (totals kept on the flow grid). Both carry
  `tetrahedron_transfer`. 3D refuses (`_three_d_issues`): out_of_plane_circuit 'shorted' (2D only; 'open' is the
  inert default), model mirror planes, currents not on tetrahedra, a flow other than fluid_flow_3d. The EMF type's
  `target_scalar_outputs` (MHD_SCALARS) is how a coupling adds '<target>_<scalar>' names to `scalar_output_names`;
  the scalars only exist after enable_motional_emf (create). The stationary loop's Picard gain is ~(2 Ha / pi)^2:
  diverges above Ha ~ 1.5 without anderson_depth (validation warning); the time-dependent explicit force is refused (model_check, at run
  time) on 2 every dt_lbm sigma B^2 / rho > 1 (element meshes: per element, fluid elements only). Selftest `selftests_mhd.py`
  (2D Hartmann flow, tensor); triangles by `examples/multiphysics/analytic_mhd_hartmann_flow_triangles.json`, 3D by
  `examples/multiphysics/analytic_mhd_hartmann_duct_3d.json`.

## Couplings across meshes
- `CouplingType.mesh_transfer` / `value_kind` / `partner_materials` (comments in model/schema.py): 'field' transforms
  run on the target mesh and see the source as a `TransferredPhysics` (one view per physics shared by every term of a
  coupling: builder `shared_views`); 'value' transforms run on the source mesh (create gets that mesh's ctx: buffers
  are source-shaped) and `transfer_value` moves the result into the persistent target-shaped `_moved`. Buffers,
  SlotSum, relaxation and `write` are unchanged; the change check stays on the real solvers;
  `DynamicMaterialUpdate(notify=)` limits materials_changed to its mesh. With source fields it also calls the optional
  solver hooks `note_state_material(name, arrays, mask)` (after materials_changed) and, at the flush,
  `judge_final_material()`: a time-stepping solver reports there how far the value of a step lagged.
  `FieldLawInputs` takes the place of a DynamicMaterialUpdate for a coefficient of the target's own |E|: it writes the
  law's other inputs, never the material arrays. Views are
  shared build-wide per (transfer, side) (`BuildContext.transfer_views`; dynamic material updates reading another
  mesh use the same views), so a field several couplings read is interpolated once per source revision
  into one buffer: a transform must never hand a view's array itself to a slot that keeps it by reference (another
  reader's refresh would rewrite it).
- Tetrahedra across meshes are opt-in per type (`CouplingType.tetrahedron_transfer`; validate refuses the others):
  set it only after the type's transforms ran on per-element arrays moved to / from a 3D tensor grid (shapes
  (n_elements,) vs (nx, ny, nz); `TransferredPhysics` moves arrays of ndim >= the transfer's `source_ndim`: 3 for a
  3D tensor source, 1 for tetrahedra, so a (d, n_elements) state array raises there). The memory estimate of these
  matrices: `meshing._tetrahedron_transfer_entries` (overlap pairs of a conservative one: uncalibrated).
- A field that jumps at material interfaces (E, strain) must not go through the builder's transfer, which interpolates
  across them. electrostatics_em_pockels shows the way: `fem.material_transfer` (mean over the source cells of the
  target cell's own material; labels = `ctx.material_index` in 3D boxes, else the region masks), read by a
  `material_field.MaterialFieldView` whose `on_cells` runs the one-mesh transform on the cells of those materials only,
  in `MaterialFieldTerm`s (`index_contributor(term_class=)`) that drop the builder's transfer. The view's
  `domain.materials` is read-only and holds those cells only: whatever records into the MaterialGrid goes into `prepare`.

## Additive source slots (E13, `slot_sum.py`)
- Contributor API (no builder or validate change): (1) the transform returns the slot's full-grid (nx, ny), 3D (nx,
  ny, nz) or per-element (n_elements,) array (shape from `ctx.domain.materials.shape`; float32 or castable; None =
  keep the last value): 'sum' = the slot's own quantity, 'index' = dn of the slot's permittivity component; (2)
  `create` returns `CouplingTerm(..., contribution='sum' | 'index')` or a `CouplingGroup` of them (one per slot) with
  `after_source_step(ctx, spec, every)`; an index coupling returns `index_terms.index_contributor`; (3) the
  CouplingType sets `writes=` (`writes_index_slots`, `writes_index_and_off_diagonal_slots`, `writes_heat_source`, or
  its own `{slot: kind}` matching the terms). Validate callbacks look endpoints up with `index_terms.physics_and_type`.
- Mixed phases on one slot with a contributor reading `slot_sum.LOSS_FIELDS` (em_heat_joule beside
  magnetic_heat_induction at equal stride) raise in `SlotSum.add` at build; model.validate does not see it yet.
  Remedy: give the after-source contributor's source an every other than the coupling's.
- 'index' eps is written over a scratch buffer (one contributor: its own buffer, `buffer_writes` telling whether it
  already holds eps; several: the sum buffer), so every index slot's `inject_source` copies its value (all do) and
  no code reads a lone index contributor's `buffer` as dn; contributors join a slot before its first transfer
  (`SlotSum.add` raises after).
- Index slots = `index_reference.INDEX_SLOTS` (`<array>_update` of eps_r / eps_xx / eps_yy): a family-'em' type takes
  every index coupling (thermo-optic, Pockels, plasma dispersion, strain-optic, acousto-optic) through them.
- solid_em_strain_optic_3d (`definitions_strain_optic3d.py`) is the one coupling with off-diagonal changes in 3D: on a
  tetrahedral em_fdfd_3d and on em_fdtd_3d it adds 'sum' terms into `fem_tensor3d.SHEAR_SHIFT_SLOTS` after its 'index'
  terms (they read the n0 those record; no entry in the type's `source_slots`). What a target leaves out (all of it on a
  diagonal target, with keep_shear off or under `EMPhysics3D.coupled_shear_obstacle`; the `uncoupled_shear_cells` of
  em_fdtd_3d else) is measured per transfer. It moves strain itself, cell to cell (`strain_optic3d.map_cells`,
  never the interpolated view, which would smear it across material interfaces), so its transforms ignore `src`.
- Every other index coupling into a 3D EM target (em_fdtd_3d, em_fdfd_3d, em_eme_3d) writes xx, yy, zz
  and drops the yz / xz / xy changes, with a warning when a crystal has them (`crystal_off_diagonal_issues`: 'full'
  entries for Pockels). An index coupling whose three shifts differ on an isotropic material needs
  `target_material_arrays=('eps_xx', 'eps_yy')` (Pockels), since em_fdtd_3d allocates them on demand.
- Pockels: `field_component` picks the field of r / r_ii only; tensor columns always use every component the source
  has. `pockels._pockels_z_index_shift` adds the third column on top, so 2D runs keep their kernels and results.
- They rewrite the background permittivity, never a pole. n0 counts the real chi(omega) of undamped poles (gamma 0, the
  `*_dispersive` library entries) on targets with `counts_undamped_poles` (frequency domain; same flag on the
  PhysicsType and the solver class, compared by the builder): the slot then gets background + (n0 + dn)^2 - n0^2. n0
  belongs to one omega: SlotSum records it again and re-transfers when the target's omega changed (`apply`), and a study
  loop calling `solve_harmonic` calls `runner.follow_omega` first. The mode solves at omega +- h of a group index and
  the harmonics of one solve keep that n0.
- For damped poles, FDTD targets and em_fdfd_nonlinear (several omegas on one eps array) n0 is the background's, several
  times too small a shift where that is small: every index coupling, and any coupling that reads eps_r as the
  permittivity, warns in its validate callback (`definitions.dispersive_background_issues`, index couplings pass
  target_type).
- Reference index n0 (`physics/em/index_reference.py`): transforms read it through `reference_index` /
  `in_plane_reference_indices` (raise when unrecorded), never compute their own: an 'index' SlotSum records it right
  before its first transfer (the array's only writer, so still unperturbed), heat records every component at prepare /
  finalize.
