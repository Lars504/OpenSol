# open_sol/coupling — conventions & gotchas

Read the first two sections always, then those that name what you touch (`grep '^#'`). What a coupling type does is in
its `description` and the header of `definitions_<topic>.py`; its law is in the header of the physics module named
there. Root rules: structure_conventions.md "Physics definitions" (source slot writers, material writers), "Import
rules".

## Runner and couplings (`runner.py`, `coupling_term.py`, `material_update.py`)
- Cadence: a tick steps the solvers, moves the clock, then applies the couplings on the runner's global tick, so a
  coupling sees the start time of the next steps. Default: just before a target of the same every steps (window-averaged
  Joule terms). With `after_source_step`: right after the source, else its targets lag one more interval.
- Creates take the cadence from `index_terms.after_source_step`, never from a stride test of their own. Scripts pass it
  themselves.
- Trailing solvers: a transient solver with every > 1 steps at the END of its window, after the couplings that fill it,
  so its state is at the runner time. Its after_source_step couplings and time updates follow right after. One trailing
  solver disables the hand-off.
- Driven solvers trail at every stride (`runner._driven_names`): a time-stepping solver that lists a slot in
  `rate_slots` (heat, carriers) while a coupling without `initial_transfer` fills it from another physics. Each step
  then has the rate of its own interval, the first one too, and a source solves no more often than without. Only a mean
  loss that goes over less often than the target steps comes one transfer late (a warning). Every coupling that reads
  such a solver follows its step, and so does an expression of t into it, which reads the clock as the start of the
  next step. `runner._couplings_in_tick` makes the whole order; `tick_order` and the tick loop only read it.
- Several driven solvers step one after the other, a rate first at the solver that makes the next one: light -> carriers
  -> heat (`runner._driven_groups`), whatever their order in the model; `flush` keeps that order. States between them (a
  temperature back to the carriers, the carriers' index and absorption back to the light) go over after these steps: the
  light of a step is that of the carriers at its start, the carriers take that light.
- A solver that solves for its start state leaves out what its `driven_slots` hold (set by the runner): a light that
  comes on with the run does not start from its own steady state. The slot may still hold the last run of a sweep.
- Runner hand-off: without couplings and with every stride 1, a solver with `advance_ticks(n_ticks, t, dt_sync,
  stop_time) -> (ticks run, t)` takes whole chunks. It must run exactly the tick loop (t += dt_sync per tick, while t <
  stop_time), else outputs and stop times land on other ticks. Time updates and dynamic materials are couplings here.
  `study._run_harmonic_pulse` hands off too. A feature that links two physics (structure_coupling,
  electrostatic_transducer) is no coupling: solvers without `advance_ticks` therefore share one tick loop, and a solver
  with it must have no such link.
- Start of a run (`runner.start`, called by every time-dependent run before tick 0): in the order of what they read,
  the physics solve or make their initial state (`PhysicsSolver.solve_start`), then pass it on. Transferred there:
  - couplings with `initial_transfer=True` (also as contributors of a SlotSum), index terms, material updates;
  - into a quasi-static target every coupling but a loss averaged over a transient source's steps (`LOSS_FIELDS`).
- Without it a staggered coupling first transfers after the steps of tick 0, so a transient target's start state and
  first step miss the source. Set `initial_transfer` on every coupling whose value is known from the source's initial
  state, if the target takes the slot before it starts: also a force on a solid, film or flow with inertia, whose first
  step else misses it. Not for a heat, loss or generation over a step: it goes into a slot of the target's `rate_slots`.
  A CouplingGroup has no such argument: set the attribute, or the argument of its terms where a SlotSum takes them.
- The start solves a quasi-static physics only where a start transfer or the snapshot at t0 reads it.
- A solver with `starts_steady` (heat, setting `initial_state` 'static_equilibrium': its `step(t, inf)` is the steady
  solve) counts as a quasi-static target there. A study solves these starters first, with every quasi-static physics
  and coupling that reaches them (`runner.steady_start_system`, `study._solve_steady_start`), as a stationary study
  does; a script's `advance` makes one pass and warns about loops.
- After a steady start the clock still reads t0 while the values of t are those just after it: whatever evaluates an
  expression of t reads `runner.value_time`, never `runner.t`. So `where(t > 0, after, before)` starts from `before`
  and acts from the first step. A coupling that reads t sets `time_dependent = True` and has `value_at(time, physics)`,
  which a study compares around the start to warn of `t >= 0` (`study._warn_start_jumps`).
- `flush()` ends a time-dependent run, also after a cancel. The after_source_step couplings go last and leave their
  quasi-static targets dirty, not re-solved. Only the thermal strain and swelling term (mechanics `coupling.StrainTerm`)
  solves its target again; couplings that read this target and stand before the term in the model hand over the state
  from before that solve.
- Change check: `apply` skips a transfer while the `state_revisions` of the physics it reads are unchanged. This is
  sound only because every state change counts: a new solver must re-solve and count after a slot injection or a
  `materials_changed` of an array it reads, else readers keep stale data silently.
- A transform that reads more than `source_field` declares it in `CouplingTerm(also_reads=...)`; one that reads the
  target's own state also sets `CouplingType.reads_target`. Loop-back detection and the change check use both.
- A loop through a physics that reads its source outside the couplings (`definitions_space_charge.py`): the returning
  term names the field that closes the loop in `also_reads`, else the stationary study sees no cycle and solves once.
  Its transform asks the source for the state of the latest solve (`traced`), because that read is lazy.
- A stationary loop-back coupling needs `transfer_value` and `write` on it or its `terms` (model/study.py), and its
  values must be arrays: relaxation and the Anderson mixer act on arrays. The dict values of magnetostriction and the
  Villari writer work only at relaxation 1 without Anderson.
- The convergence monitor of that loop compares the primary output field of each physics only: with the free-carrier
  feedback it sees V and e_abs, not N.
- Another step length during a run is `runner.change_step`, never a solver's `set_time_step` alone: it scales every
  physics alike, so the strides stay, and only at a multiple of `common_ticks`, where no window of an averaging coupling
  is half full. What a coupling caches per dt must follow `dt_sync`.
- Threshold switches (`threshold_switch.py`): with `runner.switching` set, that object runs the ticks. It takes steps
  back by the solver hooks `repeat_refusal` / `step_state` / `restore_step`; one physics that steps in time without
  them, or with every > 1, makes every switch act at the end of a common step, with a warning. In located mode the
  couplings and the quasi-static physics follow at the end of each part of a step, so nothing lags.
- A stepped physics with `follows_inputs` steps last, after the couplings that feed it: otherwise its answer to a step
  does not depend on the length of the step, and the search for the moment finds nothing. A coupling that counts
  across steps (`MeanInelasticPower`) needs `step_state` / `restore_step` as well (`_recorders`).
- What a step says is held back until it stays (`StepMessages`: ModelCheck reports, `runtime_warnings` lists, counts of
  unconverged solves). A solver that tells something another way needs a line there. Work counters count every repeat.
- A value that jumps has no moment within MOMENT_TOLERANCE of its level: the bracket is halved instead, to the same
  share of the step or for MAX_RETAKES repeats, and its later end is used.
- The order of a tick is stated once more in `runner.tick_order` for `loop_delays.py`, which counts how long news goes
  round a loop: a change of the schedule goes into both. A term whose transfer solves its target sets `solves_target`.
- Run times: `LoopTimes` opens the spans of the tick loop. On the gpu below level 'split' solvers that step nearly every
  tick share the step `loop:<a>+<b>` and their couplings stay in it: a wait per tick would change what is measured.
- The runner never calls `solver.prepare` / `finalize`: `Simulation.finalize` does.
- The stride-cost warnings of `prepare` reach scripts only (`Simulation.run`); the model path validates strides.
- Backends: couplings have no rule of their own. A partner method that a transform calls (acoustics `elastic_strain`,
  the EM loss protocol) is that physics' port. Parity cases: `selftests_backend.py`.
- Slots: whether a slot keeps the array by reference (EM `ez_source` / `hz_source`, elastic_waves `heating_power`: the
  coupling's buffer stays live until the next transfer) or copies it, and when coefficients rebuild, is in the target's
  `inject_source` docstring.
- EM loss protocol: comment at the top of `definitions.py`. Each `take_absorbed_power()` resets an FDTD window, so a
  reader's every equals its target's and a time-stepped source has one reader. Such a type sets
  `CouplingType.reads_absorbed_power`; the flag also makes the EM solver keep q_accum.
- Not a coupling: a study-time read of another physics' solved field that becomes a complex load (brillouin_scattering,
  per quadrature point) is a feature plus a study hook (root "Physics definitions", model sub file "Physics drives").
  Slots carry real values per cell or element on the runner's cadence.

## Adding a coupling type (`definitions*.py`)
- `definitions.register` finds each `definitions_<topic>.py` by name; its `register` returns early without its partners.
  The order must not matter, so a check of another module's coupling type belongs in a selftest.
- A coupling with partners from another physics package registers here (root "Import rules"); a physics
  definition keeps only couplings with fixed endpoint names.
- Couplings that hand over values element by element on one mesh share `definitions.one_mesh_issues`. The superfluid
  ones keep checks of their own (`definitions_superfluid._pair_issues`, `definitions_superfluid_motion`): a new shared
  rule goes there too.
- A (d, n_elements) slot (thermoelectric: (d + 1, d, n_elements) between quadratic solutions; piezoresistive, Hall) is
  same-mesh only: `mesh_transfer` stays None, because `field_dofs` would take it for a P0 scalar.
- Hook couplings (`definitions_ale.py`, contact conduction, free carriers of two-photon absorption): the transform calls
  a method of the target and returns None. `writes()` still names one pseudo slot per hook, so that the one-writer rule
  holds. Nothing of theirs is relaxed or mixed.
- A new material writer goes through these CouplingType fields (comments in model/schema.py):
  - `target_material_arrays` (allocates the arrays it writes);
  - `rewrites_materials`, else the estimators miss the rebuilds it causes;
  - `kept_material_arrays` for arrays it reads once, else a reused sweep silently keeps the first value;
  - `kept_arrays_property`, the property without which it leaves a material alone.
- Every writer of initial_stress_* keeps the base values it read first, so two on the same elements lose one
  contribution. A new one joins `_INITIAL_STRESS_WRITERS` (`definitions_electrostriction.py`), which validation reads.
- A window-averaged source either accumulates always or is enabled in the coupling's create, before its first step
  (`enable_loss_window`, `enable_seebeck_flux_window`). One reader per source: each transfer restarts the window.

## Heat sources (definitions_acdc.py, _thermoelectric, _inelastic_heat, _semiconductor, _two_photon, _superfluid)
- AC induction heat (magnetic_heat_induction, magnetic_3d_heat_induction) is q_eddy + q_magnetic plus the source's
  `surface_loss_density()`: thin-layer and impedance-boundary loss put into the elements beside the faces, not in
  eddy_loss. A new AC source type must have this port (the tensor grid returns None).
- The loss couplings of types with stranded coils take `definitions_magnetic.WINDING_LOSS_PARAM` (default on) and
  `winding_loss_issues`, which warns of a heat_source on the same coil: its loss would count twice.
- Surface losses of the electric-currents sources (contact_layer films, current_shells) reach the Joule couplings only
  through q_joule and the loss window. The source puts half into each element beside a facet (potential sub file
  "Contact layers"), so a Joule coupling adds no surface term of its own.
- Transient magnetic losses: the integral of a window is the gain of loss_energy / window length / window_mirror_factor.
  The H-formulation types keep the air_resistivity loss and leave out the infinite-element layer.
- Thermoelectric: the Seebeck part of J . E is in q_joule (Joule coupling), the flux S T J in the Peltier slot. Dropping
  either breaks the junction balance. Only the Seebeck coupling allocates `seebeck`, so Peltier alone is an error.
- Heat of inelastic work reads `element_history` and `time` of the nonlinear solids, which have no state fields, and
  keeps the work of its last transfer itself. Another way for the history to change than a step (a restart, a remap of
  the mesh) must tell the term.
- Carriers of nonlinear optics: the pairs come from the fields (`nlfd.absorption.pair_generation_density`), never from
  an absorbed power. That one also holds linear and free-carrier loss and counts one pair per photon.
- Three things may model the same carriers in the light: free_carriers of a chi3_medium, plasma dispersion, a material
  that follows N / P. semiconductor_em_free_carriers excludes each in its validate; a new one joins there.
- Superfluid evaporation hands heat a law q(T) (`attach_surface_law`), not a flux: q is exponential in T, an explicit
  flux would not converge. A new coupling of this kind joins `heat.surface_law.SURFACE_LAW_COUPLINGS`.

## Forces and strains
- Magneto-elastic (`definitions_magnetoelastic.py`): H is always the solver's own constitutive H, never rebuilt from
  mu_dc. The face scheme (`core.maxwell_stress`, shared with the electric force) is conservative: a change to the face
  rule must keep the body totals. A new magnetic source type needs its runs in
  `physics/magnetic/selftests_magnetoelastic.py`.
- Magneto-elastic law (`definitions_magnetoelastic_law.py`): the two directions are ONE energy, so a pair has the same
  law values. The backward writer reads its target's own B, so it is a loop-back in any order of the physics.
- Curie (`definitions_curie.py`): one per target and no other writer of mu_dc or remanence beside it. It is an initial
  transfer, because the built arrays hold at T_ref. Self-tests: header of `physics/magnetic/selftests_curie.py`.
- Thin structures (`definitions_magnetic_structures.py`): the film force J_xy x B and the shell force of J_z add up in
  one shell, so a further source of the normal force must exclude J_xy x B. A new source field needs its own mirror rule
  (`_mirror_issues`). Values are per area of the drawn mesh, in global axes.
- electrostatic_solid_force reads the solid's `solid_elements`, set by its first assembly: the solid stands before the
  electrostatics in the model (validated).
- Two-way piezo (`definitions_piezo.py`): one CouplingGroup in the order charge term, `_CoupledResolve`, field terms (no
  lag). A 'sum' charge contributor would leave the group and break the order. `writes()` declares only the E slots, so
  `_two_way_issues` checks the writer of the charge itself.
- Stress effects in semiconductors (`definitions_semiconductor_stress.py`): the strain is C^-1 sigma with the solid's
  `_stiffness`, not the strain_* outputs, so a misfit counts and free thermal expansion does not. A solid whose stress
  is not C : strain (piezoelectric, nonlinear_solid) must stay refused. A new effect is a transform class plus an entry
  of `_EFFECTS`.
- Stress effects, not covered by the self-test: a mobility tensor with an off-diagonal part, transients,
  frequency_response, mirror planes in a run.
- Piezoresistive (`definitions_piezoresistive.py`): the pi arrays are read at transfer time only, so a field-dependent
  pi acts at the next solid solve, not on its own `materials_changed`. They are allocated only on a type whose optional
  schema lists them.
- Conduction through a 3D contact (`definitions_contact_conduction.py`): the target's create must call
  `announce_contact_links`, else its finalize refuses a body held through the contact alone.
- Pyroelectric (`definitions_pyroelectric.py`) hands over host float64 `system.centroid_values()`, not
  `temperature_rise()` (float32 T - T0).
- MHD (`definitions_mhd.py`): the EMF type's `target_scalar_outputs` is how a coupling adds scalars to the target's
  outputs. They exist only after `enable_motional_emf` (create).
- Electromigration: a solid that is itself coupled is refused in a time_dependent study, because it is read before its
  couplings act.
- solid_superfluid_motion has no slot and no transfer: `create` calls `follow_solid`, the eigen studies do the rest
  (`CouplingType.joint_modes`), in a frequency response and in time the film (`superfluid/driven_wall.py`,
  `wall_in_time.py`; `MovedByFilm` then transfers nothing). One film per solid: two
  would count the modes of the solid twice.
- superfluid temperature and species potential take nodal values (`nodal_field()`), not element means: a film lies on
  edges or faces, and a mean would lose the exact Boltzmann state.

## Couplings across meshes (`material_field.py`, model/mesh_transfer.py, model/builder.py)
- `CouplingType.mesh_transfer` (comments in model/schema.py): a 'field' transform runs on the target mesh and sees the
  source as a `TransferredPhysics`; a 'value' transform runs on the source mesh, its buffers are source-shaped and
  `transfer_value` moves the result. The change check stays on the real solvers.
- Views are shared build-wide per (transfer, side), also by dynamic material updates. A transform must never hand a
  view's array itself to a slot that keeps it by reference: another reader's refresh would rewrite it.
- Tetrahedra are opt-in per type (`tetrahedron_transfer`). Set it only after the type's transforms ran on per-element
  arrays from and to a 3D tensor grid ((n_elements,) against (nx, ny, nz)). A (d, n_elements) state array raises there.
- The memory estimate of a conservative transfer with tetrahedra is uncalibrated
  (`meshing._tetrahedron_transfer_entries`).
- A field that jumps at material interfaces (E, strain) must not go through the builder's transfer, which interpolates
  across them. Pockels shows the way: `fem.material_transfer` read by a `MaterialFieldView`, in `MaterialFieldTerm`s
  (`index_contributor(term_class=)`). In 3D, `strain_optic3d.map_cells` moves strain cell to cell, so those transforms
  ignore `src`.
- The view's `domain.materials` is read-only and holds only the cells of the matching materials: whatever records into
  the MaterialGrid goes into `prepare`.
- A time-stepping solver learns how far a state-dependent material lagged through two optional hooks of
  `DynamicMaterialUpdate`: `note_state_material`, and `judge_final_material` at the flush.
- `FieldLawInputs` stands in for a DynamicMaterialUpdate when the coefficient depends on the target's own |E|: it writes
  the other inputs of the law, never the material arrays.

## Additive source slots (`slot_sum.py`, `index_terms.py`)
Writing a contributor (no change to builder or validate):
- The transform returns the whole slot array (shape of `ctx.domain.materials`; None = keep the last value): the slot's
  own quantity for 'sum', dn of its permittivity component for 'index'.
- `create` returns a `CouplingTerm(contribution=...)`, a CouplingGroup of them (one per slot), or
  `index_terms.index_contributor`.
- `writes=` must match the terms: `writes_index_slots`, `writes_index_and_off_diagonal_slots`, `writes_heat_source`, or
  its own {slot: kind}. Validation reads only this.
- Mixed phases on one slot with a reader of `slot_sum.LOSS_FIELDS` (em_heat_joule beside magnetic_heat_induction at
  equal every) raise only at the build; validation does not see it. The message names the remedy.
- The slot's sum writes eps into a contributor's own buffer: every index slot's `inject_source` copies its value, and no
  code reads the `buffer` of an index contributor as dn.

Reference index n0 (`physics/em/index_reference.py`):
- A family-'em' type takes every index coupling (thermo-optic, Pockels, plasma dispersion, strain-optic, acousto-optic)
  through `index_reference.INDEX_SLOTS`.
- Wave physics that share a mesh share its MaterialGrid. One that a coupling writes gets a grid of its own for the
  arrays of its written slots (`model/own_permittivity.py`, read from `writes`; `MaterialGrid.with_own`), so
  the other waves keep theirs. Paint through `assign` / `assign_window`, which reaches every such grid; a coupling
  writes into the target's `domain.materials` itself. A `create` gets the target's context, and a transform sees the
  source with the target's `domain`: compare meshes by `mesh_name` or `core.domain.mesh_domain`, never domains by `is`.
- Transforms read n0 through `reference_index` / `in_plane_reference_indices` (they raise when it is unrecorded), never
  compute their own. An 'index' SlotSum records it right before its first transfer, when the array is still unperturbed.
- Index couplings rewrite the background permittivity, never a pole. On targets with `counts_undamped_poles` (frequency
  domain; the PhysicsType and the solver class must agree) n0 counts chi(omega) of undamped poles.
- That n0 belongs to one omega: a study loop that calls `solve_harmonic` calls `runner.follow_omega` first. The mode
  solves at omega +- h of a group index and the harmonics of one solve keep it.
- With damped poles, on FDTD targets and in em_fdfd_nonlinear, n0 is the background's and the shift can be several times
  too small. Every index coupling, and any coupling that reads eps_r as the permittivity, warns in its validate through
  `definitions.dispersive_background_issues`.

3D EM targets (em_fdtd_3d, em_fdfd_3d, em_eme_3d):
- Only solid_em_strain_optic_3d writes off-diagonal changes: 'sum' terms into `fem_tensor3d.SHEAR_SHIFT_SLOTS`, after
  its 'index' terms, because they read the n0 those record. The slots are not in the type's `source_slots`.
- Every other index coupling writes xx, yy, zz and drops yz, xz, xy, with a warning when a crystal has them
  (`crystal_off_diagonal_issues`).
- An index coupling whose three shifts differ on an isotropic material needs `target_material_arrays=('eps_xx',
  'eps_yy')`: em_fdtd_3d allocates them on demand.
- Pockels: `field_component` picks the field of r / r_ii only; the tensor columns always use every component the source
  has. The source may be any type of `definitions_pockels.SOURCE_TYPES` that publishes element E; an em_modes target of
  a time_dependent study is solved once, so the change shows in its index_shift feature alone.
