# open_sol/physics/membrane — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `membrane` type: tensioned film or Kirchhoff plate (equation,
grids, studies, feature behaviour: the type's description and help texts in `definition.py`; numerics: the module
headers of solver_common / solver_fem / solver_line / bending_fem / ports / guide_modes / plate_ports /
port_resonances / squeeze_film / transient). Model layer of the time domain: `definition_transient.py` (settings,
time_function, initial_values / energy_monitor / time_domain_port, validation, estimates); definition.py wires it in.
Coupling: coupling/definitions_membrane.py (solid_membrane_tension -> the coupled_tension_* slots),
coupling/definitions_magnetic_structures.py (currents_sheet_lorentz_force -> coupled_pressure).

## Layout
- Solvers are host numpy (scipy in fem), the state arrays on the Domain's xp. The package imports no other physics
  package.
- Both factor roles resolve 'auto' to cuDSS on triangles (gpu backend): 'linear' cudss_mixed, 'eigen' cudss. Host
  SuperLU of a 2D P2 film fills far beyond the FEM_FILL_FACTOR x 5-point recipe (5e5 dofs: 5.3 GiB, 309 s, ~99x the
  estimate); thin strips (1D-like separators) hide it, so a SuperLU estimate validated on strips says nothing of areas.

## Model
- Plate switch = PRESENCE of the bending_stiffness array (any material sets it, 0 included), tested in three places
  that must agree: the solver (`MembraneBase.prepare`), validation (`_materials_setting`) and the estimates (`_plate`,
  where a literal 0 counts as unset).
- Real stays real by dtype, never by a flag: lossless coefficients are float64 (`MembraneCoefficients.lossy`: any loss
  != 0), so fem.harmonic factors a real pencil and harmonic_resonances runs eigsh. The estimates mirror it from the
  settings (`_complex_pencil` eigen, `_response_term_bytes` / `_complex_response` frequency_response: loss, PML, ports;
  an expression loss counts as complex: an overestimate only); a new complex term updates both.
- The plate-port time item counts each port's dense companion pencil (2 n) from its own face length
  (`definition._plate_port_pencils`): the cost grows with n^3, so one shared size is wrong for unequal ports.
- Estimated unknowns on triangles are the film's share of the mesh (`definition._film_fraction`, the hole rule of the
  solver: no tension, areal density or bending stiffness): wall objects inside the window are meshed but not solved, and
  the count decides which library 'auto' is priced as.
- System lifetime: a new solver method adding a condition / load / port (as clamp_face, add_pressure) calls
  `_discard_system` (the next solve rebuilds through `_ready_system`); a coefficient change (materials_changed,
  inject_source, restore_solution) only sets `_coefficients_dirty`, so the next solve re-applies the coefficients on
  the kept system.
- coupled_pressure is a load, not a coefficient: it adds to the pressure features at the system build
  (`_total_pressure`; a change calls `_discard_system` in the harmonic solves) and is its own term of the time stepper
  (`MembraneStepper.set_coupled_load`), outside the features' time functions.
- Ports (`ports.py`, `plate_ports.py`, shared numerics `guide_modes.py`): a port object lives as long as its system;
  its strip is built at the first assembly (the edges are fixed), positions / trace map / guide at every assembly from
  the per-edge medium `_apply_coefficients` set before it (`set_coefficients` always dirties the operator, so a
  coefficient change always reassembles). Twin guides (`link_twin_guides`, after all ports are assembled) reuse modes
  only while both keep the guide objects of the link. Film strip modes are normalised to int |phi|^2 = W / 2, first
  lobe positive: the analytic `strip_profiles` amplitudes, which the mirror-sector signs (`unfolded_modes`) and the
  projection / port cross-checks in the self-tests rely on; plate modes to peak |w| 1.
- Ports in an eigenfrequency study (`port_resonances.py`): the seed pencil holds Z frozen at the target, so
  `_complex_pencil` counts ports there (not in frequency_response, whose modal pencil has no Z); the refinement factor
  is the physics' own host SuperLU (memory `names['ports']`, time items with the `port_resonance_*` counters of
  `MembraneFEMPhysics.work_counters`).
- Mode projections: `linear_output` caches per key and plan, so the key's map (`ModeProjector.samples`) must not
  depend on the frequency; the plate profiles (`set_frequency`) are applied after it. A plate projection fits the
  first mode_count strip-mode shapes by least squares: a mode_count reaching a bending partner (same profile as a film
  mode) is refused as linearly dependent.
- Line plates (`solver_line.py`, k_y != 0) carry the Poisson terms of the strip energy like `plate_ports.PlateStrip`:
  2 (1 - nu) D k^2 in the slope term and -nu D k^2 (C + C^T), C = int phi phi''. A change to one strip energy changes
  the other (free-edge flexural modes depend on it).
- beam_spot_coupling (`beam_spot.py`, triangles only): the membrane has no thickness setting, so the feature's
  membrane_thickness (required) only feeds the slab reflectivity and is not checked against areal_density. It reads
  the whole film: mirror features and Bloch cells are refused (validation and runtime), PML and hole elements take no
  part. Overlap / m_eff normalise by max |field| over the dofs (not the continuum peak). Spot resolution
  (`SPOT_RESOLUTION_ELEMENTS`): validation judges the mesh estimate's dx_min (warns only when even the finest elements
  are too coarse: a refinement at the spot is invisible to it), the run adds a table note from the elements at the spot.
  A spot with less than WARN_SPOT_FRACTION of its power on the film warns at finalize (`film_warnings` -> `finalize_warnings`) and in the table
  notes; the numbers then describe the part that hits, without the clipping loss.

- Viscous damping (rayleigh_alpha / rayleigh_beta, per element) is the pencil's damping part C (K, C, M on one
  pattern): eigenfrequency then runs `harmonic_resonances.solve_damped_resonances` (2 n linearisation, host ARPACK,
  one factor of K + j sigma C - sigma^2 M), frequency_response adds j omega C, the time domain integrates it. The
  modal sweep refuses it (its modes are of K, M). A new damping-type form goes into `_damping_coefficients` (FEM) /
  `_stiffness_forms` (line) and into the estimates' `_viscous`.
- Time domain (`transient.py`, `MembraneStepper`): built lazily at the first `step` from the CURRENT system's real
  free-dof K, C, M (refused: a complex part, i.e. loss_factor or a PML stretch; held values must be 0). Loads are
  recorded twice: into the frequency-domain system as before AND into `_load_groups` by `_record_load` (one column per
  time function object, None = 1) — a new load method must do both, and `_group_load` (FEM / line) must assemble that
  kind. Probes / ports / energies are recorded on the run backend into `SeriesBuffer`s (no host sync per step);
  `_sync_shown` copies the state into the shown fields only when a field / state / result is read. A coefficient or
  condition change mid-run is refused (`_advance`), not re-assembled.
- PML faces in the time domain are graded mass-proportional damping rings (`_absorbing_layer`, no stretch; outer side
  clamped), not a PML: sigma_max ~ omega makes them reflect, so they need rings of ~1-3 wavelengths (pml_cells up to
  100). Frequency-domain ports are refused there; `time_domain_port` drives on the window edge of a ringed face.
- Stretching nonlinearity (stretching_stiffness, Kirchhoff-Carrier / Berger) is NOT a linear coefficient: it is read
  only by `MembraneBase.stretching` (the unit-tension form K_1 of a masked copy system, cached in `_region_systems`)
  for the Duffing columns of the resonance table and the time-domain fixed point. frequency_response stays linear.
- Masked copy systems (`_region_operators` for domain_energy / resonance regions, `stretching`) rebuild the system
  with modified coefficients and must keep the free numbering (checked); `_region_systems` is cleared whenever the
  coefficients are re-read or the system discarded.
- `scalars()` reports the fixed name set `transient.MEMBRANE_SCALARS` in every study (NaN where undefined): the
  type's `scalar_outputs` cannot see the study.

## Solve methods (model sub file "Solve methods")
- `_response_method` (frequency_response: assemble at the first frequency, ports, combine,
  `solve_steps.frequency_sweep_steps`, fields) and `_eigen_method` (assemble, what is searched, ports frozen at the
  target, `solve_steps.shift_invert_steps`, filter with a PML, port refinement, squeeze films, fields) are built in
  `_memory_estimate` from the `names` dict it fills beside each item: a new item goes into `names` (factor / solve /
  pencil / basis / assembled / shown / reduced / modes / ports) or it shows as "in no step". The job items carry
  `solver_item(role, ...)`, role 'linear' in frequency_response, 'eigen' in eigenfrequency. `_build_items` reads `context.physics_spec.name` (not
  `context.name`) because the memory estimator calls it too, for the build labels.

- The time domain (`time_domain(context)`) returns its own complete estimate from `definition_transient`
  (`transient_memory` / `transient_time`): the frequency-domain items (complex factor, eigen basis) do not apply.

## Self-tests
- Case notes: the comment above each case in selftests*.py (time domain, damping, Duffing: selftests_transient.py).
- Not built: plate modes in time-domain ports, a nonlinear static start (static_equilibrium with stretching), periodic
  vents of a squeeze film in a Bloch cell (these three refuse and run as a film port, the linear start and a film
  ending at the cell edge when model_check overrides), the error indicator on plates.
- Negative loss_factor / rayleigh_alpha / rayleigh_beta: the material params' soft range judges plain values and
  expressions, so the model's solver gets `damping_check = reported_elsewhere()`; scripts use the domain's check.
