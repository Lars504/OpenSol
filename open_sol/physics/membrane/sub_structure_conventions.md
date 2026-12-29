# open_sol/physics/membrane — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Root rules:
structure_conventions.md. Equation, studies, feature behaviour: the texts in `definition.py`. Numerics: the module
headers. Couplings live outside: coupling/definitions_membrane.py (coupled_tension_* slots) and
coupling/definitions_magnetic_structures.py (coupled_pressure).

## Layout
- Solvers are host numpy (scipy in fem), the state arrays are on the Domain's xp. The package imports no other physics
  package.
- `definition_transient.py` holds the model layer of the time domain; `definition.py` wires it in.

## Systems (`solver_common.py`, `solver_fem.py`, `solver_line.py`)
- Plate switch = the PRESENCE of the bending_stiffness array: any material sets it, 0 included. Three places test it
  and must agree: `MembraneBase.prepare`, validation (`_materials_setting`) and the estimates (`_plate`). Accepted
  exception: the estimates take a literal 0 as unset.
- Real stays real by dtype, never by a flag: lossless coefficients are float64, and the solvers downstream branch on
  that. A new complex term also enters both estimates, `_complex_pencil` and `_response_term_bytes`.
- A new method that adds a condition, load or port calls `_discard_system`: the next solve rebuilds. A changed
  coefficient only sets `_coefficients_dirty`: the next solve re-applies it on the kept system.
- coupled_pressure is a load, not a coefficient. The time stepper keeps it as its own term, outside the time functions
  of the features.
- Masked copy systems (`_region_operators`, `stretching`) keep the free numbering. Clear `_region_systems` wherever the
  coefficients are read again or the system is discarded, else energies come from the old film.
- The line plate (`solver_line`, k_y != 0) and `plate_ports.PlateStrip` hold the same strip energy, Poisson terms
  included: a change to one changes the other. Free-edge flexural modes depend on it.
- A new damping-type form goes into `_damping_coefficients` (FEM), `_stiffness_forms` (line) and `_viscous` (estimates).
- Stretching is not a linear coefficient: only `MembraneBase.stretching` reads stretching_stiffness, for the Duffing
  columns and the time-domain fixed point. frequency_response stays linear.
- `scalars()` reports the fixed names `transient.MEMBRANE_SCALARS` in every study, NaN where undefined: the type's
  `scalar_outputs` cannot see the study.

## Ports and mode projections (`ports.py`, `plate_ports.py`, `guide_modes.py`, `port_resonances.py`)
- A port lives as long as its system. Its strip is built at the first assembly, everything else at every assembly from
  the medium that `_apply_coefficients` has set before: `set_coefficients` must always dirty the operator.
- Keep the sign and the norm of the strip modes: int |phi|^2 = W / 2 and first lobe positive (film), peak |w| = 1
  (plate). The mirror-sector signs (`unfolded_modes`) and the self-tests compare with the analytic `strip_profiles`.
- `linear_output` caches per key and plan, so `ModeProjector.samples` must not depend on the frequency. The plate
  profiles (`set_frequency`) are applied after it.
- In an eigenfrequency study the seed pencil holds Z frozen at the target, so `_complex_pencil` counts ports there; the
  modal pencil of frequency_response has no Z.
- Loss rates per port (`port_resonances.port_loss_rates`) are taken from the quadratic form of the drawn part; the
  factor 2 per mirror wall of the port powers does not enter there. The S matrix (`port_sparameters`) is of the whole
  device: in a half model the unit wave has the watts of the unfolded guide.
- A new port kind gives its trace map (`StripPortTerms.trace_map`): S reads the guided modes and the outgoing waves
  through it, one solve per mode on the factor of the frequency (`HarmonicSystemBase.solve_loads`).

## Time domain (`transient.py`, `MembraneStepper`)
- Loads are recorded twice: in the frequency-domain system and in `_load_groups` by `_record_load`. A new load method
  does both, and `_group_load` of FEM and of line must assemble its kind.
- The stepper takes K, C, M of the current system at the first step and refuses a later change of coefficients or
  conditions.
- No host sync per step: probes, ports and energies go into `SeriesBuffer`s on the run backend, and `_sync_shown` copies
  the state only when somebody reads.
- PML faces are damping rings there, not a PML: they need a width of 1-3 wavelengths, since a strong ring reflects.

## beam_spot_coupling (`beam_spot.py`, triangles only)
- Its membrane_thickness only feeds the slab reflectivity: the type has no thickness, and nothing checks it against
  areal_density.
- Validation judges the spot resolution by the smallest element of the mesh estimate, which knows no refinement at the
  spot. The final word is the table note of the run.
- With less than WARN_SPOT_FRACTION of the power on the film the numbers describe the part that hits, without the
  clipping loss.

## Estimates and solve methods (`definition.py`, `definition_transient.py`)
- Validate a SuperLU estimate on an area, never on a strip only: thin strips hide the fill (5e5 dofs of a 2D P2 film:
  ~99x the estimate). That is why both factor roles resolve 'auto' to cuDSS on triangles.
- Count the unknowns by `_film_fraction`, never by all triangles of the mesh: walls inside the window are meshed, not
  solved, and the count also decides which library 'auto' is priced as.
- The time of a plate port grows with n^3 of its own face length (`_plate_port_pencils`): no shared size for all ports.
- `_memory_estimate` fills the dict `names` beside each item for `_response_method` / `_eigen_method`: a new item goes
  into it, or it shows as "in no step". Job items carry `solver_item(role, ...)`: role 'linear' in frequency_response,
  'eigen' in eigenfrequency.
- `_build_items` reads `context.physics_spec.name`, not `context.name`: the memory estimator calls it too.
- The time domain returns its own complete estimate (`transient_memory`, `transient_time`): the items of the frequency
  domain (complex factor, eigen basis) do not apply.

## Not built
- Plate modes in time-domain ports, a nonlinear static start (static_equilibrium with stretching) and periodic vents of
  a squeeze film in a Bloch cell. When model_check overrides the refusal they run as a film port, the linear start and
  a film that ends at the cell edge.
- The error indicator on plates.
