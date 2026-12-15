# open_sol/physics/membrane — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `membrane` type: tensioned film or Kirchhoff plate (equation,
grids, studies, feature behaviour: the type's description and help texts in `definition.py`; numerics: the module
headers of solver_common / solver_fem / solver_line / bending_fem / ports / guide_modes / plate_ports /
port_resonances / squeeze_film). Coupling: coupling/definitions_membrane.py (solid_membrane_tension -> the
coupled_tension_* slots).

## Layout
- Solvers are host numpy (scipy in fem), the state arrays on the Domain's xp. The package imports no other physics
  package.

## Model
- Plate switch = PRESENCE of the bending_stiffness array (any material sets it, 0 included), tested in three places
  that must agree: the solver (`MembraneBase.prepare`), validation (`_materials_setting`) and the estimates (`_plate`,
  where a literal 0 counts as unset).
- Real stays real by dtype, never by a flag: lossless coefficients are float64 (`MembraneCoefficients.lossy`: any loss
  != 0), so fem.harmonic factors a real pencil and harmonic_resonances runs eigsh. The estimates mirror it from the
  settings (`_complex_pencil` eigen, `_response_term_bytes` / `_complex_response` frequency_response: loss, PML, ports;
  an expression loss counts as complex: an overestimate only); a new complex term updates both.
- System lifetime: a new solver method adding a condition / load / port (as clamp_face, add_pressure) calls
  `_discard_system` (the next solve rebuilds through `_ready_system`); a coefficient change (materials_changed,
  inject_source, restore_solution) only sets `_coefficients_dirty`, so the next solve re-applies the coefficients on
  the kept system.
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

## Solve methods (model sub file "Solve methods")
- `_response_method` (frequency_response: assemble at the first frequency, ports, combine,
  `solve_steps.frequency_sweep_steps`, fields) and `_eigen_method` (assemble, what is searched, ports frozen at the
  target, `solve_steps.shift_invert_steps`, filter with a PML, port refinement, squeeze films, fields) are built in
  `_memory_estimate` from the `names` dict it fills beside each item: a new item goes into `names` (factor / solve /
  pencil / basis / assembled / shown / reduced / modes / ports) or it shows as "in no step". The job items carry
  `solver_item(role, ...)`, role 'linear' in frequency_response, 'eigen' in eigenfrequency. `_build_items` reads `context.physics_spec.name` (not
  `context.name`) because the memory estimator calls it too, for the build labels.

## Self-tests
- Case notes: the comment above each case in selftests*.py.
- Not built: error indicator, scalar outputs, line forces on line objects.
