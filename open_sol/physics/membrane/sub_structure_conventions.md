# open_sol/physics/membrane — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `membrane` type: tensioned film or Kirchhoff plate (equation,
grids, studies, feature behaviour: the type's description and help texts in `definition.py`; numerics: the module
headers of solver_common / solver_fem / solver_line / bending_fem / ports / plate_ports / squeeze_film). Coupling:
coupling/definitions_membrane.py (solid_membrane_tension -> the coupled_tension_* slots).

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
  `solve_steps.frequency_sweep_steps`, fields) and `_eigen_method` (assemble, what is searched,
  `solve_steps.shift_invert_steps`, filter with a PML, squeeze films, fields) are built in `_memory_estimate` from the
  `names` dict it fills beside each item: a new item goes into `names` (factor / solve / pencil / basis / assembled /
  shown / reduced / modes) or it shows as "in no step". The job items carry `solver_item(role, ...)`, role 'linear'
  in frequency_response, 'eigen' in eigenfrequency. `_build_items` reads `context.physics_spec.name` (not
  `context.name`) because the memory estimator calls it too, for the build labels.

## Self-tests
- Case notes: the comment above each case in selftests*.py.
- Not built: error indicator, scalar outputs, mode_projection on plate modes, eigenfrequency with ports, line forces
  on line objects, a port with coupled (non-uniform) tension.
