# open_sol/physics/pde — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Root rules:
structure_conventions.md. `coefficient_form_pde`, `general_form_pde`, `weak_form_pde`: equation, features and studies
are in the types' texts, numerics in the headers of `solver.py`, `form_solver.py`, `forms.py` and
`fem/coefficient_pde.py`. The mesh that moves them: physics/ale.

## Where a new name goes
- A new coefficient or solution name: `coefficients.py` (vocabulary of solver and validation), then
  `solver._equation_terms` / `_slope_terms` and `definition._COEFFICIENT_HELP`.
- A new term class or array per rule point: the counts of `definition_time.py`, the time recipe of all three types
  (`_equations`, `_POINT_ARRAYS`, `_GEOMETRY_VALUES`).
- A new input of the Jacobian: `_jacobian_key` (via MATRIX_COEFFICIENTS for t and the coupled slots), else a stale
  factor is reused silently. In the form types also `forms.form_names` / `_classify`.
- Host numpy assembles and factors; the published state is float32 on the Domain's xp.

## Numerics (`solver.py`)
- The Jacobian, the mass and K - sigma M of the eigen solve live on one FixedPatternCsr, built at finalize with the
  Dirichlet free set. Changing the fixed set later is refused.
- Coefficient derivatives are finite differences. A coefficient with a kink (abs, where) at the solution may stall
  Newton: Picard avoids them.
- Restored snapshots do not restore the time history.
- Coupled slots are constant over each element. Boundary expressions (g, q, Dirichlet) cannot read them, nor gradients.

## Moving mesh (`set_mesh_displacement`, `_update_mesh_velocity`)
- The geometry cache is keyed by the view object: a new displacement is a new DeformedMesh, never a mutated one.
- Fields render on the reference mesh. The published `ut` is the rate at the moving node.
- First order in time: the step to t_n assembles on the mesh solved at t_(n-2), since a quasi-static mesh solves at the
  start of its tick and couplings apply after every solver has stepped. A check against the mesh probe reads that
  sample.
- w = 0 in the first step: a jump before it re-maps the initial values.
- Second-order equations (e_a, utt) raise once the mesh moves.
- Never read a rate in a weak_boundary term on a moving mesh: it has no mesh-velocity term there. Nothing raises: only a
  validation warning in coupling/definitions_ale.py tells, and it wrongly says that the run stops.

## Form types (`forms.py`, `form_solver.py`, `definition_forms.py`)
- FormPDEPhysics overrides only hooks of the coefficient solver (`_covered_elements`, `_compile_domain`,
  `_compile_boundaries`, `_free_unknowns`, `_classify`, `_scales`, `_domain_terms`, `_assemble_fluxes`,
  `_assemble_mass`): a changed signature or call order of one of them breaks both form types.
- Signs (R_k = int F . grad(phi) + S phi - boundary int G phi): a weak expression gives F and S with a minus, G with a
  plus.
- A refusal of `check_test_linear` is a modelling error, not a gap of the parser.
- general_form features of one equation replace each other where they overlap, the later one wins. Weak contributions
  add.
- Weak constraints make the system symmetric indefinite: cudss is refused, and constraints cannot read gradients or
  rates.
- An eigen study takes one kind of rate per problem, utt or ut.
- The feature types dirichlet, initial_values, pde_probe and eigenvalue_table are the objects of the coefficient type.
  Validators shared with it read settings through `definition._settings`, since the form types lack some of them.
