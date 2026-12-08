# open_sol/physics/pde — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `coefficient_form_pde` type (equation-based modelling): the
equation, features and studies are in the type's description and help texts (`definition.py`); numerics in the
module headers of `solver.py` and `fem/coefficient_pde.py` (physics-neutral space, assembly, boundary traces,
DeformedMesh). The moving mesh that deforms it: physics/ale.

## Layout
- `coefficients.py` holds the name vocabulary (variables u, v, w; gradients ux, uy, uz, ...; rates ut, ...; slots
  coupled_1..3; coefficient names per dimension) shared by the solver and the definition's validation: a new
  coefficient or name goes there, then into `solver._equation_terms` / `_slope_terms` (its factor in F_k / S_k) and
  `definition._COEFFICIENT_HELP`.
- Host numpy assembly and factor; the published state (element means of u, its gradient and ut) on the Domain's xp
  as float32. Triangles and tetrahedra only: a tensor mesh is refused by validate and create (not implemented).

## Numerics
- One FixedPatternCsr (block = n_variables, one group per element chunk) built at finalize with the Dirichlet free
  set: the Jacobian, the e_a / d_a mass and K - sigma M of the eigen solve all live on it (no pattern drift, the
  shift needs no pattern_combination). A feature that changes the fixed set after finalize is refused
  (`_check_open`).
- Linear problems (no coefficient, g or q names a solution name) take one Newton step and keep their factor while
  `_jacobian_key` repeats (geometry revision, rate factors, t / coupled revision only when a MATRIX_COEFFICIENTS
  expression or q reads them). A new input of the Jacobian joins the key, or a stale factor is reused silently.
- Coefficient derivatives are forward differences per referenced solution name (`coefficients.FD_RELATIVE_STEP`,
  scale = the variable's RMS, gradients over the window size): a coefficient with a kink (abs, where) at the
  solution may stall Newton; Picard avoids the differences.
- Time: per field, order 2 (any e_a: Newmark average acceleration, u_t its velocity) beats order 1 (d_a: BDF1 /
  BDF2, BDF2 only at an unchanged dt after a first step). The initial acceleration is solved once from the equation
  (`_initial_acceleration`) on the order-2 free unknowns; restored snapshots do not restore the history.
- Coupled slots are per element and read as constants over each element; boundary expressions (g, q, Dirichlet)
  cannot read them or gradients.
- A moving mesh (`set_mesh_displacement`) replaces the mesh view: the chunk geometry cache is keyed by the view
  object, so a new displacement is a new DeformedMesh (never mutate one in place). Fields render on the reference
  mesh (the dof maps keep the base mesh).
- ALE in transient runs: the nodal values move with the nodes, so the BDF rate is the rate at a moving node;
  `_update_mesh_velocity` takes w = (d - d_last) / dt_last from the displacements of the last two steps and
  `_assemble` replaces u_t by u_t - w . grad u in the d_a term (and its Jacobian, and the d_a slope). First order in
  time (the coupling lags the geometry by a step); w = 0 at the first step (a jump before it re-maps the initial
  values). e_a (Newmark) equations raise once the mesh moves. The mesh-velocity revision is part of
  `_jacobian_key` (a changed w changes the matrix with the geometry unchanged). The published `ut` stays the nodal
  (moving-node) rate.
