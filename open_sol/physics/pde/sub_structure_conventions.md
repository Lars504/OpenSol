# open_sol/physics/pde — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `coefficient_form_pde`, `general_form_pde` and `weak_form_pde`
types (equation-based modelling): the equation, features and studies are in the types' descriptions and help texts
(`definition.py`, `definition_forms.py`); numerics in the module headers of `solver.py`, `form_solver.py` and
`fem/coefficient_pde.py` (physics-neutral space, assembly, boundary traces, DeformedMesh). The moving mesh that deforms it: physics/ale.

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

## general_form_pde / weak_form_pde (forms.py, form_solver.py, definition_forms.py)
- FormPDEPhysics subclasses the coefficient solver and overrides only its hooks (`_covered_elements`,
  `_compile_domain`, `_compile_boundaries`, `_free_unknowns`, `_classify`, `_domain_terms`, `_assemble_fluxes`,
  `_assemble_mass`): a change to a base hook's signature or call order breaks both form types. `type_name` /
  `renderer_name` are class attributes the messages and the renderer read.
- Residual convention (shared with the base): R_k,i = int F_k . grad(phi_i) + S_k phi_i - boundary int G_k phi_i. A
  weak expression (0 = int W) maps to F_k,a = -dW/d test(u_k,a), S_k = -dW/d test(u_k), G_k = +dW_b/d test(u_k);
  the general form is lowered to the weak form W = Gamma . grad(test) + (F - d_a ut - e_a utt) test.
- Test functions are the symbols `test__u`, `test__ux`, ... (`forms.TEST_PREFIX`, a reserved parameter prefix);
  `test`, `grad`, `dot` are lowered away before compiling. Linearity in the test functions is checked structurally
  (`check_test_linear`); a refusal there is a modelling error, not a parser gap.
- Jacobians are exact: model.expression_derivatives differentiates the trees (no sympy, no finite differences); the
  derivative trees are capped at MAX_DERIVATIVE_NODES and a function without a rule refuses with its name. The
  problem is nonlinear iff a derivative tree reads a solution or rate name; `_jacobian_key` inputs come from the
  derivative names, so a new name class must join `forms.form_names` / `_classify` or a stale factor is reused.
- The eigen / Newmark mass is the derivative of the residual with respect to utt (else ut) only: one rate kind per
  problem in an eigen study (the coefficient form refuses d_a together with e_a there too).
- general_form features of the same equation: later features replace earlier ones where they overlap (effective
  masks precomputed at finalize; assembly only adds). Weak contributions always add.
- Weak constraints (Lagrange multipliers): the multiplier variable has no domain terms; its dofs are free only on
  the constraint entities' dofs minus dofs where a constrained variable is Dirichlet-fixed, and held at 0 elsewhere.
  The system is symmetric indefinite (saddle point): cudss is refused; constraints cannot read gradients or rates.
- `definition._settings` resolves the settings by the physics type in the registry, so the validators shared with
  the coefficient type read the form types' settings (no nonlinear_method) correctly; the shared FeatureTypes
  (dirichlet, initial_values, pde_probe, eigenvalue_table) are the coefficient type's objects.
