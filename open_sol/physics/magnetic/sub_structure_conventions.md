# open_sol/physics/magnetic — conventions & gotchas

Sub file of the root `structure_conventions.md`. Module contents: `structure_index.md`; the solver classes' docstrings
hold the discretisations (unknowns, face rules, drives, coils, energy / linkage). DiffusionSystem (assembly, held
cells, anchors) and the damped iteration are in the core sub file, FEM assembly in the fem sub file.

## Layout and registration
- `definition.py` registers magnetostatics, magnetic_fields_ac (reusing the magnetostatics mu_dc Params, face /
  held-region FeatureTypes and `validate_magnetic_common`; `sigma_dc` Params and arrays shared with electric_currents),
  then magnetostatics_3d (own per-axis mu_dc Params, the 2D saturation / bh_curve / nonlinear settings objects), then
  magnetic_fields_ac_3d (tetrahedra only), then magnetic_fields_transient (triangles only, `definition_transient.py`).
  magnetic_fields_transient_3d (tetrahedra only, `definition_transient3d.py`) is registered last.
  `selftests_coupled.py` is registered by coupling/definitions_magnetic; `selftests_ac.py` has no cases of its own.
- Every solver of both 2D types and the 3D type dispatches on `ctx.domain.grid_kind` in its definition's create:
  tensor (MagneticPhysics / MagneticACPhysics / MagneticPhysics3D), triangles (MagneticFEMPhysics /
  MagneticACFEMPhysics), tetrahedra (MagneticFEMPhysics3D).
- Every solver's `step` is `core.solver_base.quasi_static_step` over its re-solve test, `_re_solve` and
  `_record_probes(time, replace_same_time)`.

## Shared rules (every magnetic solver)
- Snapshots: `solution_state` copies what the renderer reads (tensor: `core.fv_diffusion.FieldSnapshots` over
  `_solution_arrays` / `_material_arrays`, 2D `_solution_fields`; FEM element fields, `values`,
  nodal display arrays; 3D FEM the assembled mu while saturating) and, with materials, the rendered mu_dc (/ sigma);
  the saturation / Newton state stays live. Arrays a solve replaces are restored by replacement, never in place.
- Saturation loops (tensor 2D / 3D, tetrahedra): the set, its refusals, its reset and the compact curve masks come
  from `saturation.nonlinear_set`, the driver (first-assembly flag, kept-preconditioner offer, float32 stall watch,
  fields once, warning) is `saturation.run_saturation_loop`: a solver supplies only its propose_core, never a copy.
  The compact float64 log state over the saturating cells / elements warm-starts the next loop; prepare, add_bh_curve
  and a changed or empty saturating set reset it. Compactions index by the flat indices, never by a bool mask (a cupy
  host sync). Loop iterations compute only |B| of the saturating items, the fields (and energy / linkage) once after
  the loop: the shown fields are the last iterate's solve, not the final proposal. Anderson mixes ln nu / ln mu
  (never nu: it cannot go negative). Saturation + remanence in one material: validation error
  (`refuse_curve_conflicts` at run time); magnetic_fields_ac ignores J_s (warning). Triangles run no such loop
  (Newton in `system_fem`, the curves dispatched per element by `curve_index`): their refusals stay in
  `_set_materials`.
- nonlinear_method 'auto' = 'newton' on triangles, 'anderson' elsewhere (tensor, tetrahedra); each solver refuses the
  other kind's methods.
  Validation (`_mesh_kind_issues`) and the GUI mesh text (`_mesh_method`) share `_method_misfit` /
  `_anisotropic_saturation`: a new mesh-kind rule goes into both.
- Memory: magnetostatics / magnetostatics_3d add a cuDSS 'linear' factor through
  `fem.diffusion.cudss_diffusion_estimate` (refactorises when a material saturates); a saturating tensor model adds
  `kept_preconditioner_bytes` and (multigrid, 2D) the loop's fresh setups as a transient phase beside the loop state
  (run items), which the build peak does not see. The time recipe still prices one setup / factorisation per saturation iteration (an over-estimate since the kept preconditioner).
  MagneticPhysics keeps no window nu / mu copy: while its saturation loop runs only the mu_dc window views (float32
  material arrays) and the compact assembled nu of the saturating cells (`_assembled_reluctivity`, exactly what the
  operator holds: the loop state moves on after the last solve, so B / |B| never read exp(state)); every reader of
  nu goes through `_reluctivities`. MagneticPhysics3D likewise keeps views. Compact reads of a view take
  `unravel_index` (a ravel of a window view copies the window).
- Solve methods (model sub file "Solve methods"): magnetostatics / magnetostatics_3d (every mesh kind) through
  `definition_magnetostatics.magnetostatics_solve_method` = `fem.diffusion.diffusion_solve_method` + a 'saturate' step
  before 'fields'; `diffusion_item_groups` places items by kind only, so the estimator names its own drive / loop /
  post-processing items (sources / loop / fields) and the method moves them; a new own item that is not assembly goes
  into one of those. The kept preconditioner and the saturation loop's multigrid setups are the 'linear' job's items
  (`KEPT_PRECONDITIONER_ITEM`, `solver_item('linear', ...)`).
  magnetic_fields_ac: `definition_ac._harmonic_method` wraps the shared `physics/harmonic_direct.harmonic_direct_method`
  (mirrors RecycledFactor; tensor: host system built in the study; triangles: in finalize, run time of the 'linear'
  job only); its run-time labels are `harmonic_direct.*_ITEM`. Every complex-LDL^T type (magnetic AC 2D / 3D,
  transient, electric_currents_ac) uses harmonic_direct with its own operator property names, never another
  definition's private helpers; shared Params / checks go through public aliases (`MAGNETIC_AC_MATERIAL_PROPERTIES`,
  `FREQUENCY_PARAM`, `MAGNETOSTATICS_MATERIAL_PROPERTIES`, `validate_whole_window`,
  `circuit_feature.validate_circuit_drive`).
  3D A types: magnetic_fields_ac_3d = harmonic_direct_method with `ac3d_teaching` and, with solid conductors,
  `conductor_potential_step` (its `before=`); magnetic_fields_transient_3d = `_transient_method` (assemble,
  terminals, time_steps, factorise, solve, fields: a change of the step loop, Newton or the post-processing changes
  its texts and item lists). Both book the cuDSS factor on the 3D fill law (`cudss_ldlt_items(dimensions=3)`) with
  the bordered conductor rows in the unknowns (`bordered_conductor_rows`), the transient one an LU
  (`symmetric=False`, as RecycledFactor) with moving conductors; the conductor's terminal-potential Cholesky is the
  solid_conductor feature's host item (`conductor_memory_3d`; nothing on cuDSS, where it leaves the device before the
  field factor exists). The planar magnetic_fields_transient declares no
  solve method yet (the flow shows its plain item tables).
- Estimates of both 3D A types: coils3d and the post-processing are numpy / scipy, so their arrays are host items, never
  device build extra. Factor time is priced on the unknowns that are solved for (`free_unknowns`: outer faces with held
  dofs taken out), the memory on all dofs. Each solid conductor's terminal potential adds one factorisation to the
  role's `factorizations` counter beside the field factors.

## MagneticPhysics (2D tensor)
- Axisymmetric unknown psi = r A_phi on the PLANAR DiffusionSystem (`axisymmetric=False`, c = nu / r_c): never the
  ring-weighted operator (its 2 pi r face weights cancel the 1 / r; psi = B r^2 / 2 is then no solution). So the
  inherited `add_boundary_flux` / `perimeter_flux_weights` get planar weights: a perimeter surface-current feature
  would need the 1 / r of the psi form.
- Axis rule: x_lo = `BCSide('dirichlet', 0, conductance_factor=2.0)` set in `__init__`; the core face terms carry it
  into assembly, flux, energy, the remanence face drive and face_inward_flux, and ac_operator's `boundary_terms` reads
  it. Never add an axis term elsewhere (extra_diag stays unused). The axis remanence drive is halved, so uniform B_z
  keeps psi = B r^2 / 2 discrete-exact.
- Open (graded r, radial material interfaces): every psi-form half cell uses resistance (dr / 2) r_c / nu, the exact
  ring integral (dr / 2)(r_c +- dr / 4) / nu; the +-dr / 4 cancel only for equal neighbour dr AND equal nu, so uniform
  B_z, the remanence drive and the x_hi ring value are exact on UNIFORM r only (face flux error ~(dr_L - dr_R) / (8 r),
  worst near the axis; ac_operator alike), and a radial interface with a mu contrast is off by up to dr / (4 r) of the
  dominant half (~20 % one and a half cells off the axis). flux_concentrator_needle (+ _ac) grades r; every
  axisymmetric self-test is uniform. Fix: per-face half-cell resistances (a conductance hook or a 1 / r WindowMetric
  in core.fv_diffusion), mirrored in ac_operator and face_drive_terms, plus graded-r / radial-interface self-tests.
- w_mag differs by mesh kind in saturating material: tensor 2D / 3D and tetrahedra the secant nu B^2 / 2, triangles
  the curve energy int_0^B H dB (Newton's energy). Unifying on int H dB needs the curve terms per centre |B| in the
  tensor `_update_fields` (and a choice for `field_energy`, which stays the secant identity W = I Lambda / 2).
- Mirror planes: the face's own sign (`core.mirror.FACE_FEATURE_SIGNS`: symmetry A even, insulation A odd; A / J
  polar_z, B / H axial). `symmetry` IS a model mirror plane (`MIRROR_FEATURES`, all three types; 3D -1),
  magnetic_insulation never is; the type has no Neumann face that is not a mirror, so a face next to ideal iron and
  both y faces of a 1D slice double the totals too (x 4 in the 1D self-tests / examples, `selftests._Y_MIRROR_FACTOR`).
  Every solver is a `mirror_totals.MirrorTotals`: `_create` calls `set_mirror_faces` before any feature applies (it
  raises once a coil exists, and on the axisymmetric x_lo / x_hi); energy and losses x `window_mirror_factor`, a coil
  reaching a plane gets `mirror_factor` at add_coil (stranded in series, solid in parallel; a solid conductor on an
  odd plane raises). A new total of these solvers multiplies by the same factors. Validation:
  `definition_magnetostatics.mirror_plane_issues` (also 3D); parity sectors refuse (one sign only). The 3D
  vector-potential types (AC 3D, transient 3D) have symmetry AND antisymmetry planes: see magnetic_fields_ac_3d.
- RerunSolver (sweep reuse_build): MagneticPhysics follows current_source densities (`add_source` of the difference)
  and coil currents (`set_coil_current`; the live current is `_coil_currents`, CoilRegion.current stays the build
  value); magnetic_fields_ac follows `frequency` (`set_frequency`), not its coil values. The triangle and 3D
  magnetostatics solvers have no hook yet.
- Kept preconditioner (`kept_preconditioner.py`, 2D and 3D tensor loops): the pcg's own `_multigrid` stays None (the
  wrapper owns the hierarchy), and the wrapper is no PCGSolver, so the system's anchor check is not deferred to the
  CG's first sync. A new `_assemble` caller inside a loop must `offer_state` first, else nothing is kept. Keeping the
  hierarchy across a reused sweep's loops saved 1 of 9 setups and cost 20 % more CG iterations (bh example), so each
  loop's first assembly builds fresh. The system's `_release_assembly` unbinds only a PCGSolver, so the wrapper drops
  its own and its PCG's binding of the previous operator itself (`release_operator`, from offer_state and factorize):
  never keep a reference to the previous operator across `_build` (the setup is the peak).
- Single precision: the float32 CG stalls near a 1e-6 relative residual and iron cells (c 1 / mu_r of air's) keep |B|
  errors of percents (bh example: H_cores 8 % off at K = 100), so no stop floor can be met (a rounding floor of the
  tolerance did nothing): `Float32StallWatch` ends the loop. Validation warns on 'single' with a mu_dc contrast >= 100
  (`single_precision_contrast_issues`, 2D and 3D); the role keeps 'single' (dropping it would clash with
  solver_defaults.precision).
- Why no tensor Newton: the exact Jacobian of the centre-|B| secant has a 13-point stencil and the 9-point c_xy
  approximation is not positive definite under strong saturation. Undamped Picard diverges where the current drives H
  past the knee; Anderson converges (`examples/magnetic/bh_curve_table_core.json`).
- B-H tables propose H-based (centre |H| = nu |B|), J_s curves B-based: with s = d ln B / d ln H and w the cell's
  share of its circuit reluctance, the Picard factor is -(1/s - 1) w B-based but (1 - s)(1 - w) H-based. A B-based
  table loop diverged on the mu0 extension; deep J_s saturation under a current drive has the same limit (Anderson
  covers s down to ~0.12). Tables reach `add_bh_curve` per `ctx.material_regions` entry; `Simulation.add_material`
  refuses them.
- Energy / inductance are secant values; `field_energy` (1/2 u^T K u) is the discrete identity W = I Lambda / 2, w_mag
  (centre B) integrates to it only approximately at interfaces.

## magnetostatics_3d (MagneticPhysics3D, tensor)
- Against 2D: no xx / yy swap (c = mu_dc per axis); face kinds swapped (insulation = Neumann default, symmetry =
  Dirichlet u = 0), so FACE_FEATURE_SIGNS are opposite (insulation +1 = phi_m even): B / H declare `polar_*`
  parities, J `axial_*`. Currents only through `coil` (a free J has no T without a solve).
- Corner anchor: a new holding method must call `_release_corner_anchor` BEFORE holding cells, else the next assembly
  may clear a user-held corner cell.
- W = Lambda I / 2 holds to the CG residual only when every held cell is at 0 (corner anchor); a ring, ideal iron at a
  potential or a symmetry face add a boundary term. `field_energy` and `coil_results` read the same
  `_total_face_flows`: keep them on the same face sets.
- Saturation: one isotropic ln mu_r state; both curves propose H-based (2D runs J_s B-based); J_s cells need equal
  mu_dc_xx / _yy / _zz.
- `selftests_3d.py`: the mu_r 1000 sphere uses first-order Richardson (a staircased high-mu body has excess
  polarizability first order in h: +6 % / +3 % core field at a / 10 / a / 20). The Ampere checks telescope only on
  uniform cells across the winding.
- Device memory: post-processing runs axis by axis (`_flux_density_component`, `_flow_totals` on the per-axis
  fv_diffusion_3d helpers): one component's face flows at a time beside the accumulators; a new field or total keeps
  that (a 3-tuple of window components is the old 12-array field-update peak). Coil T per ampere lives on the HOST
  (uploaded by the drive build per assembly, the J update and `_flow_totals`); so does the tetrahedron coil's winding
  lattice (coils3d, numpy / scipy: a host item at its cap, never device build extra). `_assemble` first drops the stale drive
  terms and calls the kept wrapper's `release_operator` (the system's release skips it, and a non-loop assembly gets
  no `offer_state`); face flow / B reads between an assembly and its solve raise (`_assembled_unsolved`).
- Memory: the pcg multigrid build peak runs over its estimate (magnet3d_* self-tests: +8 to +13 % at 149k cells, +32 to
  +41 % from 590k up) by about one sparse-product workspace (`solvers.multigrid.PRODUCT_WORKSPACE_BYTES`); the peak is
  the pool's reserved size, free blocks included. Kept bytes agree within 3 %, so do not scale the items here.

## magnetostatics_3d on tetrahedra (MagneticFEMPhysics3D)
- Automatic 'linear' = sparse_direct (pcg does not declare tetrahedra): double cuDSS Cholesky on the gpu with
  nvmath-python, else host SuperLU. Constraints by `add_fixed_dofs` handles re-set per full assembly: no release
  ordering (unlike the tensor anchor).
- Coil results carry 'energy' (also tensor): the identity self-test reads it there, since field derived values raise
  on tetrahedra. Not done: a tetrahedra mirror-plane self-test, nodal B display.
- Lorentz force (both 3D layouts; `lorentz3d`): only the coils carry J (no eddy currents), so the totals per coil are
  int J x B dV of its own J (tensor: J from the centre gradient of T, moments about the cell centres, cached per
  n_solves; tetrahedra: current x curl(T per ampere) x B at the rule points in `_coil_linkages`) and
  `lorentz_force_density()` is J x B per cell / element (tensor: persistent full-grid buffers, one component at a
  time). Scalars `<coil>_force_x .. _torque_z` (about the model origin) unfold over the mirror planes the coil reaches
  (`CoilRegion*.touched`).
- cuDSS (unmeasured): saturation refactors per iteration (15-50), so plan reuse (`CudssFactorization.refactorize`) is
  the win; cudss_mixed and the mixed host back ends are risky at mu contrasts 1e3-1e5 (measure single_residual on an
  iron-core model first).

## Triangle meshes (MagneticFEMPhysics, MagneticACFEMPhysics)
- Unknown A itself (planar A_z, axisymmetric A_phi), NOT psi: P1 cannot hold psi = B r^2 / 2 and int (nu / r) |grad
  psi|^2 is singular on axis elements. B-space form (`fem.magnetostatics`), H = diag(nu_xx, nu_yy) B: NO xx / yy swap.
- One quadrature for W, R and K_t (cached per system in `blocks`): a rule change keeps all three on it, else Newton
  loses its quadratic rate and the line search its consistency (magnet_fem_tangent_check catches it).
- Derived values read the nodal display fields, so a material outline smears normal H / tangential B into the
  boundary elements (a mean H over an iron slab read ~2x): self-tests read such fields at interior points ('at'),
  never region means. Held elements carry B / H / w_mag 0 (`active_elements`: an axisymmetric held psi / r
  interpolates to a spurious B), but the nodal display averages include them.
- cuDSS: Newton = one factor + ONE solve per step on a fixed pattern per constraint set (`_to_csr` and
  `tangent[free][:, free]` keep explicit zeros); plan reuse (`previous=`, keyed on the constraint revision) pays above
  ~2e5 dofs and in sweeps (Amdahl: host law / assembly / line search cap the gain at ~2x). Double only: cond ~ mu_r
  h^-2 is past float32 at mu contrasts 1e3-1e5.
- The Session refuses max / min over mirror images on triangles: triangle self-tests read scalars with operation
  'expression' (`selftests._scalar_value`) and fields 'at' points.
- Open: a same-mesh Lorentz-force self-test, an axisymmetric remanence self-test
  (A_phi of an axial magnet shell has a 1 / r part, not in P2: needs a convergence tolerance), held regions in any
  triangle self-test.

## magnetic_fields_ac
- Tensor MagneticACPhysics runs the real DiffusionSystem assembly only for the mu_dc check, held cells, ring and the
  anchor check (`_AssemblyOnlySolver`), then assembles complex K in `ac_operator`. Complex face conductances are
  series means of complex c, so K(Re nu) + j K(Im nu) is NOT used (wrong at interfaces).
  The real system keeps no Jacobi diagonal (`ignores_preconditioner`) and drops its A_solve after the checks (nothing
  solves it: build_rhs / solve raise); its face conductances and assembled c stay for error_indicator
  (`flux_jump_indicator`). The estimate (`_assembly_only_system_estimate`) books it pcg=False with A_solve a build
  transient: a new reader of the real assembly keeps A_solve and moves it back. The kept `_HostSystem.operator` has no
  matrix (face terms only): the eliminated `matrix_free` is the copy kept beside the factor.
- Triangles: MagneticACFEMPhysics is no MagneticFEMPhysics subclass; it keeps a `MagneticFEMSystem` for the dof map,
  curl blocks and constraints only (its real 'linear' wrapper is never factorised). Load, mass, circuit rows and the
  loss integral on one rule make the circuit row and the Poynting identity exact to round-off. A solid conductor
  touching the axis raises (int sigma / r dA diverges); validation cannot see it.
- External circuits (triangles only; the tensor `coil_drive` refuses drive 'circuit'): the port target is a mutable
  `CircuitDevice` (the coil region stays frozen). A circuit-driven solid conductor is a current-driven bordered row
  with value 0 whose rhs the port column (1 / (j omega m) on its border row) carries; a stranded one has J_applied 0
  and the column (turns / area) int phi; `circuit_solve` solves the bordered matrix of the current solve
  (`_bordered`). Mirror images: stranded in series (V x m), solid in parallel (I x m), as the coil results.
- Factor (`circuit.RecycledFactor`, both meshes): complex symmetric, not Hermitian: LDL^T through
  `MAGNETIC_AC_LINEAR_ROLE` ('auto' = cudss on triangles). A cuDSS factor is not recyclable (an operator change
  refactorises on its plan); a SuperLU / MUMPS / PARDISO one is (GMRES on the old factor). complex64 'mixed' is
  doubtful at mu contrasts 1e3-1e5 plus circuit rows, so the host back ends are double only and keep the SuperLU size
  rule (`circuit.triangle_size_issue(back_end=)`, tensor `size_issue`; texts name the library by
  `host_direct.factor_label`); cusolver_qr is a validation error.
- Memory (`harmonic_direct.cudss_ldlt_items`, `host_ldlt_factor_items`): uncalibrated; circuit border entries, assembly,
  post-processing and GMRES are left out.
- Run-time estimate on triangles: `_FEM_*` in `definition_ac.py` count the numpy passes and calls of
  `MagneticACFEMPhysics._solve` / `_publish` (post-processing costs as much as the factor at P2): change them with that
  code. The curl and eddy-mass assembly is build work (`_build_time_estimate`).
- Couplings across meshes: induction heat / Lorentz force read per-element `fields` on the same mesh; the transforms'
  `magnetic.fields` reads across meshes are not covered (mesh_transfer 'value' passes the source field only).

## magnetic_fields_ac_3d (MagneticACFEMPhysics3D, tetrahedra only)
- `definition_ac3d.py` (registered last by definition.py) reuses the magnetostatics_3d mu_dc Params and the 2D AC
  mu_dc_loss Param; its own `sigma_dc` Params equal electric_currents' field by field (contract
  magnetic_not_potential). Own role `MAGNETIC_AC_3D_LINEAR_ROLE` ('auto' = cudss on tetrahedra), the same
  RecycledFactor as 2D; estimates from the shared `physics/harmonic_direct.py` with its own operator property names.
- Gauge: alpha M (alpha = gauge_regularization nu0 / L^2) on every window element, conductors included. Every load
  must stay orthogonal to gradients (coil: int T . curl W, never int J . W of a projected J; faces: the natural n x H
  load), else the regularised solve amplifies the gradient part by 1 / alpha. The energy scalar excludes the alpha
  term, so W = L I^2 / 4 holds to ~alpha (self-test tolerance 1e-4).
- Dofs no window element touches (a PML shell) are held at 0; insulation faces hold the face dofs (n x A0 with an
  external field: A0 = B x (r - centre) / 2 lies in Nedelec degree 1, prolongated exactly to degree 2).
- Affine elements only: a curved (P2 geometry) mesh raises in prepare (the coil load and post-processing use the
  affine map). The solver is a `nedelec_common3d.NedelecMagnetics3D` like the transient 3D one (space, faces, probes,
  material arrays, coil load, held dofs, Lagrange post-processing, conductor binding, mirror factors): change a
  helper there, not in one solver.
- Stranded coils: drive circuit hands the current to the external_circuit feature (core.circuit Schur complement:
  `circuit_ports` / `circuit_solve`; the held-dof part of load . A is the port offset). A frequency change rebuilds
  the whole operator (no kept curl matrix as on triangles).
- Solid conductors (feature solid_conductor, `ACSolidConductor3D`): terminals are window sides (insulation or
  antisymmetry, the conductor's faces there); phi0 is solved once on G^T M_sigma G (`_bind_conductor`, real Cholesky,
  released), g = G phi0, c = M_sigma g. A rows K a + j omega M_sigma a + alpha M a + V c = f; current I = j omega c . a
  + V G_c. Current / circuit drive borders the system with q = V / (j omega) (A column j omega c[free], border row
  [j omega c^T, j omega G_c]): complex SYMMETRIC, so the same LDL^T path; voltage drive is the load -V c. The held
  dofs enter the current through j omega c[fixed] . fixed values. The Poynting identity Re(V I*) / 2 = conductor loss
  + its magnetic loss is exact (the gauge term is real and only moves Im). A circuit port of a conductor: column
  1 / current_factor on its border row, voltage scale j omega current_factor voltage_factor. `_bind_conductors`
  caches on coil / conductor ids, sigma_eddy and the face kinds.
- Mirror planes (both 3D A types; validation `definition_ac3d.nedelec_mirror_issues`, face-kind check
  `_check_mirror_face_kinds` in finalize): symmetry = n x H = 0 (+1, PMC numerics), antisymmetry = n x A = 0 (-1,
  insulation numerics); a plane declared by another physics takes the sign of THIS physics' face kind there (PMC +1,
  insulation -1, magnetic_field refused). Refused: parity sectors, an external_field beside a plane (A0 is not
  mirrored). Factors: coils `mirror_factor` 2 per plane reached (series: V, flux linkage, R_dc x m); conductors
  `current_factor` 2 per even plane reached (parallel), `voltage_factor` 2 per odd plane holding a terminal (series);
  an odd plane reached elsewhere, a terminal on an even plane or both terminals on planes raise. Drive values
  belong to the UNFOLDED device (the drawn part gets V / voltage_factor, I / current_factor; coil voltage / m),
  unlike the 2D types, whose solid-coil current is the drawn part's. Every total (`_energies`, `_totals`, core loss
  through `set_totals(..., window_mirror_factor)`) is drawn-part internally and multiplied by
  `window_mirror_factor` in `scalars()`: a new total or a new energy (e.g. hysteresis) must go the same way.
- `lorentz_force_density()` -> (f_x, f_y, f_z) element means of Re(J x B*) / 2 (coil + eddy + conductor J) from the
  solution_state data only (A, conductor voltages, circuit currents).
- Heat: magnetic_3d_heat_induction (`coupling/definitions_acdc.py`) sums the state fields q_eddy + q_magnetic
  (`loss_couplings.StateLossHeatSource`); no self-test of its own yet.

## magnetic_fields_transient (MagneticTransientFEMPhysics, planar triangles only; hysteresis, moving band)
- Own step loop (not `quasi_static_step`): backward Euler over [t, t + dt], fields and probes belong to t + dt; dt None
  / inf only samples the probes. dt_limit = time_step.
- P1 A_z on the window: B is constant per element, so the hysteresis state (`hysteresis.JilesAtherton`) lives per
  window element (window positions `_hysteretic`, where ja_ms > 0). The model is inverse (B in, H out) and
  component-wise; `evaluate` never mutates, `accept(trial)` commits after the Newton loop converged. Its JA arrays are
  optional material arrays (`OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA`); a JA change after the first step raises.
  Explicit Euler sub-increments are never coarsened: an evaluation needing more than `MAX_SUBSTEPS` raises (also on a
  diverging Newton trial, which then reads as a time-step error; there is no step rejection).
- Newton: operator = K(dH/dB, swapped per axis as the linear nu) + M_sigma / dt, one new revision per iteration
  (RecycledFactor recycles the previous factor by GMRES first); a model without hysteretic elements keeps one
  operator per dt and solves each step once. Non-convergence raises (no silent last iterate).
- Circuit ports: column = coil load (turns dir / S int phi) on the free dofs, voltage_scale thickness / dt, series
  R_dc, offset -thickness / dt load . A_start; the circuit's transient solve is pending until `circuit.commit()`
  after convergence (a Newton loop solves a step several times). The factor is complex (RecycledFactor) though the
  system is real: real parts are kept.
- Eddy currents outside a solid_conductor have no electric potential (such a conductor may carry net current, joined
  at infinity); windings carry no eddy current. Solid conductors (feature solid_conductor, `SolidConductor`): one
  uniform potential gradient u per conductor, J = sigma (-dA/dt + u), voltage u thickness. Voltage drive puts
  coupling V(t) / thickness on the load (coupling = int sigma phi); current drive borders the free block with one
  row per conductor in the unknown w = u dt (`_with_border`, symmetric: column -coupling / dt, diagonal G / dt, G =
  int sigma; row rhs I(t) - coupling . A_start / dt), so every solve, factor and Newton update sees the augmented
  size and `circuit_ports` columns are zero-padded on the border. Each needs sigma_dc > 0 on every element and must
  miss coils, other conductors and the band (build raise). q_eddy / eddy_loss use the exact P1 mean of
  sigma (u - dA/dt)^2. Not circuit-drivable yet (a circuit port would add a voltage unknown to the border).
  `w_hyst` / `hysteresis_energy` integrate H . dB by trapezoids per step (stored plus dissipated;
  the loss only over closed cycles). `q_eddy` is the exact P1 element mean of sigma (dA/dt)^2 (its integral x
  thickness is eddy_loss).
- Permanent magnets: remanence_x / _y (the magnetostatics Params, optional arrays) enter the constitutive law of the
  linear elements, H = nu (B - B_r) (`_remanent` = nu B_r), so the residual carries the load int nu B_r . curl phi
  (the weak form of the face sources magnetostatics uses) and the tangent is unchanged. Not beside ja_ms (validation
  error, build raise) and not in the moving band. A remanence change rebuilds like a material change. Torque against
  angle: with no conductor and no hysteresis each step is static, so a turning band traces the static torque curve
  in one run (or speed 0, one step and a parameter sweep of initial_angle).
- Heat port `take_loss_power(out)` (coupling magnetic_transient_heat_loss, transform `loss_couplings.py`): the
  accumulated q_eddy dt plus the hysteretic step work per element since the last call, divided by that window's
  time, then the window restarts (one reader; saved by solution_state, cleared by reset_records). False for an empty
  window: the coupling hands None and heat keeps its last source.
- Moving band (`moving_band.py`, feature moving_band, one per physics): the annulus elements leave the FEM (`active`
  = window minus band; every element array of the solver is over `active`, not the window) and an analytic Fourier
  annulus couples the circle dofs: a dense block whose rotor-stator part turns with exp(-i n theta); the rotor is never
  re-meshed or moved, so rotor fields, probes, loops and B / H components are in the rotor frame. Both circles must be
  mesh lines (draw circle objects of the band radii) and no element may straddle them (checked at build). Harmonics
  stay <= half the nodes of the coarser circle (aliasing). The torque is the exact -dE_band/dtheta of the discrete
  system (= Maxwell stress = Arkkio for the Laplace band). Only the rotor-stator part depends on theta: `bind` fixes
  the pattern, the other blocks and the field basis at the band centroids (`flux` evaluates there only). A model
  without hysteresis keeps the whole factor matrix (`_turning_operator`, border included) and overwrites just those
  entries per angle (`_turned_operator`; located by NaN placeholders, so nothing may drop or combine them); hysteresis
  re-adds `band.matrix(theta)` to each new tangent. The matrices of all angles share their index arrays: never sort or
  edit them in place. The band block is linear in A, so it cancels from the Newton right-hand side (FEM part only
  there). Several bands
  (several rotors) are refused: `add_moving_band` raises on a second one and validation errors.
- Dynamic band (motion 'dynamic'): backward Euler J (w - w_n) / dt = T_em - T_load(t, w, theta) - b w, theta =
  theta_n + dt w, coupled by `_solve_motion`: a secant on the scalar r(theta) = theta_n + dt w(T_em(theta)) - theta,
  each iterate a full field solve (`_solve_field`, the Newton loop) at that angle, first a fixed-point step from
  theta_n + dt w_n. Do not replace it by the plain fixed point: it diverges once dt^2 k / J > 1 (stiff magnetic
  spring) or dt c / J > 1 (eddy damping c). The accepted speed is (theta_n+1 - theta_n) / dt, so field, torque and
  angle agree to angle_tolerance; non-convergence raises. `MovingBand.speed_after` solves the scalar speed equation
  (secant; nonlinear loads in w are fine). The band state (theta, speed, bookkeeping) is in solution_state.
- Energy bookkeeping (`_finish_step`, scalars input_energy / magnetic_energy / numerical_dissipation /
  energy_balance_error, band _mechanical_work): exact for the backward-Euler step up to the solve residual, because
  dA . R(A_n+1) = 0 splits into trapezoid work + (1/2) dH . dB and the band term dA . K_b(theta_n+1) A_n+1 into the
  band energy change + the frozen-flux rotor work E_b(A_n, theta_n) - E_b(A_n, theta_n+1) + (1/2) dA . K_b dA. Keep
  it exact when adding terms: B / H at rest (magnets: H = -nu B_r) seed `_last_B` / `_last_H` before the first step,
  `_finish_step` must take `band.matrix` at the ACCEPTED angle, and a time-dependent held A (not
  present: held dofs are 0) would break it. The mechanical side (kinetic + friction + load energy) is NOT exactly
  the rotor work: backward Euler damps the swing by (1/2) J dw^2 per step and T(theta_n+1) dtheta differs from the
  frozen-flux work by O(dt).
- Run-time estimate (`definition_transient._time_estimate`): the constants `_SOLVE_*`, `_OPERATOR_*`, `_TURNED_*`,
  `_STEP_*`, `_JA_*`, `_BAND_*` count the passes and numpy calls of `_solve_field`, `_operator`, `_turned_operator`,
  `_finish_step`, `JilesAtherton.evaluate` and `MovingBand.cross_block` / `matrix` / `flux`: change them with that
  code. newton_iterations counts field solves (all angles and Newton iterations). Circle nodes come from
  `_band_counts` (shared with the memory estimate; circle objects of the radii).
- Core loss (`core_loss.py` numpy model, `definition_core_loss.py` feature for all three types, field q_core, scalar
  <feature>_loss, coupling magnetic_heat_core_loss): a post-process, no feedback on the field. Phasor types use the
  ellipse major semi-axis of the B phasor (rotational loss not modelled) at quadrature points (triangles, tetrahedra)
  or cell centres (tensor), totals x window_mirror_factor (2D) and rings; the transient type keeps windows per element
  (`TimeDomainCoreLoss`): sums of |dB/dt|^p dt per step and 16 projection extremes for dB_pp (refined by a parabola),
  closed every `period` of accumulated step time; q_core holds the last closed window (0 before the first). Elements
  in the moving band are refused. Overlapping core_loss selections raise. Densities from the region parameters only:
  a core with sigma_dc or Jiles-Atherton also has that loss resolved, so the heat coupling would count it twice.

## magnetic_fields_transient_3d (MagneticTransientFEMPhysics3D, tetrahedra only)
- On `nedelec_common3d.NedelecMagnetics3D` with the AC 3D solver (helpers, conductor binding, mirror planes and
  factors: see magnetic_fields_ac_3d; the same unfolded-drive and totals rules).
- Unknown: real A on Nedelec degree 1 / 2 (`discretization`). The gauge alpha_e = gauge nu0 / (mu_e L^2) is per
  element, with the largest initial mu (bh_curve: 1 / (mu0 initial_reluctivity)). Time schemes: variable-step BDF2
  (backward Euler on the first step) or backward_euler. The factor is real (`RecycledFactor(real=True)`;
  harmonic_direct estimates with value_bytes 8).
- Operator: one FixedPatternCsr over the window element dofs, with one group per `NONLINEAR_CHUNK` saturating
  elements. Constant data = curl (linear elements) + gauge + (c0 / dt) sigma. It is rebuilt only when c0 / dt changes.
  A model without saturation sets the matrix once per key. A saturating one adds the tangent blocks
  (`fem.assembly3d.nedelec_curl_tangent_blocks_3d`) every Newton iteration.
- Constitutive seam: `constitutive_points(flux, curve_index, ...)` returns (H, dH/dB as 6 pair entries, energy
  density) per quadrature point of the single-valued laws (index -1 the saturation_polarization law, k bh curve k);
  `_points` sends curve index HYSTERETIC (-3) to `hysteresis3d.HysteresisPoints3D`. A new law goes there, not into
  Newton.
- Newton minimises W_nl + z C z / 2 - load z with an Armijo line search (system_fem constants). Port currents stay
  frozen in the line search. Non-convergence raises. The step measure is the change of B at the saturating elements'
  rule points, never of A: A's gradient part is fixed only by the gauge mass, so each solve of the full state moves
  it by ~ cond x eps |A| (measured 4e-3 relative at gauge 1e-9, steady across iterations) while B is unchanged.
- Solid conductors: terminals are window sides (`plus_face` / `minus_face`, which must be insulation sides of the
  conductor). The terminal potential phi0 is solved once on G^T M_sigma G (a real Cholesky factor, released after).
  Voltage drive is a load; current / circuit drive borders the system with q = V / s (`_bordered_matrix`). Circuit
  port of a conductor: column 1 / current_factor on its border row, scale s current_factor voltage_factor (a coil:
  scale, R_dc and offset x mirror_factor).
- The external circuit is backward Euler only: bdf2 with a circuit drive is a validation error and a finalize raise.
  A voltage-driven coil beside a circuit is refused for the same reason.
- Heat: magnetic_transient_3d_heat_loss (`coupling/definitions_acdc.py`) reads `take_loss_power` (window-averaged
  q_eddy plus the hysteretic work rate) like the planar type.
- Self-tests (`selftests_transient3d.py`) set gauge_regularization 1e-9 where an identity is checked to 1e-5 or
  better (the default 1e-6 shifts the energy at that level). The backward-Euler slab loss tolerance is 5e-2
  (numerical damping, about 3.5 %).
- Gauge vs round-off: alpha_e divides by mu_r, so the step operator's condition is ~mu_r,max (order L / h_min)^2 /
  gauge (`_gauge_condition`). Its product with eps is each solve's relative round-off (mostly in A's gradient part,
  which the residual's C A and B then carry): near 1 a tight Newton tolerance is unreachable (the JA slab at gauge 1e-9:
  ~2 on quadratic elements stalled at 2e-8, so that case runs 2e-7). Finalize warns above GAUGE_ROUNDING_WARNING
  (nonlinear models), a Newton failure names the gauge above GAUGE_ROUNDING_HINT. A smaller gauge for a cleaner
  identity is only safe while this stays well below 1.
- Hysteresis (Jiles-Atherton where ja_ms > 0; `hysteresis.JilesAtherton` with components=3, explicit sub-increments):
  one state row per element at degree 1 (constant curl), per point of tetrahedron_rule(2 x order) at degree 2
  (`HysteresisPoints3D`, parameters repeated per point). Every `_nonlinear_terms` pass is a trial (`begin`,
  `evaluate`); `_advance` commits the last pass, which is the converged A; `commit` raises unless every row is
  covered. `JilesAtherton.accept_rows` builds new arrays, never in place: solution_state holds the state by
  reference. Sub-increments are full size plus one remainder per row, so the integrated H(B) is continuous; never split
  a change evenly over a count (H(B) then jumps where the count changes and a step whose solution falls in the jump has
  no root). The sub-increment loop exists twice, numpy and the numba twin 'magnetic.jiles_atherton' (both types use it):
  change both together. Tangent: the diagonal slope at the START of the last sub-increment, the exact derivative of that map (the
  slope after it is not), floored at MIN_TANGENT_FRACTION / mu0 (solver_transient_fem). H(B) has a kink at the accepted B (rising and falling slopes
  differ ~6x near saturation), so the first pass of a step takes `reversible_slope`, the stiffer side: the old
  direction's soft slope overshoots a reversal and the points of a degree 2 element end up on both sides. Newton
  globalises by the residual norm (`_residual_step`): the trapezoid JA energy matches H(B) only to the sub-increment
  size, so Armijo on Phi stalls. Its residual test and line-search floor add the round-off of H = B / mu0 - M
  (FIELD_ROUNDING x max |B| / mu0 x int |curl W_i| over the JA elements, `_curl_mass`): where the applied field passes
  0 the loads and internal force vanish while B stays remanent, so a purely relative test cannot pass. Refused: ja_ms beside J_s or a bh_curve, JA parameters changed after the first step
  (materials_changed), a changed JA element set during a run. The gauge takes the initial JA permeability 1 +
  chi_an(0) / (1 - alpha chi_an(0)). Component-wise along x, y, z: no rotational (vector) hysteresis.
- Energy bookkeeping (`_bookkeeping`; scalars input_energy, numerical_dissipation, energy_balance_error): the step
  equation dotted with dA, input = int H_n+1 . dB (right-point work) + dA . M_alpha A_n+1 + dt (eddy + mechanical
  power) + (dA - dt rate) . (M_sigma rate + sum V c - C A_n+1) (the BDF2 remainder). `energy` / w_mag count the
  single-valued materials; the JA elements' work goes to w_hyst (cumulative), hysteresis_energy (trapezoid int (H_n
  + H_n+1) / 2 . dB) and the heat port. It closes to the Newton residual for both schemes only while the matrices
  and the post-processing share tetrahedron_rule(2 x order) (the motion term is assembled on it for that reason); a
  new energy term must enter the dotted step equation and one named total. `_energies` hold the drawn window;
  `scalars()` multiplies them by `window_mirror_factor`.
- Step post-processing runs every step on every element: its rule-point kernels are `transient_points3d.step_kernels`
  (numba, with a numpy twin: change both together). Run-time estimate: `_STEP_*`, `_FIELD_*`, `_LAW_*`, `_NEWTON_*`,
  `_TANGENT_*`, `_OPERATOR_PASSES` in `definition_transient3d.py` count the passes and numpy calls of those kernels,
  Newton and the tangent operator: change them with that code.
- Lorentz: `lorentz_force_density()` (`model.solver_hooks.LorentzForceSolver`, the magnetic_solid_lorentz_force_3d
  source hook) = element means of rule-point J x B, J = coil + sigma E (+ sigma v x B on moving conductors).
  `lorentz_scalars`: totals per coil, conductor and moving region and of the window (`lorentz_*`) about the model
  origin, unfolded over the mirror planes each body reaches (`lorentz3d.unfold_totals`: the image under x' = L x + t
  has F' = L F, M' = det(L) L M + t x F'; two planes on one axis raise).
- Moving conductors (`motion3d`, feature moving_conductor): Eulerian only, J = sigma (E + v x B) with a prescribed
  rigid translation or rotation; the operator gains -C, C_ij = int sigma (v x curl W_j) . W_i (nonsymmetric:
  `RecycledFactor(symmetric=False)`, LU; Newton uses the residual search). The conductor must be invariant under its
  motion, which is NOT checked: a finite plate translating across the window or a non-round rotor gives a wrong
  answer without an error. Build refusals: overlap with a coil, solid conductor, JA element or another moving region;
  an element without sigma_dc; element Peclet mu sigma |v| h / 2 above max_peclet (no upwinding); a mirror plane the
  motion does not map onto itself (translation needs v parallel to it, rotation an axis normal to it). Outputs
  `<region>_power` = int v . (J x B) dV, `<region>_axis_torque`, mechanical_power / mechanical_energy (in the
  balance). Not done: a moving mesh (the 3D moving band: a non-matching sliding interface on tetrahedra, mortar or
  Nitsche, and the meshers give no sliding / periodic interface), a speed from the equation of motion (C scales with
  omega: one refactorisation per step; moving_band.MovingBand's mechanics would carry over), upwinding (no SUPG for
  edge elements here), JA or solid conductors in moving material.

## Self-tests
- Tensor (`selftests.py`, `selftests_ac.py`, `selftests_backend.py`): expectations are the exact DISCRETE solutions on
  the run's cells (`_planar_line_solution`, `_axisymmetric_line_solution` with the doubled axis conductance), float64
  CG 1e-12, tolerance 1e-6; circuit-row / Poynting identities enter the error scaled by 1e-6 / 1e-10. Triangles
  (`selftests_fem.py`) use the CONTINUOUS closed forms (P2 holds piecewise-quadratic A exactly). No tensor
  flux-driven saturation case; Anderson deep saturation is the example `bh_curve_table_core.json`.
- 3D extras: `selftests_lorentz3d.py` (registered by coupling/definitions_magnetic3d: a tensor coil's torque in a
  transverse field against I x the flux-linkage change of an axial field, and the solid_mechanics_3d body force it
  receives; a transient-3D solid-conductor bar: F = I L x B and its moment),
  `selftests_transient3d_hysteresis.py` (a JA layer in a uniform sine field against the scalar JA model solved for
  H(t); heavy), `selftests_transient3d_motion.py` (a square bar spinning in a transverse field: the low-Rm drag torque
  -sigma omega B0^2 L w^4 / 12; Rm 6e-4, so the reaction field's error stays below the 1e-4 tolerance).
- `selftests_core_loss.py` (registered by definition_ac and definition_ac3d) and `selftests_transient_motion.py`
  (definition_transient): air in a held external field gives an exactly uniform B, so the AC core-loss totals are
  checked against density x volume at round-off; the pendulum / synchronous rotor use a weak magnet (B_r 0.01 T in
  0.25 T) so the magnet's image torque stays ~1e-3 of the field torque, and compare against the measured stiffness
  where the P1 band traces (~1e-2) would dominate.
- `selftests_mirror3d.py` (registered by definition_ac3d and definition_transient3d) compares half against full
  models of the 3D A types: tolerance 2e-3, because builtin Kuhn-cube tetrahedra are not mirror-symmetric (the half
  mesh is not the full mesh cut in two). It reuses the busbar / coil builders of `selftests_ac_fem3d.py` and
  `selftests_transient3d.py`. The busbar (`selftests_ac_fem3d.bus_spec`) fills the window between PMC y sides and
  insulation z faces: the 1D sheet Z = L k / (2 sigma W tanh(k d / 2)); its DC run at 1 Hz has a gauge error ~1e-7.
- Paper-matched versions of the needle templates (Carey 2026 Eq. 2): `experiments/Ben_flux/` (3D: `needle_3d/`).
