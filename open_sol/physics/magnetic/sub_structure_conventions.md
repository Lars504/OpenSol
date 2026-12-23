# open_sol/physics/magnetic — conventions & gotchas

Sub file of the root `structure_conventions.md`. Module contents: `structure_index.md`; the solver classes' docstrings
hold the discretisations (unknowns, face rules, drives, coils, energy / linkage). DiffusionSystem (assembly, held
cells, anchors) and the damped iteration are in the core sub file, FEM assembly in the fem sub file.

## Layout and registration
- `definition.py` registers magnetostatics, magnetic_fields_ac (reusing the magnetostatics mu_dc Params, face /
  held-region FeatureTypes and `validate_magnetic_common`; `sigma_dc` Params and arrays shared with electric_currents),
  then magnetostatics_3d (own per-axis mu_dc Params, the 2D saturation / bh_curve / nonlinear settings objects), then
  magnetic_fields_ac_3d (tetrahedra only), then magnetic_fields_transient (triangles only, `definition_transient.py`).
  magnetic_fields_transient_3d (tetrahedra only, `definition_transient3d.py`), then magnetic_fields_h_transient
  (`definition_h.py`, planar or axisymmetric triangles; it reuses the mu_dc / sigma_dc Params, the magnetostatics J_s /
  bh_curve Params with H-formulation help texts and the superconductor FeatureType of
  `definition_magnets.superconductor_feature(grids, description=)`; its saturation helpers `h_saturation_issues`,
  `add_h_bh_curves`, `h_saturable_fraction` and the magnet ones, `H_MAGNET_SETTINGS`, `H_REMANENCE_HELP`, `h_magnet_*`,
  are public for the 3D type), then magnetic_fields_h_transient_3d
  (`definition_h3d.py`, tetrahedra; the magnetostatics_3d mu_dc, J_s and bh_curve and AC 3D sigma_dc Params, the
  `INFINITE_ELEMENTS_H_3D` feature of `infinite_elements.py`), then magnetic_fields_h_ac (`definition_h_ac.py`,
  triangles; the 2D H rules and callbacks of `definition_h`), whose `register` also registers magnetic_fields_h_ac_3d
  (`definition_h_ac3d.py`, tetrahedra; the rules and callbacks of `definition_h3d`, the settings and phasor rules of
  `definition_h_ac`), then
  magnetostrictive_vibration
  (`definition_vibration.py`, triangles; it reuses the mechanics and magnetic material Params), then
  magnetostrictive_vibration_3d (`definition_vibration3d.py`, tetrahedra; the 2D type's settings, materials and
  `COIL_DRIVE_PARAMS`, the AC 3D validation and coil helpers). Both transient
  types also register `definition_machine`'s machine_outputs / machine_series (rotating-machine post-processing).
  `selftests_coupled.py` is registered by coupling/definitions_magnetic, `selftests_curie.py` by
  coupling/definitions_curie (the six Curie Params live in `definition_curie.py`, added to the material Params of the
  six types the coupling targets; `curie_issues` warns from each of their validates; the others: section "Curie
  law"); `selftests_ac.py` holds only `magnet_ac_axisymmetric_graded` (the psi-form cases of `selftests.py` run
  through the AC solver).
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
  (`KEPT_PRECONDITIONER_ITEM`, `solver_item('linear', ...)`). A saturating tensor solve (not newton, fem_order 0)
  rewrites the prepare / solve steps for the kept preconditioner (`kept_preconditioner_kind`, `_kept_step`: it raises
  when the shared prepare title changes).
  magnetic_fields_ac: `definition_ac._harmonic_method` wraps the shared `physics/harmonic_direct.harmonic_direct_method`
  (mirrors RecycledFactor; tensor: host system built in the study; triangles: in finalize, run time of the 'linear'
  job only); its run-time labels are `harmonic_direct.*_ITEM`. Every complex-LDL^T type (magnetic AC 2D / 3D,
  transient, electric_currents_ac) uses harmonic_direct with its own operator property names, never another
  definition's private helpers; shared Params / checks go through public aliases (`MAGNETIC_AC_MATERIAL_PROPERTIES`,
  `FREQUENCY_PARAM`, `MAGNETOSTATICS_MATERIAL_PROPERTIES`, `validate_whole_window`,
  `circuit_feature.validate_circuit_drive`).
  3D A types: magnetic_fields_ac_3d = harmonic_direct_method with `ac3d_teaching` and, with solid conductors,
  `conductor_potential_step(back_end=)` (its `before=`; the factor kind follows `factorize_host`); magnetic_fields_transient_3d = `_transient_method` (assemble,
  terminals, time_steps, factorise, solve, fields: a change of the step loop, Newton or the post-processing changes
  its texts and item lists). Both book the cuDSS factor on the 3D fill law (`cudss_ldlt_items(dimensions=3)`) with
  the bordered conductor rows in the unknowns (`bordered_conductor_rows`), the transient one an LU
  (`symmetric=False`, as RecycledFactor) with moving conductors, as the AC one; the conductor's
  terminal-potential Cholesky is the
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
- Exact psi-form half cells (graded r, radial interfaces): each x half cell has resistance int r / nu dr =
  (dr / 2)(r_c -+ dr / 4) / nu, set by `_bind_geometry` as `DiffusionSystem.set_half_cell_ratios(0, 1 - dr / (4 r_c),
  1 + dr / (4 r_c))` with the AXIS cell's lower ratio 1 (conductance_factor 2 already carries its exact r_c / 2; never
  both). The same half lengths (`self._half_x`) go to ac_operator (`half_x=`) and `face_drive_terms` (remanence
  r_c B_r integrated per half; the axis half still halved), and the x_hi ring holds psi = B r_f^2 / 2 at the ring's
  inner face. So B_z piecewise uniform in r (interfaces on x faces) is discrete-exact for any grading and mu contrast.
  y (z) faces keep the midpoint 1 / r_c, and the AC eddy mass sigma A_cell / r_c is the midpoint rule (exact for
  A_phi linear in r across the cell). The core refuses half ratios with c_xy, held walls and cut-cell apertures: an
  axisymmetric anisotropic or cut-cell tensor run raises there.
- w_mag in saturating material is the curve energy int_0^B H dB on every magnetostatics mesh kind (triangles: Newton's
  energy; tensor 2D / 3D and tetrahedra: `saturation.curve_energy_density` overwrites the secant nu B^2 / 2 on the
  saturating cells / elements in `_update_fields`; anisotropic J_s on the 2D tensor weighs each axis's curve by B_c^2
  / |B|^2, an approximation). The energy SCALAR differs: tensor / tetrahedra keep `field_energy` = the secant identity
  W = I Lambda / 2 (not the integral of w_mag), triangles the curve energy. magnetic_fields_transient (2D / 3D) also
  reports int H dB; magnetic_fields_ac reports the time average Re(nu) |B|^2 / 4 of its (effective, ac_nonlinearity)
  reluctivity: neither is comparable cell by cell with a static saturating w_mag. Its memory: CURVE_ENERGY_ARRAYS.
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
- External field beside mirror planes (every magnetic type): `mirror_fields.py` holds the rule (B normal to the plane
  where the vector potential is even or the scalar potential odd, along it otherwise; the reference point c of the
  applied potential on every odd plane, `reference_point`; two odd planes on one axis with the potential varying
  between them refused). Validation `definition_magnetostatics.external_field_mirror_issues` (potential 'vector_2d' /
  'vector_3d' / 'scalar_3d'), build twin `check_external_field`. The hold skips the mirror faces: the tensor
  `_external_ring` (2D and 3D) leaves the ring layers of mirror faces free, `system_fem.set_external_field(...,
  mirror_faces=)` and the tetrahedra magnetostatics hold only non-mirror faces, the Kelly natural-edge test excludes
  the held faces. A new type with an applied field goes through the same three calls.
- RerunSolver (sweep reuse_build): every magnetostatics / magnetostatics_3d solver (tensor 2D / 3D, triangles,
  tetrahedra) follows current_source densities (2D: `add_source` of the difference) and coil currents
  (`set_coil_current`); magnetic_fields_ac follows `frequency` (`set_frequency`), not its coil values. Tensor 2D keeps
  the live current in `_coil_currents` (CoilRegion.current stays the build value); the triangle / 3D coil objects are
  mutable and `current` IS the live value (only set_coil_current writes it; the tetrahedra T cache keys on it). A
  source / coil change keeps the operator: linear solves reuse the factor, Newton (triangles) starts from the last
  value's A, the saturation loops from their kept ln nu / ln mu state. Triangles' reset_records also takes the
  nonlinear magnets back to virgin caps (demagnetisation is the previous value's history, as in a fresh build).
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
  covers s down to ~0.12). Tables reach `add_bh_curve` per `ctx.material_regions` entry (user-set or a library
  'B-H' table, merged alike: materials sub file); `Simulation.add_material` hands a merged bh_curve to `add_bh_curve`
  of every physics on the domain that has one, refuses it when a present magnetic type reads it but no physics there
  takes it, and refuses a curve-less material over earlier curve cells (curves are never removed).
- Types that read mu_dc but not the curve say so in validation for any merged bh_curve: magnetic_fields_ac /
  _ac_3d with ac_nonlinearity 'none', magnetostrictive_vibration(_3d) (tanh law of J_s). A new such type does the same.
- `use_library_curve` (`definition_magnetostatics.USE_LIBRARY_CURVE`, a 'bool' merge directive: materials sub file
  "Table opt-outs") is declared by every type that reads or warns about bh_curve (a new one adds it beside its curve
  Param); merged properties never hold it, so code keeps testing only `properties.get(BH_CURVE_PROPERTY)`. Messages
  about a library curve append `library_curve_note`, which names the opt-out.
- Energy / inductance are secant values; `field_energy` (1/2 u^T K u) is the discrete identity W = I Lambda / 2, w_mag
  (centre B; the curve energy on saturating cells) integrates to it only in linear cells and only approximately at
  interfaces.

## magnetostatics_3d (MagneticPhysics3D, tensor)
- Against 2D: no xx / yy swap (c = mu_dc per axis); face kinds swapped (insulation = Neumann default, symmetry =
  Dirichlet u = 0), so FACE_FEATURE_SIGNS are opposite (insulation +1 = phi_m even): B / H declare `polar_*`
  parities, J `axial_*`. Currents only through `coil` (a free J has no T without a solve).
- External field beside mirror planes: potential 'scalar_3d' (symmetry phi_m = 0 is the odd plane: B normal to it;
  insulation B along it); phi_m0 = -B0 . (r - c) / mu0 with c = `mirror_fields.reference_point` (default the window's
  lower corner), on the tensor ring and the tetrahedra faces alike.
- Corner anchor: a new holding method must call `_release_corner_anchor` BEFORE holding cells, else the next assembly
  may clear a user-held corner cell.
- W = Lambda I / 2 holds to the CG residual only when every held cell is at 0 (corner anchor); a ring, ideal iron at a
  potential or a symmetry face add a boundary term. `field_energy` and `coil_results` read the same
  `_total_face_flows`: keep them on the same face sets.
- Saturation: one isotropic ln mu_r state; both curves propose H-based (2D runs J_s B-based); J_s cells need equal
  mu_dc_xx / _yy / _zz.
- A staircased high-mu body has excess polarizability first order in h (a mu_r 1000 sphere: +6 % / +3 % core field at
  a / 10 / a / 20): compare it only after first-order Richardson. The Ampere checks of `selftests_3d.py` telescope
  only on uniform cells across the winding.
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
- Coil results carry 'energy' (also tensor): the identity check (in magnet3d_fem_cpu_gpu) reads it there, since field
  derived values raise on tetrahedra. The mirror-plane totals (unfolded energy / linkage, mirror_factor) are checked
  by the 'reference_half' run of magnetic_ac_3d_coil_inductance (`selftests_ac_fem3d`); the slab self-tests check
  only fields beside a symmetry face. Not done: nodal B display.
- Pointwise B (`flux_sampler`, read by charged_particle_tracing): the element means plus mu (X_k - mean X) at the
  four corners, X = mu0 T - grad u (linear on affine elements; B_r stays in the means), built lazily from
  `_flux_drive` = (assembled mu, total-T dofs) that `_update_fields` records with the means and solution_state keeps
  by reference: coil currents are live values, so a restored snapshot must not read the current ones. A new B term
  joins `_chunk_flux`, and `_build_flux_sampler` too unless it is constant per element. Linear order without a coil
  returns the means (exact, no corner table).
- BEM exterior (`bem_exterior.py` feature over `model.definition_bem_exterior`, `set_bem_exterior`; derivation in the
  solver's header comment): the block of fem.bem_coupling at coefficient 1 (mu_r of air in the units of u = mu0
  phi_m), built in `_prepare_assembly` and kept while the plane signs repeat (insulation / unset face +1, symmetry
  -1). Only the total B_n meets Gamma, so any material may lie on it; the one condition is n x T = 0 there
  (`_check_exterior_coils`: every Nedelec dof of a coil's T on an exterior edge; a new source field H_s needs the same
  check). Default faces (none selected): the window faces without a magnetic_insulation / symmetry feature that are no
  model mirror plane (`bem_exterior.exterior_faces`, from the spec: feature order does not matter; a new face feature
  of any type with the exterior joins `_FACE_FEATURES`).
- It replaces the corner anchor (phi_m = 0 at infinity); external_field holds no face then: `_incident_field` is a load
  in `_drive_load`, c on the symmetry planes. `_exterior_energy` joins the energy (the drawn part's exterior: the
  images are in the block, `window_mirror_factor` unfolds it like the window), so W = Lambda I / 2 holds. An insulation
  plane that no other physics makes a mirror plane is imaged but not unfolded: the totals are the drawn part's.
- Ideal iron counts its potential from infinity; a net flux to infinity beside it gives one runtime warning
  (EXTERIOR_FLUX_TOLERANCE, uncalibrated). Free elements conserve the flux by themselves.
- Self-tests that read volumes: the sample lattice has 96 points along the longest side whatever the element count
  (`fem/domain3d.py`), so a slender box makes the reads cheap, a coarser mesh does not.
- Lorentz force (both 3D layouts; totals and unfolding in `core.body_totals`, `lorentz3d` keeps rule_positions):
  only the coils carry J (no eddy currents), so the totals per coil are int J x B dV of its own J (tensor: J from the
  centre gradient of T, moments about the cell centres, cached per n_solves; tetrahedra: current x curl(T per
  ampere) x B at the rule points in `_coil_linkages`) and `lorentz_force_density()` is J x B per cell / element
  (tensor: persistent full-grid buffers, one component at a time). Scalars `<coil>_force_x .. _torque_z` (about the
  model origin) unfold over the mirror planes the coil reaches (`CoilRegion*.touched`).
- Bias source of the AC small-signal solves (`bias_reluctivity`): the tensor from B-indexed curve terms at the
  element's B_rms, while the loop itself is H-indexed: both are the same curve, so at the fixed point they agree.
- Nonlinear magnets (`magnet_newton3d.py`, `_solve_magnets`): any free element with magnet_coercivity > 0 switches the
  whole physics from the linear / Anderson path to Newton on G(u) = u . K0 u / 2 - f0 . u + mu0 int int J . dH dV, the
  saturating elements included (same discrete problem as the loop: one |H|_rms per element, so their tangent has a
  rank-one part). K0 has mu_r = 1 in the nonlinear elements (never 0: it must stay in `system.active`); the tangent
  rest is the one `system.extra_terms` entry `TANGENT_TERM`, removed after the solve, so the operator left behind is
  a tangent without a name: whoever needs an operator afterwards assembles its own (`_frozen_magnets` of
  inductance_matrix). nonlinear_tolerance / _max_iterations hold, nonlinear_method / _relaxation do not.
- After that solve `_assembled` holds mu_dc in the magnets and the secant mu in the iron; the magnets' P = B - mu0
  mu_dc H plays the remanence, per rule point, in `_chunk_flux` (its B_r return is (m, 1 or q, 3)) and the probes. The
  shown fields are the solve's, read through `_solved_magnet` (a shallow copy of the law before the commit): never
  read `_magnet` for them, its caps are already the next solve's. `flux_sampler` takes P's variation inside an element
  at the recoil slope. w_mag and the energy scalar of a magnet are both int H . dB from the remanent state.
- The law binds in `_prepare_assembly` / `_re_solve` while `_magnet_stale` (materials_changed, held elements, a new
  bh_curve); held magnet elements are no rows of it.
- cuDSS (unmeasured): saturation refactors per iteration (15-50), so plan reuse (`CudssFactorization.refactorize`) is
  the win; cudss_mixed and the mixed host back ends are risky at mu contrasts 1e3-1e5 (measure single_residual on an
  iron-core model first).

## Body force / torque (`body_force.py`, the shared force_calculation of `model.definition_force`)
- magnetostatics (tensor, triangles), magnetostatics_3d (tensor, tetrahedra), magnetic_fields_ac,
  magnetic_fields_ac_3d, magnetic_fields_h_ac, magnetic_fields_h_ac_3d and (per step:
  model.definition_force.ForceSeries, a step recorder) magnetic_fields_transient, magnetic_fields_transient_3d,
  magnetic_fields_h_transient and magnetic_fields_h_transient_3d carry it: Maxwell
  stress of (B, H) from `magnetoelastic.stress_fields` (one reader for the couplings and the totals; a solver's
  `host_stress_fields()` first: the host element means of the 3D transient and of both H solvers, no device copy per
  step), taken beside the body, so magnets, held iron, anisotropic and nonlinear material (the step's constitutive H)
  need no special case; AC values are time averages. The coil Lorentz totals (`<coil>_force_*`) are a separate,
  unchanged path. Planar 2D totals are per unit depth in every type (the thickness setting does not scale them).
- Thin gaps: the parts beside a thin_gap are drawn touching, so force_calculation and the Maxwell force coupling take
  the stress in the gap at each part's own side (B_n of both elements, H_n = B_n / (mu0 mu_gap), the part's own H_t)
  through `thin_layers.gap_stress_faces(solver)`, which reads the solver's gap list (`_GAP_LISTS`; a solver with
  add_thin_gap keeping it elsewhere raises; two gaps of different mu_r on one face are refused, overridden by
  model_check: their series mu_r). A body on a BEM exterior face (every type with the feature) takes the air's
  stress the same way (`exterior_stress_faces`, constant mu0; any held region / ideal iron on such a face refuses the
  feature); the force DENSITY of the couplings has no such path (`refuse_exterior_bodies`). Self-tests:
  `magnet_thin_gap_force` (all five types with the feature), `magnetoelastic_thin_gap_pull` (registered by
  coupling/definitions_magnetoelastic). A body directly on other iron without a gap reads that iron's stress: no pull,
  stated in the feature description.
- H types (`magnetic_force_feature(..., h_formulation=True)`: own description): the element means of the Whitney H and
  B = mu H (saturating elements the point mean of B(H)) of the accepted step, recorded in `_accept` after
  `_set_fields`; they are no MagneticStressSolver (no magneto-elastic coupling reads them). Their element fields read
  0 in an infinite-element layer AND beyond it, while the shared `_apply` only drops the layer selection from the valid
  stress items: `h_formulation.refuse_hidden_surfaces` raises for a recorder surface reading a hidden element (a body
  beyond the layer), in `add_step_recorder` and in `_bind_infinite` (either may come first). A new reader of the H
  element fields beside the layer needs the same rule (magnetic_fields_h_ac / _h_ac_3d: `check_stress_surface`, called
  by the feature's own apply, since a ForceTotal is no step recorder).
- Transient rotors: `rotor_frame()` of both transient solvers (2D: window elements with centroid inside the band's
  r_inner, turned by band.theta about its centre; 3D: the sliding mask, `SlidingInterface3D.to_lab`). A body whose
  stress items are all rotor elements is turned to the lab; all outside (stator, or the 2D band annulus, whose fields
  are the lab's) as is; mixed refused. The whole 2D rotor (its faces all on the band circle) reads the annulus: the
  full-circle integral is frame-free. Not in the 2D periodic steady-state study (validation; no steps).
- Beside a periodic cut only the torque about the rotation axis (and the axial force) survive the sector join. A
  body reaching a translation cut is refused; one reaching both cuts of it with equal areas is overridable
  (core.model_check): the force of one period without the cut faces, torque NaN.
- Self-tests `selftests_body_force.py` (eight tuples: definition_magnetostatics, definition_ac, definition3d,
  definition_ac3d, definition_transient, definition_transient3d, definition_h, definition_h3d): the iron
  plate across a uniform gap on triangles, magnetostatics (`magnet_force_gap`) and magnetic_fields_ac without a
  conductor (`magnet_ac_force_gap`: the time average = half the static pull at the peak external field), and on Kuhn
  tetrahedra between two ideal-iron poles (`magnet3d_force_gap`, P1: the plate touches the Omega = 0 pole, whose held
  elements read B = H = 0, so F = B^2 A / (2 mu0) with no 1 - 1 / mu_r; a 3D external_field holds phi_m on every
  window face, side faces of a spanning plate too, so it cannot carry the 2D layout): exact, 1e-5, every
  torque component 0. The one non-zero torque, `magnet_torque_ellipse` (tilted elliptic cylinder, infinite-element
  window, 2D demagnetisation factors), selects an air circle around the body: the stress is read at the element means
  ~h / 3 outside the outline, an error ~h kappa, large on the ellipse's own tips (recorded as `direct`, not checked);
  tolerance 5e-2. The H types hold H_t, not B_n, so the normal-field gap fringes there: `magnetic_h_force_gap` /
  `magnetic_h3d_force_gap` turn the field along the plates (uniform H = H0 x exact: constant Whitney field, n . B = 0
  on every interface) and give the plates sigma_dc, read at the DC limit of a field step: F = -(mu0 H0^2 A / 2) (mu_r -
  1) (the plate's own stress on the window face less the gap's), 1e-6; air_resistivity 1e-4 keeps rho_air dt / (mu0
  h^2) ~ 1e6 (at the default 1 Ohm m and 0.1 mm cells the curl-free round-off would reach ~1e-6). The 2D case adds the
  half model on a symmetry plane and both check one series row per step. The 3D A types carry the normal-field stack
  the scalar potential cannot (`magnetic_ac_3d_force_gap`, `magnetic_transient_3d_force_series`: external_field B_z
  held as n x A0 on every face, side faces of the spanning plates too, degree 1 exact); gauge 1e-9 (AC 3D: its term
  is ~gauge x mu_r of the iron's curl term, 1e-3 at the default 1e-6 and mu 1000). The A transient series
  (`magnetic_transient_force_series`, `magnetic_transient_3d_force_series`): no conductor, so each step is the static
  field at its end time; every row against the pull at B0 sin(2 pi f t_k) of the row's own time (a lag of one step
  would fail), deviations relative to the peak (a row sits on the zero of the sine). Virtual work
  (`magnetic_transient_virtual_work`): a current-driven flux-tight 1D slot (nonlinear L(b)) needs natural y faces that
  are no mirror plane (a body reaching both y mirror planes is refused), which only magnetic_fields_transient
  (perfect_magnetic_conductor) offers, P1: its three plate positions are geometry lines in all runs (the plate moved by
  material and body selection) so the coil's P1 error is one function and cancels in the energy difference; the
  central difference times Rt(b - h) Rt(b + h) / Rt(b)^2 is dW'/db exactly (W' affine in 1 / Rt). Types without
  force_calculation (magnetostrictive_vibration(_3d)) are refused by validation (unknown feature type), never read as
  zero.

## Triangle meshes (MagneticFEMPhysics, MagneticACFEMPhysics)
- Unknown A itself (planar A_z, axisymmetric A_phi), NOT psi: P1 cannot hold psi = B r^2 / 2 and int (nu / r) |grad
  psi|^2 is singular on axis elements. B-space form (`fem.magnetostatics`), H = diag(nu_xx, nu_yy) B: NO xx / yy swap.
- One quadrature for W, R and K_t (cached per system in `blocks`): a rule change keeps all three on it, else Newton
  loses its quadratic rate and the line search its consistency (magnet_fem_tangent_check catches it).
- bh_curve kinks (every Newton solver, 2D / 3D, static / transient): `tabulated_curve_terms` gives nu_d = the stiffer
  adjacent slope within `saturation.KINK_BAND` of a node. A line-search step can land a uniform field exactly on a
  node; round-off then splits the points across the kink and a tangent mixing both sides gives no descent at any step
  (magnetic_transient_saturation_ramp at its last row, slope ratio 60). Still open: from just below a node whose slope
  ratio exceeds ~2 / MIN_STEP (128) the residual search runs out of halvings.
- Derived values read the nodal display fields, so a material outline smears normal H / tangential B into the
  boundary elements (a mean H over an iron slab read ~2x): self-tests read such fields at interior points ('at'),
  never region means. Held elements carry B / H / w_mag 0 (`active_elements`: an axisymmetric held psi / r
  interpolates to a spurious B), but the nodal display averages include them.
- BEM exterior (magnetostatics; planar here, axisymmetric (every triangle type) below: `bem_exterior.BEM_EXTERIOR_2D`,
  `MagneticFEMSystem.set_bem_exterior`; derivation in the header comment of `system_fem.py`): fem.bem_coupling's block
  at coefficient 1 / mu0, built in `_constrain` and kept while the plane kinds repeat (A = 0 face -1, symmetry +1).
  Face kind 'exterior' = natural in the FEM, no other condition, no Kelly term. Only the total H_t meets Gamma, so any
  material or remanence may lie on it. Every place that sums energy, force or stiffness must include the block (W, R,
  `_with_constant_terms`, the Newton tangent's constant data, `stored_energy`): the tangent check runs once with it.
- Its net current I (the sum of the assembled J load, so every source counts) loads -I e on the trace; the coil matrix
  does the same per column. Level: without an odd plane A counts from 0 at 1 m distance (one trace dof is pinned
  during the solve, `_pin`, and the constant subtracted after it); a fixed_potential region keeps its value instead,
  while the coil matrix still counts from 1 m, so `inductance_matrix` and <coil>_inductance differ there with a net
  current. The energy counts the outside to 1 m (W = Lambda I / 2 to round-off), one runtime warning names it
  (NET_CURRENT_TOLERANCE). An applied field is a load (`_exterior_incident`), no face is held.
- The same exterior in planar magnetic_fields_ac (`BEM_EXTERIOR_AC_2D`, `set_bem_exterior(return_distance=R)`): the net
  current is an outcome (induced, voltage, circuit), so nothing may load or pin it. The block is closed instead: A = 0
  at R gives D' = D + e e^T / rho_R (`system_fem.closed_exterior`), real, symmetric, positive definite,
  frequency-independent; net current, energy: `closed_exterior_outcome`. The block joins the kept curl matrix of
  `_build_host` (a new frequency or sigma reuses it). R must lie outside the circle about the unfolded window. The
  LEVEL of A is physical in AC (E = -j omega A): a passive conductor draws a net current from the return at R, a
  bar with open ends is a solid coil of current 0; the applied field's A is 0 on the window's centre, not its corner.
  Refused: displacement_current, one-sided layers on any outer face, sheets / impedance conductors / moving
  conductors touching an exterior face.
- The same closed block in planar magnetic_fields_transient (`BEM_EXTERIOR_TRANSIENT_2D`,
  `MagneticTransientFEMPhysics.set_bem_exterior`; header of `solver_transient_fem.py`): it takes the places of an
  infinite-element layer (`_layer_matrix`, the lift g(t) of an external field, `_applied_load`; set in
  `_bind_exterior`), so residual, tangent, line search, energy and balance hold it wherever they hold the layer: a new
  term reads A there through `_layer_values`, never `values`. `_blocks_matrix` keeps an own sparsity pattern with the
  dense block summed in once; the block is rebuilt only when the plane kinds change. Net current (circuit, voltage and
  induced currents included) is an outcome of every step: nothing may load, pin or level the trace. Shared with the
  other planar types: `closed_exterior`, `closed_net_current`, `exterior_incident` of `system_fem.py`. A moving band
  may turn inside, beside an external field too (its load is a boundary integral), one element layer off the faces.
  periodic_steady_state takes the block at every order (`_blocks_matrix`) and anchors the dc order by it, an external
  field beside it included (periodic section). Refused besides the AC list: magnetic_field, periodic / sector
  conditions, infinite elements, a thin layer reaching an exterior face.
- Axisymmetric (magnetostatics, magnetic_fields_ac, magnetic_fields_transient with periodic_steady_state): the
  vector-potential block of fem.bem_coupling (A_phi with (1 / r) d(r A)/dn, per radian: every energy, load and power of
  it takes the type's 2 pi; header of `system_fem.py`). x_hi is always exterior, x_lo is neither side nor plane, planes
  z = const only (`check_ring_exterior`). No net current, pin, level or return distance exists there (dipole far
  field): energy and inductances count all space. So `closed_exterior` returns the block as it is, `equilibrium` is None
  (code reading it must take that: `closed_net_current` gives 0), `return_distance` is None (a value raises in the
  solvers, the feature's setting is unused) and the exterior_current scalars are not declared. Applied field: g = B_z r
  / 2. No moving band beside it: the rotating one is planar, the linear one needs a periodic condition. Against
  magnetostatics / AC the transient's linear elements agree to ~1e-3 only: curl rules of degree 3 and 4 on the 1 / r
  terms.
- cuDSS: Newton = one factor + ONE solve per step on a fixed pattern per constraint set (`_to_csr` and
  `tangent[free][:, free]` keep explicit zeros); plan reuse (`previous=`, keyed on the constraint revision) pays above
  ~2e5 dofs and in sweeps (Amdahl: host law / assembly / line search cap the gain at ~2x). Double only: cond ~ mu_r
  h^-2 is past float32 at mu contrasts 1e3-1e5.
- The Session refuses max / min over mirror images on triangles: triangle self-tests read scalars with operation
  'expression' (`selftests._scalar_value`) and fields 'at' points.
- Open: a same-mesh Lorentz-force self-test, an axisymmetric remanence self-test
  (A_phi of an axial magnet shell has a 1 / r part, not in P2: needs a convergence tolerance), axisymmetric held
  regions. Planar held regions (fixed_potential) are checked only by the example
  `multiphysics/analytic_tem_line_lc_product` (a held wire in a shield against electrostatics on the same mesh: the
  same Dirichlet nodes make V / V0 = A / A0 discretely, so L' C' = mu0 eps0 eps_r to round-off).

## Periodic / sector conditions (`periodic.py`; magnetostatics, magnetic_fields_ac, magnetic_fields_transient, magnetic_fields_h_transient on triangles, magnetostatics_3d, magnetic_fields_ac_3d, magnetic_fields_transient_3d and magnetic_fields_h_transient_3d on tetrahedra; the AC H types take those of their transient)
- `periodic.py` holds only the magnetic texts and rules (Nedelec degree, moving band, external field) as hooks of
  the shared feature `model.definition_periodic` (condition, Params, shared validation, apply, mesh axes), which it
  re-exports; a rule every type needs goes there (Param names / choices are model JSON for every type using it).
- Feature 'periodic_condition': selection = the destination face, param source_face. Applied at create
  (`apply_periodic_conditions`) after set_mirror_faces and before coils / conductors (`MirrorTotals._register_periodic`
  refuses the other order). The solver ties the dofs (fem.periodic_constraints) and eliminates them, x = P y: no
  extra unknowns, the symmetric direct path stays. Every path that touches free-dof vectors works on the REDUCED size
  (`host.matrix_free.shape[0]`, `_n_unknowns`): loads / border and circuit columns restricted (P^T), solutions
  prolonged (P), Newton start values = `masters`, residual norms on reduced rows. A new solve path that indexes
  `free` directly breaks with a condition present.
- Totals: `window_mirror_factor` = mirror images x `sector_factor` (cells, or 360 / angle sectors). A coil off the
  cuts is ONE copy (factor 1: the full machine's other poles are other coils); a coil reaching a periodic cut joins
  all copies (drawn turns are per copy, the full coil has copies x turns); a coil on an antiperiodic cut, a closed
  3D winding (T support) on any cut and an AC-3D conductor on a cut raise. Displays and derived values show the
  window only (no unfolding); no coil Lorentz totals in the static / AC solvers (the body force_calculation below
  joins sector copies itself).
- What reaches a cut is judged by shape in validation (`model.definition_periodic.object_contact` / `cut_contact` /
  `image_mismatch`, used by `periodic._condition_issues`, the force body and the dynamic moving conductor: True
  error, None warning) and by mesh faces (2D edges) in
  the build: a body tangent to the cut does not reach it, except a 3D coil, whose T may not touch a cut at a node. Do
  not judge by `bounding_box` / `z_extent` alone (open prism ends are +-inf, difference boxes are not tight).
- An impedance conductor of the Nedelec types must hold image faces on both cuts (`_check_excluded_periodic`, from
  `_surface_parts`): its edges are held at 0 and held members fix their whole tie class, so a one-sided contact would
  put a perfect conductor patch into the air of the other cut. Any other term that leaves elements out of the solve
  needs the same check.
- Rotations map window faces only: 90 deg about the lower corner (y_lo onto x_lo: square window, the two faces sampled
  alike; the triangle mesher has no rotational pairing, so a model needs matching sampling, else unmatched points
  raise: its refinement splits encroached window segments unpaired, so even a symmetric model is not guaranteed to
  match), 180 deg about a face midpoint (the face onto itself: mesh mirror_x / mirror_y matches by construction, the
  model path of a sector band, examples/magnetic/pm_rotor_sector_transient; a Kuhn box is NOT mirrored).
  A translation asks the mesher for periodic axes (`mesh_periodic_axes` hook).
- Antiperiodic dofs on a rotation axis / at the corner of two antiperiodic pairs form zero classes; magnetostatics_3d
  needs no anchor when antiperiodic (the ties fix the constant), still one when periodic. Fixed values (insulation,
  held regions) propagate through the classes before the free set is formed; disagreeing ones raise.
- Refused: an external field (a uniform field is no antiperiodic image and is held on the cut faces), the moving band
  beside a translation (it needs the one rotational sector condition: "Sector band" below; the linear_moving_band
  is the opposite: exactly one translation along its motion, "Linear band"), axisymmetric models
  except a z translation, a PML ring on a cut face.
- Combinations refused at build (both orders; the features were written in parallel and share no dof numbering):
  periodic / sector beside infinite elements (2D system, 3D scalar potential, AC 3D, transient 2D, H 2D, H 3D;
  transient 3D allows it: `periodic_layers`, below) or beside thin layers / gaps /
  impedance boundaries on triangles; a periodic_steady_state study beside superconductors
  (validation and `periodic_fem._refuse`; periodic ties are solved there); the coil impedance matrix beside thin
  layers or periodic ties (2D) / periodic ties (AC 3D); infinite elements beside thin layers / impedance boundaries (AC
  and transient triangles); external fields or moving conductors beside thin layers / impedance boundaries
  (transient 3D).
  Lifting one means wiring the solve numbering of both (split sheet dofs, reduced exterior, P^T .. P) through every
  load, matrix and prolongation of the solver.
- magnetic_fields_transient: the ties are `_periodic_ties`; `_periodic` is the harmonic-balance PeriodicSteadyState of
  a periodic_steady_state study (reset to None by `_reset`): never reuse either name for the other.
- 3D Nedelec ties edge dofs with sign x orientation (an image edge running high -> low flips); the cut faces become
  natural (PMC) first. Transient energy bookkeeping stays exact: P^T R = 0 makes dA . R = 0.
- magnetic_fields_h_transient (`h_periodic_feature_type`, its own hooks; no MirrorTotals: `sector_factor` /
  `periodic_faces` of the same names on the solver): Whitney circulations of H tied like the 3D Nedelec edges
  (`nedelec_edge_pairs` works on triangles), the cut edges leave the held set (the window edge is no longer closed:
  no circulation checks). The reduction runs over ALL dofs (held rows stay their own roots), so the solver keeps full
  dof vectors and only the factor sees P^T K P: every factor solve goes through `_solve` (restrict, prolong), never
  `self._factor.solve` directly. Rules (validation `_h_condition_issues`, the build again): an external field only
  when sign R B0 = B0 (`fem.periodic_constraints.uniform_image_misfit`: any field across a periodic translation, a
  half-turn antiperiodic sector, else 0; not refused outright as in the A types, whose A holds the cut; a component
  that no held edge carries, every face along it being a cut, enters both H types as the load of the E jump on a
  translation cut, `h_common._bind_cut_drive` / `_cut_load`, on a cut no conducting region crosses, else a
  `core.model_check` refusal: the ties alone force E periodic and would drop it silently. Several bodies that run
  through the cell along the jump of E, all of them in 2D, need their own zero net current, `_through_bodies`: joined
  at infinity inside the cell but
  not across the seam they would make the loss depend on the seam); no transport
  current (current not 0 or drive circuit: the held line-current profile would need the infinite row / ring of
  copies; isolated conductors stay); an edge tied to minus itself raises (no zero classes: mesh a node at a half
  turn's centre). Totals: window x copies, a region reaching a cut x copies (one off the cuts: one copy),
  magnetisation of the drawn part.
- magnetic_fields_h_transient_3d (`h_periodic_feature_type(three_d=True)`, the 2D H hooks: `_h_condition_issues`
  reads B_x / B_y / B_z when present; `sector_factor` / `periodic_faces` / `antiperiodic_faces` / `sector_rotation`
  on the solver, the copies in `window_mirror_factor`): edges tied by `nedelec_edge_pairs` per side. Unlike 2D the
  reduction is over the FREE set only: `_bind_held` first holds every class with a held member whole
  (`propagate` of a 0 seed; the cut rims on held faces are held) and every zero class (antiperiodic axis edges) at 0,
  the applied profile takes the values its face-held members imply (`propagate`; disagreement = held faces that are
  no images: ValueError); then `self._ties.reduction(free)`. The factor sees `_reduced(data)` (P^T K_ff P of the
  pattern's free block), every free-set solve goes through `_solve` (P^T rows, P y back) — Newton, `_saddle`, so
  circuit_solve too; never `self._factor.solve` directly. Free-set vectors stay full size (x_free = P y keeps the
  ties), so the convergence test, line-search slope (y . P^T r) and energy identity (h_free . r_free = 0) hold
  unchanged. No scalar potential / cuts here: the ties keep the operator SPD. Refused at the build: a driven
  conductor that crosses the window beside any cut (`_bind_conductors`; a closed ring off the cuts may be driven), a
  conductor owning a face on a cut, a non-self-image external
  field (per condition), face conditions / mirror planes on a cut, a rotation with a mirror plane or another
  condition. The builtin Kuhn meshes pair under translations and the lower-corner quarter turn about z, but are not
  mirror symmetric: a half turn on a face needs a mirrored mesh (the self-test builds one).
  `_h_condition_issues` names the 3D H types whose rings may be driven beside a cut: add a new one there.
- magnetic_fields_transient_3d: the solve's unknowns are the class roots. Every free-set vector into the solve goes
  through `_solve_vector` (P^T v[free]: loads, port / coil columns, conductor couplings, Newton residuals), every
  operator through `_reduced` (P^T K P of the pattern's free block, before the border; cached c0 / dt operators hold
  the reduced matrix, and a build drops them), states back through `_prolong`; sizes are `_n_unknowns`, never
  `self._free.size`. A conductor on a cut is refused (before the conductors), external fields both orders.
  Both 3D A types: `NedelecMagnetics3D._tie_classes` is the one builder of the classes, called again after every dof
  split (`_split_sheets`, `_bind_sliding`). `_periodic_pairs` / `_periodic_conditions` hold mesh EDGES at either
  degree, never dof ids: ids of the solve map come from `self._periodic` only. At degree 2 some rows of P hold two
  entries: go through `_restrict` / `_prolong` / `reduction.reduce` (AC 3D: `_eliminate`), never `column` / `sign`.
  An interior thin layer may sit beside a cut but not reach it (`_split_sheets` raises). A litz winding beside a
  condition and a lamination whose normal a sector rotation turns are overridable refusals of both types
  (`_check_periodic_homogenization`; validation of the litz one: `definition_ac3d.periodic_litz_issues`).
  `periodic_layers = True`: an infinite-element layer may sit beside the cut if its stretch commutes with the
  symmetry (`InfiniteElementMap.check_symmetry` at the tied edges' midpoints, `_check_layer_periodic`, both add
  orders: a cartesian layer not stretching the cut faces, a radial one about the rotation axis). A moving region
  reaching a cut must satisfy v(T x) = R v(x) at its nodes (`motion3d.refuse_unrepeated_motion`, build
  of both 3D A types). Lorentz force / torque
  and the motion power / axis torque at a prescribed speed stay per drawn window (only mirror planes unfold them:
  `reached_planes`); a dynamic 3D moving conductor counts its copies (`joined_copies`).
- Self-tests (`selftests_periodic_symmetry.py`): the full model's mesh is the sector mesh copied by the symmetry (nodes merged,
  copy 0 first, elements copy-major) with materials and currents copied by sign, so sector vs full agree to round-off
  (1e-9) or the Newton stop (1e-6). Material arrays are float32: copied remanence must be turned exactly (snapped
  quarter / half turns), and a copied P2 element keeps its local dof order only while the copy keeps ccw orientation.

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
- Real kept-factor reuse (`circuit.RecycledFactor(real=True, reuse_tolerance=...)`, opt-in; users: the H solvers,
  both A transients' Newton (2D GMRES, 3D CG on the gauged SPD operator), the 2D A transient's linear operator
  changes at RECYCLE_RTOL (landings, turned rotor angles: the complex factor's old recycling) and potential's
  ferroelectric Newton): a changed real operator is re-solved by `solvers.pcg.kept_factor_krylov` on the
  old factor (CG with positive_definite, else float64 GMRES) before refactorising, judged on the error estimate
  ||M^-1 r||_2 <= reuse_tolerance x max(reference, ||x||_2), not on RECYCLE_RTOL; the per-revision iteration cap and
  the refactorise fallback (failure, CG stall projection, breakdown) are the complex path's; after a failed re-solve
  the next 1, 2, 4, ... (KEPT_FACTOR_BACKOFF_MAX) new revisions factorise without trying (a power law's early
  tangents fail ~8 CG iterations each), a success resets it. Every solve of a revision (update, Schur columns K^-1 C,
  circuit port responses) draws on one RECYCLE_MAX_ITERATIONS budget, each re-solve capped at what is left; a new
  revision whose predecessor had more solves than the budget holds at KEPT_FACTOR_RESOLVE_ITERATIONS each
  (`kept_factor_pays`: about 4+ conductors, or a circuit) is factorised up front (`skipped_revisions`), never after
  wasted CG; RecycledFactor counts the solves itself (no caller hint), and `kept_factor_newton_work` mirrors the rule
  from the estimator's solves per tangent. Newton callers take
  `newton_reuse_tolerance(nonlinear_tolerance)` (1 % of it, floor 1e-13, None below 1e-12): never a fixed rtol, or a
  tight Newton tolerance is never met / a loose one wastes iterations. Without reuse_tolerance (every other real
  user: the 3D A transient's linear operator changes, moving_band's K0, potential's kept operators) every change
  still refactorises. cuDSS factors
  are not recyclable: they refactorise on their plan, so the estimators' reuse branch (`kept_factor_newton_work`,
  `kept_factor_krylov_item`) applies only off cuDSS. The counters go to the runtime's count_recycled
  (recycled_solves, gmres_iterations: CG iterations included).
- External field beside symmetry planes: the tensor solver inherits `_external_ring` from MagneticPhysics, the
  triangles pass `mirror_faces` to `system_fem.set_external_field` (rule: see MagneticPhysics).
- Run-time estimate on triangles: `_FEM_*` in `definition_ac.py` count the numpy passes and calls of
  `MagneticACFEMPhysics._solve` / `_publish` (post-processing costs as much as the factor at P2): change them with that
  code. The curl and eddy-mass assembly is build work (`_build_time_estimate`).
- Couplings across meshes: induction heat / Lorentz force read per-element `fields` on the same mesh; the transforms'
  `magnetic.fields` reads across meshes are not covered (mesh_transfer 'value' passes the source field only).
- Saturating materials (`ac_nonlinear.py`, numpy only; setting `ac_nonlinearity`, Params `AC_NONLINEAR_SETTINGS`
  shared with AC 3D, curve Params the magnetostatics objects): 'none' warns and ignores J_s / bh_curve.
  'effective_curve' (tensor, triangles, tetrahedra): per saturating item nu_eff = H0 / B1 (describing function: B1
  the fundamental of B(H0 sin wt)) at B_p = sqrt(mean over the item's points of the elliptical peak^2)
  (`core_loss.peak_flux_density`); J_s closed form + bisection, tables an `EffectiveTable` (TABLE_POINTS log-spaced
  H0, exact per-segment fundamental). Fixed point on ln nu_eff (`DampedIteration`, Anderson, own Params); each
  iteration rebuilds the host system and solves (operator change: RecycledFactor GMRES / refactor). No harmonic
  balance (open): energy and losses are the fundamental's. The tensor solver overrides `add_bh_curve` (host masks in
  `_ac_curves`) and replaces the inherited `picard`; MagneticPhysics' saturation loop never runs there.
- 'small_signal' (triangles / tetrahedra; the tensor solver raises, validation refuses): model.solver_hooks
  `BiasedSolver` (`bias_physics`, `bind_bias`) on the AC solver, `MagneticBiasSource` (`bias_reluctivity`,
  `bias_revision`, `domain`) on MagneticFEMPhysics / MagneticFEMPhysics3D. The stationary study solves the bias group
  first, then calls bind_bias, then the rest (`study._solve_biased_stationary`); bind is the ONLY reader of the bias
  (never apply / create), checks `bias.domain is solver.domain`, and `_check_bias` raises when the bias re-solved
  after the bind (revision = its n_solves). The bias tensor is per element at the element-mean B: nu I + (nu_d - nu)
  e e^T (2D: `system_fem.constitutive`, the Newton tangent; 3D: B-indexed curve terms at B_rms with the mean-B
  direction). Linear and remanent elements keep 1 / (mu0 mu_dc) (recoil). Mirror planes need no extra rule: b b^T
  is even in B0. Losses in both modes: nu = nu_real / (1 - j mu_dc_loss / mu_dc) (loss tangent).
- Off-diagonal nu (triangles `_FEMHostSystem.nu_xy`, 3D `_HostSystem3D.nu_cross` (xy, xz, yz) complex, None without a
  bias or a litz winding): every reader of host nu (energy / loss densities, H = nu B in `_edge_tangential_field` and
  `magnetic_stress_fields`) must add the cross terms; the kept triangle curl matrix keys on nu_xy too.
- `magnetic_stress_fields()` (both meshes; the magneto-elastic couplings read it before `fields`) -> ((B_x, B_y),
  (H_x, H_y)) complex64 peak phasors of the last solve, H = nu B with the solve's own host nu (mu_dc_loss,
  effective_curve nu_eff, the small-signal tensor with nu_xy); tensor: full grid, the window nu edge-padded into the
  ring (B = 0 there). Never rebuild H from mu_dc: nu is what the solve used. Raises before a solve.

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
  `circuit_ports` / `circuit_solve`; the held-dof part of load . A is the port offset).
- Frequency sweeps (`_OperatorParts`): the eliminated free blocks and lifts of S = K(nu) + alpha M_1, M(sigma_eddy)
  and M(eps0 eps_dc) are kept per layout (dof map, solved elements, free / fixed dofs and values, infinite mapping,
  periodic ties); a build reassembles only the stale ones (nu: laminated cores and litz follow omega, the
  effective_curve loop changes it; the masses only with sigma / eps) and `_combined` sums their data on the one
  pattern (the eddy masses are assembled on the dof map's full kept pattern with zero blocks off the conductors, so
  the slices match: checked, RuntimeError else). A new frequency-dependent volume term joins `masses` with its own
  kind, a new input of K or M joins the keys, never a value read only at the first build. Surface terms are rebuilt
  per frequency and summed by pattern_sum (their own pattern). Not yet a pencil (`factorize_pencil`): the factor
  still goes through RecycledFactor's factorize_host (cuDSS plan / host-direct analysis reused by `previous=`).
- Moving conductors (`add_moving_conductor`; the model and the checks shared with transient 3D: `motion3d`, features
  `definition_motion3d`): the steady state at a prescribed constant speed, J = sigma (E + v x B). The motion part of
  `_OperatorParts` is the real -C + streamline (x 1 at every frequency), kept while the build's `_MotionBinding` is
  the same object: a sweep or the effective_curve loop neither reassembles nor rechecks it, and a new thing
  `_check_motion` reads must join its key or `holds`. `_bind_motion` switches `RecycledFactor.symmetric` (LU while a
  region moves; every region still: LDL^T, loss / force / torque reported, power 0) and drops a factor of the other
  kind. A new use of the operator may assume its complex symmetry only while `self._factor.symmetric`; the conductor
  borders, circuit ports, `impedance_matrix` and P^T K P solve no transposed system, so they hold either way
  (Z itself is then not symmetric).
  - Readers go through `_driving_field` (E + v x B): J, q_eddy, Lorentz force; the displacement current, the
    electric energy and the terminal quantities keep the lab E. A new reader of the conduction current must use it.
  - Re(V I*) / 2 of the drives = eddy_loss + magnetic_loss + mechanical_power is exact on the post-processing rule
    (2 x order); the streamline term is real and symmetric, so it is in none of them. `HarmonicTotals` sums the drawn
    totals, `harmonic_scalars` unfolds each region over the planes it reaches; mechanical_power x
    window_mirror_factor.
  - Refused (validation `AC_3D_SHARED_FEATURES`, build `_check_motion`): a coil, solid conductor, laminated core,
    core_loss region, impedance conductor, infinite layer, another mover; elements beside a thin layer; a thin gap
    inside. Allowed with a warning: small_signal (the magnetostatics_3d bias holds no motional currents), mu_dc_loss
    (lab frequency). The Peclet number uses the initial permeability.
- Solid conductors (feature solid_conductor, `ACSolidConductor3D`): terminals are window sides (insulation or
  antisymmetry, the conductor's faces there); phi0 is solved once on G^T M_sigma G (`_bind_conductor`, real Cholesky,
  released), g = G phi0, c = M_sigma g. A rows K a + j omega M_sigma a + alpha M a + V c = f; current I = j omega c . a
  + V G_c. Current / circuit drive borders the system with q = V / (j omega) (A column j omega c[free], border row
  [j omega c^T, j omega G_c]): complex SYMMETRIC (without a mover), so the same LDL^T path; voltage drive is
  the load -V c. The held
  dofs enter the current through j omega c[fixed] . fixed values. The Poynting identity Re(V I*) / 2 = conductor loss
  + its magnetic loss is exact (the gauge term is real and only moves Im). A circuit port of a conductor: column
  1 / current_factor on its border row, voltage scale j omega current_factor voltage_factor. `_bind_conductors`
  caches on coil / conductor ids, sigma_eddy and the face kinds.
- Mirror planes (both 3D A types; validation `definition_ac3d.nedelec_mirror_issues`, face-kind check
  `_check_mirror_face_kinds` in finalize): symmetry = n x H = 0 (+1, PMC numerics), antisymmetry = n x A = 0 (-1,
  insulation numerics); a plane declared by another physics takes the sign of THIS physics' face kind there (PMC +1,
  insulation -1, magnetic_field refused). Refused: parity sectors. An external_field must fit every plane
  (`validate_external_field_3d`, build `mirror_fields.check_external_field`): B normal to a symmetry plane, along an
  antisymmetry plane, the reference point c of A0 = B x (r - c) / 2 on every antisymmetry plane (`reference_point`,
  default the window centre; `nedelec_common3d._applied_potential_dofs`, shared with transient 3D). At most one
  external_field per AC 3D physics. Factors: coils `mirror_factor` 2 per plane reached (series: V, flux linkage, R_dc x m); conductors
  `current_factor` 2 per even plane reached (parallel), `voltage_factor` 2 per odd plane holding a terminal (series);
  an odd plane reached elsewhere, a terminal on an even plane or both terminals on planes raise. Drive values
  belong to the UNFOLDED device (the drawn part gets V / voltage_factor, I / current_factor; coil voltage / m),
  unlike the 2D types, whose solid-coil current is the drawn part's. Every total (`_energies`, `_totals`, core loss
  through `set_totals(..., window_mirror_factor)`) is drawn-part internally and multiplied by
  `window_mirror_factor` in `scalars()`: a new total or a new energy (e.g. hysteresis) must go the same way.
- `lorentz_force_density()` -> (f_x, f_y, f_z) element means of Re(J x B*) / 2 (J: coil, eddy, conductor, sigma v x B)
  from the solution_state data only (A, conductor voltages, circuit currents).
- `magnetic_stress_fields()` -> ((B_x, B_y, B_z), (H_x, H_y, H_z)) complex64 PEAK phasors (exp(+j omega t)), element
  means of the latest solve, H = nu B with the solve's complex nu; raises before a solve.
- Heat: magnetic_3d_heat_induction (`coupling/definitions_acdc.py`) sums the state fields q_eddy + q_magnetic and
  `surface_loss_density()` (`loss_couplings.StateLossHeatSource(surface_losses=True)`); self-test
  `magnetic_3d_heat_induction_impedance` (coupling/selftests_acdc_heat.py: impedance conductor object, loss vs closed
  form, heat integral vs wall_loss).
- ac_nonlinearity (rules: magnetic_fields_ac): small_signal replaces the bias elements' curl blocks of
  `nedelec_blocks_3d` by `fem.assembly3d.nedelec_curl_tangent_blocks_3d` of the real pairs (POST_CHUNK chunks) times
  the loss factor per streamed chunk of `assemble_nedelec_parts_3d`; affine elements only (bind raises on curved ones). Iron makes the
  gauge term relatively larger (~gauge_regularization x mu_r): the small-signal self-test uses 1e-9.

- BEM exterior (`BEM_EXTERIOR_AC_3D`, `set_bem_exterior`; derivation and signs in the header comment of
  `edge_exterior3d.py`): the scalar u = mu0 phi of the outside on Gamma stays as border rows [[a, C^T], [C, -D]]
  (scaled, real, complex symmetric with a; dense on the trace dofs only). Order of the solve's unknowns: free dofs,
  conductor rows, exterior rows; read sizes from `host.n_field` / `host.matrix`, never n_free + len(bordered). D and C
  hold no frequency or material: D is rebuilt when a plane changes sign, C when the dof map does (sheet split).
  - Gamma is face kind perfect_magnetic_conductor underneath (natural; the border adds n x H), so it is no terminal
    side. A is the total potential and no applied value is held: the load is the uniform H on Gamma plus C A0. A new
    volume source must vanish on Gamma as n x T does (`EdgeExterior3D.check_coils`) or bring its own surface term, and
    every load stays orthogonal to gradients.
  - The other sides are images by face kind: insulation +1, perfect magnetic conductor -1 (the static type's phi signs;
    its u dofs dropped), nothing else. A new face condition, open boundary or tie must be refused in
    `_exterior_planes` / `set_bem_exterior` (`nedelec_common3d`, shared with magnetic_fields_transient_3d, as is
    `exterior_stress_faces`; `EdgeExterior3D` works in the type's `value_dtype`).
  - `EdgeExterior3D.energy` joins the energy total before window_mirror_factor. u of the last solve is part of
    solution_state.

## Displacement current (setting `displacement_current`; magnetic_fields_ac both meshes, magnetic_fields_ac_3d, both transient types)
- `displacement.py` (numpy + constants only: definitions import it) holds the setting name, the warning thresholds
  and the eps_dc readers. Off by default: with it off no field operator reads eps_dc (AC 3D: winding_capacitance
  reads it whatever the setting; with the setting on, eps_dc on insulators is still refused).
- The admittivity sigma_eddy + j omega eps0 eps_dc replaces sigma_eddy in EVERY eddy term: the mass, solid-conductor
  coupling and conductance (complex then), and J. Read it through the host's `admittivity(omega)`
  (`permittivity` is None when off); losses stay on the real sigma_eddy (real eps is lossless), the displacement
  current goes into J_total (2D) / J (3D) and the `electric_energy` scalar (eps |E|^2 / 4, x window_mirror_factor),
  the Lorentz force stays on the conduction current. A new eddy reader must pick the right one of the two.
- 2D: in every eddy cell / element, vacuum (eps_dc unset = 1) included, i.e. the exact 2D wave equation in the closed
  window (reflecting outer faces: box resonances, nothing radiates). None in stranded coils, laminated cores, held
  regions, impedance-excluded conductors and the infinite-element layer (eps_dc != 1 there raises: the layer maps
  quasi-static space). Out-of-plane E: eps_dc_xx must equal eps_dc_yy (NotImplementedError otherwise).
- 3D default (AC 3D `displacement_region` 'conductors'; transient 3D always): only on element axes with sigma_eddy >
  0. In insulators A is fixed only by the gauge alpha M;
  -omega^2 eps0 M there would turn the operator into the full-wave curl-curl, singular on gradient modes near
  omega^2 eps0 = alpha (low-frequency breakdown). Vacuum displacement in insulators is therefore ignored, and eps_dc
  != 1 on a window axis with raw sigma_dc = 0 raises (validation `definition_ac.displacement_limit_issues` and
  `NedelecMagnetics3D._permittivity`, shared by AC 3D and transient 3D), pointing to em_fdfd_3d.
- AC 3D `displacement_region` 'everywhere' (`self.displaced_everywhere`): eps on every window element, windings and
  laminations included, and NO gauge term (alpha - omega^2 eps would vanish or change sign). The gradient part of A
  then hangs on omega^2 eps alone, ~ (k h)^2 beside the curl-curl: `_check_low_frequency` (matrix diagonals, warning
  1e-4, refusal 1e-2), and every solve must go through `_solve_system` (a factor of this very operator + one
  refinement step; a GMRES re-solve would hide the gradient error). A source must not end inside an insulator: coil
  loads are curls, applied-H sheets are checked (`_check_applied_charges`). Each solid conductor's phi is 0 on every
  node off it, so its gradient reaches one element layer beyond (`reached`): read E through `_electric_field`, never
  through `_conductor_of`; conductors in reach of each other couple through `_mutual` (border and currents). Its trace
  on the insulation walls is the feed gap of `_place_feed` (stray capacitance ~ eps0 x perimeter, mesh dependent).
  Refused: infinite elements, BEM exterior, moving conductors; overridable: laminated cores, conductors lying on an
  insulation face beside their terminals.
- 3D solid conductors keep the DC phi0 of G^T M_sigma G (any phi0 with the terminal values is valid); only c =
  M_admittivity g and G_c (complex) are rebuilt per operator build (`_conductor_admittances`, CONDUCTOR_CHUNK
  chunks). `ACSolidConductor3D.dc_conductance` keeps the real binding value for `dc_resistance`: never derive it from
  `conductance` (complex with the displacement current).
- Complex Poynting identity: V I* / 2 = eddy_loss + 2 j omega (energy - electric_energy) (+ magnetic loss); exact to
  round-off on triangles (one quadrature for mass, rows and integrals; self-test magnet_ac_fem_displacement_slab).
- eps_dc arrays (`PERMITTIVITY_ARRAYS` xx / yy, 3D + zz) are optional (`OPTIONAL_MAGNETIC_AC_SCHEMA`,
  `OPTIONAL_PERMITTIVITY_3D_SCHEMA`): allocated only when a material sets eps_dc, unset reads 1. The property name is
  shared with electrostatics, so every physics declares it through `model/definition_helpers.static_permittivity_param`
  (optional, > 0, below 1 needs the model_check override); magnetic never imports physics.potential. The transient schemas carry them too (`OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA`, 3D merged).
- Time domain (magnetic_fields_transient, _transient_3d; `TRANSIENT_DISPLACEMENT_PARAM` shared): sigma dA/dt + eps
  d2A/dt2 stepped as A' = R, eps R' + sigma R + K A = J with the field's own scheme on BOTH A and R, R eliminated:
  step matrix K + s M_sigma + s^2 M_eps (s = c0 / dt, symmetric: the keyed operator caches still hold), right side +
  M_eps (s history + rate_history) / dt (`displacement.rate_history`, `displacement_load`), R_n+1 = s A_n+1 -
  history / dt (the existing rate), d2A/dt2 = s R_n+1 - rate_history / dt (`acceleration`). So the state is (A_n,
  A_n-1, R_n, R_n-1): R_n-1 must be pushed in lockstep with A_n-1 at every accept, cleared with it (reset, dof
  split) and kept in solution_state ('rate', 'previous_rate', 'displacement'); a backward-Euler restart needs R_n
  only. A step attempt never touches them (retakes free). Energy: dA . M_eps d2A/dt2 = change of electric_energy (1/2)
  R . M_eps R + the scheme's rest (numerical_dissipation); an external field's held-row reaction gains M_eps d2A/dt2.
  J (J_z; 3D J means) includes -eps d2A/dt2, q_eddy / eddy_loss / Lorentz / 3D J probes stay conduction.
- Where: 2D every FEM element but windings and laminated cores, vacuum included (eps_dc must be 1 in an
  infinite-element layer); 3D only sigma_eddy > 0 axes (as AC 3D). Refused (validation `transient_displacement_issues`
  and the solvers' `_bind_permittivity`): solid conductors (their g v / V grad phi0 part has no rate state), moving
  conductors, a moving band / sliding interface (no rate state moves with them), the periodic_steady_state study
  (`solve_periodic_steady_state` raises too). Validation limits: `displacement_limit_issues` at f = max(highest periodic
  drive frequency, 1 / (2 pi time_step)) (`displacement_rate_frequency`).
- Validation warnings: the window diagonal > lambda / 20 of the insulators (lambda = c0 / (f sqrt(max eps mu)), 3D
  mu only; vacuum always counts): full-wave regime, use em_fdfd_3d; omega eps / sigma (2D also (k L)^2 of the
  insulators) < 1e-6 everywhere: no effect. Memory: `displacement_memory_items` (FLOAT64 + COMPLEX128 per component
  per item); 3D conductor couplings complex.

## London superconductors (setting `superconductivity`; `london.py`, `definition_london.py`)
- magnetic_fields_ac on triangles (volume and thin_layer) and magnetic_fields_ac_3d (volume only).
- The London term is an admittivity -j S / omega, S = 1 / (mu0 lambda^2), of the elements with `london_depth`: use
  `admittivity` / `conduction` of the host system for currents, `sigma_eddy` only for losses (the normal fluid). With
  sigma_dc = 0 the solve is the static London solution at any frequency; magnetostatics has no such term.
- `energy` stays the magnetic energy: L |I|^2 / 4 = energy + kinetic_energy. A thin layer's a^H K a holds both parts;
  `kinetic_blocks` gives the carriers' and `_publish` subtracts it.
- `kinetic_inductance` exists only after `impedance_matrix` with the setting on; it follows Z's mirror rule (coil i's own
  factor), not window_mirror_factor.
- A superconductor without a coil carries the zero-fluxoid current that closes at infinity / around the ring; an open
  strip is a solid coil of current 0. A film with a drive is a meshed solid coil: a thin_layer takes no coil.
- 3D: a mass kind 'london' of `_OperatorParts` (coefficient 1, kept over frequency). A superconducting solid_conductor's
  phi0 is bound with S x BINDING_TIME for a conductivity (any phi0 with the terminal values gives the same solution);
  its coupling and conductance come from the admittivity, its dc_resistance is 0 (nan if partly normal). A
  superconductor that is no solid_conductor and carries no net current needs no feature.
- No relation to `sc_*` / `superconductor.py` (E-J power law of the H formulation: vortex state, ac losses).

## magnetic_fields_transient (MagneticTransientFEMPhysics, planar or axisymmetric triangles; hysteresis, saturation)
- Own step loop (not `quasi_static_step`): fields, probes and terminal values belong to t + dt; dt None / inf only
  samples the probes. dt_limit = time_step. time_scheme 'backward_euler' or variable-step 'bdf2'
  (`core.time_stepping.bdf_coefficients`; core never imports physics, so no cycle). BDF2 takes backward Euler for its
  first step and keeps A_n-1 and dt_n-1 (solution_state; reset_records clears them).
- Steps are `_attempt` (solve; touches no committed state: the JA trial, magnet caps, circuit commit, conductors and
  `_finish_step` wait) then `_accept` or `_discard` (circuit discard, the coils' circuit_current back to the committed
  values). Anything new a step commits goes into `_accept`, never into the solve path: with a circuit an attempt may be
  thrown away. `_seed_rest` (rest B / H, JA M0, core windows, the harmonic rest sample) must stay repeatable.
- Without an external circuit step(t, dt) is exactly one attempt + accept (failures raise). With one, `_circuit_steps`
  sub-steps [t, t + dt] through `core.sub_steps.SubStepLoop` (core sub file "Time stepping"; reference loop:
  core.circuit_transient.simulate_transient) with a `StepController`
  (max_step = time_step, adaptive_time_step / time_tolerance from `circuit_step_params`) kept across step() calls
  (`_controller`; None after reset_records / restore_solution: the next step restarts by backward Euler from the
  committed circuit time, bitwise, and before the circuit's first step `set_port_start(load[free] . A[free])`). Field
  and circuit share (dt, controller.previous_step): `_attempt` refuses a circuit stage whose c differs from c0 / dt, and
  a BDF2 step whose dt_previous differs from the field's history. Order per attempt: breakpoints(t, t_end) (+ an
  inside-event time) -> propose -> stage_coefficients(start=t) -> `_attempt` (FieldNotConverged / CircuitNotConverged:
  newton_failed, retake) -> switch_event (inside: retake landing on it; start: flip_switches + restart) -> judge on
  step_error (adaptive; the first step from rest is accepted unjudged and restarts) -> `_accept` (flips restart).
  Limits core.sub_steps MAX_STEP_ATTEMPTS / MAX_EVENT_RETAKES (not hysteresis' MAX_SUBSTEPS). History rows (circuit records, B-H
  loops, harmonics, core-loss windows, the heat window) grow per sub-step; probes sample at the runner's step ends.
  adaptive_time_step without a circuit warns and runs with fixed steps (no field error estimate).
- Operator key and cache (as transient 3D, `operator_cache.py`): `_operator_key` = (scale_key(c0 / dt), theta) and
  `_fem_operator` carries the scale KEY, so a landing dt ulps off its rung reuses the assembled K + s M. A linear model
  without a moving band beside a circuit on a host back end (`_caches_operators`) keeps OPERATOR_CACHE_SIZE
  (fem_operator, matrix_free, factor, revision) entries, the circuit's responses keyed alike (`_system_operator(...,
  key)`); adaptive sub-steps are on the ladder (`StepController(ladder=True)`). Revisions come from the monotonic
  `_revision_count`. `_build_linear` drops the cache and calls `operator_changed()` without a key. A linear solve sets
  the operator BEFORE `_linear_load` (a kept entry brings its `_fem_operator`).
- Geometry (`geometry` setting, AXISYMMETRIC_SPACE_SETTINGS): planar A_z x thickness, or axisymmetric A_phi per
  radian (depth 2 pi, r weights, x_lo is the axis: A_phi = 0 held, no natural feature there, validation error with a
  feature on x_lo). Curl at points: planar one point per element (exact for P1), axisymmetric the degree-4 rule
  (`AXISYMMETRIC_DEGREE`, 6 points; B ~ A / r varies). Every new element pass must loop over `self._weights` points,
  not assume one.
- Materials per element (`_set_materials`, curve index LINEAR / SATURATION_CURVE / bh_curve table k / HYSTERETIC;
  MAGNET -4 and DISPERSIVE -5 below): linear H = diag(nu) (B - B_r); saturating curves (saturation_polarization of
  the initial mu_dc, or a bh_curve table through `add_bh_curve`): isotropic only (J_s refuses differing mu_dc axes), H = nu(|B|) B per point with the
  full symmetric tangent nu I + (nu_d - nu) e e^T and the exact energy int H dB; refused beside remanence (no
  saturating magnets) and beside ja_ms (the model saturates itself), at validation and build.
- Hysteresis (ja_ms > 0): the model is inverse (B in, H out), driven by the element-mean B (`_mean_operator`; P1
  planar: B is constant, axisymmetric: the r-weighted mean); H is constant over the element and its tangent is G^T S G
  / V (G = int Q dV). hysteresis_model 'component' (`hysteresis.JilesAtherton`, diagonal slope) or 'vector'
  (`vector_hysteresis.VectorJilesAtherton`, imported lazily, full symmetrised slope); `clamped_tangent` floors the
  slope at MIN_TANGENT_FRACTION nu0 (also imported by the 3D type). `evaluate` never mutates; `accept(trial)` commits
  after the step converged. A remanence beside ja_ms gives H = H_JA(B - B_r); the rest state (t = 0) seeds `_last_B`
  / `_last_H` from H_JA(-B_r) without accepting it. JA arrays may not change after the first step (raise). Explicit
  sub-increments are never coarsened: more than `MAX_SUBSTEPS` raises (no step rejection).
- Newton per step (`_solve_field`): tangent K_t + (c0 / dt) M_sigma, one new factor revision per iteration
  (RecycledFactor tries GMRES on the previous factor first). Converged when a full step changes A by <= the tolerance
  relative to |A|, or when the iterate's residual is already at its rounding floor (where the drive passes 0, A can
  be ~0 and the relative change never falls). Otherwise a residual-norm line search (RESIDUAL_DECREASE, halving down
  to MIN_STEP, FIELD_ROUNDING slack) at frozen circuit currents; no decrease or non-convergence raises (never a silent
  last iterate). The floor (`_residual_norm`) sums the sizes of every cancelling term: force, eddy mass terms, loads
  and, on JA elements, the largest |B| / mu0 (now or accepted) x int |curl phi| (`_hysteretic_curl_norm`, as the 3D
  `_curl_mass`): H = B / mu0 - M keeps the round-off of the step's M where loads and forces vanish, so a loads-only
  floor fails the search at a drive zero. A linear model solves once per step and keeps its operator while (c0 / dt, angle) holds (BDF2 at
  fixed dt: two factorisations; RecycledFactor applies RECYCLE_MAX_ITERATIONS per operator, not per solve, so an
  operator that stays gets its own factor after a few recycled solves).
- Circuit ports: column = coil load (turns dir / S int phi) on the free dofs, zero on the conductor border rows;
  voltage_scale m depth c0 / dt, series m R_dc, offset m depth (c0 load . A_held - load . history) / dt (m =
  coil.mirror_factor, history = w_n A_n + w_previous A_n-1 of the step: `_step_context`; backward Euler gives the old
  m depth / dt load . (A_held - A_start)); the port flux linkage of the LTE is then voltage_scale / c = m depth column
  . x. The circuit's solve is pending until `_accept` commits it. The outer Newton also needs the coil currents of the
  coupled solve settled (`_currents_settled`, tolerance x |I| + circuit ABSTOL); the line search keeps them frozen.
  Circuit state is in solution_state (`FieldCircuit.snapshot` / `restore`). The factor is real
  (`RecycledFactor(real=True)`, float64; GMRES re-solves, positive_definite False: the conductor border and the motion
  term make it indefinite / nonsymmetric): reuse_tolerance is set per revision in `_system_operator`
  (newton_reuse_tolerance in a Newton, RECYCLE_RTOL for a linear model) and `_set_linear_operator`'s cached factors
  are real too. The estimators book float64 factors; only the harmonic balance (periodic_fem) keeps complex ones.
- Eddy currents outside solid conductors carry no electric potential; windings carry none. Solid conductors
  (`SolidConductor`): J = sigma (-dA/dt + g v), g = 1 planar / 1 / r axisymmetric, v = V / depth. Voltage drive:
  load coupling v(t) (coupling = int sigma g phi); current drive borders the free block with one symmetric row per
  conductor (`_with_border`, unknown w = v / scale, conductance G = int sigma g^2), so every solve, factor and Newton
  update sees the augmented size. Each needs an element with sigma_dc > 0 (the others carry no current: a warning,
  `h_common.check_conducting`, shared with the 3D moving and the H-formulation conductors), must miss coils,
  other conductors and the band, and (axisymmetric) the axis (build raise). Not circuit-drivable. q_eddy / eddy_loss:
  exact mean of sigma (g v - dA/dt)^2.
- Model mirror planes (`set_mirror_faces(mirror_faces(spec, name))` before coils and conductors: their factors read
  the touched faces). Even (symmetry feature, sign +1) needs every plane edge natural; odd (-1) needs insulation:
  `_bind_held` raises otherwise. magnetic_field on a plane is refused (no image of either parity), so is the moving
  band. Scalars x window_mirror_factor; a coil reaching planes is in series with its images (terminal_* x
  mirror_factor), a solid conductor in parallel (terminal current x current_factor; on an odd plane raises,
  `_coil_mirror_factor`). Needs the core/mirror tables for this type (FACE_FEATURE_SIGNS, MIRROR_FEATURES,
  AXIS_UNFOLD_TYPES): without them a symmetry feature is only a natural face. Parity sectors are refused.
- External field (feature external_field, one per physics, `mirror_fields`): A0 f(t) held on every window face that
  is no mirror plane and not the axis; planar A0 = B_x (y - c_y) - B_y (x - c_x) with c = `reference_point` (on each
  odd plane), axisymmetric A0 = B_y r / 2 (B_x must be 0). `check_external_field` refuses a field that does not fit
  the planes; a natural feature on a held face raises. Its held work dA_held . R_held enters input_energy.
- Waveforms: every drive holds a `waveforms.Waveform` (`as_waveform` accepts the script form kind, frequency,
  phase); the definition builds them from `waveform_params` and checks them with `waveform_issues`.
- Harmonic analysis (feature harmonic_analysis, one per physics, `transient_harmonics.HarmonicRecorder`): the
  solver keeps the request and builds the recorder at the first build (period 0: `common_period` of the drive
  waveforms, none raises; external-circuit sources are not read), binds the signal names (coil, conductor, band,
  probe series) and feeds a rest sample at the first step's start, so windows start at t = 0. Maps harmonic_dc /
  _amplitude / _phase [rad, sine convention] of one signed element field at field_order; state in solution_state;
  reset by reset_records. `steady_state_stop` ends the study only with stop_at_steady_state.
- Permanent magnets: remanence_x / _y (optional arrays) in linear elements, H = nu (B - B_r), residual load int nu
  B_r . curl phi, tangent unchanged; not in the moving band. A remanence or curve change rebuilds like a material
  change. With no conductor and no hysteresis each step is static: a turning band traces the static torque curve.
- Heat port `take_loss_power(out)` (coupling magnetic_transient_heat_loss, transform `loss_couplings.py`): the
  accumulated q_eddy dt plus the hysteretic step work per element since the last call, divided by that window's time,
  then the window restarts (one reader; saved by solution_state, cleared by reset_records). False for an empty
  window: the coupling hands None and heat keeps its last source.
- Moving band (`moving_band.py`, feature moving_band, one per physics; planar only, refused beside mirror planes and
  axisymmetric geometry): the annulus elements leave the FEM (`active` = `_solved_elements()`: window minus band,
  impedance conductors, infinite layer; every element array of the solver is over `active`) and an analytic Fourier
  annulus couples the circle dofs: a dense block whose
  rotor-stator part turns with exp(-i n theta); the rotor is never re-meshed, so rotor fields, probes, loops and B / H
  are in the rotor frame. Both circles must be mesh lines and no element may straddle them (build check); no held dof
  on the circles. More harmonics than half the segments of the coarser circle warn (`bind(check=)`: the P1 traces are
  integrated exactly for every order, the extra ones only resolve the mesh kinks). Torque = exact -dE_band/dtheta of the
  discrete system. `bind` fixes the pattern, the other blocks and the field basis at the band centroids. A nonlinear
  model re-adds `band.matrix(theta)` to each new tangent. The matrices of all angles share index arrays: never sort or
  edit them in place. The band block is linear in A and cancels from the Newton right-hand side. Band energies come
  from the Fourier amplitudes (`energy_of`), not from the matrix.
- Turning a linear model (`_turn_linear`): the rotor-stator part acts only through the 2 (2 N + 1) Fourier amplitudes
  a = Q A, so `CondensedBand` factorises the operator without it once (K0, real symmetric, `_fixed_factor`) and solves
  a dense system of that size per angle. Its set-up costs one back-substitution per amplitude, so the first angles
  (TURNED_ANGLE_SOLVES each) run on the kept factor matrix with only its turning entries overwritten
  (`_turned_operator`; located by NaN placeholders, so nothing may drop or combine them). A new c0 / dt or new linear
  data restart both (`_forget_turning`). While `_condensed` is set, `_matrix_free` is None: solve through
  `circuit_solve` / `_operator_solution`. CondensedBand remembers the last right-hand side by identity: never write
  into one it solved. The linear right-hand side (`_linear_load`) does not depend on the angle, so without a circuit
  `_solve_motion` iterates on the dense system alone and forms the field once, at the accepted angle.
- Sector band (`_set_band_sector`, `MovingBand.set_sector`; the periodic condition is added BEFORE the band, the
  other order raises): only the orders of the symmetry exist (n = k p_s periodic with the mean term, (2k - 1) p_s / 2
  antiperiodic without it), so the amplitude layout per circle is Re, Im (, mean: `has_mean`): index through
  `amplitude_count // 2`, never `2 N + 1` or `[-1]`. The sector start is half its angle before the direction of the
  window centre (valid for every window the shared condition accepts: corner quarter, face-midpoint half). Each arc's
  end-cut node is folded into its start-cut node with the tie sign (`sector_ends`, checked against `_periodic_ties` at
  bind), so every tie class holds ONE circle dof: `_band_unknowns` maps circle dofs to the reduced unknowns with their
  signs, which `_turned_operator` (NaN slots on reduced indices, values x the two signs) and `CondensedBand(columns,
  signs)` use; never index `self._free` with reduced rows. The block, `energy_of` and `_band_energy` are per drawn
  window (/ p_s, as every other energy before x window_mirror_factor); `torque_of` and `mechanical_work` (x
  window_mirror_factor in `_finish_step`) are the whole machine's, so J, b and T_load of a dynamic rotor are whole
  machine values. A periodic model's pinned class avoids the band circles (`_bind_held`).
- Linear band (`LinearMovingBand(MovingBand)`, feature linear_moving_band, `add_linear_moving_band`; derivation in the
  moving_band.py header): a straight strip over one period L of a translation condition, mapped conformally onto the
  annulus (theta = k X, k = 2 pi / L_full, L_full = L periodic, 2 L antiperiodic). The solver and the base class work
  in the PHASE: `band.theta`, `speed`, `torque`, `inertia`, `angle_tolerance` are k X, k v, F / k, m / k^2, k x
  position_tolerance; for metres and newtons read `position`, `reported_torque`, `scalars()` and the series
  (`torques` / `angles` / `speeds` hold N, m, m/s there). `polar()` returns (distance from the mover's edge, phase)
  with r_inner = 0 and r_outer = height, so code comparing it with the two radii needs no case. `copies` (1 / 2) is
  the number of drawn windows in a Fourier period, NOT in the machine: totals use `whole_copies` (= copies for a
  rotor, = the condition's `cells` for a strip), equal to window_mirror_factor. The energy and force do not depend on
  the mover's side; only `_field_vector` does. Units, names and messages differ through the class attributes
  (`series_names`, `edges_name`, ...) and `band.linear`; new readers of the band go through those or refuse it
  (machine outputs, periodic steady state, displacement current and mirror planes refuse).
- Cylindrical band (`CylindricalMovingBand(LinearMovingBand)`, the same feature in axisymmetric geometry; derivation in
  the moving_band.py header): direction 'y' only, gap r1 = lower > 0 (the mover may fill the axis), Bessel functions
  across the gap, so D11 != D22 and B_z / B_r have their own field bases (`_BAND_BASIS_VALUES` in the estimates).
  Everything of the strip but the across-gap solution holds; what overrides it: `_bind_coefficients`, `_mean_rows`,
  `_bind_field_points`, `energy_of_amplitudes`, `flux_of_amplitudes`, `to_lab`. Band blocks and energies are per radian:
  callers hand `self.depth` (planar the thickness, axisymmetric 2 pi) to `torque_of` / `CondensedBand.torque`, never
  `self.thickness`. The mean amplitude (last row per edge) is A r / sqrt(r1 r2), not the mean of A: with it the mean
  energy stays the square (u2 - u1)^2 every shared path assumes (a constant A is no null vector here, A = d / r is), so
  read u only through the band. `to_lab` returns its arguments: ring totals sit in the 3D z slot, not in the 2D y one.
  No pin is ever needed (the axis is held). Only a gap of constant radii over the whole period: a plunger face closing
  on a fixed one along the axis is outside this element (both would lie on the mover's side).
- Dynamic band (motion 'dynamic'): backward Euler J (w - w_n) / dt = T_em - T_load(t, w, theta) - b w, theta =
  theta_n + dt w, coupled by `_solve_motion`: a secant on r(theta) = theta_n + dt w(T_em(theta)) - theta, each iterate
  the torque of the field at that angle, first a fixed-point step from theta_n + dt w_n. Do not replace it by the plain fixed point: it
  diverges once dt^2 k / J > 1 or dt c / J > 1. The accepted speed is (theta_n+1 - theta_n) / dt; non-convergence
  raises. `MovingBand.speed_after` solves the scalar speed equation. The band state is in solution_state.
- End stops and return spring of a dynamic band (`band_travel.py`; `band.travel` a stateless `BandTravel` or None;
  Params / texts of both bands in `definition_band_travel.py`): then `_solve_motion` takes theta(T_em) from
  `travel_after` (SDIRK2 flights between impacts inside the step) in place of `speed_after`, and its secant is kept in
  a `PositionBracket`; without them the path is untouched. The accepted `TravelStep` travels in `_Step.travel` to
  `band.commit`, the only place that changes state (its speed is NOT (theta_n+1 - theta_n) / dt; theta on a stop is the
  stop's value bitwise: contact is derived from (theta, speed), there is no contact flag). Everything BandTravel holds
  is in the band's coordinates (phase, F / k). theta(T_em) must stay continuous within angle_tolerance: that sets the
  rest rule of small rebounds. `has_travel` (raw spec values) decides alike for the solver keywords and the scalar
  names. The 3D sliding rotors and movers share all of it (`RigidRotor.travel`, below); a dynamic moving_conductor has
  neither.
- Energy bookkeeping (`_finish_step`, scalars input_energy / magnetic_energy / hysteresis_energy / eddy_energy /
  numerical_dissipation / energy_balance_error, band _mechanical_work): exact up to the solve residual for either
  scheme, because dA . R(A_n+1) = 0 on the free rows. Input = coil, applied-face, conductor (dt v I) and held external
  work; it splits into the right-point work sum H_n+1 . dB dV (= stored change + trapezoid hysteresis work + (1/2) dH
  . dB), the band terms (energy change at the ACCEPTED angle, frozen-flux rotor work, (1/2) dA . K_b dA), dt x ohmic
  loss and the BDF2 remainder (dA - dt dA/dt) . (M dA/dt - sum v coupling) (0 for backward Euler), the rest is
  numerical_dissipation. Keep it exact when adding terms: the rest state seeds `_last_*` before the first step, held
  values enter through the held-row residual, and every term uses the accepted sub-step's own dt, scale and history
  (variable steps: a restart step is backward Euler, its remainder 0). The mechanical side (kinetic + friction + load) is NOT exactly the rotor
  work (backward Euler damps the swing).
- Estimates (`definition_transient`): memory counts the rule points (`_rule_points`), _POINT_VALUES /
  _ELEMENT_VALUES, live evaluations (_EVALUATION_*, _EVALUATIONS_ALIVE), _DOF_VECTORS, curve terms
  (_CURVE_POINT_VALUES), JA arrays (_JA_ARRAYS, _VECTOR_JA_ARRAYS), the harmonic windows (_HARMONIC_COMPLEX_COPIES x
  (n_harmonics + 1) x elements), band copies and the condensed band (_CONDENSED_DENSE_COPIES, _CONDENSED_BLOCK_VALUES;
  a sector band: arc segments, annulus / p_s and no mean amplitude when antiperiodic, `_band_sector`;
  `_BAND_BASIS_VALUES` field-basis values, twice as many axisymmetric).
  Run time: the constants _EVALUATION_*, _CURVE_*, _TANGENT_*, _CURVE_BLOCK_*, _JA_BLOCK_*, _SOLVE_*, _RESIDUAL_*,
  _OPERATOR_*, _TURNED_*, _GMRES_*, _STEP_*, _JA_*, _VECTOR_JA_FLOPS, _HARMONIC_*, _BAND_*, _CONDENSED_* count the
  passes and numpy calls of `_constitutive`, `_tangent_matrix`, `_solve_field` / `_residual_norm`, `_operator`, `_turned_operator`, `_finish_step`, the JA `evaluate`, the harmonic
  `add`, `MovingBand.cross_block` / `matrix` / `flux` and `CondensedBand`: change them with that code
  (_TURNED_ANGLE_SOLVES = the solver's TURNED_ANGLE_SOLVES). JA sub-increments follow the fastest drive frequency
  (sum_of_sines: f x highest order). newton_iterations counts field solves; line-search
  steps add evaluations and residual norms. Circle nodes come from `_band_counts`.
  An external circuit adds the item 'external circuit sub-steps' (both 2D and 3D, `circuit_feature.
  circuit_substep_item`): the sources' breakpoints in [0, duration] x SUBSTEPS_PER_BREAKPOINT x
  ADAPTIVE_STEP_FACTOR_GUESS, priced at one time step's ops (`time_estimate.per_step_ops`). Both constants are
  uncalibrated guesses; switching events / retakes stay not-estimated. Keep the item last (it reads the combined
  per-step ops).
- Core loss (`core_loss.py` numpy model, `definition_core_loss.py` feature for all four types, field q_core, scalar
  <feature>_loss, coupling magnetic_heat_core_loss): a post-process, no feedback on the field. Phasor types put
  the time-domain formulas on the polarisation ellipse of the B phasor (`harmonic_densities` takes the components, never
  a peak: `ellipse_factor` for the <|dB/dt|^p> terms, sum |B_i|^2 for the classical one, the major axis only for
  steinmetz) at quadrature points (triangles, tetrahedra) or cell centres (tensor), totals x window_mirror_factor and
  rings; a change of a formula goes into both paths (`harmonic_densities`, `_close`), core_loss_formulas compares them
  on elliptic fields. The drop of the rotational hysteresis loss near
  saturation is in neither (vector Jiles-Atherton has it). `peak_flux_density` (major axis) is the effective curve's.
  Both transient types keep windows per element
  (`TimeDomainCoreLoss(components=2 / 3)`, on the element-mean B; first windows start from B at rest): sums of
  |dB/dt|^p dt per step and projection extremes for dB_pp (2D: 16 in-plane directions, one parabola; 3D: the 57
  directions of a (theta, phi) half-sphere grid, parabolas along the peak's meridian and latitude, at the pole along
  two perpendicular meridians: the latitude wraps at phi = pi onto theta -> pi - theta, so keep the azimuth count
  even and change `_diameter_3d` with the grid), closed every `period` of accumulated step time; q_core holds the
  last closed window (0 before the first). 2D: elements in the moving band are refused. Overlapping core_loss
  selections raise. Densities from the region parameters only: a core with sigma_dc or Jiles-Atherton also has that
  loss resolved, so the heat coupling would count it twice. Readers of the totals (machine_outputs) take the
  solver's `core_losses` (a CoreLossSet, empty without the feature), never a getattr default.
- `magnetic_stress_fields()` -> ((B_x, B_y), (H_x, H_y)) float32 element means of the latest step (`_state`, the
  constitutive H of `_finish_step`: nu (B - B_r), the curve H per point, JA H of the mean B, band elements B / mu0;
  axisymmetric means r-weighted); restored with the solution state. Without it the magneto-elastic couplings had no
  B / H on this solver.

## 2D moving conductors (`motion2d.py` + `definition_motion2d.py`; magnetic_fields_ac and magnetic_fields_transient)
- Eulerian only (the motion3d model in 2D): J = sigma (E + e), e = s (v_x B_y - v_y B_x), s = +1 planar, -1
  axisymmetric (A_phi); coupling C_ij = -int sigma phi_i e(phi_j), nonsymmetric, so both solvers switch their
  RecycledFactor to `symmetric=False` (LU) while a region that is not still is bound (the factor is dropped on a
  change). Planar: translation (velocity_x/y) or rotation (centre, speed rpm, positive counter-clockwise);
  axisymmetric: translation along z only (rotation about the axis gives v x B with no phi part: refused; v_r:
  `bind_region` / validation refuse it, overridable as a snapshot at the drawn radius).
  dynamics 'dynamic' refused (3D only). Refused beside a moving band, periodic conditions or the
  periodic_steady_state study (transient).
- `motion2d` holds the whole model; the solvers only call `bind_region` (solved / claims / sigma > 0 / Peclet refusal
  or warning / mirror misfit / invariance), `motion_terms` (per region a MotionPart: rows into the solver's element
  blocks, coupling + streamline blocks), `still_parts`, `part_forces`, `record_outputs` (clears and accumulates power,
  loss, force, torque x depth through `clear_outputs`, never `clear`: the cumulative `work` survives steps, only a
  reset zeroes it; returns rule-point J and e) and `region_scalars`. Claims: windings, laminated / hysteretic / magnet
  / remanent elements, elements beside thin layers, solid conductors, superconductors, other moving regions.
- A still region (speed 0 / v = 0) has no motion term: its `still_parts` (emf / coupling None) stay apart from
  `_motion_parts` (`_still_parts`), never reach the operator (the factor stays symmetric when every region is still;
  `definition_motion2d.motion_term_features` mirrors `still` for the LU estimate), and record_outputs gives them the
  loss, force and torque of J = sigma E (power 0): a locked-rotor point of a speed sweep must not read 0. Each
  record_outputs call clears only the regions of its parts.
- Rules: transient planar uses a degree-2 triangle rule on the moving elements (exact for linear C, J, loss), the
  axisymmetric transient reuses the solver's degree-4 sub-rule; the AC solver uses its own curl blocks (every group).
  Transient: motion blocks are added into the kept-pattern element blocks (same dofs, no new pattern); AC: a CSR
  summed into the operator by `pattern_sum`, rebuilt with every host build.
- Transient energy: rate . C A = loss_extra + power; the BDF2 remainder gains (dA - dt rate) . C A, the streamline
  work dA . K_up A is numerical dissipation; mechanical_power / mechanical_energy are energy scalars and
  energy_balance_error subtracts mechanical_energy. At steady state power = -loss per rule point (example
  `spinning_rod_eddy_brake_transient`). J_z / q_eddy include the motional part (AC: J_conduction / q_eddy from the
  conduction E; the displacement current from the lab E).
- Mirror planes: region totals unfold over the reached planes (`core.body_totals`); a mirrored velocity must keep the
  parity (`refuse_mirror_misfit`). Axisymmetric force: F_z only.
- Estimators (`definition_motion2d`): extra block memory and assembly per rebuild, LU fill via `lu_factor_scale`
  (CUDSS_LU_OVER_LDLT on non-SuperLU host back ends); a cuDSS LU is listed as not estimated.
- Self-tests (`selftests_motion2d.py`, registered by definition_transient): a belt filling a 1D slice against the
  steady 1D magnetic-Reynolds closed form, and at function level (no run) the motion / streamline blocks on one
  triangle and the invariance and mirror refusals (every solved case and example passes them trivially or switches
  them off). A moving region on both mirror planes of one axis is refused (`body_totals.reached_planes`), so a 1D
  moving slice needs non-mirror natural y faces: perfect_magnetic_conductor (transient); magnetic_fields_ac has none
  (its AC motion path is checked by the spinning-rod AC example only).

## Periodic steady state of magnetic_fields_transient (harmonic balance: periodic_fem.py, harmonic_balance.py)
- Method: harmonic balance, chosen over time-periodic FEM and shooting: spectral accuracy in time (10-20 odd orders
  vs hundreds of BDF2 steps per period), a linear model decouples into exactly magnetic_fields_ac's system per order,
  and the per-order factors of the period-mean tangent (K(mean dH/dB) + j k omega0 M, the dc block real; bordered by
  the current-driven conductors with the transient's `_with_border(matrix, j k omega0)`) are kept across Newton steps
  (refreshed after the first step and when a GMRES needed > REFRESH_ITERATIONS). Memory: one factor per kept order,
  each with the dense trace block of a BEM exterior and, on cuDSS, all of them on the device (`periodic_memory_items`,
  `periodic_cudss_items`).
  A refresh refactorises each order's factor in place (`previous=`; SuperLU's dropped first): its operator terms are
  summed by `pattern_sum`, never chained `+`, or a value-dependent pattern replans cuDSS / MUMPS / PARDISO. Not a
  pencil: the mean tangent changes K itself, and S_k / D_k / the border differ per order.
- The nonlinearity is the transient solver's own `_constitutive` at each AFT sample (no copy of the B-H laws): a law
  added there works here if single-valued. Superconductors, a dynamic moving band, expression waveforms and beside
  ja_ms the vector model or a ja_initial_m_* are refused (solver and definition_periodic); ramps and circuit IC= are
  ignored.
- Jiles-Atherton (`periodic_hysteresis.PeriodicLoops`): H of the samples is the closed loop of the element-mean
  B waveform of the iterate, with its exact derivative over the whole period (`LoopCycle.field_change`). It integrates
  the law of `hysteresis.JilesAtherton` in He itself: the increments of that class drift and never close a biased
  loop to Newton accuracy, so a change of the law must go into both. Call `PeriodicSteadyState._constitutive(values,
  loop)`, never `solver._constitutive`, on this path: the solver's own `_ja` stays at rest and would answer with a
  first magnetisation. The result does not depend on the start state (accommodated loop); compare a time-stepped run
  only after its loops have settled. hysteresis_energy and w_hyst are the loss per period (time stepping: cumulative int
  H dB); the straight path between samples needs >= HYSTERESIS_TIME_POINTS (automatic).
- Nonlinear magnets (magnet_coercivity): the cap of each rule point is a function of the iterate's own waveform (the
  recoil line through its lowest B_par over the period, or the committed cap where that is lower), so it is solved
  inside the Newton loop (periodic_fem module header: derivation, tangent, meaning). Do not turn it into passes at
  frozen caps with a commit in between: a cap never rises again, so whatever an unconverged cycle loses stays lost.
  The first Newton step has the magnets on the lines of their committed caps without a knee (`_evaluate(start=True)`:
  at A = 0 the law would read them as reversed). Pass the iterate's caps as `_constitutive(..., magnet_caps=)`; the
  law's own caps change once, in `_commit_magnets` before `_publish`, and every later evaluation reads those. The
  lowest point is refined between the samples (`period_minimum`), so shown samples between the AFT times stay on the
  recoil line too. The rotor of a moving band keeps its elements in its own frame, so a cap stays with its material
  point. The jump of w at the commit is not booked: the scalars are per period of the steady cycle, whose magnets lose
  nothing (hysteresis_energy 0).
- `solve_periodic_steady_state` starts A from rest but takes the caps of earlier solves and steps of the same build over
  its `reset_records` (a second solve is idempotent: the cap already is the cycle's); an explicit reset_records or a
  new build makes them virgin. A failed solve leaves them as they were.
- Unknowns per order: [solve's field unknowns (`_n_unknowns`: the tie roots with periodic ties) | conductor border |
  circuit MNA x]. Field rows go through P^T (`_restrict`), values back through P (`_prolong`); held dofs stay in A
  (`_full`). Factors per order are `_reduced_block` (P^T K P) of K + S_k + j k omega0 M, bordered like the transient.
- Surface terms (thin layer / gap / impedance) are NOT the transient's low-order / fitted blocks: per order the exact
  thin_layers admittances at k omega0 (`_surface_blocks`; the impedance boundary is 0 at dc, the omega -> 0 limit),
  so a periodic run matches magnetic_fields_ac per harmonic, not a time-dependent run with thick sheets.
  `_surface_parts` rebuilds the kind of each `TransientSurfaces` term from the `_layers` order (`sheet_terms`:
  interior then outer): a change of that layout must follow there. The dc order needs a held window dof, the pin,
  antiperiodic ties or an insulation-backed outer sheet (sheets, gaps and impedance boundaries leave the constant
  free at dc). Thin layers beside periodic ties stay refused by `_bind_surfaces` (not by the periodic study).
- External field at infinity (beside infinite elements or a BEM exterior): `self.applied` holds the harmonics f_k of
  its waveform; every sample passes its lift f(t_n) `_lift_unit` to `_constitutive(lift=)`, the load gains f_k
  `_applied_load`, the input loses <f' g . K_layer (A - f g)>, and `select_sample` sets `_layer_lift` (exterior_current,
  snapshots). f comes from the spectrum, never from `external.factor(t)` (start ramp). A new reader of the open
  boundary at a sample needs that lift: the solver's default is the committed one.
- External circuit without D / S / M / Q / J: rows (G + j omega_k C) x + S s_k - E V with
  `CircuitSystem.harmonic_operator` (a transmission line enters it exactly; beside D / S / M / Q / J a line is refused),
  V_p = m (R I + depth j omega_k load . A) (full A: held part included); the field rows get - I_p load_p. Sources:
  `harmonic_balance.source_spectrum` (SIN theta 0, PULSE ncycles 0, PWM; PWL refused; the AC token is ignored as in a
  transient run), truncated at highest_order; their fundamentals join `base_frequency`. Preconditioner per order:
  the Schur complement on the circuit rows (port responses F_k^-1 C, one solve per port and factor; the dc solves the
  circuit first: no field term in a dc port voltage). GMRES and the line search weigh the circuit rows [V] by the
  state's field / circuit scale ratio; convergence is hypot of both relative residuals. The circuit's series /
  circuit_probe get one period synthesised at the AFT times (`FieldCircuit.set_periodic`, last_kind 'periodic').
- External circuit with D / S / M / Q / J (`periodic_circuit.PeriodicCircuit`, `self.devices`): solved in time over the
  period, never as harmonics of its node voltages (they jump: Gibbs ringing through an exponential law). The circuit
  block of the unknowns is then the port emfs E_k = V_k - Z_inf,k I_k, not the MNA x: `_port_currents` and
  `_circuit_schur` are the linear circuit's only, read currents through `_state_currents(state)`. Z_inf = R_inf + j k
  omega0 L_inf (port impedance at the highest order) stands for the field above the kept orders; it changes only in
  `_close_ports`, which rebuilds E and the residual with it. The per-order factors must be set up (port impedances)
  before the first circuit solve. Flip times of voltage-controlled switches are frozen in a Newton solve
  (`update_switches` after it rebuilds the time grid: a CircuitPeriod belongs to the grid it was solved on; evaluate
  again). Every source and gate fundamental joins `base_frequency`; every order from the dc up is kept ('odd' refused).
  Ideal edges are left-continuous nodes of the grid: read sources at `samples`, switch states inside the interval.
  Its result table adds the period-mean powers (`publish`); powers in Z_inf above the kept orders show up as
  power_balance_error (warning: raise highest_order).
- Phasors: x(t) = X_0 + Re sum X_k e^{j k omega0 t} (peak, cosine), = the harmonic_analysis C_k (sine amplitude |X_k|,
  phase angle(j X_k)); a sine of phase phi is X = -j e^{j phi}. The Jacobian is only real-linear (A_k couples with
  conj A_m): GMRES runs on the real packing (dc: real part only).
- Results go into the existing harmonic_analysis feature (`HarmonicRecorder.set_periodic`): its period must be a
  whole multiple of the steady state's (else ValueError); its order m = multiple x the order here.
- `select_sample` republishes the element fields as `_finish_step` does: its q_eddy / J_z formulas are copies (keep
  both in step). Scalars are period means (energy_balance_error = (input - eddy - hysteresis - surface - homogenized
  loss) x T measures truncation / aliasing; input includes the circuit coils' I d(lambda)/dt, the surface terms' mean
  energy joins magnetic_energy); `layer_results` returns the period means after a periodic solve.
- After a periodic solve `step` raises until `reset_records` (its state is no time-step history).
- A solver created for a periodic_steady_state study (`periodic_study=True`, from `is_periodic_study` in
  `definition_transient._create`) builds none of the time-stepping fits: no litz proximity Foster fit (an empty
  `FosterSeries` placeholder, `proximity.exact` only), no skin ladder (`coil.skin = None`), no impedance-boundary
  fit (`term.fit = None`, `TransientSurfaces` states None), no check_band warning; its `step` raises. Code reading
  those fits must stay off the periodic path or test for None.
- Commensurate tones: f0 = the largest base with every tone a whole multiple (order <= 1000); incommensurate tones are
  refused (a multi-time harmonic balance is not implemented). harmonics 'auto' keeps odd orders only when every drive
  order is odd, nothing is dc and no linear remanence (the saturating laws are odd in B).
- The dc order of an all-natural model with eddy currents is singular (A up to a constant): refused (`_check_dc`).
- Moving band (`periodic_band.py`, prescribed speed only): the exact harmonic-domain shift, not an AFT. The order-n
  cross term of the band couples time order k of one circle with k +- s_n of the other, s_n = m n / n_min, m =
  n_min f_m / f0 a whole number (`band_tone` n_min |f_m| joins `base_frequency`; `band_requirement` explains a
  failure). An odd m makes every order needed (`harmonics` 'odd' refused, `kept_orders(..., even_needed)`); shifted
  products beyond highest_order are dropped (Galerkin truncation: the energy balance stays exact, the mean torque
  converges with highest_order; asynchronous or full-turn cases can need many orders).
- The angle-mean band block (`MovingBand.mean_matrix`, or `matrix(theta0)` at standstill) is in every order's K: add it
  in BOTH `_bind_operators` (stiffness) and `_factorize`. Only the turning remainder goes through `band.force` /
  `turning_force` (index maps on the circle amplitudes, `PeriodicBand.cross`).
- Preconditioner: `_precondition` = `PeriodicBand.precondition` (Woodbury on the packed amplitude harmonics, exact for
  a linear model) around `_base_precondition` (the per-order factors); above WOODBURY_LIMIT packed amplitudes only
  the base one runs (GMRES then carries the turning coupling). Keep the two names apart when editing either.
- Band quantities come from the band samples (a power of two > 3 highest_order + spread, MAX_BAND_SAMPLES cap): no
  aliasing of the quadratic torque / energy. `_publish_band` CLEARS the MovingBand series and records the solved
  period (times, angles, torques; closed at T). Scalars: <band>_torque the period mean, _mechanical_power = mean
  torque x omega_m, _mechanical_work = that x T; energy_balance_error subtracts the mechanical work. Band-element
  B / H come from the band amplitudes (`_band_field_harmonics`, `flux_of_amplitudes`), not from the FEM.

## Periodic steady state of magnetic_fields_transient_3d (periodic_fem3d.py, periodic_scope3d.py)
- `PeriodicSteadyState3D` subclasses the 2D class for its Newton-Krylov driver (`_solve`, line search, tolerances,
  counters) and circuit rows and overrides all that knows the element: a change of the 2D driver reaches 3D, a new
  driver attribute (`band`, `magnets`, ...) needs its off value in `PeriodicSteadyState3D._bind_drives`.
- The solver attribute is `_steady_state` (`_periodic` is the periodic-tie data of `NedelecMagnetics3D`).
- Refusals: the one table `periodic_scope3d.PERIODIC_3D_REFUSALS`, read by validation (`definition_periodic3d`) and by
  the backstop (`_refuse`). An extension drops its entry there and in the study's description. An entry on a material
  property or setting that matters only beside another property names it in `beside` (the vector model and
  ja_initial_m_* beside ja_ms).
- Unknowns per order: free edge dofs (class roots beside periodic ties), the drive w of every current- or circuit-driven
  solid conductor (the driver's border, V_0 = w_0, V_k = j k omega0 w_k), then the driver's circuit rows: the
  voltage-driven coils' currents of the DRAWN winding (rows in V), then the external circuit's MNA unknowns or, with
  D / S / M / Q / J, one emf per port. A voltage-driven winding without resistance has no dc current: refused when
  order 0 is kept.
- Ports are one list, `port_items` = voltage-driven coils, then the X elements in netlist order (coils and conductors),
  with one array each of loads, border shares 1 / current_factor, series and voltage factors: the factors are those of
  the solver's `circuit_ports` (unfolded current, coil V x mirror_factor, conductor V x voltage_factor); change both
  together. A conductor port has no load of its own: its current enters its border row, its voltage is the border
  unknown, also at dc (a coil's dc voltage is only m R I). `_circuit_rows`, `_circuit_schur` and `_emf_rows` of the 2D
  class run on these arrays.
- With circuit devices the voltage-driven coils stay unknowns beside the emfs: Z_inf is the circuit ports' impedance
  with those coils eliminated, `closure` is 0 on them, and their rows have the opposite sign of the linear case (V_p -
  V / m, as the emf rows). `replace()` of a state loses `rest_weight` (no dataclass field).
- Solid conductors keep the 3D sign, field rows + V c and I = G_c V + c . dA/dt (2D: rows - v coupling, border G v -
  rates . coupling - I): never copy a border line between the two classes. Everything is the DRAWN part's; only ports,
  drives, `_signal_harmonics` and `scalars` see current_factor / voltage_factor. The dc border row holds no A (I_0 =
  G_c V_0), so it is solved before the field and the dc factor stays real and unbordered.
- Periodic ties: residual and Jacobian on all dofs, `_restrict` / `_prolong` once. The 3D `_prolong` multiplies by P (at
  degree 2 a row of P may hold two entries); the 2D column / sign form is wrong there.
- The dc order needs no anchor (unlike 2D `_check_dc`): the time steps' own gauge mass is in every order, K + M_alpha is
  positive definite and all loads are orthogonal to gradients. The one exception is a solid conductor's net current
  when no insulation face joins its terminals (no return path): `_check_return_path` refuses it after the solve by the
  gauge term's share of the work (~1 there, ~gauge_regularization otherwise). The gauge energy is in neither `energy`
  nor the loss.
- Stored tangents are pulled back to the reference tetrahedron and weighted (`_pulled_tangent`; degree 1 one point per
  element); the preconditioner takes the physical period mean. Only the saturating elements' dofs pass the AFT.
- Open boundaries: an infinite-element layer is in the build's pattern already; with an external field its elements read
  `self.reduced` = A - f_k g (`_flux_means`, the probes, the stored energy, `_check_return_path`), never `self.A`, and
  H there is 0: a new reader of element fields goes through `_flux_means`. A BEM exterior adds no Newton unknown: the
  residual and Jacobian eliminate it (`EdgeExterior3D.eliminate` / `edge_force`, one Cholesky factor of D), every
  order's matrix is `extend`ed and every solve on a factor passes `_factor_solve` (padding): never call
  `factor.solve_host` directly. External fields beside either have `background` (and beside an exterior no `lift`);
  `select_sample` puts `_layer_lift` / the exterior's potential of the instant in the solver before `_publish`.
- Core loss: `_core_losses` feeds the time steps' windows with B summed from its harmonics on `core_loss_samples` points
  (not the AFT grid: a linear model has 16 samples only), through `periodic_fem._feed_core_loss`, shared with 2D. The
  time steps' `_publish` must skip `accept` at dt 0. A window that holds no whole number of repeats of its region's B
  warns (validation from the drives, the solve from the solved orders).
- Hysteresis and nonlinear magnets reach the time steps' own passes (`_nonlinear_terms`, `_points`, `_publish`) through
  stand-ins for `solver._hysteresis` / `solver._magnet` that `_laws` puts in for one instant: `_LoopPoints` must keep
  the interface of `HysteresisPoints3D` (begin, evaluate, accepted) and `_RecoilLaw` that of `MagnetLaw.evaluate`. Any
  constitutive call beside ja_ms belongs inside `_laws(loop)`: the solver's own Jiles-Atherton state is at rest, never
  the periodic one. Magnets need `_laws` only before their caps are committed; the results read the committed law.
- Hysteretic elements keep no stored tangent: their Jacobian is `LoopCycle.field_change` on the law rows' sparse flux
  map (`loop_flux`, on `curve_dofs`; rows law point x component), so `curve_index` / `curve_maps` / the pulled tangents
  skip them (`point_rows`) while the preconditioner's means keep every element of a group. The magnets' map
  `magnet_flux` has one row per rule point at either degree (the loops: per element at degree 1).
- `solve_periodic_steady_state` keeps the magnet caps over its `reset_records`; the dc order is always kept beside
  magnets (`_factorize` puts their caps' share in the dc matrix alone).
- `select_sample` shows a sample through the time steps' `_publish(0.0)`: per-step accumulators there must stay
  proportional to dt.

## magnetic_fields_transient_3d (MagneticTransientFEMPhysics3D, tetrahedra only)
- On `nedelec_common3d.NedelecMagnetics3D` with the AC 3D solver (helpers, conductor binding, mirror planes and
  factors: see magnetic_fields_ac_3d; the same unfolded-drive and totals rules).
- Unknown: real A on Nedelec degree 1 / 2 (`discretization`). The gauge alpha_e = gauge nu0 / (mu_e L^2) is per
  element, with the largest initial mu (bh_curve: 1 / (mu0 initial_reluctivity)). Time schemes: variable-step BDF2
  (backward Euler on the first step) or backward_euler (`core.time_stepping.bdf_coefficients`; the definition keeps
  its choice order ('bdf2' first, saved models), the solver checks BDF_SCHEMES). The factor is real (`RecycledFactor(real=True)`;
  harmonic_direct estimates with value_bytes 8). A saturating / hysteretic / magnet-law model re-solves each Newton
  tangent on the kept factor first (`_set_matrix`: reuse_tolerance = newton_reuse_tolerance, positive_definite =
  symmetric: CG on the Hessian of Phi, GMRES with the motion LU; a linear model's new operator gets no reuse). How well
  that converges on the gauged operator (penalty gauge alpha: condition ~ the gauge's, round-off near the tolerance
  floor) is UNMEASURED: compare `work_counters` (the 'linear' runtime's factorizations, recycled_solves, gmres_iterations)
  with reuse on and off (newton_reuse_tolerance None) on a saturating model before trusting the estimators'
  kept_factor_newton_work figures here.
- Operator: one FixedPatternCsr over the window element dofs, with one group per `NONLINEAR_CHUNK` saturating
  elements. Constant data = curl (linear elements) + gauge + (c0 / dt) sigma. It is rebuilt only when c0 / dt changes.
  A model without saturation sets the matrix once per key. A saturating one adds the tangent blocks
  (`fem.assembly3d.nedelec_curl_tangent_blocks_3d`) every Newton iteration.
- Operator key and cache (`operator_cache.py`, shared with magnetic_fields_transient): the key is c0 / dt rounded to
  SCALE_KEY_DIGITS (`scale_key`): a landing dt (end - start)
  is ulps off its rung, an exact float key refactorised every sub-step. A linear model beside a circuit on a host
  back end (`_caches_operators`; cuDSS keeps one factor on its plan) keeps OPERATOR_CACHE_SIZE (= the circuit's
  RESPONSE_CACHE_SIZE) operators with their own RecycledFactor in an LRU, the circuit's port responses keyed alike
  (`operator_changed(key)`); adaptive steps are on the ladder time_step / 2^k (`StepController(ladder=True)`), so
  the keys recur. Revisions come from a monotonic counter (`_set_matrix`): a restored factor keeps its revision. A
  rebuild (`_build`: materials, mesh, motion) and `prepare` drop the cache. `_memory_estimate` books the further
  factors, constant matrices and responses (an upper figure).
- Constitutive seam: `constitutive_points(flux, curve_index, ...)` returns (H, dH/dB as 6 pair entries, energy
  density) per quadrature point of the single-valued laws (index -1 the saturation_polarization law, k bh curve k);
  `_points` sends curve index HYSTERETIC (-3) to `hysteresis3d.HysteresisPoints3D`. A new law goes there, not into
  Newton.
- Newton minimises W_nl + z C z / 2 - load z with an Armijo line search (system_fem constants). Port currents stay
  frozen in the line search. Non-convergence raises FieldNotConverged (beside a circuit: retaken shorter). The step
  measure is the change of B at the saturating elements'
  rule points, never of A: A's gradient part is fixed only by the gauge mass, so each solve of the full state moves
  it by ~ cond x eps |A| (measured 4e-3 relative at gauge 1e-9, steady across iterations) while B is unchanged.
- Solid conductors: terminals are window sides (`plus_face` / `minus_face`, which must be insulation sides of the
  conductor). The terminal potential phi0 is solved once on G^T M_sigma G (a real Cholesky factor, released after).
  Voltage drive is a load; current / circuit drive borders the system with q = V / s (`_bordered_matrix`). Circuit
  port of a conductor: column 1 / current_factor on its border row, scale s current_factor voltage_factor (a coil:
  scale, R_dc and offset x mirror_factor).
- Steps: `_attempt` (scratch only: step context, lift, `_stage`, operator, port currents, the JA trial, the circuit's
  pending stage) then `_accept` (circuit commit, JA commit, magnet caps, `_finish_step`) or `_discard` (circuit
  discard, port currents back to the committed ones). Anything new a step commits goes into `_accept`. Without a
  circuit step() is one attempt + accept on time_step (BDF2 history from `_dt_previous`, as before); with one
  `_sub_steps` mirrors magnetic_fields_transient's `_circuit_steps` (same order, limits, first step unjudged, controller
  None after reset_records / restore_solution, sub_step_* counters, adaptive without a circuit refused), the circuit on
  the field's stage (BDF2 too; `_attempt` refuses a stage c != c0 / dt). Port flux error: coils weigh m (= default
  voltage_scale / c), conductor ports 0 (their projection q = V dt / c0 depends on dt, no state). Circuit snapshot in
  solution_state. History rows (circuit records, B-H loops, energies, the heat window) grow per sub-step; probes and
  the harmonic analysis sample at the runner's step ends.
- Voltage-driven coils are a Schur complement inside `circuit_solve`: rhs and solution carry one extra row per such
  coil (drive u = V + load . history / dt - s load . lift; current), linear in the extended rhs, so the circuit's
  Schur complement closes around it (its port columns carry 0 there; R_dc may be 0). Both drives work beside a
  circuit. The outer Newton also needs these port currents settled (`_currents_settled`, as 2D).
- Heat: magnetic_transient_3d_heat_loss (`coupling/definitions_acdc.py`) reads `take_loss_power` (window-averaged
  q_eddy plus the hysteretic work rate plus the thin-layer / impedance heat) like the planar type; q_core (core_loss)
  goes through magnetic_heat_core_loss, never into the loss window.
- Core loss (`add_core_loss`, `_bind_core_losses` at the end of `_build`): the 2D window model on 3 components of
  the element means `_publish` writes (the previous step's from `_element_values` before they are replaced, so a
  restored state or reset_records needs nothing more; B at rest is 0: A starts at 0). Weights = volume x
  window_mirror_factor, so region totals and <feature>_loss are already unfolded (scalars() adds no factor). Refused
  at the build: impedance-boundary conductors (out of the solve), the infinite-element layer and beyond, moving
  conductors (Eulerian: the element B is the lab-frame field, not the moving iron's waveform); sliding-interface
  rotor elements are fine (Lagrangian: their B is in the rotor frame). The windows survive rebuilds and live in
  solution_state.
- Thin layers / impedance boundaries: see "Thin layers, thin gaps, impedance boundaries" (`_bind_surfaces`, the
  pattern groups, the cache key, the refusals).
- BEM exterior (`BEM_EXTERIOR_TRANSIENT_3D`; rows, planes and refusals as magnetic_fields_ac_3d, time-domain energy
  and work in the header of `edge_exterior3d.py`): border rows constant in time after the conductor rows (`_n_border`
  counts both; the voltage coils' rows of `circuit_solve` follow). Real symmetric INDEFINITE: LDL^T / LU and GMRES
  re-solves, never Cholesky or CG.
  - `self._matrix` and the cached constant operators do NOT hold the dense block: solve through `_factor_solve`,
    multiply through `_operator_product`, never `self._factor.solve` / `matrix @ x` directly.
  - Phi is a saddle in the exterior's unknowns; the Armijo search is valid only because their rows hold at its start:
    whatever changes their right-hand side between steps must move the start too (`_exterior_start`).
  - An external field has no lift here (`_bind_exterior_fields`): A is the total potential, its work is
    f applied . dA - df x . load_k (`_exterior_step`, `_bookkeeping`).
  - u has no history, but `solution_state` keeps it (the start value and the work of the next step). The image planes
    may not change after the first step. A sliding interface is refused (validation and `_refuse_sliding_exterior`).
- Self-tests (`selftests_transient3d.py`) set gauge_regularization 1e-9 where an identity is checked to 1e-5 or
  better (the default 1e-6 shifts the energy at that level). The AC and transient coil cases share
  `selftests_ac_fem3d._coil_spec` on COARSE_COIL_CELL, twice the cell of the magnetostatic comparison: keep the coil's
  boxes on even cells. The backward-Euler slab loss tolerance is 5e-2 (numerical damping, about 3.5 %).
- Gauge vs round-off: alpha_e divides by mu_r, so the step operator's condition is ~mu_r,max (order L / h_min)^2 /
  gauge (`_gauge_condition`). Its product with eps is each solve's relative round-off (mostly in A's gradient part,
  which the residual's C A and B then carry): near 1 a tight Newton tolerance is unreachable (the JA slab at gauge 1e-9:
  ~2 on quadratic elements stalled at 2e-8, so that case runs 1e-7 on 1 mm cubes). Finalize warns above GAUGE_ROUNDING_WARNING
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
  change both together; so does the vector model's ('magnetic.vector_jiles_atherton': `_slopes` is written out in
  `_integrate_numba`, self-test magnetic_transient_3d_vector_ja_numba). Tangent: the diagonal slope at the START of the last sub-increment, the exact derivative of that map (the
  slope after it is not), floored at MIN_TANGENT_FRACTION / mu0 (solver_transient_fem). H(B) has a kink at the accepted B (rising and falling slopes
  differ ~6x near saturation), so the first pass of a step takes `reversible_slope`, the stiffer side: the old
  direction's soft slope overshoots a reversal and the points of a degree 2 element end up on both sides. Newton
  globalises by the residual norm (`_residual_step`): the trapezoid JA energy matches H(B) only to the sub-increment
  size, so Armijo on Phi stalls. Its residual test and line-search floor add the round-off of H = B / mu0 - M
  (FIELD_ROUNDING x max |B| / mu0 x int |curl W_i| over the JA and nonlinear magnet elements, `_remanent_curl_mass`):
  where the applied field passes 0 the loads and internal force vanish while B stays remanent, so a purely relative
  test cannot pass. The Armijo slack adds ENERGY_ROUNDING x |B|^2 / mu0 x magnet volume for the same reason. A new law
  with a remanence joins both. Refused: ja_ms beside J_s or a bh_curve, JA parameters changed after the first step
  (materials_changed), a changed JA element set during a run; ja_alpha ja_ms / 3 >= ja_a (a folded anhysteretic
  curve) is refused through the `check` of the JA models, overridable. The gauge takes the initial JA permeability 1 +
  chi_an(0) / (1 - alpha chi_an(0)), on a folded curve 1 + chi_an(0). Setting
  `hysteresis_model`: 'component' (default, independent along x, y, z, diagonal tangent) or 'vector'
  (`vector_hysteresis.VectorJilesAtherton`, the vector inverse model of Leite et al. 2004 with the Bergqvist
  pinning term: dM/dB = (I + mu0 (1 - alpha) X)^-1 X per sub-increment, rotational loss). The
  vector tangent is the symmetrised Jacobian of the integrated path map: along the path direction the last
  sub-increment's I / mu0 - dM/dB (exact), across it central differences of the path (c - 1 extra pairs of
  integrations; turning B turns the whole path, so the last slope there is ~1 / c too stiff and Newton crawls). The
  Jacobian itself is a few % non-symmetric, so Newton on the symmetric operator converges linearly (~8 passes per
  step). `HysteresisPoints3D.begin(tangents=False)` (line searches) skips the extra paths; it floors the eigenvalues
  (eigh) at MIN_TANGENT_FRACTION / mu0. Along one fixed direction both models give the scalar
  JA loop (self-test); a model change rebinds the state. The explicit sub-increments run past the Euler stability
  limit in saturation (dB / (mu0 k) >> 2): bounded along the direction (the gap overshoots and switches off; round-off grows
  ~7 x per active sub-increment there, so compare two implementations over a few saturated sub-increments only), but
  across it the gap grows from round-off, so `_slopes` limits the across part to closing; keep any change of the
  irreversible law stable across the direction (the oblique uniaxial self-test catches it).
- Waveforms: every drive (coil, solid_conductor, magnetic_field face, external_field) carries a `waveforms.Waveform`
  (`definition_waveforms.waveform_params` / `waveform_from_values`, sine / constant / sum_of_sines / expression),
  value = amplitude f(t). A new drive takes the same Params and `as_waveform`, never its own frequency / phase.
- External fields (feature external_field, several superpose: two in quadrature give a rotating field): A0(t) = B(t)
  x (r - c) / 2 held on the insulation faces only (`_bind_external`; none raises). The held part is a lift: the free
  rows carry -(K_lin + M_alpha - C) lift - s M_sigma lift, a voltage coil its open-voltage part. Its boundary work
  (`_bookkeeping`: dA_held . reaction, the reaction from the held rows of the stiffness, M_sigma rate, the last Newton
  force, remanence, coil / face / conductor loads) enters input_energy, so the balance closes as without a field. A
  conductor touching an insulation face then sees a prescribed tangential E: keep conductors off those faces.
- Remanence (remanence_x / _y / _z): H = nu (B - B_r), load int nu B_r . curl W, w = nu |B|^2 / 2 - nu B_r . B (zero
  at rest; constitutive in the balance, not an input). Linear elements only: refused beside ja_ms / J_s / bh_curve in
  the same element and in moving conductors (`_bind_remanence`).
- bh_loop (probe feature): element means of B and H along one axis per accepted step (`solver_transient_fem.
  BHRecorder`); H means (`_mean_field`, n x 3) include the JA H and the remanence shift.
- harmonic_analysis (at most one; `harmonic_analysis.RunningHarmonics` / `PeriodicSteadyState`): sine convention,
  absolute time, windows of n_periods whole periods from t = 0 (period 0 = the drives' `common_period`, an error
  with circuit drives). Fields harmonic_dc / _amplitude / _phase of one element field at field_order (NaN until the first
  window closes; phase in rad for the mirror parity 'phase_<kind>', the 'xy' result in degrees); signals = probes (by
  feature name) and coil / conductor / moving-region series. Scalars `<name>_steady`, `_steady_time`, `_change`;
  `steady_state_stop()` (None with the stop rule off) reports a reached steady state. The state survives solution_state.
- `magnetic_stress_fields()` -> ((B_x, B_y, B_z), (H_x, H_y, H_z)) float32 element means of the latest step on the
  domain's array module (instantaneous, the JA H where hysteretic).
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
  origin, unfolded over the mirror planes each body reaches (`core.body_totals.unfold_totals`: the image under
  x' = L x + t has F' = L F, M' = det(L) L M + t x F'; two planes on one axis raise).
- Moving conductors (`motion3d`, feature moving_conductor; Params, motion text, apply and the validation shared with
  magnetic_fields_ac_3d in `definition_motion3d`, the refusal functions in `motion3d`): Eulerian only, J =
  sigma (E + v x B) with a prescribed
  rigid translation or rotation; the operator gains -C, C_ij = int sigma (v x curl W_j) . W_i (nonsymmetric:
  `RecycledFactor(symmetric=False)`, LU; Newton uses the residual search). The conductor must be invariant under its
  motion: `refuse_variant_region` checks it coarsely (feature param check_invariance, default on). It moves the
  centroids of the region's interface faces (window-side faces excluded) by fixed test motions (`INVARIANCE_ANGLES`
  about the axis, `INVARIANCE_SHIFTS` x the region's length along v, both signs: a region leaving the window on one
  side is caught by the inverse motion) and needs each image in a window element with a region node (one element
  layer of tolerance: a facetted cylinder passes, so does any misfit below about one element, e.g. a square bar on a
  coarse mesh) or out of the window only through a side the region reaches (beyond the face size); a rotating
  region's per-axis sigma_dc / mu_dc (linear and J_s elements) must be alpha I + beta a a^T. Not checked: the spatial
  distribution of sigma / mu inside the region. A test angle near a multiple of 2 pi / k lets a k-fold rotor pass:
  keep one angle off every such multiple for small k when changing them. check_invariance off is for a low-Rm
  snapshot of a non-invariant body (the square-bar self-test and examples: the drawn instant's answer; a square's
  low-Rm drag depends only on its second moment of area across B, the same at every angle, so the spin-down example
  holds for the whole run). Build
  refusals: overlap with a coil, solid conductor, JA element or another moving region; no element with sigma_dc (only
  some without: a warning, they are left out of `region.elements` and of the invariance check); element Peclet mu
  sigma |v| h / 2 above max_peclet without stabilization; a mirror plane the motion does not map
  onto itself (translation needs v parallel to it, rotation an axis normal to it); a region not invariant (above).
  Outputs `<region>_power` = int v . (J x B) dV, `<region>_axis_torque`, mechanical_power / mechanical_energy (in the
  balance). Not done: JA or solid conductors in moving material. Non-invariant moving parts: the sliding interfaces
  (rotating, linear) below.
  - stabilization 'streamline' (`motion3d.streamline_blocks`): not SUPG (the edge-element residual has no strong
    form on one element), an artificial reluctivity N = nu_a (|v|^2 I - v v^T) / |v|_max^2, nu_a = xi(Pe) Pe / (mu0
    mu_r), xi = coth Pe - 1 / Pe: it damps curl A across v only, O(h) first order. Its data `_upwind_data` joins the
    constant operator, `_bind_external` and the bookkeeping (its work dA . K_a A_n+1 is numerical_dissipation): a new
    operator path must add it too. max_peclet then only warns (finalize_warnings; runtime_warnings once per region
    when a dynamic region speeds past it). Its size is nu_a / nu ~ Pe^2 / 3 at low Pe: the spin-down example runs it
    (Pe ~ 1e-4) only as a path check. Its scale and sign are checked at the function level
    (`magnetic_transient_3d_streamline_weight`: upwind_weight and one tetrahedron's block against the hand-integrated
    int B . N B dV at Pe 2-5); the solved O(h) effect at Pe >~ 1 has no closed-form check (Rm ~ 12 Pe there).
  - The invariance refusal of a rotation runs in no solved self-test or example (all set check_invariance off;
    `magnetic_transient_3d_slide_field` passes a translating slab through it): it is covered at the function level
    (`magnetic_transient_3d_invariance_refusal`: a square bar on a Kuhn box, rotating refused,
    translating along it passes, across it refused, anisotropic sigma refused). A change of the test motions or the
    one-layer tolerance keeps the bar's rotation misfit (~2 cells there) above the tolerance and the along-bar
    translation inside it.
  - dynamics 'dynamic' (`_spin_step`; `moving_band.RigidRotor`, a translation `RigidMover`: the same scalar equation
    with omega = v [m/s], theta = x [m], mass, F_em; "spin" names mean both): backward Euler on the step-end speed,
    secant on g(omega) = speed_after(T_em(omega)) - omega, each trial rescales the unit-speed C (`_motion_parts`),
    recomputes the streamline term and refactorises. The committed speed is the field's last trial (its power is the
    booked work), within angle_tolerance / dt of the motion's. T_em = `lorentz_motion_load` x 2 per reached mirror
    plane (never cancelled: `refuse_mirror_misfit` leaves only planes the motion maps onto itself) and x
    `region.copies` (next item). Refused: a second dynamic rotor (moving or sliding), a translation without a line
    (`translation_start`: direction_x / _y / _z, or the initial velocity's). The motion's checks at the build take the
    unit-speed copy `sweep`, never `region`: it may start from rest, where every one of them passes. A translation's
    `velocity` is speed x direction, never assigned. Position is bookkeeping: no finite plunger. A rebuild resets
    `region.speed` from the mechanics: `_attempt` builds before the first trial. The loop runs inside
    `_attempt` (spin None -> `_spin_step`, which returns the last trial's attempt, its speed in `_spin_pending`;
    `_accept` commits the motion, `_discard` drops it).
  - Periodic / sector conditions beside it: every trial goes through `_reduced` / `_prolong` as any step (the unit C is
    kept unreduced on the pattern), either tie sign (J x B is even). `region.copies` (`joined_copies`, set at the build)
    is 1 for a prescribed region: its power / axis torque stay per drawn window. A dynamic one reaching a cut, or
    spinning about the sector's axis, is one body with its copies: mechanics and `<region>_power`, `_axis_torque`,
    `_force`, energies, rest are of the whole machine, `<region>_force_x` .. `_torque_z` still of the drawn window. Off
    the cuts it is one copy with its own mass, while `mechanical_power` / `_energy` always count every copy. Never use
    `window_mirror_factor` here (it counts planes and cuts the region does not reach). Self-test
    `magnetic_transient_3d_spin_periodic`.
  - External fields beside it: v x B0 needs no term of its own (A is the total potential in the region), but the held
    faces' lift is multiplied with the operator outside the solve: `_set_spin` renews that product and the held rows
    (`_bind_lift_stiffness`, only when the region has held dofs: `_lift_moves`). The inner lift, the layer's loads and
    the BEM exterior's loads hold no speed. A new speed-dependent operator term must join `_bind_lift_stiffness` too.
    Self-test `magnetic_transient_3d_spin_field`.
  - Circuit beside it: as beside the dynamic sliding rotor below, but the motion has no mesh positions, so the circuit
    sub-steps, lands, retakes and adapts freely (the step error does not see the speed; a speed loop without a root
    raises FieldNotConverged: retaken shorter). The trial speed is in the operator but not in the key (c0 / dt,
    position): `_caches_operators` is False, so every new operator reaches the circuit without a key and drops its port
    responses; a keyed one would hand back those of another speed.
- Sliding interface (`sliding3d.py`, `definition_sliding3d.py`, `add_sliding_interface`): a rotor of any shape turns
  rigidly (prescribed speed, or motion 'dynamic' below); the mesh faces between rotor and stator (solved elements) are
  the sliding surface. Coupling 'matching' (default; 'interpolated' below): the surface must repeat under one pitch
  2 pi / N (both sides meshed with N equal segments: `fem.prism_layers.polar_prism_mesh`, in a model
  `MeshSpec.polar_segments`; checked at the build) and the rotor is step-locked
  (theta / pitch an integer at every step end: speed x time_step a multiple of 60 / N rpm s, initial_angle a multiple of
  the pitch, the study's steps whole time_steps; else an overridable refusal at add / the step: `locked` then takes
  the nearest position, theta stays the true angle, never derive one from the other). Gotchas:
  - The first build splits the dofs once (every surface edge gets a rotor-side copy, degree 2: its two dofs and the
    two of every surface face, numbered after the unsplit dofs: `copies[j]` of dof `origins[j]`); the
    base periodic classes are rebuilt on the split map and each position's ties come from
    `PeriodicConstraints.attached` (copy -> the stator edge under its turned image, orientation sign, the sector's
    wrap sign and its sign per whole sector turned). The free set and the reduced unknown count are the same at every
    position (checked): P changes only the copies' columns, so start values and the BDF history carry over.
  - Degree-2 ties: a reversed edge image swaps the edge's two dofs (L_lo W, L_hi W) with sign -1; a face's two dofs
    map by the 2 x 2 matrix of its node permutation (`fem.periodic_constraints.nedelec_face_ties`), whose rows with
    two entries are the `second` terms of `attached`. On a polar mesh the node order changes only where the turn
    crosses the angular numbering's wrap. The torque integrates the linear B on the surface faces (STRESS_DEGREE).
  - Coupling 'interpolated' (`SlidingInterface3D.interpolated`, linear or quadratic): any conforming mesh whose surface
    nodes lie on one cylinder about the axis; no end caps (a rotor closed inside the window is refused).
    `segments` = rotor positions per turn, free of the mesh, so step lock, position search, caches, circuit
    rules and restore are the same code. The copies' rows are the line integrals C(theta) of the
    stator trace (`fem.cylinder_trace.CylinderTrace`; its header: why gradients map to gradients, the accuracy), P is an
    `InterpolatedReduction` built by `tie_reduction` on `_slide_base` instead of `attached` (never read its `column` /
    `sign` as +-1). Never replace the exact cuts by a quadrature: C would stop mapping gradients to gradients.
    Quadratic: `QuadraticCylinderTrace` (edge moments against P1, face moments from exact triangle-triangle overlays,
    expressed in the repository's hierarchical dofs, rows in the order of `copies`) and `ProductReduction`; a change of
    the degree-2 basis or of its slot order (`fem.elements3d` / `dofs3d`) must change `_QUADRATIC_TRACES` with it.
  - Its torque is `tie_torque` (dC/dtheta and the reaction on the copies), through `_slide_torque`, the one place that
    picks the torque of either coupling: it is the angle derivative of the discrete energy, so torque x speed and the
    booked tie work agree to O(step^2) per step. `torque_at` (stress) stays callable there but reads the noisy
    layers; element-stress features (magnetic_stress_fields) on surfaces inside those two layers do too.
  - Sector: `_slide_base` = `_tie_classes` on the split map (cut ties of both sides, with the cut faces' second terms
    at degree 2), each position attached on top. Surface dofs on the cuts are edges (+-1 classes); cut faces are never
    surface faces, so the two sets of 2 x 2 ties cannot chain (`attached` raises if they did).
  - Operators are keyed (c0 / dt, position): a linear model with cache_factors keeps one factor per distinct position
    (period / gcd(segments per step, period), + 1 for the restart steps; period N, N_s or 2 N_s) and the position's
    reduction (P plus its
    P^T K P slot map); memory grows with the positions (the estimate counts them). Nonlinear models refactorise.
  - Lagrangian rotor: its element fields, probes, Lorentz density and magnetic_stress_fields stay at the drawn
    position in rotor axes; scalar Lorentz totals of rotor bodies and the window are turned to the lab (to_lab). The
    gauge change between the frames (E' = -dA'/dt + grad(v . A)) needs every element touching a surface node to be
    air (sigma 0, linear mu_r 1, no remanence / winding / conductor / moving region; refused otherwise).
  - Mechanical work = the tie reaction R on the surface dofs (rows of K_linear + M_alpha, minus the loads there),
    trapezoid -dA . (R_n + R_n+1) / 2 (exact energy change of a lossless static step); the right-point -dA . R_n+1
    is what closes the step equation, so their difference goes to numerical_dissipation. `<name>_torque` is
    (coupling 'matching') the Maxwell stress on the surface faces (the mean of both sides' element B), `<name>_power`
    the trapezoid
    work / dt: they agree only to the discretisation error.
  - Coils: a drive field T reaching the other side is moved off it by a discrete gradient (`drive_off_side`: T - G
    psi, psi 0 on nodes of natural outer faces): same current and load; refused when T is not curl-free there, psi is
    not one value on the natural faces (e.g. a z-axis coil around the rotor with natural z faces: use insulation),
    or the moved T reaches other mirror / periodic faces. Rotor coils and rotor solid conductors are supported.
  - Committed rotor state: `whole` (mesh position), `theta`, `omega`, set only by `commit` from `_slide_pending`
    (prescribed: `_attempt` fills it from the schedule; dynamic: `_turning_step`); `rotation()`, `to_lab`, `slot_of`
    and `field_angle` read the committed position, never a time. `torque_at(values)` needs `bind_torque` (after the
    split). The feature result is 'xy' (times, torque, angle, speed series).
  - motion 'dynamic' (`_turning_step`): theta / omega integrate continuously (backward Euler), the field's rotor sits
    on the mesh position nearest theta (at most half a pitch off: the angle is quantised, torque accurate to O(pitch)
    of its angle derivative). Integer search on r(m) = theta(T_em(m)) / pitch - m (|r| <= 1/2 accepts; secant in a
    bracket; neighbours bracketing with no accepted m interpolate the torque). Each trial is a full `_attempt`;
    `motion_iterations` counts them. Not adaptive dt (cannot land on step ends, unbounded at standstill). The cache
    holds `period + 1` positions. Kinetic energy is outside the field balance: `<name>_motion_dissipation` =
    `RigidRotor.rest(tie work)`.
  - End stops / return spring of the dynamic rotor (`RigidRotor.set_travel`, `band_travel.mover_travel`, settings and
    texts of `definition_band_travel`; whole machine, angles from the drawn position): `motion_after` returns the
    `commit` arguments (theta, omega, TravelStep or None), with travel from `BandTravel.advance`; without it every path
    is the backward Euler one. An impact is located inside the step, never by a shorter field step. The search stays on
    `reachable()` (`positions_between`: within half a pitch of the travel; also the size of the operator cache and of
    the estimates), starts from the motion under the committed torque and, between neighbours, solves for the share of
    the interpolated torque (`motion_between`: theta is not linear in the torque at a stop). theta is on the stop
    bitwise, the field on the nearest position: a stop off the multiples of the pitch only warns. In an interpolated
    step the reaction belongs to the interpolated torque, `<name>_torque` to the field's position.
  - External circuit (either motion): the sub-step loop takes exactly one sub-step per time_step, so every
    coupled solve stands on a mesh position (`locked` in `_attempt` stays the last guard). Circuit corners on step
    ends restart as usual; a corner (`_sub_step_breakpoints`) or voltage-controlled crossing (`_sub_step_event`)
    inside a step goes through `between_positions` (core.model_check; overridden: at the step end),
    adaptive_time_step is refused and a failed Newton is final (`_sub_step_failed`). Also refused where a corner meets
    an intermediate mesh position (several segments per step): the BDF2 ratio cap would split the step after it off
    the positions. Never sub-step with the rotor held at the nearest position: the turn's whole flux change then falls
    into one sub-step, a port voltage ~ d(lambda) / dt_sub. A prescribed rotor at 0 rpm (`turning` False) sub-steps
    freely.
    Port columns are P^T load and the responses belong to P^T K P, so both are keyed (c0 / dt, position) like the
    operators: a new cached port quantity takes that key. load . A is in the coil's own dofs: port flux linkages and
    histories need no transfer between positions. Sizes: `response_cache_size` positions x 2 with BDF2 (the step's and
    the restart's c0 / dt); the operator cache positions + 1 (at least OPERATOR_CACHE_SIZE), its restart operators
    evicted first (`_recurring_operator`: plain LRU over a full cycle would miss at every position). Validation checks
    the corners of the first _CORNER_STEPS steps (`circuit_issues`), the estimates drop the sub-step item
    (`whole_circuit_steps`).
  - Circuit beside a dynamic rotor: not step-locked, but its field moves by whole pitches, so a shorter sub-step has the
    same pulse: the same whole-step rules and refusals (`whole_steps_reason` holds both reasons). The position loop runs
    inside `_attempt` (position None -> `_turning_step`, which returns the last trial's attempt with the motion in
    `_slide_pending`), so the sub-step loop sees one attempt per step: every trial closes the same stage coefficients
    from the committed circuit state and is `_discard`ed (pending stage, port currents) before the next; switching
    events are judged on the accepted position only. Steps shorter than time_step come only from
    the runner (output times off its multiples). The motion takes the coupled solve's step-end torque.
  - Refused: external fields, thin layers / impedance boundaries (one dof split), a moving_conductor in the rotor,
    mirror planes not normal to the axis (a plane containing the axis would mirror the spin), a periodic sector about
    another axis or a translation across the axis, infinite elements touching the rotor, rotor and stator sharing nodes
    off the surface.
  - Model meshes (coupling 'matching'; 'interpolated' takes every mesh but builtin cubes, a sector about the axis stays
    scripts only there too): only swept tetrahedra with `MeshSpec.polar_segments` (model sub file "Swept prism layers")
    yield
    the N-segment surface; builtin Kuhn cubes are not invariant under a quarter turn (their diagonals), the free swept
    footprint splits prisms by node-index keys and gmsh gives no equal segments. Validate (`_mesh_issues`) refuses
    every other mesh, an axis other than z, centre_x / _y off the window centre and segments not dividing N; whether
    the rotor's boundary lies on a ring (a z cylinder centred on the window at a ring radius) stays the build's check.
    The model polar mesh is closed (no sector): a periodic sector about the axis is scripts only (`polar_prism_mesh(
    cells=)`). Example `pm_rotor_sliding_interface_3d` (torque vs angle, the torque self-test's closed form with an
    iron yoke of mu_r 1e4 in place of the ideal iron cylinder).
- Linear sliding interface (`linear_sliding3d.LinearSlidingInterface3D`, a subclass of `SlidingInterface3D`;
  `definition_linear_sliding3d.py`, `add_linear_sliding_interface`): the same code with a travel coordinate, so every
  rule above holds with theta [rad] -> x [m], omega -> v, torque -> force along the travel (`theta`, `omega`, `torque`,
  `initial_angle`, `angles` .. keep their names inside). What depends on the kind of motion is a method or class
  attribute at the top of `SlidingInterface3D` (`prescribed`, `reported`, `_along`, `_turned`, `_share`, `to_lab`,
  `sector`, `mirror_misfit`, `cut`, the names and units): never test the class in the solver, add a hook. Gotchas:
  - The mover is a channel of one cross-section from one window face normal to the travel to the other, and one
    translation condition (periodic or antiperiodic) closes those faces: the "sector" of length L = the window with N =
    `segments` cells of L / N. No open ends: without the condition, or with a surface face across the travel, refused.
    A finite mover is a channel with air at its ends (its images one period off). Remeshing a closing gap is not
    there: A has no transfer that keeps curl A, the gauge and the energy, and dA / dt would divide its error by dt.
  - Matching meshes: builtin Kuhn boxes with equal cells along the travel, or swept tetrahedra with equal layers and
    travel z (their split keys repeat from layer to layer). gmsh and travel across a sweep need 'interpolated', which
    takes one plane or one circular cylinder (whole or a part) only: `_bind_trace` scales x to an angle pi x / L
    (`trace_scale`; the force is trace_scale x the angle derivative) and passes the arc length as height, with
    `closed` = the girth for a whole tube. Whitney traces do not see that affine map.
  - A coil around the channel links it: psi of `drive_off_side` then rises by N I over the period. `cut` lets it: the
    uniform T = N I / L along the travel stays on the other side (invariant under the shift; antiperiodic: psi centred
    to -+N I / 2, nothing stays). Only the two travel faces may be reached by the moved T (`cut_faces`).
  - Mirror planes must be parallel to the travel, other translation conditions normal to it, a sector about an axis
    parallel to it. The force has no share of the mover's two end faces (equal stresses one period apart).
  - `sliding_positions`, `circuit_issues`, `sliding_result`, `sliding_scalar_suffixes` (`definition_sliding3d`) serve
    both features (`SLIDING_FEATURES`); a rule about either belongs there.

## Machine outputs (`machine_outputs.py` + `definition_machine.py`; both transient types with a rotor)
- Features `machine_outputs` (table + `<feature>_<quantity>` scalars, a ScalarFeature) and `machine_series`
  (timeseries of one machine's series), registered in both transient definitions; the 2D one needs a moving_band
  (a linear_moving_band is refused), the 3D one a sliding_interface (a
  linear_sliding_interface is refused). Phases text `A: c1 -c2; B: ...`: coils of the
  physics, each once.
- Data path: `solver.add_step_recorder(recorder)` -> `recorder.record(solver)` at the end of every accepted
  (sub-)step (`_accept`, after the step's coils / band / energies are committed) and `recorder.clear()` in
  `reset_records`. `record` drops its rows at or after the new time (a run continued from a restored state), so no
  snapshot hook is needed. After a 2D periodic steady-state solve the analysis reads `solver._periodic` (coil
  harmonics, the band's closed period) instead of the records; `reset_records` clears `_periodic`.
- Whole machine: phase lambda / v = window_mirror_factor / parallel_paths x sum(sign x DRAWN coil values), phase
  current = parallel_paths x sign x the first coil's current (a spread among the phase's coils warns); energies,
  copper and other coils' / conductors' powers x window_mirror_factor; 2D band torque / work are already whole, 3D
  sliding torque / work are drawn x window_mirror_factor.
- Conventions (keep them in step with the help texts): motor convention v = R i + dlambda/dt, back-EMF e =
  -dlambda/dt; phase k axis at 2 pi k / m electrical, amplitude-invariant space vector, x_d + j x_q = x_s
  exp(-j (p theta_m + offset)); torque_dq = (m / 2) p (psi_d i_q - psi_q i_d); alignment 'flux' puts d on the
  window-mean flux space vector (the magnet axis only at open circuit). dq / line outputs need m >= 3.
- pole_pairs that is no order of the band sector (`allowed_pole_pairs`) only warns: `_no_fundamental` leaves everything
  that reads the fundamental NaN (dq, electrical angle / offset, phase fundamentals, k_e, k_t; scalars and series); a
  new output that uses p must do the same. Validation puts it in the log, the result's `warnings` repeat it.
- Window: period 0 = one electrical period 2 pi / (p |omega_m|) of the prescribed speed (refused for a dynamic rotor or
  standstill: set period; the 3D angle sampled is the field's mesh position `field_angle`, not the integrated one); the
  latest window ending at the last record, resampled by linear interpolation onto N uniform points (N = records inside
  it; `resampled` says whether they were already uniform). Cumulative quantities (band / tie work, energies) are
  differenced at the window ends, with the solver's rest (0 at t = 0) before the first record. P_mech = that work / T,
  not torque x speed (2D: frozen-flux band work). Efficiency: motoring (P_mech > 0) (P_mech - core_loss) / P_in,
  generating P_in / (P_mech_in + core_loss) with signs flipped; NaN otherwise. core_loss (the core_loss features, `solver.core_losses`:
  0 W without any, both types) is post-processing, so it is not in power_balance_error.

## Magneto-elastic law (`magnetoelastic_law.py`, `magnetoelastic_writers.py`)
- One energy for everything magneto-elastic that needs consistency (static two-way coupling, small-signal
  tangents, second-order mixing): a new consumer takes `MagnetoelasticLaw` (stress / field / tangents /
  second_order), never a formula of its own. Voigt order xx, yy, zz, yz, xz, xy with ENGINEERING shear strains (the
  2D solid states hold tensor strain_xy: x 2 on the way in); 2D order (xx, yy, zz, xy), zz = out-of-plane / hoop.
- second_order has no factor 1/2 (the raw third derivative contracted bilinearly): a mixing caller applies the 1/2 of
  the Taylor term and of the cosine product itself.
- The magnetic solvers carry only a per-axis mu_dc and a remanence, so the solid -> magnetic writer passes the full
  law (shear, off-diagonal dH/dB) as a chord step whose fixed point is exact: never read the written mu_dc as a
  physical permeability (it is the step's tangent). Its chord guard (Gershgorin of the Jacobi-scaled dH/dB, limit
  1.9) keeps the step contracting; dropping it can make a sheared or obliquely saturated material diverge.
- 2D: isotropic solid stiffness only (the 2D c_ij arrays lack the anti-plane entries the law needs); plane stress is
  condensed over sigma_zz = sigma_yz = sigma_xz = 0, which equals the solid's own zz-only condensation only for
  stiffnesses without c_I4 / c_I5 (the reason for the isotropic rule). A 3D cubic crystal's stiffness comes from the
  solid material in MODEL axes (the coupling's Euler angles rotate only the magnetostriction).
- Overridable refusals (core.model_check): a stiffness that is not uniform under one coupling (the mean), a cubic law in
  an axisymmetric model (axes along r, z, phi), a magnetically unstable element while the diagonal of dH/dB is > 0, the
  linear Villari denominator in (0, VILLARI_MIN_DENOMINATOR). A negative diagonal or a denominator <= 0 always raises.

## magnetostrictive_vibration (MagnetostrictiveVibrationPhysics, `solver_vibration.py` + `vibration_system.py`)
- Shared with the 3D type: `vibration_common.VibrationStudies` (bias Newton, K(omega), coil elimination, impedances,
  eigenfrequencies, two-tone mixing, study hooks; written on x = [u (n_vector); A (n_potential)] of `self.system`,
  dimension-specific parts as hooks) and `vibration_system.MagnetoelasticFields` / `tangent_blocks` (law evaluation
  and integrals over `block_states(x)`, mixing sources over `nonlinear_states`). A change to a hook needs both solvers.
- One self-contained monolithic (u, A) system on the window triangles (unknowns: u interleaved 2 n, then A n on one
  Lagrange map), not a coupling of the magnetic and solid types: the bias Newton, the harmonic operator and the
  mixing source all differentiate the SAME energy (magnetoelastic_law), so the bias tangent is the small-signal
  operator. Non-magnetostrictive element groups (every lambda 0) get `LinearMagnetoelasticLaw` (linear = True: no
  second-order source); a new law must keep `stress_and_field`, `tangents`, `second_order`, `energy`.
- Law frame: planar plane strain eps = (exx, eyy, 0, 0, 0, gxy), B = (Bx, By, 0); axisymmetric (r, z, phi) -> (x, y,
  z), eps = (err, ezz, ett, 0, 0, grz). Cubic lambda_100 / lambda_111 are crystal = model axes;
  axisymmetric refused, overridable (`reduce_2d` picks the rows: axes along r, z, phi).
- Sign of the magnetic face terms: the residual holds + s int N (n x H)_z dS with s = +1 planar, -1 axisymmetric
  ((r, z, phi) is left-handed); an applied magnetic_field enters as the load -s int N (n x H_app)_z dS. Changing one
  without the other flips every applied-field drive.
- Held dofs: planar A without any magnetic_insulation / magnetic_potential face is anchored at one dof (B does not
  see it) and refused with sigma_dc > 0 (the constant part of A is an E_z then); axisymmetric holds u_r = A_phi = 0 on
  r = 0; u dofs touched by no element with youngs_modulus > 0 are held at 0 (air carries A only).
- Harmonic K(omega) = elastic (1 + j eta + j omega beta) + coupling + magnetic + j omega sigma M_A + (-omega^2 + j
  omega alpha) rho M_u from six BiasTangent parts on one CSR pattern (the solver restricts each to the free dofs once
  per bias and sums data arrays per frequency); omega = 0 (the dc mixing product) uses the real static tangent.
  Mixed units: every factorisation is row-scaled (1 / sqrt|diag|, scale_superlu).
- Eigenfrequencies: ARPACK shift-invert on the mechanical free dofs only; each OPinv application solves the full
  (u, A) pencil with zero A rows (exact magnetic condensation), so the A part of a mode is (omega^2 - sigma) times
  that solve of M u. No eddy currents and no loss there (undamped modes about the bias).
- Mixing (both types, signs and factors derived in the `vibration_common` header): law.second_order is the raw bilinear
  third derivative; `solve_mixing` applies 1/2 (sum, difference) and 1/4 (harmonics, dc). The difference product
  conjugates the LOWER tone (f1 >= f2: 1/2 R''[x1, x2*]) so the phasor is that of |f1 - f2| either way (selftest
  magnetostrictive_rod_mixing_swap). Products are solved with every drive and held value at 0: current-driven coils
  carry no product current, so their product voltages are open-circuit values; voltage-driven coils are loops closed
  through their resistance and do carry it (table columns current_<coil>). At omega = 0 (dc, or the difference of equal
  tones) `_solve_harmonic` takes their current as 0, also at R = 0.
- Voltage-driven coils (`drive` 'voltage'; the bias is always `current_bias`): V = R I + j omega m (l . A), V, R and Z
  of the unfolded coil, so m multiplies l . A and never the load I l. The currents are eliminated on the factor of K
  (all right-hand sides in one `solve_host_block`; why no border: module header), so K, its CSR pattern and its
  row scale never see a coil. A voltage-driven coil is closed in EVERY harmonic solve with omega > 0, at V = 0 for the
  tones it does not belong to; only a current-driven coil at 0 A is an open pick-up. Eigenfrequencies leave every coil
  open (validation warns). `_solve_harmonic` returns (x, currents): a new caller passes the source voltages of
  `_drive`, or None to leave those coils open.
- Coil impedance = induced voltage / I without any resistance, for both drives (a voltage source sees R + Z); NaN when
  the coil's own drive is 0 (V = 0 would give -R). Motional = impedance - impedance_blocked: u held at 0, a second
  factorisation per frequency (setting blocked_impedance), its coils loaded with the currents solved in the free run
  (no second elimination), so Z_blocked with several coils does not depend on the drive kind either.

## magnetostrictive_vibration_3d (MagnetostrictiveVibrationPhysics3D, `solver_vibration3d.py` + `vibration_system3d.py`)
- The 2D type's law, signs, row scaling, coil drives and impedances (section above) on tetrahedra: u Lagrange P1 / P2,
  A Nedelec degree 1 / 2, both numbered over the whole mesh (u off the solid and A off the window are held). Space,
  faces, coil load and mirror planes are `nedelec_common3d.NedelecMagnetics3D`'s; MRO: VibrationStudies first.
- Unset outer faces are magnetic insulation (every 3D A type), unlike the 2D type's natural faces.
- Gauge: alpha int A . W, alpha = gauge_regularization nu0 / L^2, on every element in the residual, the tangent AND the
  harmonic magnetic part (one without the other breaks Newton or the linearisation); not in bias_energy. The law sees
  curl A only and every load is orthogonal to gradients (coils: int T . curl W), so results do not depend on it. The
  Newton step test measures A by sqrt(int |curl A|^2): its gauge part is round-off no step reduces.
- One FixedPatternCsr for the static tangent and the six harmonic parts, solid and void elements as two block shapes
  (void: no u rows); `set_layout` rebuilds it only when the solid or the held set changes. Element data are recomputed
  per chunk, never stored.
- The bias Newton starts from the external field's A0 on the free dofs too (`_bias_start`): from A = 0 inside, its flux
  crowds into the elements at the faces, deep in saturation.
- Mirror planes carry two parities: the plane sign (`core.mirror`) is that of tangential A, but the strain is even in B,
  so u_n = 0 and u unfolds as on a +1 plane on both kinds. Every mechanical FieldInfo sets `plane_signs`
  (`vibration_fields3d._MECHANICAL_PLANES`); a new one must too.
- `vibration_fields3d.py` holds names, probe units and fields free of solver imports (nedelec_common3d loads cupy
  through core.monitors): the definition imports it, never the solver, at module level.
- Eigenfrequencies (`vibration_common`, section above): the inertia is 0 on A, which puts the gradients of A (held by
  the gauge term alone) at infinity; any mass term on A would turn them into spurious modes near 0. Mirror planes give
  the modes with u_n = 0 there only. Every connected solid part must be held against all six rigid motions
  (`_check_eigen_model`).
- Infinite elements (`set_infinite_elements`, FeatureType in `definition_vibration3d.py`): `VibrationSystem3D` builds
  the layer's blocks in the mapped exterior itself (curl, vectors and weights: `_layer_block`), so the law, gauge,
  residual, tangent, harmonic parts and energy take them unchanged; `NedelecMagnetics3D._mapped` / `_layer_matrices` are
  not used, and a new pass over `system.elements` goes through `_blocks`, never `element_chunks_3d` alone (only
  `flux_norm`, a Newton step size, does). External field: the AC 3D reduction with a bias lift (`_lift_bias`) and one
  per small-signal tone (`_lift_ac`); modes and the static shown state have no lift, so a new reader of B in the layer
  picks the lift of its state (`_flux_at`, `element_means(x, lift)`). `bias_energy` counts the reduced field in the
  layer (`_layer_force`). A solid in or beyond the layer always raises.
- Two-tone mixing: the 2D type's (section above). Small-signal drives are kept per `tone`: magnetic_field features of
  different tones add up on a face (bias too), of one tone the later wins (the 2D type adds all); external fields are
  one per tone, so a reader of B in an infinite-element layer takes `_small_signal_lift(tones)` of the tones that drove
  its state: none for a product, which has no applied field. The source leaves the gauge term out (`PointStates.A`
  None: it is linear in A).
- Not built: bem_exterior, periodic conditions, solid conductors
  (validation: unknown feature type or study); curved elements (refused at build).
- Self-tests: the 2D rod turned along z, driven and its modes (`selftests_vibration` theory), 48 quadratic tetrahedra;
  the constant-H run has no insulation face, so the gauge term alone fixes A there. `magnetostrictive_rod_mixing_3d`:
  the mixing table of a uniform state against the law's second-order terms (12 linear tetrahedra, per-tone drives).
  `magnetic_vibration_3d_infinite_elements`: the layer against magnetic_fields_ac_3d on one mesh (the same discrete
  magnetic system, so 1e-6; it needs both types to keep one rule, map and gauge).

## Infinite elements (`infinite_elements.py` feature, `fem/infinite_elements.py` map)
- `infinite_elements.py` holds the magnetic texts, the external-field centring rule (every layer kind centred on the
  mirror planes beside external_field) and the memory items over the shared factory `model.definition_infinite`
  (Params, apply, shared validation).
- Covered: magnetostatics and magnetic_fields_ac on triangles (planar / axisymmetric, the shared
  `fem.magnetostatics.curl_quadrature` blocks), magnetostatics_3d on tetrahedra (scalar potential,
  `FEMDiffusionSystem3D.stretch`) and the Nedelec types magnetic_fields_ac_3d / magnetic_fields_transient_3d
  (`nedelec_common3d`: feature types `INFINITE_ELEMENTS_AC_3D` / `_TRANSIENT_3D` with their own texts, entity rules
  and memory), magnetic_fields_transient on triangles (`INFINITE_ELEMENTS_TRANSIENT_2D`, below) and
  magnetic_fields_h_transient (`INFINITE_ELEMENTS_H_2D`) and magnetic_fields_h_transient_3d (`INFINITE_ELEMENTS_H_3D`),
  both also of their AC types, each a bullet in its own section below. Rectangular cells: planar
  magnetostatics only (`INFINITE_ELEMENTS_2D` lists TENSOR_MESH; magnetic_fields_ac takes the triangles-only copy
  `INFINITE_ELEMENTS_2D_TRIANGLES`, its tensor solver and MagneticPhysics3D raise NotImplementedError pointing to the
  element meshes).
- Rectangular cells (`MagneticPhysics.set_infinite_elements`, `fem.infinite_elements.TensorInfiniteLayer`): a
  'cartesian' frame (window minus one inner box of cells) built into the FV geometry (half-cell ratios + transverse
  face areas, `DiffusionSystem.set_coordinate_stretch`, re-bound in `_bind_geometry` after every prepare); the
  faces it reaches are held at A = 0 and accept only insulation / Neumann 0 afterwards (`_layer_face_bc`, also
  `set_face_value`); a mirror face cannot be reached. Refused: axisymmetric (the psi form owns the r half ratios),
  a second layer, external_field beside it either order (validation `_tensor_issues` and both solver methods:
  the applied-at-infinity reduction is element-only), non-air contents (`_check_infinite_layer`, one host read,
  before each changed solve). B, H, w_mag read 0 in the layer (`_update_fields`); energy (`field_energy`, the
  conductance quadratic form) and coil linkages include it; A there is the stretched-coordinate value.
- magnetic_fields_transient (2D): the layer and the `outside` elements leave `active` (`_solved_elements`, as the
  moving band), so `self.elements` / `_local_dofs` / rule-point arrays never cover them; the layer's constant mapped
  blocks (`_layer_stiffness`, sigma 0: no mass) join the FEM blocks in ONE block-row list (`_block_rows`,
  `_blocks_matrix(blocks)`: every operator assembly, periodic_fem's K too, must go through it) and its CSR
  `_layer_matrix` gives `_constitutive`'s force K_layer r and `layer_energy` (stored energy, AFT energies).
  `_bind_infinite` (in `_build_linear`, before the band) refuses anything but source-free linear air; external field:
  `_bind_infinite_external` (lift on inner dofs, `_applied_load`), r = `_layer_values` = A - g with the TRIAL lift
  f(t_{n+1}) g while a step solves (`_trial_lift`, set in `_attempt`, cleared on accept / release) else the committed
  `_layer_lift` (saved / restored); the linear rhs adds K_layer g_trial. Refused: periodic / sector, thin layers /
  gaps / impedance boundaries, a moving band touching the layer or beside an external field. The layer's outer dofs are
  held but outside `_local_dofs`: ask `_holds_level(held)` whether the constant of A is fixed (the pin of `_bind_held`,
  the periodic dc check), never `held[_local_dofs]` alone.
- Nedelec types: every `nedelec_blocks_3d` call over solved elements takes its coefficients through
  `NedelecMagnetics3D._mapped(curl, mass)` (SplitCoefficients: `map.curl_coefficient` for the curl term,
  `map.vector_mass_coefficient` for every mass-type term: gauge alpha, j omega sigma), so a new assembly pass that
  calls `nedelec_blocks_3d` directly on the solved elements is wrong beside a layer. `set_infinite_elements` holds
  the tangential dofs of the outer surface (`_infinite_dofs`, through `_held_dofs`; window faces only on the sides
  the cartesian layer stretches, never a mirror plane's frame corner) and drops the `outside` elements from
  `self.elements` (`_solvable_mask`: the AC surface layout starts from it). Totals take the layer's energy from its
  own mapped curl matrix (`_layer_matrices`: AC (1/4) Re(a^H K a), transient (1/2) a K a and the right-point work
  dA . K a), never from the rule-point B there; element B in the layer is the pulled-back curl A = det F F^-1 B'
  (displayed, probes read it), w_mag / H / q read 0. The Newton tangent blocks (`nedelec_curl_tangent_blocks_3d`)
  stay unmapped: saturating / hysteretic / magnet / small-signal elements in the layer are refused. AC external field:
  the lift g (A0 about the layer centre on the inner region's dofs) holds the insulation faces and enters the load
  int_inner curl W . H0 + (K + M)_layer g, the inner region's natural window faces corrected by +int W . (n x H0)
  (`_background_load`); the layer's natural faces must be crossed normally. Transient 3D the same, per external
  field (`_bind_external`: `inner`, `applied`, `background` per unit waveform; `_infinite_background`): the held rows
  skip `_infinite_dofs`, `_prescribed_load` adds f(t) background, the layer reads `_layer_values()` = A - g with g =
  `_layer_lift` (sum f_k inner_k at the COMMITTED time, saved / restored with the state, zero at rest), and the
  bookkeeping's input adds f applied . dA - dg . K_layer (A - g)_{n+1} (the K_layer g part of the load is booked by
  the layer's right-point work). Anything new reading the layer's A must take `_layer_values`.
- The layer is source-free air (mu_dc = 1, no remanence / curve / coil / current / sigma / core_loss / held
  region): every solver refuses anything else at build, never silently (2D transient: sigma_dc and eps_dc there are
  overridable and ignored); mu_dc up to `materials.NEAR_VACUUM` off 1 only
  warns (`materials.check_vacuum_layer`, the same rule as `check_vacuum_winding` of a litz winding, which is computed as
  vacuum), further off the refusal is overridable (core.model_check: an unbounded exterior of that mu_dc), except
  beside an applied field, whose loads take the exterior as vacuum. A sigma in the layer: overridable in 2D AC, which
  computes it (`_check_layer_conductors`: eddy mass and loss on the mapped quadrature), and in the 2D A transient and
  the 2D / 3D H types, which ignore it (air); refused in AC 3D and the 3D A transient (their eddy mass and losses are
  unmapped). Elements beyond a radial layer's outer
  surface (window corners) are held at 0 (`InfiniteElementMap.outside`).
- External field: unknown = total potential in the inner region (connected component of non-layer elements nearest
  the centre), reduced (total - applied, relative to the layer centre) in the layer. Loads = the inner-region
  background term + K_layer g (g = lift on inner dofs only). Never apply the uniform field on the layer itself: the
  integral over the stretched exterior diverges. Insulation / Dirichlet faces the layer does not reach hold the lift,
  so the centre must lie on every mirror plane beside an external field (validated); natural faces must be crossed
  (2D symmetry) / passed (3D insulation) by the field as the mirror rules say.
- Element-mean fields (B, H, w_mag, q_*) read 0 in the layer (Nedelec types: pulled-back B, see above); its nodal display and any probe / 'at' value placed in it
  are the stretched-coordinate field: self-tests read points >= 3 elements inside the inner surface. Totals (energy,
  losses) include the layer; with an external field its energy is that of the reduced field.
- A system rebuilds its curl blocks on `set_infinite_elements` (one layer per physics): anything caching
  `element_measure` / `blocks` (AC `_measure`, `_kept_curl`, Newton `_tangent_pattern`) must refresh in
  `_infinite_changed`.
- Self-tests `selftests_infinite.py`: cylinder / sphere in B0 against closed forms (1e-2 B0, 3D 3e-2) and the bifilar
  energy (5e-3), each with a truncated-window run that must be >= 2x worse; the Nedelec types against
  magnetostatics_3d with the same cartesian layer (`magnetic_ac_3d_infinite_elements`, registered by
  definition_ac3d; it also runs the transient type); magnetic_fields_transient 2D: a conducting cylinder in a
  stepped field after ~3 tau (DC limit = the open-space closed form) plus an energy-balance check
  (`magnetic_transient_infinite_elements`, tolerances uncalibrated; the same layout in the H formulation:
  `magnetic_h_infinite_elements` in selftests_h_formulation.py; 3D H: `magnetic_h3d_infinite_elements`, below). A
  spherical layer needs >= 3 P2 elements
  across it: with two the mapped dipole is ~10 % too stiff (3D sphere: B inside +3 % of B0). Rectangular cells:
  `magnet_tensor_infinite_bifilar_energy` (square conductors, GMD closed form, 1e-2 uncalibrated, truncated run).

## Thin layers, thin gaps, impedance boundaries (`thin_layers.py`; transient: `transient_surfaces.py`)
- Formulas and conventions: module header (two-port nu gamma [[coth, -csch], [-csch, coth]](gamma d) on the side
  traces, backed one-sided coth / tanh, gap d nu int B_n^2, Leontovich nu_c gamma; loss (omega / 2) Im(a^H K a),
  energy Re / 4). The drawn material under a sheet or gap line is never reduced by d.
- magnetic_fields_ac triangles: interior sheets double the dofs (`split_sheet_dofs` = `fem.interface_layers`
  split_interface on the window map's elements with junctions refused (> 2 sides raise), copies numbered after the
  map's dofs; fem sub file "Interface layers"). Every assembly / load / post-process of the solve must use the split `_blocks` and the split numbering
  (n_dofs = window dofs + copies, copies after them; `_potential` has that size, `values` = full_values of the first
  n_original only, i.e. the window side). A new pass over `system.blocks` with `_potential` is wrong beside a sheet.
  A closed sheet (a tube) links its inside to the outside only through its layer matrix: any connectivity / anchor
  check takes the operator with `_surface_matrices` added, never the curl matrix alone.
  Copies follow their originals into the constraints (`extended_constraints`); sheets may not touch held regions or
  impedance conductors (one side held only), gaps may not lie on a sheet or on an impedance conductor's outline (its
  excluded elements hold B = 0, and the gap stress averages B_n of both sides).
- Impedance conductors (objects) leave the solve: zero stiffness / sigma_eddy, in `host.held`, dofs only they touch
  held at 0 (`_SurfaceLayout.inactive`); coils on them raise. Outer-face terms make the face natural (`_claim_faces`)
  and refuse insulation / external_field there at build. An impedance conductor cannot be driven (no coil or terminal on
  it: its surface current is induced only), so a line whose go and return are both impedance walls (a coax) has no
  drive: its external L' is the held-A
  magnetostatics of `multiphysics/analytic_tem_line_lc_product`.
- Sheet / impedance losses are NOT in eddy_loss (scalars `<feature>_loss`, table result); their energies are in
  energy. Heat: `surface_loss_density()` (both AC types; None on the tensor grid and without such a feature) is the
  per-edge (per-face in 3D) loss (omega / 2) Im(a^H K_e a) of the term's own blocks (`thin_layers.SurfaceBlocks`, 3D
  `tangential_mass_blocks` x Im Y) as a W/m^3 density in the elements beside it: interior sheet half per side,
  outer face the element beside it, an impedance conductor object its own excluded element (its skin; the heat mesh
  has it). Its integral (x ring, x window_mirror_factor) is the sum of the `<feature>_loss` scalars exactly; the
  induction couplings add it to q_eddy + q_magnetic. No new state field (renderer / memory estimate unchanged): 2D
  computes it per publish (cheap, kept in solution_state), 3D lazily per solve (`_surface_density_solve`). A new
  lossy surface term must hand its blocks there too, or its heat is lost silently. Display: nodal A / B show the
  window side at split nodes; the element A centroid uses each element's own side; the error indicator reads the
  window-side values (refinement at a sheet sees its jump).
- magnetostatics triangles: only thin_gap (`system_fem.set_surface_matrix`: a constant matrix added to K, R, W and
  the Newton tangent through pattern_sum; no doubled dofs in the static solver: a magnetic sheet is
  magnetic_fields_ac with sigma 0).
- magnetostatics_3d tetrahedra: thin_layer = single-valued tangential stiffness mu_r d int grad_s u . grad_s v dA on
  interface faces (`sheet_stiffness_3d`, flat faces) through `FEMDiffusionSystem3D.extra_terms`; a coil T on the
  sheet's elements raises (the sheet's own T drive is not assembled). magnetostatics_3d has no thin gap (its scalar
  potential would have to jump); the 3D thin gap is the thin_gap feature of the Nedelec A types (below).
- thin_gap on tetrahedra (magnetic_fields_ac_3d and magnetic_fields_transient_3d; `thin_layers.ThinGap3D`,
  `fem.nedelec_faces3d.normal_curl_blocks / normal_curl_values`): K_gap = d nu int (n . curl W_i)(n . curl W_j) dS
  on the faces of a sheet OBJECT (feature param `sheet`, `mesh.sheets[name].faces`, any sheet_kind: an object
  interface would also take iron / air faces). A stays single-valued (no dof split); the blocks are face data only
  (one FaceSet per gap, owner = element side 0), so they hold on any dof map; the face-local dofs are taken at each
  build (`_gap_dofs`, the owner's side on a split map). Only face-local functions have a normal curl, so the block is
  (trace_count)^2 per face. AC: `_gap_matrix` joins the surface matrices in `_combined` (eliminate + pattern_sum, no
  loss); transient: `pattern.add_elements(curl_data, ...)` in `_build`, so every operator path through curl_data
  (constant operator, Newton constant, lift / reaction rows, slide matrix) carries it. Energy: AC (1/4) Re a^H K a,
  transient (1/2) a^T K a in `energy` (not w_mag), its right-point work (a - a_old)^T K a in `_publish` (so
  energy_balance_error closes). Refused (base `_gap_dofs`, `add_thin_gap`): faces not interior to the window,
  beside an unsolved element (impedance conductor, beyond the infinite layer), on the infinite layer, on an interior
  thin_layer, on a dof split (sliding surface, interior sheet edges); inside a moving conductor (a gap on
  its surface is allowed); curved faces (fem helper). Validation refuses a sheet on an outer face (mirror planes
  included). Mirror planes and periodic cuts may cut the gap (the operator reductions include it; energies x
  window_mirror_factor).
- Tetrahedra (both Nedelec types): the surface terms live in `nedelec_common3d` (`SurfaceTerm3D`, `add_thin_layer`,
  `_impedance_term`, `_surface_parts` -> `SurfacePart3D` per face set: sides, face-local dofs, the REAL tangential
  trace mass, heated elements; `_split_sheets`, `_interior_sheet_part`, `_check_infinite_surfaces`). Geometry and
  refusals are shared; each solver only turns the face masses into its operator (AC: admittance x mass, two-port
  blocks; transient: `transient_surfaces.sheet_term / backed_term / trace_impedance_term`). A new refusal or face
  rule goes into the base, not one solver. The mass is linear in a constant coefficient (affine faces only), so
  admittance x mass == `assemble_tangential_mass(..., admittance)`.
- magnetic_fields_ac_3d: Robin face terms (`SurfaceTerm3D`: impedance on outer faces / excluded conductor
  objects, one-sided sheets on outer faces; faces made PMC numerics, mirror faces and periodic cuts refused).
  Excluded conductors shrink `self.elements` at each build (so `_held_dofs` holds their own dofs); a coil whose T is
  nonzero inside one raises (its load would need the surface term).
- Interior sheets on tetrahedra (thin_layer on objects: `SurfaceTerm3D.interior`, faces between two window
  elements; faces on the window boundary dropped as in 2D): the FIRST build (`_split_sheets`, from `_surface_parts`)
  replaces `self.dofs` by the Nedelec split map (fem sub file "Interface
  layers"; grouped on the solved elements, junctions refused, rim edges shared) and re-derives every dof-sized array
  held from the features (`coil.load`, the periodic constraints, `_infinite_dofs`; the solver's own A / history /
  binding in its `_dofs_split` hook, which a new Nedelec solver must implement). Anything
  new that keeps a dof-sized array or dof ids from before the first build must be re-derived there; a sheet added
  after it raises, a periodic condition too. `edge_map` (T), `_prolongation` and the Lagrange maps stay unsplit: a
  continuous field put onto the solve map goes through `_to_solve_map` (fills the copies). Everything element-based
  (assembly, `rule_values_3d`, probes, publish, Lorentz force) reads each element's own side: displays and probes show
  the element's side, never an averaged or side-0 value. The term is [[Y11, -Y12], [-Y12, Y11]] x the real
  tangential face mass on the two owners' traces (one FaceSet per side, the mass from side 0: face data only); loss /
  energy from its CSR (`surface_loss_and_energy`), heat half per side element (`_SurfaceHeat`). Refused at build
  (`_interior_sheet_part`): beside an unsolved element, a coil winding or a nonzero T on the sheet edges (int T . curl W
  would carry a sheet term), a solid conductor (E has its terminal part), the infinite layer; on a periodic cut
  (`_split_sheets`). Validation (`_validate_thin_layer`) catches the same objects shared with those features.
  Estimates: the split map is a physics item (`_interior_sheets`), the face blocks / CSR the feature's
  (`sheet_faces_guess`: 6 cells^(2/3)), the split and first blocks a build-time item; the factor is priced without
  the copies (a surface's worth of dofs).
- magnetic_fields_transient triangles (`transient_surfaces.py`, `surface_impedance_fit.py`; wiring in
  `solver_transient_fem._bind_surfaces`): low-order sheets in time (K = (nu / d) [[1, -1], [-1, 1]] x M, D = sigma d
  [[1/3, 1/6], [1/6, 1/3]] x M on the side traces; one-sided: insulation K = nu / d M, D = sigma d / 3 M, symmetry
  D = sigma d M) = the AC two-port's first order in (gamma d)^2 with j omega -> c0 / dt. Impedance: sqrt(s) fitted by a
  passive Foster ladder (NNLS, every coefficient >= 0) with normalised branch states zeta = z / kappa per boundary
  node. The first `_build_linear` replaces `self.dofs` by the split map of `_base_dofs` (copies last, originals kept)
  and resets A: anything holding a dof-sized array from before the build, or a layout change after the first step
  (RuntimeError), is wrong. `fem_field` / probes show the original side at split nodes (`values[:n_base]`). Field-
  boundary loads are recomputed on the split map from window-side edge traces. The surface history load is folded
  into the step's `load` (residual, linear load and the held-row work see it); `supplied` reads `boundary.load`
  only, so the history never counts as input. The surface operator depends on c0 / dt: `SurfaceTerm.blocks` caches
  per scale and the fixed-pattern CSR (FEM + surface slots) is rebuilt per operator key. Bookkeeping per accepted
  step: work dA . force = stored change (magnetic_energy) + dt x loss (`surface_loss_energy`, a term of
  energy_balance_error) + the rest (numerical_dissipation). Branch states move on in `_accept` only (attempts and
  discards leave them), and solution_state / restore carry them. The periodic_steady_state study takes the same
  layout with exact per-harmonic blocks instead (periodic_fem; definition_transient_surfaces' texts and time_step
  warnings still describe only the time-dependent case). Refused: periodic ties, a
  sheet on the band nodes, conductors in the band / under coils / solid conductors / superconductors / core_loss /
  bh_loop points, one-sided terms on mirror planes, beside external_field, under magnetic_field or insulation.
  Defaults: band 10 Hz .. 100 kHz, DEFAULT_POLES 10 (poles over the band widened by POLE_EXTENSION 5); validation
  warns above FIT_TOLERANCE 1 %, when the band misses 1 / (2 pi time_step) or 1 / (2 pi duration), and for a sheet
  thicker than delta / 2 at omega = 1 / time_step (`surface_warnings`, shared with 3D).
- `transient_surfaces` is dimension-free: a `SurfaceTerm` is (local trace dofs, heated (k, 2), K / D / T blocks over
  the trace mass); 2D builds them from `edge_trace_mass`, 3D from the face mass of `SurfacePart3D`. Keep the 2D names
  (`sheet_terms`, `impedance_term`, `gap_term`, `TransientSurfaces(terms, n, fem_local)`) importable:
  solver_transient_fem uses them. Without `fem_local` `TransientSurfaces` has no own pattern: the host adds
  `groups()` to its pattern and `add_blocks` into its data.
- magnetic_fields_transient_3d (`_bind_surfaces`, wired as 2D): the surface layout runs first in `_build` (it sets
  `self.elements` and splits the dofs once); the terms are pattern groups after the NONLINEAR_CHUNK groups
  (`_surface_group`), and the interior sheets' two-side locals must also enter the pattern CONSTRUCTOR (their
  cross-side couplings lie outside every element block: `with_groups` cannot add entries). The surface blocks join
  the constant data in `_constant_operator`; they depend on c0 / dt alone and are fixed between builds, so the
  scale-keyed OperatorCache covers them (a build drops it). Anything else that makes them change must change the key
  or drop the cache. A rebuild in a run (materials) keeps the branch states (restore of the old object, same
  layout); terms added after the first step raise. Bookkeeping: the surface stored energy joins `energy` (after
  `_publish`, so `_stored_before` includes it), `right_work` gains work - dt loss, `surface_loss_energy` the loss;
  heat into `_loss_energy` over the element volume (take_loss_power). Refused: external fields (the lift would need
  the surface coupling and reaction), terms touching moving conductors, a saturating / JA / magnet / remanent
  material or bh_loop point inside an impedance conductor (left out of the solve: its Newton rows / loads would
  reach the surface dofs). Periodic ties, circuits, infinite elements (off the layer) and hysteresis elsewhere work.

## Coils of any shape, coil matrices, homogenized windings and cores
- Computed coil path (`coils_general3d.py`, 3D coil Param `path` 'computed' from `coil_path_params()`, tetrahedra
  only; the tensor magnetostatics_3d add_coil and validation refuse it): every tetrahedron solver gets T per ampere
  from `coil_per_ampere(..., path)`, so a new 3D solver's add_coil must call that, never coils3d directly. The axis
  argument is then unused (CoilRegion axis_index stays the Param's value: nothing reads it on tetrahedra).
- Its T lives on a support S (winding bounding box + SUPPORT_MARGIN element sizes) with T = 0 on S's boundary edges:
  n x T = 0 there, so the loads (int T . curl W, int grad v . mu T) carry no boundary term. In 'window_face' mode the
  terminal side's edges stay free: that side MUST be an insulation / antisymmetry face (A solvers: tangential A held, a
  PMC side would add a boundary term silently; magnetostatics_3d: the Neumann insulation face, not 'symmetry', and no
  external-field hold there). Checked at every build: add_coil stores `coil.terminal` = (side, faces where T is free
  and nonzero; `open_terminal`) and `_check_coil_terminals` (NedelecMagnetics3D: face kinds of those faces, in
  `_build_host` / `_build`; magnetostatics_3d: bcs[side] in `_assemble`) raises; a new 3D solver must do the same.
  Validation decides what the spec shows first (`definition3d.computed_coil_terminal_issues`, called by each 3D type's
  coil validate; the A types through `definition_ac3d.nedelec_coil_terminal_issues`): a whole-side face feature
  outside the type's insulation kinds (A types: an outer impedance_boundary / thin_layer too: PMC numerics), a periodic / sector cut, no selected winding object whose bounding box reaches
  the side; magnetostatics_3d also an external_field without infinite elements unless the side is a model mirror
  plane. Partial face selections, infinite-element reach and the mesh stay with the build check (the backstop): a
  new terminal rule goes into both.
- Cost: one KKT (RT0 / P0 + one constraint row) SuperLU on the winding and one SPD normal-equation SuperLU (C^T C on
  the cotree edges) on S, both host, both outside the memory estimate (coil_memory_3d prices the axis ramp only). A
  winding whose bounding box spans most of the model makes S the whole window: fine to ~1e5 elements, heavy beyond.
- inductance_matrix (MagneticFEMPhysics3D, MagneticFEMPhysics on triangles; the 2D tensor grid refuses through
  `grids`: its solver keeps no factor) / impedance_matrix (2D tensor and triangles, AC 3D): superposition on the
  kept factor after the solve, one extra solve per coil (+ one base solve without drive in magnetostatics_3d to remove
  held / external-field parts); they restore the solver's values / load / n_solves (3D static) or never touch the
  solution (AC, 2D static). They read `RecycledFactor.solve` at the current revision: after a recycled (GMRES) solve
  the revision is the old factor's, so the matrix re-solves by GMRES too (correct, slower). Mirror conventions =
  coil_results' (2D solid: current x m of the driven conductor; 3D conductors: unfolded current 1 = 1 /
  current_factor drawn).
- 2D static (`system_fem.compliance_matrix`): G = b_i . K^-1 b_j with the coil loads assembled in float64 from the
  coil geometry (never through J_applied / set_coil_current: float32), every fixed dof at 0 (held values, the external
  field and remanence are no part of a superposition column), L = ring x mirror_factor_i x G. Saturating / nonlinear
  magnets: the frozen-permeability operator of 3D's definition (`constitutive(frozen=True)`: curves their secant
  nu(|B|) I, magnets their tangent = recoil), assembled at the CURRENT values (a restored snapshot too) and factorised
  once, replacing Newton's factor (the next Newton step refactorises; a linear model's kept factor is never touched).
  G is checked for reciprocity before scaling (`inductance_asymmetry`, a warning above `_reciprocity_limit`: 1e-6
  double / 1e-3 single, at least 100 x an iterative tolerance); the scaled L is not symmetric with different mirror
  factors (export_note, as in 3D). Estimates: `definition_magnetostatics.inductance_matrix_solves` (also the 3D
  tetrahedra's n + 1 solves) per inductance_matrix feature per result, + one factorisation when saturating (2D); the
  2D feature's own host items (`_inductance_matrix_memory`, memory_estimate_context).
- Their SPICE export (`definition_homogenization`, `core.circuit_export.lumped_subckt` kind 'pair' through
  `model.definition_helpers.subckt_export`, the same helper potential's node_subckt_export uses; magnetic never
  imports physics.potential): inductance_matrix -> L + K only (static coils carry no DC resistance);
  impedance_matrix -> R + L (+ H for mutual R) at the frequency; planar 2D (per metre) multiplies by the feature's own
  `length` Param (magnetic_fields_ac and magnetostatics have no thickness setting), axisymmetric / 3D are
  whole-device. Ports are the device names in solver order; a non-symmetric matrix (devices of different mirror
  factors), L not PD or R not PSD gives export_note, never a raise. The feature's resolved values reach the result
  through `MatrixMarker.values`. The planar `length` follows reused sweep builds (`follows_parameters`,
  `_apply_length_marker` re-sets `values['length']` through `ctx.follow_parameters`): a new resolved value read at
  build must do the same.
- Homogenization (`homogenization.py`, its header holds the formulas): litz = stranded coil `winding` 'litz' (2D AC
  tensor and triangles): complex nu on the winding (proximity) and a COMPLEX stranded resistance (skin + local strand
  field) through `_stranded_resistance` (also the circuit port's series term on triangles); fill from turns x strands.
  Overridable (`check=model_check_of(domain)` of litz_winding / litz_conductivity): a fill between hexagonal packing
  and 1, a sigma that is not uniform (the mean of the cells enters the strand model, R_dc keeps the local values).
  laminated_core (2D AC both grids, AC 3D): complex per-axis nu from the cells' isotropic mu_dc / sigma_dc and
  sigma_eddy = 0 there (no net sheet current: the sheets' eddy loss is magnetic_loss / q_magnetic, not eddy_loss). Both
  are rebuilt with the host system (frequency, sigma, mu changes); 2D: applied after the effective_curve nu (the stack
  permeability, not per sheet), triangles refuse them beside a small-signal (biased) nu_xy, AC 3D refuses
  effective / small-signal elements inside a lamination. AC 3D litz: per winding element nu_t (I - d d^T) + nu_a d d^T,
  d = curl T / |curl T| per element (`ACCoil3D.directions`, from add_coil), nu_a the exact axial mix 1 + fill beta;
  the full-tensor elements (bias and litz) go through one `_TensorElements` into `_volume_matrices`
  (nedelec_curl_tangent_blocks_3d is float64: real pairs x factors + j imaginary pairs, two calls for litz) and their
  off-diagonals into nu_cross; the skin factor sits in `ACCoil3D.impedance_factor` (set at host build): read
  `series_resistance` (coil_results, impedance_matrix, circuit ports), never `resistance` alone. The fill is per
  winding from S = turns V / int |curl T| dV (the coil result's fill_factor; `NedelecMagnetics3D._strand_directions`,
  shared with the 3D transient).
- Transient homogenization (2D magnetic_fields_transient; `transient_homogenization.py` header: what is exact and what
  approximated; `definition_transient_homogenization.py`): laminated_core (exact sheet modes + one lumped tail with the
  exact dc share and first moment) and coil `winding` 'litz' (proximity: low-order slope or a passive fit of nu_r(s)
  with the dc value 1 held; skin: `SkinLadder`, an RL ladder in the coil voltage / the circuit port's series and
  offset). Elements get curve index DISPERSIVE (not LINEAR: `_linear_blocks` are 0 there, `_tangent_matrix` adds
  `DispersiveRegion.blocks(scale)` BEFORE the linear early return, `_constitutive` fills H there; anything new that
  walks curve indices must handle -5). The model stays linear: per step H = nu(c) B - offset per rule point; the offset
  load is `_dispersive_load` (added in `_linear_load` only: a nonlinear model's force already holds it). Step context
  (`_begin_dispersive` in `_attempt`, `_end_dispersive` in `_accept` / `_release_step`); outside a step the regions
  answer the dc law (the remanent load, the rest seed). Branch states move in `_finish_step` only. Rebuilds keep them
  (`DispersiveRegion.adopt` by (label, name); a changed layout or a new region during a run raises). Laminated
  elements have sigma_eddy 0. Loss: homogenized_loss_energy (a term of energy_balance_error), q_eddy and the heat
  port; the litz skin / R_dc loss is neither (`<coil>_ohmic_loss` scalar only). The proximity fit error needs the
  drawn area (the fill): reported as finalize_warnings, not by validation. Refused: non-LINEAR laws, remanence,
  overlaps (coils / conductors / superconductors / band / impedance conductors / other laminations).
- Transient homogenization in 3D (magnetic_fields_transient_3d; `transient_homogenization.py` header 4,
  `TensorDispersiveRegion`): one region per laminated core / litz coil with per-element frames R (rows = local axes)
  and `SeriesPart`s on local axes (lamination: in-plane axes 0, 1 the sheet series, axis 2 static mu_n; litz: (t1, t2)
  the proximity RATE series, d the axial LEVEL series `litz_axial_series`; d from `TransientCoil3D.directions`, a
  zero-current element takes the coil axis: on Kuhn cubes the axis-coil ramp leaves the prism away from the hole
  corner of the two ring corners off the cube diagonal current-free, so those strands run along the axis). Curve index
  DISPERSIVE -5 in 3D too: excluded from the linear curl data
  and the Newton set, but `_linear_elements` includes it so `_publish` treats them as linear and then ZEROES their
  ENERGY / RIGHT_WORK / FIELD_MAGNITUDE integrals and field; `_publish_dispersive` redoes them at the region rule
  (`_region_degree` = max(1, 2 (order - 1)): exact for the curl products, 1 point linear, 4 quadratic) where the branch
  states live. The step blocks are added in `_constant_operator` (`_region_blocks`, element-constant tensor broadcast
  to the points): a function of s = c0 / dt alone, so the scale-keyed OperatorCache holds (any new dispersive term must
  depend on s only or join the key). The offset load joins the step load in `_attempt` (both linear and Newton rhs).
  Region elements must not touch the external-field lift rows (`_lift_stiffness` / the lift coupling know only the
  linear curl data) nor the sliding surface (its air check); litz refuses any periodic condition (build and 3D
  validation), a lamination a sector rotation about another axis than its normal (both overridable). Skin
  ladder: `_voltage_system` impedance R gain, `_voltage_drive` + R u, `circuit_ports` series / offset, `_finish_step`
  voltage and accept. `adopted_skin_ladder` is shared with 2D.
- Homogenization in the periodic steady state (`periodic_fem._bind_dispersive`): NOT the Foster series / ladder but
  the exact homogenization.py laws per order (`transient_homogenization.exact_reluctivity`, `DispersiveRegion.exact`
  set by `_bind_dispersive` of the solver; dc = `region.dc`). The AFT force already holds the dc law D_0 A_k (the
  DISPERSIVE `_constitutive` outside a step), so the residual adds only (D_k - D_0) A_k (`dispersive_shifts`), the
  Jacobian and factors the full D_k (`dispersive_ops`); energies subtract the dc-law energy of those elements before
  adding Re(a^H D_k a) / 4. A new consumer of the AFT force must keep that split. The litz skin factor goes into
  `port_series` (n_orders, n_ports) and `coil_impedance` per coil; `coil_ohmic` (period mean, drawn) is the
  machine_outputs copper loss. q_eddy of those elements holds the period-mean loss density at every sample. The
  periodic-study build makes no time-domain proximity fit or skin ladder (see the periodic_study rule above).
- `foster_series.py` is the shared positive-real -> Foster series -> BDF branch-state module (impedance boundary,
  laminations, litz). RATE (power y dx/dt) vs LEVEL (power x dy/dt) decides the energy and loss formulas; the skin
  ladder uses a RATE series as an impedance (V = R z(s) I), so its loss is R (I^2 + sum z^2 / r), not
  `loss_rate`. Arrays: branch axis LAST (`surface_impedance_fit.branch_update` keeps its branch-first layout for
  transient_surfaces).

## Winding capacitance (`winding_capacitance.py` + `definition_winding_capacitance.py`; magnetic_fields_ac_3d)
- Feature `winding_capacitance` (selection-free, names a coil; one per coil): C = 2 W / V^2 of a voltage falling
  uniformly along the wire, as a capacitor across the coil's terminals. The field operator, the coil's results, the
  totals and impedance_matrix never see it: the coil 'current' stays the winding current, only the feature's results
  (`terminal_values`) and the external circuit hold C. A circuit-driven coil gets it as an element C_<coil> on the
  nodes of its X element (`place_capacitor` replaces the FieldCircuit's netlist and system; no unknown is added; a
  netlist element of that name raises).
- W inside (round-wire flux tubes, turn to turn and layer to layer) is closed form; W outside one real Lagrange solve
  with the turn potential as Dirichlet data on the winding surface. Equipotentials (floating: one merged unknown per
  piece connected through shared dofs; grounded: 0) are every element with sigma_dc > 0, the other windings and the
  impedance conductors; a new feature that makes elements conduct must join `_update_winding_capacitances`, one whose
  conductor has no elements (thin layers) is refused there.
- Turn potential: a function of (rho, zeta) of the unfolded winding, start = innermost layer at the low end of the
  axis. `winding_geometry` reads rho from the two lateral patches of the winding's surface, so a winding must be a
  ring of constant height; it raises otherwise. Never read the layer from the drawing coordinates.
- Mirror planes: the winding must reach every plane (an image is otherwise a second winding of unknown voltage). Plane
  along the axis: odd in A, even in the electric potential (natural), W x 2. Plane normal to the axis: even in A, the
  middle of a winding of twice the drawn turns; the turn potential is split into its even part (natural there) and odd
  part (0 there), two solves whose energies add, x 2.
- Solved in finalize and again only when the conducting elements or eps_dc change (`_capacitance_inputs`), never for a
  new frequency. Validity ends about the self-resonance (runtime warning above it).
- `winding_capacitance_matrix` (2 unknowns per winding: the potentials of start and end) reads layers and wire of the
  coils' winding_capacitance features and shares their geometry, refusals and `_exterior`; the self capacitance features
  keep their own solve and meaning (others one equipotential). Entries are terminal charges held^T K u, not energies:
  their asymmetry and row sums are the check of the solve (`checked_matrix` raises, never symmetrise).
- In an external circuit exactly one of the two holds a coil's capacitance: `_bind_capacitance_matrices` names the coils
  whose C_<coil> comes from the matrix network (`place_network`), the others get `place_capacitor`. Network branches may
  be negative (the linear potentials: -C0 / 6 across each of two facing windings); they are built as `Element`s because
  the netlist grammar refuses them, so a core.circuit check on element values must not reject them. For the same reason
  the matrix has no SPICE export (`lumped_subckt` refuses negative branches).
- Start / end name the wire's ends (geometry), n+ / n- the current: only `WindingLayout.positive_terminal` links them.

## Nonlinear magnets, initial JA magnetisation, superconductors (magnet_law.py, superconductor.py)
- Shared vocabulary in `definition_magnets.py` (one Param object per name for magnetostatics, both transient types;
  the arrays are `materials.py` optional schemas, appended there by `.update`). An element is a nonlinear magnet where
  `magnet_coercivity` > 0: it needs a remanence (the easy axis) and an isotropic mu_dc (the recoil permeability), never
  beside saturation_polarization / bh_curve / ja_ms (validation and the solvers refuse). Tensor magnetostatics refuses
  it in validation, 2D and magnetostatics_3d alike (`magnet_refusal_issues`; also a library value, naming its opt-out:
  `library_magnet_note`). The AC and H types and magnetostrictive_vibration do not list the Params; they declare
  `PhysicsType.ignored_material_properties` (`IGNORED_MAGNET_LAW_NO_REMANENCE`, the H types
  `IGNORED_MAGNET_LAW_LINEAR_REMANENCE`: linear magnets, the law beside a remanence is an error there: what the magnet
  does there), so model
  validation warns about a set magnet_coercivity, a user's or a library magnet's (ndfeb_n42, smco_2_17), saying what
  the type computes instead; the opt-out is magnet_coercivity 0. A new magnetic type without the law declares it (or a
  text of its own; no per-type check).
- Law (MagnetLaw): along the axis J = J_a min(tanh((H + H_k) / H_w), m) + L(H), across it B = mu0 mu_rec H; B-indexed
  (H(B) by a bracketed Newton per point, RuntimeError if it fails), w(B) = H B - int_0^H B dH exact for the frozen
  caps, so energy Armijo (magnetostatics, 3D) and the residual search (2D transient) both hold. The scalar potential
  of magnetostatics_3d reads the same curve H-indexed (`field_terms`: J, dJ/dH, int J . dH, no inversion): a new term
  of the law goes into `polarization` / `reversible` / `polarization_coenergy`, which both forms use. evaluate and
  field_terms never change the caps; the solvers commit them after an accepted solve / step (caps_after + commit; caps
  never rise).
- Where the caps live: per ELEMENT in magnetostatics and magnetostatics_3d (2D: constitutive is also called at nodal
  and edge points: one row per element, the commit takes the element's lowest H over its quadrature points, other
  points move to the recoil line);
  per RULE POINT in both transient types (rows (m, q): the commit leaves H at the accepted B, so the energy balance
  closes). The magnets' remanence is part of the law: magnetostatics (2D and 3D) zeroes their rows of the linear
  remanence load,
  the transient types give them curve index MAGNET (-4, not LINEAR), 3D `_bind_remanence` skips them.
- Energy: a commit changes w at the accepted B without work. The 2D transient adds the jump to magnetic_energy and
  takes it off hysteresis_energy (and rewrites `_last_energy` of the magnets); the 3D one passes `hysteresis_work -
  jump` to `_bookkeeping` (its `energy` is re-published with the new caps). energy_balance_error is unchanged by it.
- Reset rules: caps start at 1 (virgin) with each build (so every sweep value: EM types never reuse sweep builds),
  `reset_records`, and a new magnet element set (refused once a run has stepped); a material change of the magnet
  arrays (temperature: B_r(T), H_ci(T) as expressions of a parameter or heat_T) keeps the caps, `set_parameters`
  refitting J_a / H_k: the cap is a fraction of the knee term, so the lost share persists. bh_curve tables follow T
  only through heat_magnetic_curie's `magnetization_scale` (below). Start-up: A starts at 0, so a CONDUCTING magnet
  passes B ~ 0 (H ~ -B_r / (mu0 mu_rec))
  during the first steps and a weak magnet demagnetises there (no exemption: ramp the model or give the magnet
  sigma_dc 0).
- Initial JA magnetisation (`ja_initial_m_*`, `magnet_law.magnetize_ja`): the JA state starts at H = 0, M = Mirr = M0,
  B = mu0 M0 (directions sign(M0) / M0 / |M0|), re-applied by `reset_records`, refused to change during a run; the 2D
  transient seeds `_last_B / _last_H` of those elements from the state, A still starts at 0 (the first step's
  numerical_dissipation holds the start-up). 3D remanence beside ja_ms stays refused: this is the magnetised route.
  An M0 far above the anhysteretic curve can have alpha dM/dHe > 1: H(B) folds back there and any reverse field makes
  B jump to the other branch in one step (the model, not a solver fault).
- Superconductor (feature, 2D transient only): A formulation, J = J(E) at E = -dA/dt of the BDF rate replaces sigma E
  (`_Evaluation.current_force`, added in `_base_residual`, `_residual_norm` and the external-field reaction; the
  tangent c0 / dt int J' phi phi on a degree-4 rule). The step context (`SuperconductorTerms.set_step`) is set in
  `_attempt` after the rest evaluation and cleared by `_accept` / `_release_step`: `_constitutive` outside a step has
  no SC term.
  Loss int J . E dV joins eddy_energy / eddy_loss / q_eddy / J_z; the BDF2 difference change . current_force - dt
  loss goes to the scheme remainder. Kim J_c uses the step-start element-mean B (lag). Its elements need sigma_dc 0,
  no coil / solid conductor / band; the all-natural pin of `_bind_held` is skipped with superconductors (they fix
  the constant). 3D superconductors in the A formulation are not implemented (the 3D H formulation has them:
  magnetic_fields_h_transient_3d); transport currents: the two H types.

## magnetic_fields_h_transient (MagneticHTransientFEMPhysics, `h_formulation.py`; planar or axisymmetric triangles)
- Unknowns are Whitney edge circulations (`nedelec_dofs(mesh, 1)`, lower -> higher node); J_K = sum_k c_k h_k with
  c = sigma s / |K| needs ccw triangles (checked: a non-positive area raises); sigma = -1 axisymmetric (J_phi =
  -curl_z H: e_phi = -(e_r x e_z) with x = r, y = z), so conductor columns, J_z / E_z and the transport sign all
  follow `_curl_sign`, never a separate flip. The P0 fields B / H are (r-weighted) element means of the Whitney field,
  J / E / q constant per element. It shares no code path with the A-formulation solvers (no MirrorTotals mixin, no
  coils; its external circuit is its own saddle port, below). Periodic / sector conditions: section above.
- Infinite elements (`set_infinite_elements`, feature `INFINITE_ELEMENTS_H_2D`): covariant pullback H = F^T H'; the
  layer's mass rows are mu0 x `_layer_mass_unit` (int W . det F F^-1 F^-T W, axisymmetric x r'/r, on its own rule)
  and `set_infinite_elements` OVERWRITES the layer rows of `_weight` (int 1 / det F, axisymmetric int r'/det F) and
  `_curl_outer`: every element pass that multiplies by `_weight` is mapped for free (the air resistivity too), and the
  layer joins the constant tangent part (kept-factor reuse unchanged). Beyond-layer elements get weight / mass 0 and
  their dofs plus the layer's outer-surface dofs are held at 0 (`_far_field_dofs`; a natural face there raises).
  Air only in the layer (mu 1, sigma 0; no conductor / superconductor / curve / probe in it or beyond; mu, sigma and
  curves are overridable refusals, computed as air: `_build` zeroes sigma there, `_bind_saturable` drops them); element
  fields read 0 there (`_hidden_positions`). External field: total h inside, reduced r = h - f g in the layer, g =
  H0 . edge on the interface dofs (`_lift_unit`); `_current(values, offset)` subtracts f J(g) on the layer, the
  residual adds rate (L - M_L g) (`_lift_load`, L the interface load int E0 W . t of E0 = mu0 (H0y (x - xc) - H0x
  (y - yc)) f', axisymmetric -B_z r / 2: B_n continuous), rate the BDF rate of the lift factor; `_history` entries
  are (t, h, lift factor, b, R) and the committed `_lift_factor` is saved / restored; the energies add the lift terms
  (`_lift_stored`, the layer work in `_HStep.layer`). Transport currents: no held line field beside the layer; planar
  the driven currents must sum to 0 per step (`_check_net_current`, after the circuit solve) unless an odd mirror
  plane gives the image return (2D inductance diverges logarithmically); axisymmetric free. Refused both orders:
  periodic conditions.
- Axisymmetric: every element integral carries the weight w_K (planar |K|, axisymmetric int r dA per radian, x depth
  2 pi in the scalars, as the A types): the r-weighted Whitney mass uses the exact cubic barycentric moments, the
  curl term w E c and tangent w dE/dJ c c^T are the same element arrays as planar (no per-step cost). Any new element
  pass multiplies by `_weight`, never by `_area`. The axis x_lo is natural, not held: its edges carry H_z, the r
  weight removes the boundary term and any condition on H_r; the window must start at x = 0 (raises), a face feature
  on x_lo is a validation error and a build raise. The held profile of a transport conductor is a coaxial loop field
  (elliptic integrals, Gauss points per held edge; `_loop_profile`), never closed by itself (the axis is free), so
  axisymmetric models skip the circulation checks.
- Mirror planes (`set_mirror_faces`, signs of J as the 2D A_z: core.mirror FACE_FEATURE_SIGNS / MIRROR_FEATURES): +1
  (own symmetry feature, or a perfect magnetic conductor on another physics' plane) holds H_t = 0, -1 (magnetic
  insulation, or an unset face on another physics' plane) is natural. A symmetry edge off the +1 faces raises (scripts
  call set_mirror_faces themselves). Window totals x `window_mirror_factor`, region totals x touch_factor of the faces
  the region reaches (`_region_faces`), magnetisation of the joined region (`_magnetisation`: per reached plane the
  lever-arm parts take (1 +- s) / 2). A conductor reaching an even plane drops its plane edges from C_c (held 0) and
  joins its image (`joined`): the feature current is the joined one, the drawn part carries current / joined
  (`prescribed`), `_current` reports x joined; an odd plane raises; the held profile adds the images (`_image_maps`,
  sign = the product of the plane signs), refused for a driven conductor between two planes on one axis.
- Every non-superconducting element with sigma_dc_xx = 0 gets `air_resistivity` (iron included); sigma_dc_xx is read
  as the out-of-plane conductivity. A superconductor over sigma_dc > 0 material raises (stabiliser = own domain; the
  A formulation overridable: sigma E adds to J(E)).
- Transport currents: one Lagrange multiplier per `conductor` feature on C_c (the curl signs summed over its elements:
  only its boundary edges stay, +-1), solved by the Schur complement on the SPD tangent (held rows = identity x the
  mean free diagonal), K^-1 C cached per operator revision. A conductor may not touch the window edge (but the axis and even
  mirror planes), or share an edge with another conductor (raises at the build), elements that do not conduct only warn
  (none conducting: a raise). With a nonzero current every outer face must
  stay at the default: the held profile adds I_c d_theta / 2 pi per edge about the conductor centroid, so the window
  edge circles sum I_c exactly (a face feature on a face that is no mirror plane is refused by validation and build,
  magnetic_insulation overridable; the circle check runs only when every outer edge is held). Superconducting
  or conducting regions outside any conductor feature carry no constrained net current: their return path is the air.
- Conductor voltage (`_voltage`, the circuit port voltage): depth (-lambda_c + p_c . R_held), the multiplier plus the
  held profile's reaction (terminal voltage with the window edge as return path); at DC / with no held motion it is
  -depth lambda_c as before. Keep `_newton`'s final reactions (residual on the held rows) consistent with it.
- External circuit (drive 'circuit' conductors are FieldCircuit X elements; the 3D H type: its section below): the
  circuit current of the joined conductor sets both its C_c row (/ joined) and its
  held line-field profile, so the profile moves within a step and the saddle system x = [dh; mu; nu] (nu = held
  reactions) needs the unmasked tangent columns K[:, held] (`_held_coupling`, kept only when circuit rows exist; the
  operator's linear key includes it). Port column [0; e_c; p_c] / joined, voltage_scale -depth joined, no series or
  offset. `circuit_solve` must stay linear and symmetric (FieldCircuit caches port responses per
  `operator_changed(('h', revision))`; `_noticed_revision` triggers it, `_build` resets it). Newton converges only on
  a coupled step (its size within tolerance and the circuit currents settled): the lift / constrained step that
  follows is not judged alone, since it holds the currents fixed. `_advance` (`h_common.HTransientBase`) runs the A
  types' loop, `core.sub_steps.SubStepLoop` (anchored at circuit.time, breakpoints, switching-event retakes, flips ->
  restart, adaptive norm max(h error, circuit.error_norm), on the dt ladder); every rejected attempt must call
  circuit.discard (`_discard`). The exits of both H Newton loops (max-norm, energy floor, the coupled circuit test that
  alone may end a coupled step) and their iteration-log stream are `h_common.NewtonExits`: a loop body never tests
  convergence itself. solution_state
  carries the circuit snapshot (restore refuses a mismatch).
- Newton: the line search is the exact minimum of the convex step functional along the direction (1D safeguarded
  Newton, bracket grown to ALPHA_MAX), not a residual-norm halving: E ~ J^n is far too steep for Armijo halving from
  the slow side. The safeguard bisects when a 1D Newton step does not halve the one before last (rtsafe): from the steep
  side (a Newton update overshooting a power law, dPhi ~ alpha^n) plain Newton shrinks alpha by 1 / n per evaluation
  and exhausts LINE_SEARCH_ITERATIONS. A nonlinear step starts from the linear extrapolation of the last two committed
  states (half the iterations of the Norris wire). Besides the max-norm step test, a step is converged when the update
  no longer descends and ||dh||_K^2 <= tolerance^2 x the first iteration's: the max-norm update of a stiff power law
  can sit on a round-off floor above the tolerance (then 'no descent' used to fail and halve every step). Both H solvers (2D and 3D) take the real kept-factor reuse (`RecycledFactor(real=True,
  positive_definite=True, reuse_tolerance=newton_reuse_tolerance(tolerance))`, bullet "Real kept-factor reuse"): the
  update solve passes `reference=max |h|` (the update is an increment: its error is judged against the state, the
  convergence test's scale); the 2D Schur columns K^-1 C keep the default (their own norm). The descent test of the
  line search holds because the re-solve error is <= 1 % of tolerance x max |h| < 1 % of |update| before convergence.
  Every failure raises FieldNotConverged, which `_advance` turns into StepController.newton_failed (also without
  adaptive steps: a quarter step, growing back); the run stops only below min_step.
- A linear model (no superconductor, no saturable element) keeps its factor while c0 / dt holds (`_linear_key`);
  invalidate it on any material or face change (`_built` False rebuilds; the Kim J_c lag uses `_mean_flux` of the last
  accepted step).
- Saturation (both H types; `h_saturation.SaturableMass`, curves `saturation.*_coenergy_terms`, H-indexed: never invert
  the A types' B-indexed terms): the saturating elements (J_s > 0 with mu_dc > 1, or a bh_curve region) leave M (their
  mu blocks / mu are zeroed in the linear mass, 3D the mass data of group 0) and enter Phi through the point term at a
  rule exact for the Whitney mass (planar degree 2, axisymmetric degree 3 with r in the point weights, tetrahedra
  degree 2): with a constant curve the point sums are the exact mass, so a new element pass must keep that rule. Every
  quantity that read M for the magnetic part now needs the point term too: the residual (`_magnetic` forces), the
  tangent (2D `_tangent` blocks, 3D its own pattern group, the last one), the line search (`line_terms`: the curve along
  the direction, relative to alpha = 0 since slope0 already holds it), the stored energy (H . B - W, not h^T M h / 2)
  and the flux b in `_accept`, the element B (point mean) of the fields and of Kim's J_c. `_nonlinear` means
  superconductors or saturation (3D: `_superconducting` for the power-law parts).
  Refused: J_s beside differing mu_dc axes (build ValueError, validation error via `definition_h.h_saturation_issues`),
  a table beside J_s (refuse_curve_conflicts); no Curie properties exist in these types. The
  external field is held as H_t (n x H) whatever the face material, so saturable elements on held faces are well
  defined (the feature's B is mu0 x the applied H, not the B there).
- Hysteresis (both H types; `h_hysteresis`, its header holds the equations; state, restore and accept in `h_common`,
  settings, texts, checks and estimate items `definition_h.h_hysteresis_*` / `h_ja_properties`): the Jiles-Atherton law
  of the A types driven by H at the points of the Whitney mass (`_mass_points`), elements with ja_ms > 0. `_saturable`
  is then a `JoinedMass` (its last part is `_hysteresis`), so whatever serves the saturable elements
  serves them; a new method of `SaturableMass` that the solver calls must exist on `HystereticMass` and `JoinedMass` too
  (shared geometry: `PointMass`).
  - Every evaluation is a trial from the accepted state; only `_accept` commits (the step's `hysteresis`). State arrays
    are never written in place: `solution_state` keeps references. The bound object survives rebuilds after the first
    step, so ja_* changes during a run raise.
  - No co-energy: magnetic_energy holds the state function W, the scalar `hysteresis_energy` the dissipated rest (>= 0;
    the A types' scalar of that name is the whole int H dB of these elements). It is not in loss_energy, q_loss or the
    region losses, but in the heat port. Both leave the work H . dB, so the balance stays the Newton residual.
  - The component model still has a convex step potential; the vector model has none: the line search finds the zero of
    the residual along the update, the tangent is symmetrised and floored. Never judge its convergence on an energy.
  - The component model follows the coordinate axes: in a rotational sector whose angle is no multiple of 90 deg the
    turned copies obey another law (the build warns); the vector model is isotropic.
  - Refused (ValueError and validation error): beside a saturating curve or a remanence in one element, magnets with
    magnet_start 'magnetized', ja_alpha ja_ms / 3 >= ja_a (final here: B(H) folds back; the B-driven types may override
    it). In the infinite-element layer: overridable.
    ja_initial_m_* is an ignored property.
- The BDF history of both H types is of B: `_flux` / `_history[k][3]` keep each accepted step's flux functional b = M h
  + the saturable points' part, taken with that step's curves. Never rebuild it from an old h with the current M: a
  changed mu_dc / J_s would lose H dmu/dt. It is part of the solution state.
- Linear permanent magnets (both H types; `h_common`, module header; settings, texts and checks `definition_h.h_magnet_*`
  / `H_MAGNET_SETTINGS`): B = mu H + s(t) B_r, b = M h + b_sat + R with R = s L, L_e = int B_r . W_e. A constant R drops
  out of every step, so the magnets act through the start state: `magnet_start` 'magnetized' = the static field, no
  current (`_magnet_start`: at `finalize`, again before the first step after `reset_records` or a rebuild), 'ramped' =
  s = sin^2(pi t / 2T) from h = 0. Never add a way for s to jump (a ramped run that starts at t > 0 raises): the step
  length would set the induced currents. `_history[k][4]` / `_remanent` keep each committed R (B_r(T) then induces E,
  as a changed mu does); `_flux` holds the total b, so a reader of `_flux` minus M h finds R in it.
  - The static start minimises 1/2 h . M h + W_sat + h . L over h = Q y (`_curl_free_basis`): discrete gradients of the
    window nodes with the ends of every held edge tied (+1) and the periodic node ties from the edge ties; plus one jump
    column per periodic (+1) translation (the free mean H of a cell: `tie_offsets`), none beside an antiperiodic
    condition. A new kind of held edge or tie needs nothing here as long as it is in `_held` / `_tied_edges`. Equal to
    the P1 scalar potential of magnetostatics_3d on the same mesh. Its nodal factor is a separate RecycledFactor; an
    'auto' runtime decides its back end by the step operator's size first.
  - Energy: magnetic_energy counts (1/2) mu H^2 in a magnet; -h . (c0 R - R_hist) (`_magnetising_work`) is input and
    leaves the work H . dB in `_accept`, so the balance stays exact. A magnetized start books its stored energy as input.
  - Moment and `_magnetization_*` are those of the currents, never B_r V / mu0. Element B includes s B_r (Kim J_c and
    the force stress read it).
  - Refused: a saturating element with a remanence (ValueError; validation), magnet_coercivity > 0 beside a remanence
    (validation), a remanence in the infinite-element layer or beyond (overridable). A magnet element on a held edge of
    the applied profile (a default outer face: n x H = the applied field, ideal iron to the magnet) warns at the build.
- Energies per depth inside, x depth (thickness / 2 pi) x the window mirror factor in `scalars`; the balance error is
  dt (-lambda . I - h_free . r_free): it measures the Newton residual outside span C, so keep the multiplier the
  least-squares one of the converged residual.
- Heat port `take_loss_power(out)` (both H types; couplings magnetic_h_transient_heat_loss / _3d_heat_loss in
  coupling/definitions_acdc): `_accept` adds dt x the element density E . J (the `density` that loss_energy weights:
  air_resistivity elements included, so the heat integral equals the loss_energy gain; plus the hysteresis loss, the gain
  of hysteresis_energy) to `_loss_energy` (per window
  element) and `_loss_time`; the take writes the mean, zeroes the infinite-element layer and beyond (`_hidden_positions`
  / 3D `_hidden`: the exterior), restarts. The window is saved / restored with the solution state. A new loss term must
  enter `density` (or the window beside it), else heat and loss_energy disagree. Two-way: a sigma_dc / mu_dc expression
  of heat_T reaches the solver through `materials_changed` -> a full `_build` (history kept; the time estimate lists
  it as not estimated); J_c and n are feature values, not temperature dependent.
- force_calculation (both H types; section "Body force / torque"): `step_recorders` record in `_accept` (after
  `_set_fields`, so each accepted sub-step, rejected attempts never), cleared in reset_records; `host_stress_fields`
  returns the `_element_values` arrays themselves (written in place per step, the dict replaced on restore: a reader
  fetches them per evaluation, never keeps them). A new element-field pass must keep B / H there the physical step
  values (0 only where `_hidden_positions` / `_hidden`).

## magnetic_fields_h_ac (MagneticHACFEMPhysics, `h_harmonic.py`, `definition_h_ac.py`; the 2D H formulation at one frequency)
- A type beside the transient one, as magnetic_fields_ac beside magnetic_fields_transient (frequency a setting,
  stationary study, own fields and scalars, sweeps by a parameter: `set_frequency`). It SUBCLASSES
  MagneticHTransientFEMPhysics for the geometry, features, `_build`, `_solve`, `_responses` and replaces the stepping: a
  change of the 2D transient's `_build`, `_bind_*`, `_weight`, `_curl_outer` or `_magnetisation` reaches both; a new
  attribute of the transient's `_rest` or `solution_state` that `_build` reads must be set in the AC `_rest` too.
- What it shares with magnetic_fields_h_ac_3d is the mixin `h_harmonic_common.HarmonicHFormulation`, BEFORE the
  transient class in the bases: solver contract, `_rest`, solution state, refusals, `_superpose`, `_corrected_solve`
  (hooks `_free_solve`, `_constrained_update`), the external circuit (`circuit_solve`, `_close_circuit`, `_check_ports`;
  hooks `_reactions`, `_constraint_currents`, `_field_voltage`), power scalars. A change there reaches both types. It
  hides the transient's step hooks (`add_step_recorder`, `take_loss_power` = None): a subclass that needs one calls it
  on the transient class, not through super().
- Phasors exp(+j omega t), peak, as magnetic_fields_ac; q_loss, w_mag, energy and losses are time averages. The
  residual and its signs (lift, cut load, multipliers, voltage) are in the module header; `power_balance_error` is
  an algebraic identity of them (round-off): it finds a term missing on one side, not a discretisation error.
- Applied field with a phase per component: `_superpose` runs the transient's real binds once per part of constant
  direction and adds what is linear in the field. A new array of `_bind_held` / `_bind_cut_drive` that is linear in the
  applied field must join its name lists, else the last part alone is kept (`_lift_energy`, quadratic, is not read).
- One factor of a badly scaled operator (rho_air / |K| over omega mu0): solves repeat on the residual, at least twice;
  a loose residual alone does not show an error of the curl-free part of h.
- No linear phasor: saturation, ja_ms, remanence are refused by `nonlinear_materials` (validation and `_create`,
  overridable: linear at mu_dc), array-wise by `_refuse_nonlinear_arrays` for scripts; superconductors and B-H curves
  raise. Heat: magnetic_h_ac_heat_loss copies the state field q_loss (no window: `take_loss_power` None).
- External circuit (drive 'circuit' conductors, linear netlists): the transient's `_port_columns` / `circuit_ports`,
  the mixin's `circuit_solve` = the bordered system WITHOUT loads (`_phasor_residual(loads=False)`), held rows read from
  the matrix-free residual (no `_held_coupling`). A new load of the residual must be added under `loads` only, else the
  port responses contain it. The coupled solution only starts the solve at the found currents, so results are those of
  a current-driven run; `_check_ports` compares its voltages with the circuit's. `_assemble` calls `operator_changed()`:
  a new way to change the operator must pass there.

## magnetic_fields_h_ac_3d (MagneticHACFEMPhysics3D, `h_harmonic3d.py`, `definition_h_ac3d.py`; the 3D H formulation at one frequency)
- The section above holds (phasors, correction loop, `_superpose` name lists, refusals of nonlinear materials) on
  MagneticHTransientFEMPhysics3D instead: its `_build`, `_bind_*`, `_reduced`, `_ring_responses`, `_ring_voltages` and
  `_unfolded_moment` run with complex data, so they must stay free of float() / np.real; `_ring_responses` reads
  `_step_operator`, set by `_assemble`. The transient's `_solve` keeps the real part: this class overrides it.
- `voltage` of a ring is its full loop's (drawn EMF x `series`), `current` the drawn part's (scalars x `joined`);
  a crossing conductor of current 0 has no profile, so its voltage reads 0.
- Constraint rows are the rings with a prescribed or circuit current only (`_ring_rows`, the order of the transient's
  `_constrained`), not all conductors as in 2D. A ring of drive 'voltage' is no row but the load `_emf_load`
  (`_phasor_residual(loads=True)`), its current read from its section after the solve; its `phasor` is 0.
- External circuit: the bullet above holds; a crossing conductor's port moves the held edges alone (no multiplier), a
  ring's its constraint row alone. circuit_probe is no feature of either type (it samples transient circuit steps).
- Periodic / sector conditions: the transient's ties; `_solve` is the one place that restricts and prolongs, so every
  solve goes through it and the vectors stay free-set ones. Infinite elements: the transient's layer and lift; every E
  comes from `_linear_field` (`_rho` is 0 in the layer) of `_current(values, _lift_current)`, `q_loss` there is
  Re(E . J*) / 2, and `_set_totals` runs before the hidden elements are set to 0. The loads (lift, cut, electromotive
  force) enter `_phasor_residual` under `loads` only, each with its term of S in `_set_totals` (module header).
- Refused by solver methods AND `_REFUSED_FEATURES` of the definition: superconductors (circuit_probe by the definition
  alone). The rest is refused by the inherited build: a driven crossing conductor beside cuts or a layer, a conductor on
  a cut, cuts beside a layer.

## magnetic_fields_h_transient_3d (MagneticHTransientFEMPhysics3D, `h_formulation3d.py`; tetrahedra only)
- No NedelecMagnetics3D, no MirrorTotals: it shares `h_common.HTransientBase` with the 2D H solver (step driver,
  held values and drawn currents, the Kim J_c lag, saturable history, probes, counters) and `NewtonExits`, imports
  the 2D module's constants (ALPHA_MAX, CLOSURE_TOLERANCE, line-search, ENERGY_NAMES, CONDUCTOR_DRIVES,
  refuse_hidden_surfaces); its Newton loop body (held-edge saddle instead of transport multipliers) and line search
  stay parallel to the 2D ones: keep them in step when changing either. A shared behaviour goes into h_common. Unknowns: Whitney circulations on `nedelec_dofs_3d(mesh, 1)`
  (dof = mesh edge, lower -> higher node, no signs: tets keep ascending nodes); J = curl H per element; B / H are
  element means of the Whitney field ((grad L_b - grad L_a) / 4).
- Periodic / sector conditions: bullet in "Periodic / sector conditions" (free-set reduction: `_reduced` / `_solve`).
- Scope: linear diagonal mu, isotropic saturation or hysteresis (bullets of the 2D type), straight elements (curved raises), no PML shell use (window elements only; a hole in
  the window boundary raises).
- No gauge: rho_air in every non-conducting element makes (c0 / dt) M + curl^T rho curl SPD, and the gradient part of
  h is fixed by the discrete div(mu H) the steps conserve (0 from rest). A constant applied field therefore relaxes to
  the exact uniform interpolant with uniform mu (the self-test's 'uniform' run relies on it).
- One FixedPatternCsr over the window element dofs (group 0: mass and linear curl data summed in ASSEMBLY_CHUNK
  stacks once per build, the constant part once per c0 / dt) plus the superconductors' dofs (group 1: their tangent
  blocks per Newton iteration); the free-free `reduced` block goes to RecycledFactor(real=True). Superconducting
  elements carry rho 0 in the linear data (their whole E lives in group 1). Mixed-axis sigma (some axes 0) is an
  overridable refusal: the axes without sigma take air_resistivity, and any conducting axis makes the element conduct
  for the conductor and cut checks.
- Boundary: every outer face is applied (held n x H = B0 f / mu0 + the conductors' line fields, 0 without either),
  perfect magnetic conductor / symmetry / even mirror plane (held 0, wins on shared edges) or magnetic insulation / odd
  mirror plane (natural; an edge also on a held face is held). Every fully held face off the conductor patches must
  close under each profile separately (CLOSURE_TOLERANCE): a PMC face needs the applied field normal to it (overridable
  for the applied field: a net current through those faces; never for a conductor's profile).
- Closed rings (`TransportConductor3D.ring`: a conductor feature that meets no outer face at the default,
  `_bind_ring`): the air is solved for H too, so a ring carries its free induced net current without any feature, cut
  or multiplier; a feature only adds the drive. Section = the signed rim edges C of an integer chain of element faces
  across the ring (`ring_sections3d.ring_section`: spanning tree of the element graph, one relation per interior edge,
  exact integer elimination; the number of free unknowns = loops, exactly 1 wanted), I = C . h exactly. Drive 'voltage'
  (rings only, `H3_CONDUCTOR_DRIVES`; the 2D CONDUCTOR_DRIVES stays without it): the load V C in the history term, no
  solve. 'current' / 'circuit': C h = I in `_saddle` (`_sections`, `_ring_responses` Z = K_ff^-1 C_f per revision), V
  the multiplier; nonlinear steps are lifted onto the current before the line search, whose descent uses r - V C (the
  part along C is not free). The reported V is S^-T Z r (`_ring_voltages`), not a fit of r on the rim: the Newton
  remainder of the stiff air edges there would show. V I goes into `_HStep3.held_power`. circuit_solve's layout has the
  ring rows between dofs and held edges, [a; b; d]; K[held, :] is built only for circuit conductors that cross the
  window (`_circuit_moves_held`). Factors: `joined` (even plane, lengthwise all round: currents) and `series` (odd
  planes the ring runs across: half / quarter rings, section = an end patch, voltages), `reached` = both kinds. A plain
  insulation face as end adds no image. Sense: right-handed about `axis` (`_ring_sense`). The default faces do not hold
  the ring's own field. The definition decides "may be a ring" by bounding boxes (`definition_h3d.ring_conductors`,
  also read by periodic.py and infinite_elements.py), the build by the mesh.
- Transport currents through the window need no multiplier, unlike 2D: every boundary loop around the conductor
  is made of held edges and the held line-field profile (circling each patch rim exactly -+1, checked) fixes the net
  current; a 2D-style constraint row on its cross-section would have no free edge (a singular Schur complement), and
  holding the side faces at a closed profile while constraining the conductor would force the return current into
  the air. Do not add one unless the rims become free (e.g. an all-insulation enclosure: the PEC-box return path).
  The patch interiors are free (natural); a new face rule must keep them out of `_held` and out of the closure check
  (`_patch_face`). Elements that do not conduct only warn while a face-connected conducting path joins the patches
  (`_joins_patches`; without one an overridable refusal). Beside a set outer face off the mirror planes: PMC a
  ValueError, insulation overridable (`h_formulation.INSULATED_RETURN`, also 2D). The voltage is the profile's
  reaction p_c . R_held (input_energy already holds V I: never add a
  separate transport term). The profile and all checks are per unit drawn current (prescribed = amplitude / joined).
- External circuit (drive 'circuit', the 2D type's bullet "External circuit" mirrored; `_advance`, `_attempt` /
  `_newton`, `_coupled_step`, `_discard`, `_accept` returning the flipped switches follow h_formulation: keep them in
  step). With no multiplier the current of a crossing conductor enters only through the held values (h_held = I /
  joined p_c + the rest), so circuit_solve (rings: their bullet) is x = [dh; nu] for rhs [a; d]: dh_held = d, dh_free
  = K_ff^-1 (a_f - K_fh d), nu = a_held - K[held, :] dh (`_saddle`); port column [0; p_c / joined], voltage_scale
  -joined, no series / offset, so the port voltage is exactly `_voltage` (p_c . R_held) and the circuit's V I the
  field's held-edge input. K_fh comes from the tangent's held rows (`_held_coupling` = CSR K[held, :] of the same
  pattern data, symmetric; built in `_operator` only with circuit ports, kept in `_linear_key` for a linear model,
  whose revision keys the circuit's response cache: `operator_changed(('h', revision))` via `_noticed_revision`,
  `_build` forgets all). Any new tangent term must go through the pattern data both `reduced` and `_coupling` read,
  else Z and the field step disagree. A circuit-driven conductor counts as driven (`TransportConductor3D.driven`:
  profile, set-face and mirror-row refusals, validation `_driven`); its amplitude stays 0 (no drive waveform for
  cycle_loss).
- Mirror planes as 2D (`set_mirror_faces`, signs of J; symmetry must lie on +1 faces), J polar like the 3D A types
  (external_field parity: `check_external_field(..., 'vector_3d')`). Reached faces are those where a region's element
  owns an outer face (`_reached`; a line or point contact does not join). Images of a conductor reflect both patch
  centroids (`_image_maps`, sign = product of plane signs: the direction flip of the normal part is in the reflected
  ends). The unfolded moment about a point on each reached plane is diag(1 + s on the normal axis, 1 - s on the others)
  x the drawn one; nan with two reached planes on one axis.
- Scalars: energies and the balance as 2D (no depth factor) x window_mirror_factor, window cycle_loss and
  magnetic_moment (of the unfolded window, about its centre, air currents included), per superconductor / conductor
  _magnetization_x / _y / _z per volume of the joined region, per conductor _current (joined) and _voltage. The
  moment is 1/2 int r x J: a current leaving through insulation faces (a 1D slab) shows HALF of <H> - H_a.
- Heat port: the 2D type's bullet "Heat port" (same window, `_hidden` zeroed on take).
- Infinite elements (`set_infinite_elements`, feature `INFINITE_ELEMENTS_H_3D`), the 2D bullet in 3D: H = F^T H', J =
  det F F^-1 J'; per layer element (`_layer_positions` order) the unit-mu0 mapped Whitney mass `_layer_mass_unit` and,
  J being constant per element, `_layer_resistive` = rho_air T / |K| with T = int F^T F / det F (`_layer_geometry`,
  rule quadrature_degree(2), LAYER_CHUNK stacks). `_build` zeroes mu and rho on the layer and beyond (`_hidden`) in the
  regular chunks and ADDS the mapped blocks to group 0 (constant part, kept-factor reuse unchanged); every E of the
  linear law goes through `_linear_field` (`_law`, the line-search curvature): a new pass that multiplies J by
  `_rho` alone is wrong in the layer. Held at 0: every edge beyond the layer and the layer's outer-surface faces
  (`_surface_face`: layer-owned, on a stretched side, all corners `on_outer_surface`; natural there raises); only
  `_inner_edge` held edges take the applied profile, layer faces skip the closure check. External field
  (`_bind_infinite_external`): lift g on the interface edges (inner and layer), `_lift_current` per layer element,
  the interface load over the inner / layer faces of Faraday's E0 / f' = -B0 x (x - c) / 2 (n_L out of the layer,
  triangle rule 2); refused: n x E0 != 0 on a natural face, n x B0 != 0 on a held-at-zero face (beyond-owned faces
  exempt). `_current(values, offset)`, rate (L - M_L g) in the history term, `_history`, the saved
  `lift_factor` and the energy terms (`_HStep3.lift / .layer`, `_lift_stored`) are the 2D ones. Element fields and
  `_element_current` (the moment) read 0 on `_hidden`. Refused (build, both orders where it applies): anything but air
  in or beyond the layer (mu 1, sigma 0, no superconductor / saturable / bh_curve; mu, sigma and saturation overridable:
  computed as air), a conductor feature in the layer or crossing the window (which the layer closes; rings inside are
  fine), probes in or beyond it, periodic conditions. DC limit = the P1
  reduced scalar potential of magnetostatics_3d with the same layer (the self-test's reference).

## Curie law (`curie.py`, coupling heat_magnetic_curie in coupling/definitions_curie)
- Scaling law only (no temperature axis on MaterialTable): M_s(T) / M_s(T_ref) = s =
  ((1 - T/T_c) / (1 - T_ref/T_c))^beta multiplies the magnetisation part of every curve (mu_dc - 1,
  saturation_polarization, mu_dc_loss, B - mu0 H of a bh_curve); magnets: B_r, magnet_saturation x (1 + alpha_Br
  (T - T_ref)), H_ci, knee width x (1 + alpha_Hc (T - T_ref)), both 0 at T_c. Above T_c s = min(1, C / (T - T_c)
  / chi_ref) with the Curie-Weiss constant C (default 0: s = 0), so C > 0 makes s JUMP at T_c (Param help says so).
- The writer (`CurieTemperatureWriter`) writes the material arrays of curie_temperature > 0 items (per element, element
  T of the heat state 'T' on the SAME mesh) and keeps the base values it read at its first transfer: like the
  magneto-elastic writers, a reused sweep build or a user change of the arrays after the first step is not seen. It
  refuses parked arrays, ja_ms > 0 (Jiles-Atherton) and state-dependent expressions of a scaled array (validate).
- bh_curve tables are never rewritten: every bh_curve consumer (tensor 2D / 3D `tabulated_reluctivity`, FEM
  `tabulated_curve_terms`, AC `effective_curves`, both transients' constitutive points) reads the optional
  `magnetization_scale` array (default 1). A new curve consumer must read it too, or it silently ignores the Curie law.
- Floors keep the solvers' item sets constant (the transients refuse set changes mid-run): s, B_r, H_ci, J_s never
  below 1e-6 of the reference, and mu_dc of a J_s item stays one float32 ulp above 1. Air above T_c is therefore
  1e-6-magnetic, not exactly air; self-tests compare against that.
- After a write the writer calls `materials_changed` on EVERY solver whose domain holds the same MaterialGrid (not
  only the coupling target): each magnetic solver marks its saturation / effective curves / operator stale for the
  Curie arrays. The writer is an `initial_transfer` coupling (coupling sub file): the first magnetic step of a
  time-dependent run already sees the heat's start temperature, whatever the cadence.
- Targets: the six A / scalar-potential types (`MAGNETIC_TYPE_NAMES` of the coupling). The H-formulation types and
  magnetostrictive_vibration(_3d) have no law: their `ignored_material_properties` carry
  `definition_curie.IGNORED_CURIE` (a curie_temperature > 0, a user's or a library entry's, is a validation warning;
  curie_temperature 0 is the opt-out). A new magnetic type either reads the Curie arrays or lists it.
- Self-tests (`selftests_curie.py`, uniform T from a heat physics with one held face, the cheapest feed): magnetostatics
  core and transient magnet on triangles, magnetic_fields_ac induction slab on P2 triangles (boundary-layer rows on
  the slab face resolve the 76 um skin below T_c, the 200 um slice elements the 1.6 mm one above; R_s / X_s against
  j omega mu tanh(k S) / k), magnetostatics_3d iron box on Kuhn tetrahedra (B = mu_r(T) B_ext). AC 3D and transient
  3D have no run of their own (same writer, same arrays; their materials_changed rebuilds), nor do the tensor grids.

## Self-tests
- Coils / homogenization: `selftests_coils3d.py` (registered by definition3d: the computed drive's leg currents on a
  Kuhn ring, axis vs computed rings with inductance_matrix and the AC 3D impedance_matrix, the 'window_face' terminal
  refusals: validation of both families and the tensor grid, the per-face build backstop by finalize only) and
  `selftests_homogenization.py` (registered by definition_ac: formula limits, a resolved vs homogenized lamination
  stack against the exact 1D solution, a 4 x 4 litz bundle, impedance-matrix reciprocity / superposition).
  `selftests_transient_homogenization.py` (registered by definition_transient): 8-triangle 1D cuts with uniform B,
  so the FEM equals a scalar replay of the series (`_replay`); a lamination step against the exact sheet series, a
  litz bundle against the classical proximity loss; TRANSIENT_HOMOGENIZATION_3D_CASES (registered by
  definition_transient3d): the same
  lamination step on a 48-tetrahedron Kuhn box (uniform B_x); the litz tensor law without a run (the region built as
  `_bind_dispersive` builds it against homogenization.py's AC laws); a litz ring (5 x 5 x 1 cubes, zero current) under a
  field step along the coil axis: H stays uniform whatever the per-element law, so each probe follows the replay of
  its law (the fill from the ramp's exact mean section 8 cell^2 / (6 + sqrt(2))).
- `selftests_inductance_matrix.py` (definition_magnetostatics): the planar 2D inductance_matrix of two windings in the
  1D flux-tight slot (A = 0 on both x faces) with a band between them, against the layered-slot closed form in the
  permeance coordinate R(x) = int mu dx (exact for P2); linear (kept factor: linkages, energy, the subcircuit read back
  by parse_netlist with the feature's length) and saturating (frozen operator: the band's uniform |B| fixes the secant
  mu_s, and the differential mu_d's matrix must miss by far, so a tangent operator fails); the reciprocity warning on a
  SimpleNamespace stand-in calling `MagneticFEMPhysics.inductance_matrix` unbound (a member it reads must be added to
  `_fake_physics`). Uncalibrated tolerances.
- Tensor (`selftests.py`, `selftests_ac.py`, `selftests_backend.py`): expectations are the exact DISCRETE solutions on
  the run's cells (`_planar_line_solution`, `_axisymmetric_line_solution` with the doubled axis conductance), float64
  CG 1e-12, tolerance 1e-6; circuit-row / Poynting identities enter the error scaled by 1e-6 / 1e-10. Triangles
  (`selftests_fem.py`) use the CONTINUOUS closed forms (P2 holds piecewise-quadratic A exactly). No tensor
  flux-driven saturation case; Anderson deep saturation is the example `bh_curve_table_core.json`.
- Psi form (`magnet_axisymmetric_graded`, `magnet_ac_axisymmetric_graded`): graded-r uniform field, a graded-r
  magnet cylinder and an iron core one cell off the axis, all against CLOSED forms (piecewise-uniform B_z is
  discrete-exact); the details also report the old midpoint-half error (`exact_halves=False`) for comparison.
- 3D extras: `selftests_lorentz3d.py` (registered by coupling/definitions_magnetic3d: a tensor coil's torque in a
  transverse field against I x the flux-linkage change of an axial field, and the solid_mechanics_3d body force it
  receives; a transient-3D solid-conductor bar: F = I L x B and its moment),
  `selftests_transient3d_hysteresis.py` (a JA layer in a uniform sine field against the scalar JA model solved for
  H(t), one two-period run per order; its flux error is the gauge current in the air layers, proportional to the gauge,
  not the time step), `selftests_transient3d_motion.py` (a square bar spinning in a transverse field: the low-Rm drag
  torque -sigma omega B0^2 L w^4 / 12; Rm 6e-4, so the reaction field's error stays below the 1e-4 tolerance; and the
  streamline term at the function level, no run). `magnetic_ac_3d_moving_slab` (selftests_ac_fem3d): a belt filling the
  window slides past an alternating field: 1D convection-diffusion phasor, force mu0 H0^2 / 4 per area at any speed,
  loss = face power - v x force (sign and size of the motion term, of v x B in J and of the power).
- Anisotropic mu_dc / sigma_dc at field level (equal components cannot see an axis swap; in the 2D A_z form nu_yy
  multiplies dA / dx): `magnet_fem_infinite_anisotropic_cylinder` and its magnetic_fields_ac twin (selftests_infinite:
  mu_dc_xx 4, mu_dc_yy 20 in an oblique B0; the axes decouple, B_in,i = 2 mu_ii / (mu_ii + 1) B0_i; the AC twin is
  its own path, `_complex_reluctivities`, not system_fem), `magnet3d_fem_anisotropic_slab` (the layered slab normal
  to z driven along each axis: one component per run, exact) and `magnetic_ac_3d_anisotropic_slab` (the skin slab
  under H_x and H_y: the 1D loss of sigma_yy resp. sigma_xx; the three losses differ >= 2.7x, so a permutation fails).
  Not checked with distinct components: the 2D and 3D tensor grids, magnetic_fields_transient (2D / 3D: the 3D one
  shares `_conductivities` but assembles its own mass) and both H types (own rho tensor).
- mu_dc_loss on triangles (`magnet_ac_fem_magnetic_loss`): a non-conducting lossy strip across the width in a held
  B_y (uniform B on any mesh: energy with Re(nu), magnetic_loss with Im(nu), 1e-8) and the skin slab with complex mu
  (gamma^2 = j omega sigma mu0 (mu' - j mu''); the frequency keeps |gamma| h at the copper slab's 0.14, 1e-3). The 3D
  busbar is the other mu_dc_loss check (its Poynting identity).
- Displacement current: one ferrite (constants in `selftests_ac.py`, shared by every 2D case) for the tensor
  `magnet_ac_displacement_slab` (exact discrete tridiagonal with the admittivity on the diagonal, 1e-6), the triangle
  `magnet_ac_fem_displacement_slab` and the 2D transient slab. `selftests_transient_displacement.py`: the rate-state
  weights on a quadratic A(t) over uneven steps (no run; shared by both transient types), the 2D ferrite slab in a sine
  external field against the phasor A = -B0 L sinh(gamma x) / sinh(gamma L) (definition_transient), and
  `magnetic_transient_3d_displacement_slab` (TRANSIENT_DISPLACEMENT_3D_CASES, definition_transient3d): the
  magnetic_ac_3d_displacement_slab layout stepped (BDF2, 100 steps per period, 5 periods: the ferrite's free modes ring
  down as exp(-sigma t / 2 eps)), its order-1 amplitude against that AC 3D run on the same mesh, the phase against the
  1D phasor.
- `selftests_ac_wave3d.py` (definition_ac3d; `displacement_region` 'everywhere'): `magnetic_ac_3d_displacement_line`,
  a short-circuited parallel-plate line near and beyond its quarter-wave resonance against the 1D line, fed by applied
  H and by solid conductors (feed gap with its stray capacitance, `_mutual`, complex power to round-off). No case:
  coils, circuits, mirror planes, impedance boundaries, thin gaps, periodic ties, an external field, the refusals.
- `selftests_winding_capacitance.py` (definition_ac3d): a ring as high as the window around a core, so the outside
  energy against the reference potential is the 2D square-gap capacitor exactly (differences of runs cancel the
  parts without a closed form); the inside part against an independent flux-tube sum; half vs full winding. The matrix
  case puts a one-layer ring in place of the core: winding to winding is that square-gap capacitor, the self
  capacitances follow from the matrix to round-off, the network against Kirchhoff's laws written out.
- `magnet_fem_bem_exterior` (`selftests_fem.py`): half a square wire with a net current on a symmetry plane (L from
  the square's self GMD to 1 m: checks the net-current load, rho and the outside energy; coil matrix and W = L I^2 / 2
  to round-off), a quarter bar magnet filling its window (both plane signs: mean B = B_r / 2, energy of all space) and
  the applied-field patch test on P1. `magnet_fem_tangent_check` covers the block in W / R / K_t and a Newton run with
  a net current. Tolerances uncalibrated.
- `magnet_fem_ring_exterior_kernels` (function level: multipole energies of a sphere, both image signs, a loop inside a
  cylinder) and `magnet_fem_bem_exterior_axisymmetric` (half a magnetised / permeable sphere): run the first after any
  change of the ring kernels. Tolerances uncalibrated.
- `magnet_ac_fem_bem_exterior_axisymmetric` (half a conducting permeable sphere in an axial field at infinity: |A| and
  loss of the closed form; a voltage-driven ring beside it: V I* / 2 = loss + 2 j omega energy to round-off) and
  `magnetic_transient_bem_exterior_axisymmetric` (rod in a coil on the open cylinder: settled against magnetostatics,
  BDF2 by its energy balance): the 2 pi of the outside energy. No case: insulation planes, circuits, thin layers, moving
  conductors, magnets or saturation beside the ring exterior in these two types. Tolerances uncalibrated.
- `magnet_ac_fem_bem_exterior` (`selftests_ac_fem.py`): half a voltage-driven solid square bar on a symmetry plane at
  low frequency (R, L from the self GMD to a return_distance that is not 1 m; net current = coil current and V I* / 2 =
  loss + 2 j omega energy to round-off: checks the closed block, rho_R and the outside energy) and a solid bar of
  current 0 filling the open window in an applied field (loss of a uniform B). Tolerances uncalibrated.
- `magnetic_transient_bem_exterior` (`selftests_transient.py`): a coil pair, a conducting iron block on an exterior
  face and an applied field at infinity: settled constant drives against magnetostatics (linear elements, same mesh),
  a BDF2 sine run by its energy balance and the net current = the block's. Image planes, a moving band and circuits
  beside the exterior have no case. Tolerances uncalibrated.
- `magnet3d_fem_bem_exterior` (`selftests_fem3d.py`): an eighth of a mu_dc 1 cube magnet with the BEM exterior on its
  own faces (all three image planes, both signs): centre field 2/3 B_r and energy B_r^2 V / (3 mu0) by the cubic
  symmetry (2e-2, uncalibrated); the applied field at infinity over an empty P1 box (patch test, 1e-6). A coil's
  exterior energy identity and the force on a body at an exterior face have no case.
- `magnetic_ac_3d_bem_exterior` (`selftests_ac_fem3d.py`): an eighth of a weakly permeable cube in an applied field with
  the exterior on its own faces (centre B by the demagnetising factor 1/3; degree 2 and 1, both plane signs), the same
  cube conducting (loss of square current loops: J_n = 0 on Gamma), a coil in an all-open window (W = L I^2 / 4 with
  the outside energy). Tolerances uncalibrated. No case: circuit rows, solid conductors, a mover or a sweep beside it.
- `magnetic_transient_3d_bem_exterior` (`selftests_transient3d.py`): that coil at constant current against the AC type,
  and that cube conducting and weakly saturating in a sine field at infinity (centre B at the crest, energy balance:
  Newton, both plane signs, the applied field's work). Tolerances uncalibrated. No case: circuit and voltage rows,
  solid conductors, a mover, magnets or hysteresis, solution_state beside it.
- `selftests_core_loss.py` (registered by definition_ac, definition_ac3d and definition_transient3d) and
  `selftests_transient_motion.py` (definition_transient): air in a held external field gives an exactly uniform B, so
  the AC core-loss totals are checked against density x volume at round-off; the 3D transient twin holds B along a
  grid direction of the 3D projections (its diameter exact; off-grid directions and rotating fields are checked in
  core_loss_formulas); the pendulum / synchronous rotor use a weak magnet (B_r 0.01 T in 0.25 T) so the
  magnet's image torque stays ~1e-3 of the field torque, and compare against the measured stiffness
  where the P1 band traces (~1e-2) would dominate. `magnetic_transient_condensed_band` steps one physics on a
  hand-built polar mesh twice (`_condense_bands` True / False). `magnetic_transient_sector_band` (hand-built quarter
  disc, cut nodes snapped onto x = 0 / y = 0) uses an ideal Halbach ring: free of field inside, so the closed gap form
  needs only the iron reflection; its 6 steps cross into the condensed band, so both tied paths run.
  `magnetic_transient_linear_band`: two mu0 coil sides across a straight gap have an exact Fourier series; the model
  run covers mover below / x / antiperiodic, the scripted one mover above / y / periodic with cells, so both
  orientations of the gap field and both k are pinned. `magnetic_transient_cylindrical_band` (no run): the gap element
  alone on two rows of nodes (matrix, energy and field against each other, both mover sides and periodicities, A = r for
  the mean term's scale: the first two share its rows and cannot see it), then the same coil sections as rings by the
  scripted model with `axisymmetric=True` against their Fourier-Bessel series. `magnetic_transient_band_travel` (no
  run): `BandTravel` alone under given forces (`travel_after` + `commit`, no bind), then three field steps on a stop.
- `selftests_mirror3d.py` (registered by definition_ac3d and definition_transient3d) compares half against full
  models of the 3D A types: tolerance 2e-3, because builtin Kuhn-cube tetrahedra are not mirror-symmetric (the half
  mesh is not the full mesh cut in two). It reuses the busbar / coil builders of `selftests_ac_fem3d.py` and
  `selftests_transient3d.py`; the AC half coil runs in `magnetic_ac_3d_coil_inductance`. The busbar (`selftests_ac_fem3d.bus_spec`) fills the window between PMC y sides and
  insulation z faces: the 1D sheet Z = L k / (2 sigma W tanh(k d / 2)); its DC run at 1 Hz has a gauge error ~1e-7.
- `selftests_mirror3d.py` also cuts an AC copper cube in an external B_z to its eighth (antisymmetry x_lo / y_lo,
  symmetry z_lo; tolerance 5e-3, a 3D eddy field). `selftests_mirror_fields.py` (definition_magnetostatics): the
  mirror_fields rules on a CPU table, and the 1D permeable band in an applied B_y normal to symmetry y faces, exact
  on the tensor cells and on triangles (holding the mirror faces would bend the field).
- `selftests_library_curves.py` (definition_magnetostatics, no run): every library entry with a 'B-H' table (found in
  materials.REGISTRY, so a new entry is covered) through the model's bh_curve Param / `saturation.bh_curve` rules and
  the solvers' curve functions: B(H) and H(B) increasing, slopes >= mu0, the tail <= 1.5 mu0, mu_dc and the stated
  saturation polarisation (materials sub file), W at the rows against the trapezoid sum and W + w = H B to round-off
  (`tabulated_coenergy_terms` / `curve_energy_density`; the trapezoid sum is the independent reference, the
  identity then pins w).
- `selftests_ac_nonlinear.py` (definition_ac, definition_ac3d): the curve functions against midpoint quadrature (no
  run); effective_curve in the current-driven 1D layout (H0 imposed by Ampere, so the iron's |B| must be B1(H0); the
  band is air so the iron alone saturates); small_signal about an all-iron uniform bias in a uniform applied b
  (2D: B0 held exactly by the A ring; 3D: H0 = B / mu0 held by u = mu0 phi_m) against (1/4) b . nu_d b x volume.
- `selftests_transient3d_fields.py`: the harmonic analysis of a sine-driven slab against the 1D phasor mu0 H0 /
  cosh((1 + j) d / 2 delta) (magnetic_field faces, not an external field: the lift prescribes tangential E on a
  conductor touching insulation faces); a copper cube in an external field against the AC 3D run on the same mesh;
  the vector JA against the scalar loop along a fixed direction and its numba twin (CPU, 1e-9); a rotating field on a
  JA cube (balance of the vector and component models, the vector model's loss over the second half turn read from the
  derived_series of each half turn; vector on the cpu, component on the gpu: cuDSS refactorises on its plan per Newton iteration, at
  ~5 ms even on this small mesh; the JA law stays on the host).
- `selftests_magnetoelastic.py` (registered by coupling/definitions_magnetoelastic when every magnetic type and both
  solids are): the Maxwell force, magnetostriction and Villari couplings from every source type and mesh kind in
  uniform fields (exact in every discretisation, closed-form references). Tensor force checks skip the held ring and
  its neighbour cells (B = H = 0 in the ring); FEM ones use the mean force density over an iron layer touching the far
  face (its outer face carries the iron stress, so the mean is -p / thickness, ring weights cancel). magnetostatics_3d
  holds H = B / mu0 (scalar potential), so a normal B through iron is not uniform there: use a tangential field.
- `selftests_thin_layers.py` (registered by definition_ac, definition_magnetostatics, definition_ac3d,
  definition_transient, definition_transient3d and definition3d): thin features in air are exact in P2 / Nedelec 2
  (linear A), so their closed-form tolerance is 1e-5; the thin-shell formula is compared with the exact Bessel shell
  at O(d / R), the C-core thin gap with a meshed gap
  at the fringing size (5 %); the 3D magnetic shell needs gmsh (heavy, skipped without). thin_gap in
  magnetic_fields_ac / magnetic_fields_transient (`magnet_ac_fem_thin_gap`, `magnetic_transient_thin_gap`): a flux-held
  iron slab with the gap across it (A stays linear: the energy is the series-reluctance one exactly, 1e-5) and the
  thin-gap C-core on coarse cells against magnetostatics on the same mesh and order (no conductor: AC energy x 2 and
  inductance, the transient's magnetic_energy and flux linkage at constant current, 1e-6; the transient is P1, so its
  static twin runs 'linear'). Their heat transfer:
  `magnet_induction_heating_surface_losses` (selftests_coupled: the same 1D layout with heat, imports its helpers).
  The transient cases compare the FEM with a replay of the same discrete recursion (2-node sheet; the fit's scalar
  `replay_step_response`), so their 1e-5 is exact; the continuous references (tau, 2 sqrt(t / pi)) are loose. The 3D
  transient case reuses both replays on the 96-tetrahedron Kuhn box (degree 1, A_y linear in z: exact); 3D probes
  have no A, so the impedance wall potential comes from input_energy = area H0 (mu0 H0 Lz - a_lo) (the face load
  telescopes over the steps). 3D thin_gap (`magnetic_ac_3d_thin_gap_flux` / `_core`,
  `magnetic_transient_3d_thin_gap`): a held uniform B_z through a full-section gap sheet keeps A = A0 (the gap term is
  stationary on it), so its energies and mean_B_n are exact (1e-4, gauge); the gapped iron core checks N^2 (1 / L_gap
  - 1 / L_closed) against d / (mu0 A_c) (the iron path drops out; 5 %: bypass through the winding air) and the energy
  identity (the gap in operator and energy alike); all runs use gauge 1e-9 (the default 1e-6 reaches ~1e-4 of the mu
  1e4 iron's energy). The transient case compares with the AC inductance of the same mesh and checks the balance.
  The core runs are degree 1 only: the degree-2 normal-curl table is pinned exactly by fem_nedelec_faces3d_terms
  (against the owners' volume curls), which a uniform held field cannot do (its A0 has no degree-2 part).
- `selftests_magnet_materials.py` (definition_magnetostatics, definition3d, definition_transient,
  definition_transient3d): the
  magnet law against an independent scalar reference (no run); exact layouts so the magnets meet closed forms: a
  magnet layer under an applied tangential H between PMC sides (uniform H: demagnetisation and recoil, 2D and 3D), a
  transversely magnetised cylinder (uniform interior field: the load line B = -mu0 N H, N from the far box, 1e-2), H = 0
  with all faces PMC (B = B_r(T)), magnet, gap and saturating layer in series between two phi_m = 0 faces (H constant
  per layer: exact for P1 on one column of cubes; built directly, since a time-dependent study needs a physics that
  steps), and the superconducting slab (heavy) against a 1D H-formulation solution of
  the same power law: never Bean's closed form, flux creep at n = 30 puts the loss well above it.
- `selftests_h_formulation.py` (definition_h): a round superconducting wire with an AC transport current (heavy)
  against a 1D power-law solution in the enclosed current u(r) and against Norris (looser: at E ~ E_c the power law
  carries J slightly above J_c, so its loss lies below Bean's); an axisymmetric cylinder in an axial field filling a
  two-row window above a y_lo symmetry plane (the axis, the r weights, the even mirror hold and the image factor in one
  run) against a 1D power-law solution in r (Bean only reported, as for the A slab); a cheap case of a saturating
  window (planar bh_curve, axisymmetric J_s) in a held uniform field: the relaxed B(H0) and the stored energy (H0 B -
  W) V (the table's reference integrates the rows itself, the J_s one is
  `selftests_h_formulation3d.saturated_stored_energy`: neither calls saturation.py). A cheap normal wire
  driven by V1 through R1 of an external circuit: the DC current V / (R + R_wire), its voltage and the energy balance
  (circuit probes against the scalars).
  `magnetic_h_periodic_slab_step`: the `selftests_transient3d` slab step in 2D (its constants and series imported:
  one source), a copper strip two triangles wide (half the 3D cell: the Delaunay probe element's centroid sits off the
  centre) filling the window between x_lo -> x_hi periodic faces (3 cells) and y faces holding the stepped external
  field; probe, loss_power x cells and the balance (P^T r = 0 on the ties) on 120 linear steps.
  `magnetic_h_periodic_applied_field` and `magnetic_h_permeability_history` (scripted, a few triangles): eddy losses at
  uniform dB/dt, exact on structured right triangles (centroid values of a linear E), for the E-jump drive and for a
  permeability changing at constant H; the first also runs a 2D half-turn sector against its full model.
  `magnetic_h_permanent_magnets` (scripted, 24 triangles): a stack of layers magnetised along them that no flux leaves,
  so H is uniform and in closed form on any mesh: planar, x periodic (the jump column), axisymmetric, with saturating
  iron (the static Newton), and a ramped remanence beside copper (loss, balance, the same end state).
  `magnetic_h_hysteresis_loop` (scripted, 8 triangles, H held on every face): B(H), int H dB and the loop area against
  a midpoint integration of the scalar law written in the test, a step repeated after a restore, and the vector law
  alone in a rotating field against the B-driven `vector_hysteresis` (no solver run covers a rotating field).
- `selftests_h_ac.py` (definition_h_ac), two scripted cases: `magnetic_h_ac_external_circuit` (a ring with R and L, two
  coupled bars beside a mirror plane, against current-driven runs on the same mesh; no case: infinite elements beside a
  circuit) and `magnetic_h_ac_skin_effect`: a periodic slab row (cut drive, phase, `set_frequency`), a
  round wire's resistance, the wire in a rotating field beside an infinite-element layer (lift, complex magnetisation).
- `selftests_h_ac3d.py` (definition_h_ac3d), five scripted cases: `magnetic_h_ac_3d_skin_effect` (a slab filling the
  box against the 1D solution per cell layer, an air box in a field of three phases, the refusals),
  `magnetic_h_ac_3d_driven_conductors` (bar and ring, whole and beside an even / odd plane: R, V I* / 2, L, moment),
  `magnetic_h_ac_3d_external_circuit` (bar and half ring in series with R and L, the half ring on a given voltage, a
  ring in an applied field closed through R, against current-driven runs on the same mesh),
  `magnetic_h_ac_3d_periodic_conditions` (a driven ring in a quarter turn, periodic and antiperiodic, against its merged
  copies; a row of plates with the field along both cuts against the 1D solution) and
  `magnetic_h_ac_3d_infinite_elements` (a field of three phases, a driven and a short-circuited half ring inside a
  cartesian layer against a large air box). No case: the force, probes, the model path, the heat coupling, two ports in
  one circuit, a circuit beside cuts or a layer, radial layers, mirror planes beside cuts.
- `selftests_h_formulation3d.py` (definition_h3d), one case of three cheap runs: a copper slab filling the window (PMC x,
  insulation y, z faces holding a sine H_x; BDF2) against the 1D skin-effect loss per cycle, and a conducting block in
  a constant oblique field held on every face (the uniform-field relaxation: magnetic energy = (1/2) B0^2 / mu0 V checks
  the Whitney mass, no final loss, zero moment, probed B_y), plus the same field over a cube of J_s material (the
  co-energy stored energy, probed B(H0)). A second case of three runs: a square bar crossing the window with a DC-stepped transport current
  (uniform J = I / A, Joule loss and the reaction voltage at steady state: exact on any mesh, so 5 mm cubes; the field
  outside is not checked), the same bar as a half model on a symmetry plane (joined conductor), and the uniform run on
  half the cube with the field normal to its symmetry plane (the image factor of the energy). A third case: a
  superconducting slab one cube thick transversely (the copper-slab faces, 240 tetrahedra) under a quarter sine rising
  to H_p / 2, constant J_c and Kim, against a 1D power-law solution (energy, loss, 2 x magnetisation) and Bean (-Kim)
  loosely, plus the energy balance (the Newton residual). A fourth case: the 'wire' bar (same mesh and steps) driven
  by V1 through R1 = R_bar of an external circuit, as the 2D `magnetic_h_circuit_wire_dc` (DC current V / (R + R_bar),
  its voltage, the circuit probes' sum dt V I against input_energy). A fifth case
  (`magnetic_h3d_periodic_slab_step`, the 3D twin of `magnetic_h_periodic_slab_step`): copper filling a 2 x 2 x 32
  cube window (half the A case's cube), x and y periodic (3 x 2 copies), the stepped field on the z faces against the
  slab series (probe, loss x 6, balance); plus a scripted half-turn antiperiodic sector (a Kuhn half box mirrored
  across the y_lo midpoint) against its full model (element B / J, energies), and the 3D twins of the two scripted 2D
  loss checks (`_cell_ratios`; the plate crosses the y cut, so the jump must go on the x cut). A sixth case
  (`magnetic_h3d_infinite_elements`): the mu 10 block of `magnetic_ac_3d_infinite_elements` in a constant B_x inside
  the cartesian layer, 4 backward-Euler steps of rho_air dt / (mu0 h^2) ~ 1e7, B_abs probes against magnetostatics_3d
  'linear' with the same mesh and layer (the DC limit: equal up to relaxation and round-off), the truncated window
  >= 2x worse, the energy balance. A seventh, scripted (`magnetic_h3d_closed_ring`, `_ring_model`, 450 tetrahedra): a
  3 x 3 cube ring with near-ideal corner cubes, so R = 4 / (sigma h) is exact on any mesh; end states per drive
  (voltage, circuit, current with superconducting legs, half ring on an odd plane), the voltage / current duality over
  a transient, the refusals of a block, a two-hole plate and a voltage on a crossing bar. An eighth, scripted
  (`magnetic_h3d_permanent_magnet`, 288 tetrahedra): a magnet beside iron and copper, element B against
  magnetostatics_3d order 1 on the same mesh (the same discrete field), as a box, an antiperiodic quarter and the end of
  a ramp. A ninth, scripted (`magnetic_h3d_hysteresis_loop`, 48 tetrahedra): the 2D loop case along an oblique direction
  with the vector model, and the 3-component law alone on a turned path of the 2-component one (no solver run covers a
  rotating field, the component model in 3D or hysteresis beside conductors, magnets, sectors or a circuit).
- `selftests_curie.py` (coupling/definitions_curie): the law, the scaled tables against tables rebuilt with B - mu0 H
  x s and the AC effective reluctivity of the rebuilt table (no run); a 1D core between two current sheets (P2,
  linear A: exact) from iron to air above T_c, and a magnet with all faces PMC (B = B_r(T)) in
  magnetic_fields_transient.
  Heat holds only x_lo at T (no heat face feature on a magnetic mirror plane: a warning there).
- Paper-matched versions of the needle templates (Carey 2026 Eq. 2): `experiments/Ben_flux/` (3D: `needle_3d/`).
- `selftests_periodic.py` (definition_transient): a 1D-cut iron slab under a coil strip. x_hi is natural: a symmetry
  plane only beside magnetic_fields_ac (no perfect magnetic conductor there; the same image factors in both models),
  else a perfect magnetic conductor, so the coil's terminal voltage and the window totals share the y planes' factor 4
  and (1/2) Re(V I*) of the transient table equals the eddy_loss total. Linear: HB against magnetic_fields_ac
  'linear' P1 at round-off; saturating / two-tone: HB against BDF2 400 steps per period (heavy), run just long enough
  that the analysed last period starts >= 10 slowest slab time constants (1 ms) in. The nonlinear magnet: a magnet
  layer beside air under a held mean B (external_field with a dc offset, symmetry on the y faces) has one uniform H and
  so a load line at every instant (exact on any mesh; the scalar law from `selftests_magnet_materials._Reference`);
  the hysteresis case uses the same layout with a Jiles-Atherton layer against a scalar loop marched to its closure.
  `magnetic_periodic_open_field`: an iron block in a field at infinity beside a BEM exterior and an infinite-element
  frame (and as an axisymmetric ring beside the exterior) against magnetic_fields_ac on the same mesh, and without a
  conductor, with a dc offset, against magnetostatics.
- `selftests_periodic3d.py` (definition_transient3d): the linear case compares V / I and loss / |I|^2 with
  magnetic_fields_ac_3d (free of the drive phase) at `_QUIET_GAUGE`, the two types scaling the gauge term
  differently; in the saturating layer H is uniform, so the B-H loop's samples, not a truncated Fourier series of
  B(H0 sin), are exact. The circuit case needs no second formulation: the busbar's Z_k come from its current-driven run,
  the switched one keeps a constant Thevenin resistance (complementary switches), so it shares the PULSE run's phasors.
  The open-field case takes its dc reference from magnetic_fields_ac_3d too, at a frequency without eddy currents.
- Case sizes: a 1D layout (symmetry or PMC faces across it) keeps its transverse extent at two element rows (every
  column carries the same discrete solution; totals scale with that extent); a run whose field is exact in its
  elements (a thin feature in air, a homogenized region, a uniform field) or a check that holds on any mesh (sector vs
  full model, reciprocity / superposition) takes the coarsest cells that put the geometry on cell edges; only the
  resolved skin layers set fine cells.
