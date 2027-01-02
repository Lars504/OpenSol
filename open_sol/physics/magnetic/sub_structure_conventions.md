# open_sol/physics/magnetic — conventions & gotchas

How to read: "Read always", then the sections whose heading names your files (`grep -n '^## '`). Discretisations,
derivations, signs and unknowns are in the module headers and solver class docstrings and are not repeated here.
Shared machinery: DiffusionSystem, damped iteration, circuits (core sub file), FEM assembly, BEM, infinite-element
maps (fem sub file), solver roles (solvers sub file). Module list: `structure_index.md`.

## Read always
Names: "A types" = magnetostatics, magnetic_fields_ac(_3d), magnetic_fields_transient(_3d); "H types" =
magnetic_fields_h_transient(_3d), magnetic_fields_h_ac(_3d); magnetostatics_3d solves a scalar potential phi_m.

- Mirror planes: `set_mirror_faces` runs in every create before any feature applies (it raises once a coil exists).
  Every new total (energy, loss, linkage, force) is multiplied by `window_mirror_factor`, or by the coil's
  `mirror_factor` (stranded coils join their image in series, solid ones in parallel).
- `symmetry` IS a model mirror plane for every type, magnetic_insulation never is. magnetostatics has no Neumann face
  that is not a mirror: a face next to ideal iron and both y faces of a 1D slice double the totals too (x 4 in the 1D
  self-tests, `selftests._Y_MIRROR_FACTOR`). The A types in 3D have symmetry and antisymmetry planes.
- The sign of a face kind is opposite in magnetostatics_3d (insulation +1 = phi_m even, symmetry -1) to the A types:
  its B / H fields declare `polar_*` parities, J `axial_*`.
- An applied external field in a new type makes three calls: validation
  `definition_magnetostatics.external_field_mirror_issues`, the build's `mirror_fields.check_external_field`, and
  `reference_point` for its potential. The held values skip the mirror faces.
- Periodic / sector conditions solve on REDUCED unknowns (section "Periodic / sector conditions"): a new solve path
  that indexes the free dofs directly breaks with a condition present.
- Snapshots (`solution_state`) copy what the renderer reads; saturation and Newton state stay live. Arrays that a
  solve replaces are restored by replacement, never in place.
- Coil currents: only `set_coil_current` writes the live value (tensor 2D: `_coil_currents`, `CoilRegion.current`
  stays the build value; elsewhere the coil object's `current` is live, and the tetrahedra T cache keys on it).
- `use_library_curve` is declared beside bh_curve by every type that reads or warns about the curve. Merged properties
  never hold it: code tests only `properties.get(BH_CURVE_PROPERTY)`. Messages about a library curve append
  `library_curve_note`.
- A type that reads mu_dc but not the B-H curve warns in validation for any merged bh_curve (magnetic_fields_ac(_3d)
  with ac_nonlinearity 'none', magnetostrictive_vibration(_3d)); a new such type does the same.
- `Simulation.add_material` hands a merged bh_curve to every magnetic physics on the domain and refuses a curve-less
  material painted over earlier curve cells: curves are never removed.
- What another definition shares has a public name that says what it is outside its module (`H_GRIDS`,
  `h3d_unknowns`, `MAGNETOSTATICS_MATERIAL_PROPERTIES`), never a leading underscore: `import_contracts` fails on one
  that a `definition*` module here imports from this folder.
- w_mag of saturating material is int_0^B H dB in the static and transient A types, but the time average
  Re(nu) |B|^2 / 4 in magnetic_fields_ac: do not compare them cell by cell. The energy SCALAR of a static tensor or
  tetrahedra model stays the secant W = I Lambda / 2, on triangles it is the curve energy.
- magnetostatics and magnetic_fields_ac on triangles read B and H one-sided at outlines (`fem.outline_fields`); only
  the drawing uses their node means. A new material input that B or H jumps with goes into `outline_materials`
  (magnetostatics: `_bodies`), field-dependent ones with their zero-field value; a sheet that carries a current or a
  flux without a material step goes into `outline_edges`. Linear elements still average their constant B inside a body.

## Solve methods and estimates (definition*.py)
Rules of the machinery: model sub file "Solve methods", "Memory estimate". A change of a solver's step order, lifetime
of an array or factor kind changes the texts and item lists here.
- magnetostatics(_3d): `magnetostatics_solve_method` places the shared items by kind only (`diffusion_item_groups`);
  an own item that is not assembly goes into sources / loop / fields. The time recipe still prices one setup or
  factorisation per saturation iteration, too many since the kept preconditioner.
- Complex LDL^T types (magnetic_fields_ac(_3d), electric_currents_ac) wrap `physics/harmonic_direct`; its
  `*_ITEM` constants are the run-time labels. The transient 3D type has its own `_transient_method`; planar
  magnetic_fields_transient declares no solve method yet.
- The 3D A types book the cuDSS factor on the 3D fill law with the bordered conductor rows among the unknowns
  (`bordered_conductor_rows`), as LU (`symmetric=False`) with moving conductors. A solid conductor's terminal-potential
  Cholesky is a host item of the feature (`conductor_memory_3d`) and one more count in the role's `factorizations`.
- coils3d and the 3D post-processing are numpy / scipy: their arrays are host items, never device build extra.
- Factor time is priced on the solved unknowns (`free_unknowns`), factor memory on all dofs.
- magnetostatics_3d tensor: the measured multigrid build peak runs 8 to 41 % over the estimate by about one
  sparse-product workspace (`multigrid.PRODUCT_WORKSPACE_BYTES`); kept bytes agree within 3 %, so do not scale the
  items here.

## Saturation loops: tensor grids, tetrahedra (saturation.py, kept_preconditioner.py)
Triangles run no such loop: Newton in `system_fem`, with the curve refusals in `_set_materials`.
- A solver supplies only its propose_core to `run_saturation_loop` and takes its set from `nonlinear_set`, never a copy
  of either. The shown fields are the last iterate's solve, not the final proposal.
- The loop mixes ln nu / ln mu, never nu, which could go negative. The state warm-starts the next loop.
- Saturation and remanence in one material: a validation error, and `refuse_curve_conflicts` at run time.
- A new mesh-kind rule of nonlinear_method goes into `nonlinear_method_misfit` / `anisotropic_saturation`, which
  validation (`_mesh_kind_issues`) and the GUI text (`_mesh_method`) share.
- J_s curves propose from |B| on the 2D tensor grid, from |H| in 3D; B-H tables always from |H|. With s = d ln B /
  d ln H and w the cell's share of its circuit reluctance, the Picard factor is -(1/s - 1) w from B and
  (1 - s)(1 - w) from H: a table loop from B diverged on the mu0 extension. Anderson covers s down to ~0.12.
- Undamped Picard diverges where the current drives H past the knee; Anderson converges.
- No Newton on the tensor grid: the exact Jacobian has a 13-point stencil, and its 9-point c_xy approximation is not
  positive definite under strong saturation.
- Single precision: the float32 CG stalls near 1e-6, so |B| in iron keeps errors of percents (8 % at K = 100) and no
  stop floor is ever met; `Float32StallWatch` ends the loop. A rounding floor of the tolerance did not help. The role
  keeps 'single' with a warning (`single_precision_contrast_issues`): dropping it would clash with
  solver_defaults.precision.
- Kept preconditioner: a new `_assemble` caller inside a loop calls `offer_state` first, else nothing is kept. Never
  hold a reference to the previous operator across `_build`: that setup is the memory peak, and the system's
  `_release_assembly` does not reach the wrapper (`release_operator` does).
- Each loop's first assembly builds afresh on purpose: keeping the hierarchy across a reused sweep saved 1 of 9 setups
  and cost 20 % more CG iterations.
- Loop reads of a window view use `unravel_index`: a ravel of a view copies the whole window. Every reader of nu goes
  through `_reluctivities`; |B| reads use the assembled nu, since the loop state moves on after the last solve.

## Tensor grid, 2D (solver.py, solver_ac.py, ac_operator.py)
- Axisymmetric psi = r A_phi runs on the PLANAR DiffusionSystem with c = nu / r_c. Never use the ring-weighted
  operator: psi = B r^2 / 2 is no solution of it. `add_boundary_flux` / `perimeter_flux_weights` therefore have planar
  weights: a surface-current feature on the perimeter would need the 1 / r of the psi form.
- The axis is only `BCSide('dirichlet', 0, conductance_factor=2.0)` on x_lo; the core face terms carry it everywhere.
  Never add an axis term elsewhere, and never set a half-cell ratio besides 1 on the axis: it would count twice.
- The exact half-cell ratios of `_bind_geometry` must reach ac_operator (`half_x=`) and `face_drive_terms` alike. The
  axis half of the remanence drive is halved. The core refuses the ratios beside c_xy, held walls and cut cells: an
  axisymmetric anisotropic or cut-cell tensor run raises there.
- sweeps with reuse_build follow source densities and coil currents (magnetostatics), or only `frequency`
  (magnetic_fields_ac). Triangles' `reset_records` also returns the nonlinear magnets to virgin caps: the
  demagnetisation belongs to the previous value.
- The anisotropic J_s curve energy weighs each axis by B_c^2 / |B|^2: an approximation.

## magnetostatics_3d, both meshes (solver3d.py, solver_fem3d.py, magnet_newton3d.py, coils3d.py)
- Currents enter only through `coil`: a free J has no T without a solve.
- W = I Lambda / 2 holds to the CG residual only when every held cell is at 0. A ring, ideal iron at a potential or a
  symmetry face add a boundary term. `field_energy` and `coil_results` read the same `_flow_totals`: keep them
  on the same face sets.
- Tensor: a new way to hold cells calls `_release_corner_anchor` BEFORE holding, else the next assembly may clear a
  user-held corner cell. Tetrahedra re-set their constraints at each full assembly and need no such order.
- Tensor: face-flow and B reads between an assembly and its solve raise (`_assembled_unsolved`).
- Tensor device memory: post-processing works on one component at a time beside the accumulators, and coil T per
  ampere lives on the HOST. A new field or total keeps both: a 3-tuple of window components was the old peak.
- Tensor: a staircased high-mu body has an excess polarizability of first order in h (mu_r 1000 sphere: +6 % core
  field at a / 10, +3 % at a / 20). Compare it only after Richardson extrapolation.
- Tetrahedra: `flux_sampler` (pointwise B, read by charged_particle_tracing) is rebuilt from `_flux_drive`, recorded
  with the solve: coil currents are live, so a restored snapshot must not read the current ones. A new B term joins
  `_chunk_flux`, and `_build_flux_sampler` too unless it is constant per element.
- Tetrahedra with any magnet_coercivity > 0 run Newton for the whole physics, saturating iron included;
  nonlinear_method and its relaxation then do nothing. K0 keeps mu_r = 1 in nonlinear elements, never 0: they must
  stay in `system.active`.
- After that Newton the operator left behind is a tangent without a name: whoever needs an operator assembles its own
  (`_frozen_magnets` of inductance_matrix). Shown fields read the magnets through `_solved_magnet`, never `_magnet`,
  whose caps are already the next solve's.
- Lorentz totals and force density read only the coils' own J. Unmeasured: cuDSS with saturation refactorises 15 to
  50 times, so plan reuse is the gain; test 'mixed' factors on an iron core before trusting them at mu contrasts of
  1e3 to 1e5.
- A volume read samples 96 points along the longest side whatever the mesh: a slender box makes a self-test cheap, a
  coarser mesh does not.

## Body force and torque (body_force.py; shared feature: model.definition_force)
- Reader order: a solver's `host_stress_fields()` first (host element means, no device copy per step), else
  `magnetoelastic.stress_fields`. The stress is taken beside the body, so magnets, held iron and nonlinear materials
  need no special case. The coils' Lorentz totals (`<coil>_force_*`) are a separate path.
- Planar totals are per unit depth in every type: the thickness setting does not scale them.
- A body directly on other iron without a gap reads that iron's stress, so it feels no pull.
- Parts beside a thin_gap are drawn touching: the stress comes from `thin_layers.gap_stress_faces`, which reads the
  lists of `_GAP_LISTS`; a solver that keeps its gaps elsewhere raises there. A body on a BEM exterior face reads
  `exterior_stress_faces`; the force DENSITY of the couplings has no such path and refuses (`refuse_exterior_bodies`).
- H types: the element fields read 0 in AND beyond an infinite-element layer, so `h_formulation.refuse_hidden_surfaces`
  (AC twins: `check_stress_surface`) must refuse a surface that reads hidden elements. A new reader of H element
  fields beside the layer needs the same check. H types are no MagneticStressSolver.
- Transient rotors: `rotor_frame()` turns a body made only of rotor elements to the lab frame, one outside it is read
  as is, a mixed one is refused.
- At a sector cut only the torque about the rotation axis and the axial force survive the join of the copies.
- Self-tests: a 3D external_field holds phi_m on every window face, so magnetostatics_3d cannot carry the 2D layout
  of a plate across a normal field; the H types hold H_t, so their cases run the field along the plates. A torque
  must be read on an air circle around the body: at the outline the element means err by ~h kappa. Cases and
  tolerances: comments of `selftests_body_force.py`.

## Triangles: magnetostatics and shared 2D parts (system_fem.py, solver_fem.py)
- The unknown is A itself (planar A_z, axisymmetric A_phi), NOT psi: P1 cannot hold psi = B r^2 / 2, and the psi form is
  singular on axis elements. H = diag(nu_xx, nu_yy) B: no xx / yy swap, unlike the tensor grid.
- Energy, residual and tangent share one quadrature (`blocks`). A rule change keeps all three on it, else Newton loses
  its quadratic rate (magnet_fem_tangent_check).
- B-H kinks (every Newton solver, 2D and 3D): `saturation.KINK_BAND` gives points next to a node the stiffer slope,
  else round-off splits one uniform field across the kink and Newton finds no descent. Open: from just below a node
  whose slope ratio exceeds ~128 the line search still runs out of halvings.
- Held elements have B = H = w_mag = 0 (`active_elements`), but the nodal display averages include them (triangles:
  the drawing only).
- The Session refuses max / min over mirror images on triangles: self-tests read scalars with operation 'expression'
  (`selftests._scalar_value`) and fields 'at' points.
- cuDSS: one factor and ONE solve per Newton step on a fixed pattern per constraint set (`_to_csr` keeps explicit
  zeros). Plan reuse pays above ~2e5 dofs. Double only: cond ~ mu_r / h^2 is past float32 at mu contrasts of 1e3.
- Not covered by self-tests: a same-mesh Lorentz force, axisymmetric remanence (A_phi of an axial magnet has a 1 / r
  part, not in P2), axisymmetric held regions. Planar held regions are checked only by the example
  `multiphysics/analytic_tem_line_lc_product`.

## Periodic / sector conditions (periodic.py; every element-mesh type)
Shared by all types:
- Condition, Params, shared validation and apply live in `model.definition_periodic`; `periodic.py` holds only the
  magnetic hooks. A rule every type needs goes there. Param names are model JSON.
- Order at create: mirror faces, then `apply_periodic_conditions`, then coils and conductors
  (`MirrorTotals._register_periodic` refuses another order).
- Ties are eliminated, x = P y. Loads, border and circuit columns are restricted (P^T), solutions prolonged (P), Newton
  starts from the masters, residual norms run on reduced rows. Sizes are `matrix_free.shape[0]` / `_n_unknowns`.
- Totals count `window_mirror_factor` = mirror images x `sector_factor`. A coil off the cuts is ONE copy; a coil that
  reaches a cut joins all copies. Displays and derived values show the window only.
- What reaches a cut is judged by shape in validation (`object_contact`, `cut_contact`, `image_mismatch`: True error,
  None warning) and by mesh faces in the build, never by `bounding_box` / `z_extent` alone: prism ends can be
  infinite and difference boxes are not tight. A body tangent to the cut does not reach it, except a 3D coil, whose T
  may not touch a cut even at a node.
- A term that leaves elements out of the solve (as an impedance conductor) must hold image faces on both cuts
  (`_check_excluded_periodic`): a held member fixes its whole tie class, so a one-sided contact would put a perfect
  conductor patch into the air of the other cut.
- Meshes: neither mesher pairs faces under a rotation. A quarter turn needs matching sampling on both faces and a half
  turn a mirrored mesh (mesh mirror_x / mirror_y; a Kuhn box is not mirrored); unmatched points raise.
- Antiperiodic dofs on a rotation axis or at the corner of two antiperiodic pairs form zero classes. magnetostatics_3d
  needs no anchor when antiperiodic, still one when periodic.
- An external field is refused in the A types, whose A holds the cut. The H types admit one that is its own image.
- Refused at build in both orders: beside infinite elements (except magnetic_fields_transient_3d,
  `periodic_layers = True`), beside thin layers / gaps / impedance boundaries on triangles, the 3D coil
  impedance matrix. Lifting one means wiring the solve numbering of both features through every load, matrix and
  prolongation of the solver.
Per type:
- magnetic_fields_transient: `_periodic_ties` are the ties, `_periodic` is the PeriodicSteadyState of the harmonic
  balance. Never reuse one name for the other.
- 3D Nedelec: edge dofs tie with sign x orientation, and the cut faces become natural first.
- magnetic_fields_transient_3d: every free-set vector goes through `_solve_vector`, every operator through `_reduced`,
  states back through `_prolong`; sizes are never `self._free.size`.
- Both 3D A types: `NedelecMagnetics3D._tie_classes` is the one builder, called again after every dof split.
  `_periodic_pairs` hold mesh EDGES at either degree, never dof ids. At degree 2 rows of P can hold two entries: use
  `_restrict` / `_prolong` / `reduction.reduce` (AC 3D: `_eliminate`), never `column` / `sign`.
- Transient 3D: a layer may sit beside the cut if its stretch commutes with the symmetry (`_check_layer_periodic`).
  Both 3D A types: a moving region reaching a cut must satisfy v(T x) = R v(x)
  (`motion3d.refuse_unrepeated_motion`). Lorentz force, motion power and axis torque at a prescribed speed stay per
  drawn window; a dynamic mover counts its copies (`joined_copies`).
- magnetic_fields_h_transient reduces over ALL dofs, magnetic_fields_h_transient_3d over the FREE set only (`_bind_held`
  first holds every class with a held member). In both every factor solve goes through `_solve`, never
  `self._factor.solve`. The solvers have no MirrorTotals: `sector_factor` / `periodic_faces` are their own.
- H types: a component of the applied field that no held edge carries enters as the load of the E jump on a
  translation cut (`h_common._bind_cut_drive`): the ties alone would force E periodic and drop it silently. Several
  bodies along that jump each need zero net current (`_through_bodies`), else the loss depends on where the cell is
  cut.
- H types refuse a transport current beside a cut: the held line-current profile would need the infinite row of
  copies. In 3D a closed ring off the cuts may be driven (`_h_condition_issues` lists those types: add a new one).
- Self-tests copy the sector mesh by the symmetry. Material arrays are float32, so copied remanence must be turned
  exactly (snapped quarter or half turns). A copied P2 element keeps its local dof order only while the copy stays
  ccw.

## Time-harmonic A types, shared (solver_ac.py, solver_ac_fem.py, solver_ac_fem3d.py, circuit.py, ac_nonlinear.py)
- exp(+j omega t), PEAK phasors. The operator is complex symmetric, not Hermitian: LDL^T, never Cholesky. With a moving
  conductor it is a general LU: use the symmetry only while `self._factor.symmetric`.
- Never rebuild H from mu_dc: H = nu B with the solve's own nu (`magnetic_stress_fields`). Every reader of the host nu
  adds the off-diagonal part too (`nu_xy` on triangles, `nu_cross` in 3D; None without a bias or a litz winding).
- Losses use the real `sigma_eddy`; currents use `admittivity(omega)` / `conduction`, which also hold the displacement
  and the London term. A new eddy reader must pick the right one.
- The resistive loss of stranded coils is in no loss field: scalar winding_loss, and `add_winding_loss(out)` adds its
  density for the heat couplings. With harmonic_losses q_eddy and eddy_loss hold it: the method then adds nothing and
  the scalar is absent. The transients keep it per coil (`coil.heat`) beside the loss window, so that a coupling can
  leave it out; R_dc and `loss_density` are bound together at every build (sigma_dc of T).
- Circuit ports on triangles go through a mutable `CircuitDevice`, since the coil region stays frozen; in 3D the coil
  and conductor objects are the ports themselves. The tensor grid refuses drive 'circuit'.
- TUNED_AT capacitors (`circuit.tune_circuit`, rules in definition_tuning): the values survive `set_frequency` only. Every
  other change of the operator after a solve calls `circuit.forget_tuning()` where it sets `_host_dirty`.
- Real kept-factor reuse (`circuit.RecycledFactor(real=True, reuse_tolerance=...)`; opt-in, used by the H solvers, the
  A transients' Newton, the 2D A transient's linear operator changes and potential's ferroelectric Newton): the rules
  are in the class docstring. Newton callers take `newton_reuse_tolerance(nonlinear_tolerance)`, never a fixed rtol:
  else a tight Newton tolerance is never met or a loose one wastes iterations. `kept_factor_newton_work` mirrors the
  rule for the estimators: change both together. cuDSS factors are not recyclable, so the estimators' reuse branch
  applies only off cuDSS.
- complex64 'mixed' is doubtful at mu contrasts of 1e3 to 1e5 with circuit rows: the host back ends are double only.
- effective_curve: no harmonic balance, energy and losses are the fundamental's. The tensor solver overrides
  `add_bh_curve` and replaces the inherited `picard`: MagneticPhysics' saturation loop never runs there.
- small_signal: `bind_bias` is the ONLY reader of the bias, never apply / create: the stationary study solves the bias
  group first (`study._solve_biased_stationary`). `_check_bias` raises when the bias was solved again after the bind.
- Memory estimates leave out circuit border entries, assembly, post-processing and GMRES (uncalibrated).

## magnetic_fields_ac (solver_ac.py, ac_operator.py, solver_ac_fem.py)
- Tensor: the complex face conductance is the series mean of complex c, so K(Re nu) + j K(Im nu) is wrong at
  interfaces and not used.
- Tensor: the real DiffusionSystem is assembled only for its checks and drops its A_solve. A new reader of the real
  assembly keeps A_solve and moves it back in `_assembly_only_system_estimate`.
- Triangles: MagneticACFEMPhysics is no MagneticFEMPhysics subclass; its `MagneticFEMSystem` serves dofs, blocks and
  constraints only and is never factorised.
- Triangles: load, mass, circuit rows and losses stay on one quadrature rule: that makes the circuit row and the
  Poynting identity exact to round-off. The kept curl matrix keys on nu_xy too.
- A solid conductor touching the axis raises at build (int sigma / r dA diverges); validation cannot see it.
- The run-time counts `_FEM_*` in definition_ac count the numpy passes of `_solve` / `_publish`: change them with that
  code.
- Induction heat and Lorentz force read `magnetic.fields` on the same mesh; reads across meshes are not covered.

## magnetic_fields_ac_3d (solver_ac_fem3d.py, definition_ac3d.py)
- Shared with the transient 3D solver: `nedelec_common3d.NedelecMagnetics3D` (space, faces, conductors, coil load,
  layers, mirror factors). Change a helper there, not in one solver.
- Gauge: every load must stay orthogonal to gradients (coil: int T . curl W, never int J . W of a projected J), else
  the regularised solve amplifies the gradient part by 1 / alpha. The energy excludes the gauge term, so W = L I^2 / 4
  holds to ~alpha. Iron makes the term relatively larger (~gauge_regularization x mu_r): iron self-tests use 1e-9.
- Affine elements only: a curved mesh raises in prepare.
- Frequency sweeps keep the frequency-independent parts (`_OperatorParts`). A new frequency-dependent volume term joins
  `masses` with its own kind, a new input of K or M joins the keys; never read a value only at the first build.
- Drive values belong to the UNFOLDED device (coils and solid conductors), unlike the 2D types, whose solid-coil
  current is the drawn part's. Totals are drawn-part values inside and multiplied by `window_mirror_factor` only in
  `scalars()`: a new total or energy goes the same way.
- A mirror plane declared by another physics takes the sign of THIS physics' face kind there (perfect magnetic
  conductor +1, insulation -1, magnetic_field refused). A conductor reaching an odd plane without a terminal there, a
  terminal on an even plane and both terminals on planes raise.
- Solid conductors (3D transient too): the terminals `plus_face` / `minus_face` are window sides, and the conductor's
  faces there must be magnetic insulation (n x A = 0, the electrode); `_terminal_faces` raises.
- The conductor's `dc_resistance` reads `dc_conductance`, never `conductance`, which is complex with the displacement
  current.
- `lorentz_force_density` may read only what solution_state keeps.

## Prescribed motion in the harmonic types (motion2d.py, motion3d.py, definition_motion*.py)
- 3D: every reader of the conduction current goes through `_driving_field` (E + v x B): J, q_eddy, Lorentz force. The
  displacement current, electric energy and terminal quantities keep the lab E.
- 3D: a new thing that `_check_motion` reads joins the `_MotionBinding` key or its `holds`: a sweep otherwise neither
  reassembles nor rechecks it.
- Re(V I*) / 2 of the drives = eddy_loss + magnetic_loss + mechanical_power holds exactly on the post-processing rule;
  the streamline term is in none of them. mechanical_power counts `window_mirror_factor`.
- The Peclet number uses the initial permeability. small_signal and mu_dc_loss beside motion are only warned about:
  the bias holds no motional currents.

## Displacement current (displacement.py; magnetic_fields_ac(_3d), both A transients)
- Off by default; then no field operator reads eps_dc, except winding_capacitance in AC 3D.
- 2D: it flows in every eddy element, vacuum included (the wave equation in a closed window: outer faces reflect,
  nothing radiates), but not in stranded coils, laminated cores, held regions, impedance conductors or an
  infinite-element layer.
- 3D ('conductors', and the transient type always): only on axes with sigma_eddy > 0. In insulators only the gauge
  fixes A, and -omega^2 eps M would make the operator singular near omega^2 eps0 = alpha; eps_dc != 1 there raises.
- AC 3D 'everywhere' (`displaced_everywhere`): no gauge term. Every solve goes through `_solve_system`: a GMRES re-solve
  would hide the error of the gradient part. E is read through `_electric_field`, never `_conductor_of`: a conductor's
  potential reaches one element layer beyond it. No source may end inside an insulator.
- V I* / 2 = eddy_loss + 2 j omega (energy - electric_energy) + magnetic loss.
- Time domain: the state is (A_n, A_n-1, R_n, R_n-1). R_n-1 is pushed in lockstep with A_n-1 at every accept, cleared
  with it (reset, dof split) and kept in solution_state. A step attempt never touches them. J includes the displacement
  current; q_eddy, losses, Lorentz force and the 3D J probes stay conduction only.
- Time domain refuses solid conductors, moving conductors, a moving band / sliding interface and the periodic steady
  state: none of them has or moves a rate state.
- The property eps_dc is shared with electrostatics: every physics declares it through
  `definition_helpers.static_permittivity_param`; magnetic never imports physics.potential.

## London superconductors (london.py, definition_london.py; magnetic_fields_ac on triangles, magnetic_fields_ac_3d)
- `energy` stays the magnetic energy: L |I|^2 / 4 = energy + kinetic_energy. A thin layer's a^H K a holds both parts;
  `_publish` subtracts `kinetic_blocks`.
- `kinetic_inductance` exists only after `impedance_matrix`; it follows Z's mirror rule, not window_mirror_factor.
- An open strip is a solid coil of current 0; a body without a coil carries the zero-fluxoid current that closes at
  infinity. A film with a drive must be a meshed solid coil: a thin_layer takes none.
- 3D: a solid_conductor's phi0 is bound with S x BINDING_TIME for a conductivity (any phi0 with the terminal values
  gives the same solution); its dc_resistance is 0, nan if partly normal.
- No relation to `superconductor.py` (`sc_*`: the E-J power law of the H types).

## Time stepping, both A transients (solver_transient_fem.py, solver_transient_fem3d.py, operator_cache.py)
- A step is `_attempt` (solves, touches no committed state), then `_accept` or `_discard`. Whatever a step commits goes
  into `_accept`, never into the solve path: beside a circuit an attempt may be thrown away. `_seed_rest` must stay
  repeatable.
- Without an external circuit one step() is one attempt; a failure raises. With one, `_circuit_steps` (3D: `_sub_steps`)
  drives sub-steps (`core.sub_steps.SubStepLoop`): field and circuit share dt and dt_previous, and `_attempt` refuses a
  stage whose c differs from the field's c0 / dt. History rows grow per sub-step, probes sample at the runner's step
  ends.
- `_controller` is None after reset_records / restore_solution: the next step restarts by backward Euler, bitwise.
- The operator cache is keyed on the scale KEY of c0 / dt (`scale_key`), so a landing dt a few ulps off reuses its
  operator. `_build_linear` (3D: `_build`) drops the cache and calls `operator_changed()` without a key. A linear solve
  sets the operator BEFORE its load, since a kept entry brings its own operator. Revisions come from `_revision_count`
  only.
- Energy bookkeeping (energy_balance_error) is exact up to the solve residual because dA . R(A_n+1) = 0 on the free
  rows. A new term keeps it exact: the rest state seeds the `_last_*` values, held values enter through the held-row
  residual, and every term uses the accepted sub-step's own dt, scale and history. The mechanical side (kinetic +
  friction + load) is NOT exactly the rotor work: backward Euler damps the swing.
- Rounding floor of the Newton residual (`_residual_norm`): it sums the size of every cancelling term, with |B| / mu0
  on Jiles-Atherton elements. A floor from loads alone fails the line search where the drive passes 0.
- The line search keeps the circuit currents frozen; the outer Newton also waits until they settle. No descent or no
  convergence raises: never return the last iterate.
- The heat port `take_loss_power` restarts its window at every call: one reader per physics.

## magnetic_fields_transient (solver_transient_fem.py, definition_transient.py; triangles)
- Every element pass loops over the `self._weights` points: planar one per element, axisymmetric six. Element arrays
  are over `active` = `_solved_elements()` (window minus band, impedance conductors and infinite layer).
- A layer or BEM exterior carries the reduced field beside an external field: a new term reads A there through
  `_layer_values`, never `values`.
- Jiles-Atherton: B in, H out. `evaluate` never mutates, `accept(trial)` commits after convergence. Explicit
  sub-increments are never coarsened: more than MAX_SUBSTEPS raises. Its arrays may not change after the first step.
- Eddy currents outside solid conductors and windings carry no electric potential: conductors are joined at infinity.
- Core loss (`core_loss.py`, all four A types with eddy currents) is a post-process without feedback. A changed formula
  goes into both the time-domain (`_close`) and the phasor path (`harmonic_densities`). The phasor path takes the
  components of B, never a peak |B|: a rotating field has another loss than an alternating one of the same peak.
  A core that also has sigma_dc or Jiles-Atherton resolves that loss too, so the heat coupling counts it twice. The 3D
  direction grid needs an even azimuth count, and `_diameter_3d` changes with it. Readers take the solver's
  `core_losses`, never a getattr default.
- Estimates: the run-time constants in definition_transient (_EVALUATION_*, _TANGENT_*, _SOLVE_*, _STEP_*, _BAND_*,
  _JA_*, ...) count the passes and numpy calls of the solver, hysteresis and band: change them with that code
  (_TURNED_ANGLE_SOLVES equals the solver's constant). The item 'external circuit sub-steps' stays last: it reads the
  combined per-step ops; its two constants are uncalibrated guesses.

## Moving band, 2D (moving_band.py, band_travel.py, periodic_band.py)
- Rotor fields, probes, loops and B / H are in the ROTOR frame: the rotor mesh never turns.
- The band matrices of all angles share their index arrays: never sort or edit them in place. Band energies come from
  the Fourier amplitudes (`energy_of`), not from the matrix.
- Linear model, `CondensedBand`: while `_condensed` is set, `_matrix_free` is None; solve through `circuit_solve` /
  `_operator_solution`. It remembers the last right-hand side by identity: never write into one it solved. The first
  angles overwrite entries located by NaN placeholders (`_turned_operator`): nothing may drop or combine them. A new
  c0 / dt or new linear data call `_forget_turning`.
- Dynamic rotor: `_solve_motion` is a secant on the end angle. Do not replace it by the fixed point: that diverges once
  dt^2 k / J > 1 or dt c / J > 1.
- Sector band: add the periodic condition BEFORE the band. Index amplitudes through `amplitude_count // 2`, never
  `2 N + 1` or `[-1]` (the mean term exists only when periodic). Circle dofs reach the reduced unknowns through
  `_band_unknowns`, never `self._free`.
- Totals: the block, `energy_of` and `_band_energy` are per drawn window; `torque_of`, `mechanical_work`, J, b and
  T_load are the whole machine's.
- Linear band: solver and base class work in the PHASE theta = k X (`theta`, `speed`, `torque`, `inertia`,
  `angle_tolerance`). For metres and newtons read `position`, `reported_torque`, `scalars()` and the series. `copies`
  is the number of drawn windows in a Fourier period, NOT in the machine: totals use `whole_copies`. New readers go
  through `series_names`, `edges_name`, `band.linear`, or refuse the linear band.
- Cylindrical band: callers hand over `self.depth`, never `self.thickness`: blocks and energies are per radian. The mean
  amplitude is A r / sqrt(r1 r2), not the mean of A: read it only through the band. Ring totals sit in the z slot
  of `to_lab`. A plunger face closing on a fixed face along the axis is outside this element.
- Travel stops and return spring (`BandTravel`, also of the 3D rotors and movers): the accepted `TravelStep` changes
  state only in `band.commit`; its speed is NOT (theta_n+1 - theta_n) / dt. Contact is derived from (theta, speed),
  there is no flag, so theta on a stop is the stop's value bitwise. theta(T_em) must stay continuous within
  angle_tolerance: that sets the rest rule of small rebounds. `has_travel` decides alike for solver keywords and
  scalar names.

## Moving conductors, 2D transient (motion2d.py, definition_motion2d.py)
- Eulerian: the mesh stays, so a conductor must be invariant under its motion. `motion2d` holds the whole model; the
  solvers only call `bind_region`, `motion_terms`, `still_parts`, `part_forces`, `record_outputs`, `region_scalars`.
- `record_outputs` clears with `clear_outputs`, never `clear`: the cumulative `work` survives steps.
- A still region (speed 0) has no motion term and keeps the factor symmetric, but still reports its loss, force and
  torque: a locked-rotor point of a sweep must not read 0. `definition_motion2d.motion_term_features` mirrors that
  test for the LU estimate.
- The motion rule (planar degree 2, not the solver's one point) carries C, J and loss alike: the balance closes
  exactly only then. J_z and q_eddy include the motional part.
- Self-tests: a moving region on both mirror planes of one axis is refused, so a 1D moving slice needs
  perfect_magnetic_conductor faces. magnetic_fields_ac has none: only the spinning-rod AC example checks its motion.

## Periodic steady state, shared (periodic_fem.py, harmonic_balance.py, periodic_circuit.py, periodic_hysteresis.py)
The 2D solver and the driver of both. Method, unknowns, magnets, circuits: header of periodic_fem.py. Why harmonic
balance, not time-periodic FEM or shooting: 10 to 20 orders instead of hundreds of steps per period, and a linear
model decouples per order.
- Memory is one factor per kept order, each with the dense trace block of a BEM exterior, all on the device with cuDSS.
- Per-order operators are summed by `pattern_sum`, never chained `+`: a value-dependent pattern makes every back end
  plan again. No pencil: K itself, the surface terms and the border differ per order.
- The nonlinearity is the transient solver's own `_constitutive` at each time sample: a single-valued law added there
  works here. Beside Jiles-Atherton call `PeriodicSteadyState._constitutive(values, loop)`, never the solver's: its own
  state is at rest and would answer with a first magnetisation.
- `PeriodicLoops` integrates the Jiles-Atherton law again in He (the explicit increments drift and never close a biased
  loop): a change of the law goes into both.
- Magnet caps are solved inside the Newton loop. Do not turn that into passes at frozen caps with a commit between them:
  a cap never rises again, so what an unconverged cycle loses stays lost. Pass the iterate's caps as `magnet_caps=`.
- `solve_periodic_steady_state` keeps the caps of earlier solves over its own `reset_records`; an explicit
  reset_records or a new build makes them virgin.
- Surface terms (`_surface_blocks`) are the exact per-order admittances, not the transient's low-order blocks: a run
  matches magnetic_fields_ac, not a time-dependent run with thick sheets. `_surface_parts` follows the order of
  `_layers`: change both together.
- Open boundary beside an external field: every sample passes its lift to `_constitutive(lift=)`; the solver's default
  is the committed one. The lift comes from the spectrum, never from `external.factor(t)`, which holds the start ramp.
- Circuit with D / S / M / Q / J: the circuit unknowns are port emfs, not node values. Read currents through
  `_state_currents(state)`; `_port_currents` and `_circuit_schur` belong to the linear circuit. A `CircuitPeriod`
  belongs to the time grid it was solved on. Ideal edges are left-continuous: read sources at `samples`, switch states
  inside the interval.
- The per-order factors (`port_impedances`) are set up before the first circuit solve: `_close_ports` closes the circuit
  on the impedance of the highest order.
- `select_sample` copies the q_eddy / J_z formulas of `_finish_step`: keep both in step. In 3D it calls the time steps'
  `_publish(0.0)`: per-step accumulators there must stay proportional to dt.
- After a periodic solve `step` raises until `reset_records`.
- A solver built for this study (`periodic_study=True`) has none of the time-stepping fits: `coil.skin`, `term.fit` and
  the surface states are None. Code that reads them stays off this path or tests for None.
- Moving band: the angle-mean block joins K in BOTH `_bind_operators` and `_factorize`; only the turning rest goes
  through `band.force`. `_precondition` (Woodbury) wraps `_base_precondition` (per-order factors): keep the names
  apart. An odd shift m needs every order. `_publish_band` clears the band's series and records the solved period.
- Scalars are period means; energy_balance_error measures truncation, so the remedy is highest_order.
- Incommensurate tones are refused: there is no multi-time harmonic balance.

## Periodic steady state, 3D (periodic_fem3d.py, periodic_scope3d.py, definition_periodic3d.py)
- `PeriodicSteadyState3D` subclasses the 2D driver: a change there reaches 3D, and a new driver attribute needs its off
  value in `_bind_drives`. The solver attribute is `_steady_state`: `_periodic` holds the periodic ties.
- Refusals are one table, `PERIODIC_3D_REFUSALS`, read by validation and by the build. An extension drops its entry
  there and in the study's description.
- Never copy a border line between the classes: in 3D the conductor coupling has the opposite sign to 2D.
- Everything is the DRAWN part's; only ports, drives, `_signal_harmonics` and `scalars` see current_factor /
  voltage_factor. The port arrays use the factors of the solver's `circuit_ports`: change both together.
- The 3D `_prolong` multiplies by P (degree 2 has two entries per row); the 2D column / sign form is wrong there.
- `replace()` of a state loses `rest_weight`, which is no dataclass field.
- Read element fields through `_flux_means`: in an infinite-element layer beside an external field they are the reduced
  ones. Every solve on a factor goes through `_factor_solve`, which pads the rows of a BEM exterior; never call
  `factor.solve_host` directly.
- Hysteresis and magnets reach the time steps' passes through stand-ins that `_laws(loop)` puts in for one instant:
  every constitutive call beside ja_ms belongs inside it. `_LoopPoints` keeps the interface of `HysteresisPoints3D`,
  `_RecoilLaw` that of `MagnetLaw.evaluate`.
- Core loss reads B on `core_loss_samples` points, not on the transform's grid (16 samples in a linear model). The time
  steps' `_publish` must skip `accept` at dt 0.
- No anchor at dc: the gauge mass holds A. A solid conductor whose terminals no insulation face joins has no return
  path: `_check_return_path` refuses it after the solve.

## magnetic_fields_transient_3d (solver_transient_fem3d.py, definition_transient3d.py, transient_points3d.py)
Shares `NedelecMagnetics3D`, unfolded drives and totals rules with magnetic_fields_ac_3d (that section), steps and cache
with "Time stepping, both A transients".
- A new single-valued law goes into `constitutive_points` / `_points`, not into Newton.
- The step measure of Newton is the change of B at the rule points, never of A: the gradient part of A hangs on the
  gauge alone and moves by ~cond x eps at every solve (4e-3 measured at gauge 1e-9).
- Gauge against round-off: cond x eps (`_gauge_condition`) near 1 makes a tight Newton tolerance unreachable. A smaller
  gauge for a cleaner identity is safe only while it stays well below 1. Self-tests use 1e-9 where an identity is
  checked to 1e-5; one Jiles-Atherton slab on quadratic elements needs 1e-7.
- Kept-factor reuse of the Newton tangents on the gauged operator is UNMEASURED: compare the `work_counters` with reuse
  on and off before trusting the estimators' kept_factor_newton_work here.
- Voltage-driven coils are a Schur complement inside `circuit_solve`, nested in the circuit's own.
- A conductor touching an insulation face that holds an external field sees a prescribed tangential E: keep
  conductors off those faces.
- Step kernels (`transient_points3d.step_kernels`) exist as numba and numpy twins: change both together. The estimate
  constants `_STEP_*`, `_FIELD_*`, `_LAW_*`, `_NEWTON_*`, `_TANGENT_*`, `_OPERATOR_PASSES` count those kernels and
  Newton.
- Energy balance: matrices and post-processing share tetrahedron_rule(2 x order). A new energy term enters the step
  equation dotted with dA and one named total. `_energies` are drawn-window values; `scalars()` multiplies them. Core
  loss totals are unfolded already, so `scalars()` adds no factor there.
- Core loss is refused on moving conductors (Eulerian: B there is not the iron's waveform), allowed on a sliding rotor.
- q_core goes through magnetic_heat_core_loss, never into the loss window of `take_loss_power`.
- The AC and transient coil self-tests share `selftests_ac_fem3d._coil_spec`: keep the coil's boxes on even cells.

## Jiles-Atherton hysteresis (hysteresis.py, vector_hysteresis.py, hysteresis3d.py)
- Every pass is a trial (`begin`, `evaluate`); only the converged pass is committed. `accept_rows` builds new arrays,
  never in place: solution_state holds the state by reference.
- Sub-increments are full size plus one remainder. Never split a change evenly over a count: H(B) then jumps where the
  count changes, and a step whose solution falls into the jump has no root.
- Each model exists twice, numpy and numba ('magnetic.jiles_atherton', 'magnetic.vector_jiles_atherton'): change both.
  The periodic steady state holds the law a third time (`PeriodicLoops`).
- 3D: the first pass of a step takes `reversible_slope`, the stiffer side of the kink at the accepted B: the old
  direction's soft slope overshoots a reversal. Newton globalises by the residual norm, not by the energy: the
  trapezoid energy matches H(B) only to the sub-increment size and Armijo stalls.
- A new law with a remanence joins the round-off terms: `_remanent_curl_mass` in the residual floor and
  ENERGY_ROUNDING in the Armijo slack. Where the applied field passes 0 a purely relative test cannot pass.
- The vector tangent is symmetrised, so Newton converges linearly there (~8 passes per step). Across the direction the
  explicit increments are unstable in saturation and `_slopes` limits them: keep any change of the irreversible law
  stable across the direction (the oblique uniaxial self-test catches it).
- Compare two implementations over a few saturated sub-increments only: round-off grows ~7 x per increment there.
- ja_alpha ja_ms / 3 >= ja_a (a folded anhysteretic curve) is an overridable refusal.

## Moving conductors, 3D (motion3d.py, definition_motion3d.py)
- Eulerian: the conductor must be invariant under its motion. `refuse_variant_region` checks that with an element layer
  of tolerance and not the distribution of sigma or mu inside. When changing INVARIANCE_ANGLES keep one off every
  multiple of 2 pi / k for small k, else a k-fold rotor passes. check_invariance off is for a low-Rm snapshot.
- The streamline term (`_upwind_data`) is an artificial reluctivity across v, not SUPG. A new operator path must add
  it to the operator, the lift product and the bookkeeping. No closed form checks its solved effect at Pe >~ 1.
- Dynamic motion (`_spin_step`; "spin" names mean translations too): build checks take the unit-speed copy `sweep`,
  never `region`, which may start from rest and would pass them all. A rebuild puts `region.speed` back to the
  committed speed, so `_attempt` builds before it sets the trial speed.
- `region.copies` (1 for a prescribed region) counts the periodic copies that move as one body. Never use
  `window_mirror_factor` there: it counts planes and cuts the region does not reach. mechanical_power and _energy count
  every copy, `<region>_force_x` .. `_torque_z` only the drawn window.
- A new speed-dependent operator term also joins `_bind_lift_stiffness`: the held lift is multiplied with the operator
  outside the solve.
- The trial speed is in the operator but not in the cache key, so `_caches_operators` is False: a keyed operator would
  hand the circuit the port responses of another speed.
- No solved case runs the rotation refusal: `magnetic_transient_3d_invariance_refusal` checks it at function level.
  A changed test motion or tolerance must keep its square bar refused in rotation and passed along its length.

## Sliding interfaces, 3D (sliding3d.py, linear_sliding3d.py, definition_sliding3d.py, definition_linear_sliding3d.py)
- The rotor is Lagrangian: its element fields, probes and Lorentz density stay at the drawn place in rotor axes; only
  scalar totals are turned to the lab. Every element touching the surface must be linear air.
- `theta` is the true angle, `whole` the mesh position: never derive one from the other (`locked` may take the nearest).
  Both are set only by `commit` from `_slide_pending`; `rotation`, `to_lab`, `slot_of`, `field_angle` read the
  committed position, never a time.
- Ties: the free set and the reduced size are the same at every position, so start values and history carry over. With
  'interpolated' never read the reduction's `column` / `sign` as +-1. Never replace the exact cuts of
  `CylinderTrace` by a quadrature: gradients would no longer map to gradients. A changed degree-2 basis or slot
  order (`fem.elements3d`, `dofs3d`) changes `_QUADRATIC_TRACES` too.
- Torque comes from `_slide_torque` only, the one place that picks it per coupling. `torque_at` (stress) reads the two
  noisy element layers of an interpolated surface, as do element-stress features on surfaces inside them. With
  'matching', torque x speed and `<name>_power` agree only to the discretisation error.
- Operators, reductions and port responses are keyed (c0 / dt, position): a new cached port quantity takes that key.
  Memory grows with the number of positions. The restart operators are evicted first (`_recurring_operator`): a plain
  LRU over a full cycle would miss at every position.
- External circuit beside a turning rotor: exactly one sub-step per time_step (a prescribed rotor at 0 rpm, `turning`
  False, sub-steps freely). Never sub-step with the rotor held at the nearest position: the flux change of the turn
  would fall into one sub-step, a voltage pulse ~ d(lambda) / dt_sub.
- Dynamic rotor: an integer search for the position nearest theta (`_turning_step`), each trial a full `_attempt` that
  is discarded unless it is the last. No adaptive dt: it cannot land on step ends and is unbounded at standstill.
- With end stops the search stays on `reachable()`, which also sizes the operator cache and the estimates.
- Coils: a drive field T that reaches the other side is moved by a discrete gradient (`drive_off_side`). A z-axis coil
  around the rotor needs insulation on the z faces, not natural ones.
- Model meshes for 'matching': only swept tetrahedra with `MeshSpec.polar_segments`; Kuhn cubes, the free swept
  footprint and gmsh do not repeat under the pitch. A periodic sector about the axis is for scripts only.
- Linear interface: a subclass on a travel coordinate that keeps the names `theta`, `omega`, `torque`. What depends on
  the kind of motion is a hook at the top of `SlidingInterface3D`: never test the class in the solver, add a hook.
  Rules for both features (`SLIDING_FEATURES`) belong in definition_sliding3d.
- Linear, 'matching': builtin Kuhn boxes with equal cells along the travel, or a sweep along z with equal layers.

## Infinite elements (infinite_elements.py; map: fem/infinite_elements.py)
Covered types: module header. Rules for every solver:
- The layer is source-free linear air. Every solver refuses anything else at build, never silently. mu_dc within
  `materials.NEAR_VACUUM` of 1 only warns. A sigma in the layer is refused everywhere; overridden, 2D AC computes it
  (final in a coil or beside an external field), the 2D A transient and the H types ignore it. In AC 3D and the 3D A
  transient the refusal is final, since the eddy mass there is unmapped.
- External field: the unknown is the total potential inside and the reduced one in the layer. Never apply the uniform
  field on the layer itself: the integral over the stretched exterior diverges. Its centre must lie on every mirror
  plane.
- Natural faces beside an external field and a layer (each solver raises on its own; a new one needs its own check, else
  the field at the face is silently wrong). Triangles: the applied field crosses every natural face of the modelled
  region at right angles. Nedelec A types: it crosses the LAYER's natural faces at right angles, those of the inner
  region are corrected by a load (`_background_load`, `_infinite_background`). magnetostatics_3d: it runs along every
  insulation (natural) face that the layer does not reach.
- Element-mean fields read 0 in the layer (Nedelec types: the pulled-back B). A probe there reads the stretched field:
  self-tests read points at least 3 elements inside. Totals include the layer; beside an external field its energy is
  that of the reduced field.
- A spherical layer needs at least 3 P2 elements across it: with two the mapped dipole is ~10 % too stiff.
- Whatever caches `blocks` / `element_measure` refreshes in `_infinite_changed`.
- Tensor grid: planar magnetostatics only, a cartesian frame built into the FV geometry. Refused beside an external
  field: that reduction exists on elements only. The faces it reaches accept nothing but A = 0 afterwards.
- magnetic_fields_transient: the layer and the elements beyond it leave `active`. Every operator assembly,
  periodic_fem's K too, goes through `_blocks_matrix`. During a step the lift is the trial one, else the committed
  `_layer_lift`: read A by `_layer_values`. Whether the constant of A is fixed: ask `_holds_level(held)`, never
  `held[_local_dofs]`.
- Nedelec types: a pass that calls `nedelec_blocks_3d` on the solved elements takes its coefficients through
  `NedelecMagnetics3D._mapped`; calling it directly is wrong beside a layer. The Newton tangent blocks stay unmapped, so
  saturating, hysteretic, magnet and small-signal elements are refused there. The layer's energy comes from its own
  mapped curl matrix (`_layer_matrices`), never from the element B.
- Transient 3D: anything new that reads the layer's A takes `_layer_values()`.

## BEM exterior (bem_exterior.py, edge_exterior3d.py; block: fem/bem_coupling.py)
Derivations: headers of system_fem.py (2D), solver_fem3d.py (phi_m), edge_exterior3d.py (3D A).
- A new face feature of any type with the exterior joins `bem_exterior._FACE_FEATURES`: the default faces are those
  without a face feature.
- Only the total H_t (A) or B_n (phi_m) meets the exterior, so any material may lie on it. In 3D the source field must
  not: n x T = 0 on it (`_check_exterior_coils`, `EdgeExterior3D.check_coils`); a new source field needs the same check.
- An insulation plane that no physics makes a mirror plane is imaged but not unfolded: totals are the drawn part's.
- magnetostatics on triangles: every place that sums energy, force or stiffness includes the block (energy, residual,
  tangent, `stored_energy`). The net current is known and loads the trace; without an odd plane A counts from 0 at 1 m
  distance. A fixed_potential region keeps its own level, but the coil matrix still counts from 1 m, so
  `inductance_matrix` and `<coil>_inductance` differ there with a net current.
- Planar AC and transient: the net current is an OUTCOME (circuit, voltage, induced), so nothing may load, pin or level
  the trace. The block is closed at a return distance R instead (`closed_exterior`). In AC the level of A is
  physical: a passive conductor draws a net current from the return, a bar with open ends is a solid coil of current 0.
- 2D transient: the block takes the places of an infinite-element layer: read A there by `_layer_values`.
- Axisymmetric: no net current, pin, level or return distance. `equilibrium` and `return_distance` are None there: code
  reading them must take that. The transient agrees with magnetostatics only to ~1e-3 (curl rules of degree 3 and 4).
- magnetostatics_3d: the exterior replaces the corner anchor, and ideal iron counts its potential from infinity.
- 3D A types: the outside potential stays as border rows. Unknowns: free dofs, conductor rows, exterior rows; read
  sizes from `host.n_field` / `host.matrix`, never n_free + len(bordered). The faces are kind
  perfect_magnetic_conductor underneath, but no terminal side. A new volume source must vanish on them or bring its
  own surface term. A new face condition, open boundary or tie must be refused in `_exterior_planes` /
  `set_bem_exterior` (nedelec_common3d).
- 3D transient: the system is symmetric INDEFINITE, so no Cholesky or CG. `self._matrix` does not hold the dense block:
  solve through `_factor_solve`, multiply through `_operator_product`. Whatever changes the right-hand side of the
  exterior rows between steps moves the start too (`_exterior_start`): the line search is valid only while those rows
  hold.
- 3D: the exterior's energy joins the total before `window_mirror_factor`. Its u has no history, but solution_state
  keeps it.
- Refused beside it: displacement current, one-sided layers on outer faces, sheets and impedance conductors that touch
  it, periodic conditions, infinite elements, a sliding interface (3D), a moving band on the axisymmetric one.

## Machine outputs (machine_outputs.py, definition_machine.py; both A transients with a rotor)
- Data path: `add_step_recorder` -> `record(solver)` at the end of every `_accept`, after the step's coils, band and
  energies are committed. `record` drops rows at or after the new time, so no snapshot hook is needed. After a 2D
  periodic steady state the analysis reads `solver._periodic` instead.
- 2D band torque and work are the whole machine's already; 3D sliding torque and work are drawn values x
  `window_mirror_factor`.
- Signs and transforms (motor convention, back-EMF, dq): module header. Keep the help texts in step with it.
- A pole_pairs that the band sector cannot carry only warns: `_no_fundamental` makes everything that reads the
  fundamental NaN. A new output that uses p does the same.
- P_mech is the work over the window / T, not torque x speed. core_loss is post-processing, so it is not in
  power_balance_error. The 3D angle is the field's mesh position `field_angle`, not the integrated one.

## Magneto-elastic law (magnetoelastic_law.py, magnetoelastic_writers.py)
- One energy for the static coupling, the small-signal tangents and mixing: a new consumer takes `MagnetoelasticLaw`,
  never a formula of its own.
- Voigt order xx, yy, zz, yz, xz, xy with ENGINEERING shear; the 2D solid states hold tensor strain_xy (x 2 on the way
  in). 2D order: (xx, yy, zz, xy).
- `second_order` has no factor 1/2: a mixing caller applies the Taylor 1/2 and that of the cosine product.
- Never read the written mu_dc as a physical permeability: it is a chord step's tangent. Its guard (CHORD_LIMIT) keeps
  the step contracting; without it a sheared or obliquely saturated material can diverge.
- A 3D cubic crystal's stiffness is in MODEL axes: the coupling's Euler angles turn only the magnetostriction.

## Magnetostrictive vibration, shared and 2D (vibration_common.py, vibration_system.py, solver_vibration.py)
- `VibrationStudies` and `MagnetoelasticFields` serve both types: a change to a hook needs both solvers.
- One monolithic (u, A) system, not a coupling of two physics: bias Newton, harmonic operator and mixing source
  differentiate the SAME energy. A new law keeps `stress_and_field`, `tangents`, `second_order`, `energy`.
- Magnetic face terms have the sign s = +1 planar, -1 axisymmetric, in the residual AND in the applied-field load:
  changing one alone flips every applied-field drive.
- Planar A without a face that fixes it is anchored at one dof, and refused with sigma_dc > 0, where its constant is an
  E_z.
- Every factorisation is row-scaled (mixed units). Six data arrays on one CSR pattern are summed per frequency.
- Voltage-driven coils are eliminated on the factor of K, so K never sees a coil. V, R and Z are the unfolded coil's:
  the mirror factor multiplies l . A, never the load I l. Such a coil is closed in EVERY harmonic solve, at V = 0 for
  tones it does not belong to; only a current-driven coil at 0 A is an open pick-up. A new caller of `_solve_harmonic`
  passes the source voltages of `_drive`, or None for open coils.
- Coil impedance is induced voltage / I without resistance, for both drives. impedance_blocked costs a second
  factorisation per frequency.
- The difference product conjugates the LOWER tone, so its phasor is that of |f1 - f2|.

## Magnetostrictive vibration, 3D (solver_vibration3d.py, vibration_system3d.py, vibration_fields3d.py)
- Unset outer faces are magnetic insulation, as in every 3D A type; the 2D type leaves them natural.
- The gauge term sits in the residual, the tangent AND the harmonic part; one without the others breaks Newton. The
  Newton step test measures A by |curl A|: its gauge part is round-off that no step reduces.
- The bias Newton starts from the external field's A0 (`_bias_start`): from A = 0 the flux crowds into the face
  elements, deep in saturation.
- On both kinds of mirror plane u unfolds as on a +1 plane: every mechanical FieldInfo sets `plane_signs`
  (`_MECHANICAL_PLANES`), a new one too.
- No mass term on A: it would turn its gradients into spurious modes near 0.
- vibration_fields3d stays free of solver imports: the definition imports it at module level, and a solver import
  loads cupy.
- Infinite elements: a new pass over `system.elements` goes through `_blocks`, never `element_chunks_3d` alone. A
  reader of B in the layer picks the lift of its state (bias, tones; none for modes and mixing products).
- Several magnetic_field features of one tone: refused here (the solver keeps the later), the 2D type adds them.
- Not built: BEM exterior, periodic conditions, solid conductors, curved elements.

## Thin layers, thin gaps, impedance boundaries (thin_layers.py, transient_surfaces.py, surface_impedance_fit.py)
Formulas: the module headers. Dof splits: fem sub file "Interface layers".
All types:
- The drawn material under a sheet or gap line is never reduced by the thickness d.
- An impedance conductor leaves the solve and cannot be driven: its surface current is induced only. No coil or terminal
  on it, so a line whose go and return are both impedance walls has no drive.
- Sheet and impedance losses are not in eddy_loss but in `<feature>_loss`. A new lossy surface term hands its blocks to
  `surface_loss_density` (AC) or the step's heat (transient) too, or its heat is lost silently.
- A sheet splits the dofs once, at the first build, copies last. Anything that holds a dof-sized array or dof ids from
  before is wrong afterwards. Layout changes after the first step raise.
Triangles, magnetic_fields_ac:
- Every assembly, load and post-process uses the split `_blocks` and numbering. `_potential` has the split size,
  `values` only the window side: a pass over `system.blocks` with `_potential` is wrong beside a sheet.
- A closed sheet links its inside to the outside only through its layer matrix: a connectivity or anchor check takes the
  operator with `_surface_matrices`, never the curl matrix alone.
Triangles, magnetostatics: only thin_gap. A static magnetic sheet is magnetic_fields_ac with sigma 0.
Tetrahedra, magnetostatics_3d: thin_layer only. A thin gap would need a jump of the scalar potential.
Triangles, magnetic_fields_transient:
- The surface operator depends on c0 / dt alone, so blocks are cached per scale. Whatever else changes it must change
  the key or drop the cache.
- Branch states move in `_accept` only. The history load is part of the step's `load`; `supplied` reads `boundary.load`,
  so history never counts as input.
- The periodic steady state takes exact blocks per harmonic instead of the fit, so there are no fit and time_step
  warnings there.
- `transient_surfaces` is dimension-free and serves 3D too: keep the names `sheet_terms`, `impedance_term`, `gap_term`,
  `TransientSurfaces` importable.
Tetrahedra, Nedelec A types:
- Geometry, dof split and refusals live in nedelec_common3d; a solver only turns the face masses into its operator. A
  new refusal or face rule goes into the base, not into one solver.
- The first build (`_split_sheets`) re-derives every dof-sized array from the features. Anything new that keeps one is
  re-derived there; a new Nedelec solver implements the `_dofs_split` hook.
- `edge_map`, `_prolongation` and the Lagrange maps stay unsplit: a continuous field goes onto the solve map through
  `_to_solve_map`. Fields and probes read each element's own side.
- 3D transient: the two-side locals of interior sheets enter the pattern CONSTRUCTOR: `with_groups` cannot add entries.
- thin_gap needs a sheet OBJECT; an object interface would also take iron / air faces. It is face data only and keeps A
  single-valued. In the transient it sits in the curl data, so every operator path carries it.
- The factor's estimate leaves out the sheet copies (a surface's worth of dofs).

## Coils of any shape and coil matrices (coils_general3d.py, coils3d.py, definition_homogenization.py)
- A new 3D solver's add_coil calls `coil_per_ampere(..., path)`, never coils3d directly.
- With 'window_face' terminals T stays free on that side, so it MUST be an insulation / antisymmetry face: any other
  face adds a boundary term silently. Every build checks it (`_check_coil_terminals`; magnetostatics_3d in
  `_assemble`); a new 3D solver must too. Validation shows the same earlier (`computed_coil_terminal_issues`): a new
  terminal rule goes into both.
- The path solve is two host factorisations outside the memory estimate. A winding whose bounding box spans the model
  makes the support the whole window: heavy beyond ~1e5 elements.
- Coil matrices (inductance_matrix, impedance_matrix) are superposition on the kept factor. magnetostatics_3d restores
  its values, load and `n_solves` (else couplings and the next step see a new solve); AC and 2D static never touch the
  solution.
- 2D static matrix: loads are assembled in float64 from the coil geometry, never through J_applied (float32). Held
  values, external field and remanence are no part of a column. Saturating material uses the frozen operator at the
  CURRENT values.
- The scaled matrix is not symmetric when devices have different mirror factors: then the SPICE export writes
  export_note, never raises.
- A planar `length` follows reused sweep builds (`ctx.follow_parameters`): a new resolved value read at build must too.
- Windings, loss matrices, harmonic sums (`windings.py`, `harmonic_losses.py`): a new loss term of an AC solver must
  also enter its `loss_forms` / `surface_loss_forms` and `loss_items`, else loss_balance and harmonic_losses miss it; a new
  source of the field must enter `_foreign_sources`.
- A solve with harmonic_losses publishes the fundamental, then `publish_losses` writes the period means over the loss
  fields and `scalars` ends with the feature's. A new loss field or scalar needs both.
- The bounds of harmonic_losses hold for resistor / inductor networks: what resonates or stores carrier energy
  (displacement, superconductivity) stays refused.
- iGSE and Bertotti densities from a waveform: `core_loss.waveform_densities` only, for the transient and the sum.

## Homogenized windings and cores (homogenization.py, transient_homogenization.py, foster_series.py)
Formulas, and what is exact or approximated: the module headers.
- AC: the coil's `series_resistance` holds the complex skin factor: read it, never `resistance` alone.
- Laminated elements have sigma_eddy 0. In AC their loss is in magnetic_loss, not eddy_loss; in the transient in
  homogenized_loss_energy, q_eddy and the heat port. A litz coil's skin and R_dc loss is `<coil>_ohmic_loss`, part of
  winding_loss.
- AC 3D full-tensor elements (bias and litz) go through one `_TensorElements`: nedelec_curl_tangent_blocks_3d is
  float64, so complex pairs take two calls.
- Transient: these elements have curve index DISPERSIVE (-5), not LINEAR: whatever walks curve indices must handle it.
  The model stays linear, H = nu(c) B - offset.
- Transient 2D: the offset load joins in `_linear_load` only; a nonlinear model's force already holds it. Branch states
  move in `_finish_step` only and survive rebuilds (`adopt`).
- Transient 3D: `_publish` counts them as linear and zeroes their integrals, then `_publish_dispersive` redoes them at
  the region rule where the branch states live. A new dispersive term depends on c0 / dt alone or joins the cache key.
- Periodic steady state: exact laws per harmonic, not the fit. The AFT force already holds the dc law, so the residual
  adds only (D_k - D_0) A_k and the Jacobian the full D_k; a new consumer of the AFT force keeps that split.
- foster_series: RATE (power y dx/dt) or LEVEL (power x dy/dt) decides the energy and loss formulas. The skin ladder
  uses a RATE series as an impedance, so its loss is R (I^2 + sum z^2 / r), not `loss_rate`. Branch axis LAST;
  `surface_impedance_fit.branch_update` keeps branch-first.

## Winding capacitance (winding_capacitance.py, definition_winding_capacitance.py; magnetic_fields_ac_3d)
Model, mirror planes and network: module header.
- The field operator, coil results, totals and impedance_matrix never see C: only the feature's results
  (`terminal_values`) and the external circuit hold it.
- A new feature that makes elements conduct joins `_update_winding_capacitances`; a conductor without elements (thin
  layers) is refused there.
- The winding must be a ring of constant height that reaches every mirror plane. Never read the layer from the drawing
  coordinates: `winding_geometry` takes it from the lateral surfaces.
- The matrix entries are terminal charges, not energies: their asymmetry and row sums are the check of the solve. Never
  symmetrise them.
- In a circuit exactly one of the self capacitance and the matrix holds a coil's C (`_bind_capacitance_matrices`).
- Network branches may be negative, so they are built as `Element`s: a core.circuit check on element values must not
  reject them. Hence no SPICE export of the matrix.
- Start / end name the wire's ends, n+ / n- the current: only `WindingLayout.positive_terminal` links them.

## Nonlinear magnets, initial Jiles-Atherton magnetisation (magnet_law.py, definition_magnets.py)
- A magnetic type without the nonlinear law declares `ignored_material_properties` with a text that says what it
  computes instead: library magnets set magnet_coercivity. A new type does so too, never by a per-type check.
- A new term of the law goes into `polarization` / `reversible` / `polarization_coenergy`: the B-indexed and the
  H-indexed form both read them.
- `evaluate` and `field_terms` never change the caps. The solver commits after an accepted solve or step; caps never
  rise.
- Caps live per ELEMENT in both magnetostatics types (constitutive is also called at nodal and edge points there), per
  RULE POINT in both transients, where the energy balance must close.
- The remanence is part of the law: magnetostatics zeroes those rows of the linear remanence load, the transients use
  curve index MAGNET (-4), not LINEAR.
- A commit changes w at the accepted B without work: the transients book that jump between magnetic_energy and
  hysteresis_energy. Keep energy_balance_error free of it.
- Caps restart at 1 with each build, `reset_records` and a new magnet set. A temperature change keeps them: the cap is a
  fraction of the knee term.
- A CONDUCTING magnet starts from A = 0, passes B ~ 0 and may demagnetise in the first steps. No exemption: ramp the
  model or use sigma_dc 0.
- `ja_initial_m_*` starts the state at H = 0, B = mu0 M0, while A still starts at 0: the first step's
  numerical_dissipation holds the start-up. In 3D this is the route to a magnetised Jiles-Atherton body: a remanence
  beside ja_ms is refused. M0 far above the anhysteretic curve makes B jump: the model, not a solver fault.

## Superconductors, E-J power law (superconductor.py, definition_superconductor.py)
- One law for the A type and both H types: the feature, its checks and `law_arguments` live in
  definition_superconductor.py, the values per step in `SuperconductorRegion.law` / `step_laws`, E(J) with a parallel
  normal_resistivity in `parallel_law` (H types), J(E) + E / rho_n in `SuperconductorTerms` (A type). Add a field
  dependence there, never in a solver.
- J_c, n and rho_n are read once per step at its start (B, the heat temperature, t): no tangent of J_c(B), first order
  in the step. Fields of other physics arrive through `FieldLawInputs` before the first step (`apply_now`) and after
  each transfer; `field_law_inputs_changed` drops what was computed with the old ones.
- J_c <= 0 is the normal state and needs a normal_resistivity (else an error, also for nan). `current_ratio` is capped.
- A type: J(E) at the BDF rate replaces sigma E. The term exists only inside a step (`set_step` in `_attempt`, cleared
  by `_accept` / `_release_step`): `_constitutive` outside a step has none. The all-natural pin of `_bind_held` is
  skipped beside them. Planar, every connected piece holding one (touching plain sigma_dc metal included) has an
  unknown v and a bordered row of net current 0 (`_bind_pieces`, `_border_size`: rows after `_bordered`'s), except
  where its image or Ampere's law on all-natural faces already sets the current. Whoever evaluates a state passes the
  border (`_constitutive(values, border=...)`), or E lacks v.
- Planar external_field: E = -dA/dt + v counts from the reference point c, so a piece without an own v carries a net
  current set by where it stands (right field inside a closed shell, loss wrong by orders of magnitude). AC
  (passive_pieces.py) and the transient (`_bind_pieces`) give every passive piece a v and a row of net current 0, sheets
  and impedance walls included. A new conducting term must join both the labelling and the rows, or it is silently wrong
  off c: check its loss with the object off the window centre, not its field.
- Planar metal beside coils without an external_field: E counts from the A = 0 edge, so a loose piece carries a net
  current that returns there. The solvers cannot know whether that is meant: `finished_run_warnings`
  (passive_pieces.LoosePieces, rule in its header) says it after the run. A new conducting term must join these rows
  too. Hold a piece at net current 0 by a solid `coil` (AC) or a `solid_conductor` (transient) of current 0.
- Transport currents and 3D superconductors: the H types.

## H formulation, shared by all H types (h_common.py, h_saturation.py, h_hysteresis.py, definition_h.py)
Equations: headers of h_formulation.py, h_formulation3d.py, h_common.py, h_hysteresis.py. No code path is shared with
the A-type solvers.
- The BDF history is that of B, not H (`_flux`, `_history`). Never rebuild it from an old h with the current M: a
  changed mu_dc / J_s would lose H dmu/dt.
- `NewtonExits` holds every exit of both Newton loops: a loop body never tests convergence itself. A step coupled
  to a circuit ends only through the coupled test.
- The line search is the exact minimum along the direction, not residual halving: E ~ J^n is too steep for Armijo. It
  needs the bisection safeguard: from the steep side plain Newton gains only 1 / n per evaluation.
- Besides the max-norm test an energy floor ends Newton: a stiff power law holds the max norm above the tolerance.
- Kept-factor reuse passes `reference=max |h|`: the update is an increment, judged against the state.
- Failures raise FieldNotConverged; `_advance` retakes the step shorter. Every rejected attempt calls circuit.discard.
- `circuit_solve` stays linear and symmetric: FieldCircuit caches port responses per operator revision.
- The conductor voltage includes the held profile's reaction: keep the final reactions of `_newton` consistent with it.
- balance error = Newton residual outside span C: keep the multiplier the least-squares one of the converged residual.
- Saturating and hysteretic elements leave the mass M and enter by points of a rule exact for the Whitney mass: a new
  element pass keeps that rule. Whatever read M for the magnetic part needs the point term too: residual, tangent, line
  search, stored energy (H . B - W), flux b, element B.
- Never invert the A types' B-indexed curves: the H types read the H-indexed `saturation.*_coenergy_terms`.
- A new `SaturableMass` method that a solver calls must exist on `HystereticMass` and `JoinedMass` too.
- Hysteresis: every evaluation is a trial, only `_accept` commits, state arrays are never written in place. The vector
  model has no step potential: never judge its convergence on an energy. The component model follows the coordinate
  axes, so a sector angle that is no multiple of 90 degrees warns.
- hysteresis_energy is only the dissipated rest here; the A types' scalar of that name is the whole int H dB. It is not
  in loss_energy or q_loss, but in the heat port.
- Linear magnets act through the start state, since a constant remanence drops out of every step. Never add a way for
  their scale s to jump: the step length would set the induced currents. Moments are those of the currents only.
- The static magnet start needs nothing for a new held edge or tie as long as it is in `_held` / `_tied_edges`.
- A new loss term enters the element `density` (or the heat window beside it), else heat and loss_energy disagree.
- A new element-field pass writes the physical step values of B and H: the force recorders read those arrays, which are
  overwritten each step. Fetch them per evaluation, never keep them.

## magnetic_fields_h_transient, 2D (h_formulation.py, definition_h.py)
- J_K needs ccw triangles. The axisymmetric sign is `_curl_sign` = -1: columns, J, E and transport signs follow it,
  never a separate flip.
- Every element pass multiplies by `_weight`, never by `_area`: it carries r (axisymmetric) and the infinite-element
  layer's map.
- The axis is natural, not held (its edges carry H_z). The window must start at x = 0, no face feature on x_lo.
- Transport currents: every outer face stays at the default, since the held profile must sum to the current; mirror
  planes and the axis excepted. Conductors touch neither the window edge nor share an edge.
- Axisymmetric models skip the check that the held profile circles the conductor once: the axis is free, so the profile
  never closes by itself.
- Conducting regions outside any conductor feature carry no net-current constraint: they return through the air.
- A conductor on an even plane is joined with its image: the feature current is the joined one, the drawn part carries
  current / joined. One on an odd plane raises.
- Infinite elements: planar driven currents must sum to 0 per step unless an odd plane images the return (2D inductance
  diverges).
- An external field is held as H_t whatever the material on the face: the feature's B is mu0 x the applied H there.
- A linear model keeps its factor while c0 / dt holds: invalidate it on any material or face change.
- Windings (h_winding.py, definition_h_winding.py): a turn is a `TransportConductor` with the `share` of each element in
  its cell, so turns may share edges and the constraints are not orthogonal: use `_gram_inverse`, never a count per
  column. Anything per element of a turn is weighted by `share`. Loop over `transport_regions()` for what belongs to a
  feature (claims, scalars, checks), over `conductors` for constraints. `TRANSPORT_FEATURES` / `driven_transport` name
  the features that carry a current: test for them, not for 'conductor'.
- `StepRecord` keeps every accepted step of a conductor or winding (values as drawn: x `joined`, x `region_scale`); the
  turns keep only their latest step and the largest J_ratio.
- A tangent or Schur matrix that is singular because |J| >> J_c raises FieldNotConverged (`_factor_solve`,
  `_solve_multipliers`): the step is retaken shorter. Every solve goes through them.

## magnetic_fields_h_transient_3d (h_formulation3d.py, ring_sections3d.py, definition_h3d.py)
- The Newton loop body, the line search and the circuit loop (`_advance`, `_attempt`, `_coupled_step`, `_discard`,
  `_accept`) stay parallel to the 2D ones: change both. Shared behaviour goes into h_common.
- No gauge: air_resistivity in every non-conducting element keeps the operator definite.
- A conductor crossing the window needs no multiplier: the held edges around it fix its net current. A 2D-style row
  would have no free edge (singular Schur complement). Do not add one unless the patch rims become free.
- Patch interiors are free: a new face rule keeps them out of `_held` and of the closure check (`_patch_face`).
- V I of a crossing conductor is already in input_energy: never add a separate transport term. A ring's V I goes into
  `_HStep3.held_power`.
- A ring carries its free induced current without any feature; a conductor feature only adds the drive. Its reported
  voltage is S^-T Z r, not a fit on the rim, where the Newton remainder of the stiff air edges would show.
- `joined` counts images in parallel (currents), `series` images in line (voltages), `reached` both.
- "May be a ring" is decided by bounding boxes in the definition (`ring_conductors`, also read by periodic.py and
  infinite_elements.py) and by the mesh in the build.
- Circuit: any new tangent term goes through the pattern data that both `reduced` and `_coupling` read, else port
  response and field step disagree.
- Infinite elements: every linear E goes through `_linear_field`. Multiplying J by `_rho` alone is wrong in the layer,
  where `_rho` is 0.
- The moment is 1/2 int r x J: for a current that leaves through insulation faces it is HALF of <H> - H_a.

## Time-harmonic H types (h_harmonic_common.py, h_harmonic.py, h_harmonic3d.py)
- They SUBCLASS the transient solvers: a change of the transient's `_build`, `_bind_*`, `_weight`, `_curl_outer` or
  `_magnetisation` reaches both. A new attribute of the transient's `_rest` or `solution_state` that `_build` reads is
  set in the harmonic `_rest` too.
- What the 3D type inherits runs with complex data: keep float() and np.real out of `_build`, `_bind_*`, `_reduced`,
  `_ring_responses`, `_ring_voltages`, `_unfolded_moment`.
- The mixin `HarmonicHFormulation` comes BEFORE the transient class. It hides `add_step_recorder` and
  `take_loss_power` (None): a subclass that needs one calls it on the transient class, not through super().
- A new array of `_bind_held` / `_bind_cut_drive` that is linear in the applied field joins the name lists of
  `_superpose`, else only the last part of a rotating field is kept.
- A new load enters the residual under `loads` only (`_phasor_residual`), else the port responses contain it. In 3D it
  also needs its term in `_set_totals`.
- Solves repeat on the residual at least twice: a small residual does not show an error of the curl-free part of h.
- `power_balance_error` is an identity: it finds a missing term, not a discretisation error.
- Every new way to change the operator passes `_assemble`, which calls `operator_changed()`.
- 3D: `_solve` is the one place that restricts to the periodic classes and prolongs. `_set_totals` runs before the
  hidden elements are set to 0.
- 3D rows are the rings with a prescribed or circuit current only, in 2D all conductors. A ring of drive 'voltage' is a
  load, no row. Its `voltage` is the full loop's, its `current` the drawn part's.

## Curie law (curie.py, definition_curie.py; writer: coupling/definitions_curie)
- bh_curve tables are never rewritten: every curve consumer reads the optional `magnetization_scale` (default 1). A new
  consumer must read it too, or it silently ignores the Curie law.
- The writer keeps the base values of its first transfer: a reused sweep build or a user change of the arrays afterwards
  is not seen. It refuses ja_ms > 0 and state-dependent expressions of a scaled array.
- Floors of 1e-6 of the reference keep the solvers' item sets constant, since the transients refuse set changes during a
  run. Material above T_c is therefore 1e-6 magnetic, not exactly air.
- After a write it calls `materials_changed` on EVERY solver whose domain holds the same MaterialGrid, not only on the
  coupling target. The coupling is an `initial_transfer`: the first step sees the start temperature.
- A `curie_weiss_constant` > 0 makes the scale JUMP at T_c.
- A new magnetic type reads the Curie arrays or lists `definition_curie.IGNORED_CURIE`, as the H and vibration types do.

## Self-tests (selftests*.py)
What each case checks: its module header and description. `selftests_curie`, `selftests_coupled`,
`selftests_lorentz3d` and `selftests_magnetoelastic(_law)` are registered by coupling/definitions_*, the others by
the definition of their type.
Writing one:
- Sizes: two element rows across a 1D layout. The coarsest cells wherever the field is exact in its elements or the
  check holds on any mesh. Only resolved skin layers set fine cells.
- Tensor cases compare with the exact DISCRETE solution on the run's cells, triangles with the continuous closed form.
- Kuhn cubes are not mirror-symmetric: a half and a full model agree to the discretisation error only.
- Equal components cannot see an axis swap: use distinct mu / sigma per axis (in the 2D A_z form nu_yy multiplies dA /
  dx).
- magnetostatics_3d holds H = B / mu0 on its faces, so a normal B through iron is not uniform there: use a tangential
  field.
- An applied field prescribes tangential E on a conductor touching insulation faces: drive it with magnetic_field faces.
- A superconductor at finite n is compared with a 1D power-law solution, with Bean's or Norris' closed form only
  loosely: flux creep moves the loss.
- An iron core needs gauge 1e-9: the default 1e-6 reaches ~1e-4 of the energy of mu 1e4 iron.
- A curve or law test integrates its reference itself and does not call saturation.py.
- After any change of the ring kernels run `magnet_fem_ring_exterior_kernels` first.
- `selftests_inductance_matrix._fake_physics` stands in for the solver: a new member that `inductance_matrix` reads is
  added there.
Without a case, so a change there needs its own check:
- distinct per-axis mu / sigma on both tensor grids, in the A transients and in the H types;
- Curie law in AC 3D, transient 3D and on tensor grids;
- displacement_region 'everywhere' with coils, circuits, mirror planes, impedance boundaries, thin gaps, periodic ties;
- BEM exterior: 2D transient with image planes, a moving band or circuits; axisymmetric AC / transient with insulation
  planes, circuits, thin layers, moving conductors, magnets, saturation; magnetostatics_3d coil energy and forces on
  exterior faces; AC 3D and transient 3D with circuit rows or solid conductors;
- H types: a rotating field with hysteresis in a solver run, hysteresis beside conductors, magnets, sectors or a
  circuit;
- harmonic H types: infinite elements beside a circuit; in 3D also force, probes, the heat coupling, two ports in one
  circuit, radial layers, mirror planes beside cuts.
