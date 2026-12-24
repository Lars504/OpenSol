# open_sol/physics/mechanics — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Solid mechanics (C3).

## Layout (2D and 3D)
- Tensor meshes: `solver_common.SolidMechanicsBase` (subclass contract in its docstring) under `solver.py` (2D) /
  `solver3d.py`; element meshes: `FEMSolidCommon` under `solver_fem.py` / `solver_fem3d.py`. A tensor solver writes
  outputs only through `_show_outputs` (or `_extend_into_pml` after its own extra writes): a bare `_write_outputs`
  leaves the PML ring stale.
- Logic both FEM solids share is a `FEMSolidCommon` template method with small per-dimension hooks (relaxed Lame pair,
  c_ij / moduli-route refusal, viscoelastic moduli and group terms, harmonic output moduli, the Newton static state,
  frequency-response reset / plan / publish; hook list in the class), never a copy in each solver: a fix to one kind
  goes there or into its hook. Both 2D solvers (tensor, triangles) check the c_ij set of their out-of-plane condition
  through `stiffness.check_plane_stiffness`.
- Definitions: `definition_common.py` (pieces both types share), `definition.py` (2D type, heat_solid_thermal_strain,
  registers definition3d), `definition3d.py`, `definition_estimates.py` (estimate pieces both FEM estimators share:
  section "Memory estimates"); the couplings with the EM types (solid_em_strain_optic,
  em_solid_optical_force) and the optomechanics templates register from `coupling/definitions_mechanics.py`, which
  sees every EM type whatever the package name order (a physics register sees only the packages before it). The 2D
  selftest loader reads the registered EM types when it runs, never at register. A solid that
  `StudySpec.solved_physics` leaves out is a stationary background: validate / estimators rebind their context by
  `definition_common.background_context`, create reads `solid_study`; a new study check goes through them, never
  `spec.study.type` of an unbound context.
- Type catalogue: `solid_mechanics` (default 'solid'; shares alpha / alpha_xx / alpha_yy and their arrays with heat,
  adds alpha_zz; rho read only by the modal and frequency_response studies; youngs_modulus / poisson_ratio /
  photoelastic_p11 / _p12 are elastic_waves' Param objects, `material_params.py`; optional c_ij, piezoelectric,
  axial_wavenumber = 2.5D guided modes, frequency_response study, periodic_x / _y + bloch_kx / _ky Bloch cells on both
  mesh kinds: section "Bloch cells, 2D"). Both FEM types: the shear_modulus / bulk_modulus route, viscoelastic moduli
  and the setting formulation (sections "Viscoelastic moduli ..." and "Mixed u-p formulation").
  `solid_mechanics_3d` (3D only, separate type like em_fdtd_3d; default 'solid'; same material Params incl. rho; tensor
  meshes: lowest modes only; tetrahedra: target_frequency / search targets / band, 21 c_IJ, piezoelectric (charges in
  C, static on 'linear' sparse_direct, short / open modes on 'eigen'), frequency_response on 'linear'; elastic PML in
  eigenfrequency and frequency_response, waveguide ports: section "Waveguide ports").
- Exact self-test cases (1e-8 .. 1e-9) need float32-exact material constants (`selftest_helpers.float32_value`); an
  isotropic E / nu pair is not exact even then (its float32 storage shifts frequencies ~7e-9), so exact roller boxes
  use orthotropic c_ij.

## Principal stresses and safety factors
- `stress_measures.py` holds every formula of the principal stresses, their direction, maximum shear and hydrostatic
  pressure (s1 >= s2 >= s3 signed, tension > 0; pressure > 0 in compression) for display, probes and criteria; the
  fields are `on_request` and computed from the stress components at the place they are read (cell, node, integration
  point), never stored or averaged themselves: averaging principal values or directions is wrong. The nonlinear
  solids list their own `pressure` instead of `hydrostatic_pressure`.
- In 2D stress_zz is a principal stress in every formulation; a solution with xz / yz shears (azimuthal order >= 1,
  guided modes) has no measures (`shear_refusal`; validation: `definition_safety.derived_field_issues`).
- The direction components are a unit axis with the sign rule n . (4, 2, 1) >= 0, 0 where the largest stress is double
  or, in 2D, out of plane: never interpolate or average them.
- `safety.py`: each element is judged with its own stress and strength (`stress_samples()` of each solver; FEM: the
  element's own values before nodal averaging), so an interface never mixes materials. A solver with the feature needs
  `stress_samples`, `safety_checks` and `checked_fields(self)` in its renderer. FEM samples belong to the shown
  solution: `_points_current` / `_kept_samples` drop them when a new solution or a restored state is shown (a restored
  state has output fields only: safety factors raise there).
- Mode shapes and harmonic amplitudes have no safety factor (`SAFETY_STUDIES`).

## Fatigue
- `fatigue_laws.py` (numpy only) holds the counting and every life law, `fatigue.py` the checks a solver carries in
  `fatigue_checks`, `definition_fatigue.py` the features. N counts cycles, 2 N reversals; exponents carry their sign;
  Darveaux constants take the energy unit they were fitted in as `reference_energy`, so K3 is in m per cycle whatever
  K4. No life constant has a default or a library entry: a new one needs its source, temperature, joint and, for
  energy laws, the element thickness and constitutive law of the fit.
- A solid with the features calls `record_fatigue(self, t)` first in its own `_record_probes` (after an accepted step
  only: the histories cannot go back in time) and `reset_fatigue(self)` in `reset_records`. A repeated time replaces
  the last sample, so a check keeps it apart from what it has counted. `cycle_fatigue` also needs `element_history` and
  `element_volumes` (nonlinear solids).
- Fatigue fields belong to the run, not to the shown snapshot: they are neither in `solution_state` nor cached with
  the outputs. They exist only on triangles and tetrahedra (tensor-mesh stresses at staircase outlines are no fatigue
  stresses).
- Never count an unsigned or accumulated scalar (von Mises, equivalent inelastic strain). The signed scalars of
  `signed_stress` are ambiguous near pure shear; the check records it and the table warns.
- A static state is cycled with `load_ratio` only where the stress is proportional to the load (`_not_proportional`).

## Overridable refusals (`core.model_check`, root rule)
- Values with a soft range are judged by the validation (Param `soft_min` / `soft_max`, `refusal_issue`); the solver's
  own check of them goes through `plate_shell_dynamics.validated_check(domain)`, silent on an overridden model build
  (already reported) and the domain's policy in a script. Refusals the validation cannot foresee use
  `model_check_of(domain)`; give a `key` when the text holds numbers that change per step or frequency.
- poisson_ratio (one Param, `material_params.POISSON_RATIO_PARAM`): soft up to 0.499, hard 0.99. Only plates, shells,
  frames and beams compute beyond (`check_structure_poisson`: plane-stress constants, stable below 1); 2D / 3D solids
  refuse at every level (`material_issues`, their own < 0.5 checks): a new reader of lambda = E nu / ((1 + nu)(1 - 2
  nu)) needs its own check.
- Rayleigh coefficients, hardening moduli, Mooney constants and frame springs may be negative when overridden: switches
  test `!= 0`, never `> 0` (a lone negative value would be dropped), and an operator that can turn indefinite must not
  be declared positive definite (`_maybe_indefinite`). Hard limits remain: 3 G + H > 0, c10 + c01 > 0, a yield stress
  used up by softening (FloatingPointError: a step cut), creep_exponent >= 1 (below 1 the backward-Euler return does
  not converge).
- c_ij that are not positive definite: refused by `check_positive_definite` / `_3d`; a negative diagonal entry stays an
  error (diagonal scalings take its root; plane stress also needs c33 > 0).
- Beam, frame, plate, shell, nonlinear solids and dynamic FEM solids set `long_step = ONE_LONG_STEP`: their implicit
  step takes any dt, a longer one than time_step only loses accuracy.

## Backends (gpu and cpu)
- Both types run on 'gpu' and 'cpu'; modal, guided and piezo solves are host on both.
- 3D: every kernels3d / multigrid3d RawKernel is a twin. The numpy twins allocate per call, so a cpu CG iteration is
  far slower (the estimator books their temporaries as cpu build extra); the per-iteration kernels have numba twins. A
  numba twin that needs another kernel calls its registered twin (`_TWINS[name]`), never its factory, so each kernel
  is compiled / cache-loaded once per process.
- Parity cases (`selftests_backend.solid_parity_case`) grade the cpu runs by the wrapped case's own check and the named
  fields against the gpu runs relative to the max of the gpu fields of the same kind (u / strain / stress + von_mises):
  name a NONZERO field of each kind (a zero u_x under rollers would be graded by its own round-off); a field only the
  parity reads needs a closed-form item in the case's check.

## SolidMechanicsPhysics / ElasticSystem
- Static, small strain; every coefficient goes through `stiffness.ElementStiffness` (E / nu or c_ij), never lambda /
  mu directly. Rules are written for plane strain unless they say otherwise; out_of_plane plane_stress /
  generalized_plane_strain: `solver.py` header, `stiffness.operator_coefficients`, `generalized_plane_strain.py`.
  Setting thickness (planar) only scales reactions (N): the system stays per m of depth.
- Axisymmetric: x = r from the x_lo window edge (padding ignored), y = z. A new load goes through `add_stress_load` /
  `add_volume_load` / `face_node_lengths` / `segment_node_lengths` (ring weights), never `element_area` products.
- Q1 accuracy (not in the help texts): stiff in pure bending, so mesh thin films with >= 4 cells over the thickness;
  plane-strain bending stiffness is high by ~c / n^2 (n cells over the depth, square cells), c = (1 - nu) / 2 + nu^2 /
  (1 - 2 nu): 3.5 % at nu = 0.3, n = 4 (examples/mechanics/simply_supported_beam_gravity.json matches it to ~1e-3). A
  fixed_domain cell holds all four corners, suppressing its free strain: the far field gets a rigid kink (translation
  + rotation ~ strain x dx^2 / depth), so far-field displacements carry an offset (stresses fine).
- Rigid-mode check (`ElasticSystem._check_rigid_modes`): hinge (corner) contacts count as joined, so a mechanism
  through a corner contact shows as an unconverged CG, not as a refusal; validation only checks that both directions
  are held somewhere.
- Linear solver: `definition.SOLID_LINEAR_ROLE` (its comment holds the choices and their measurements: block-Jacobi
  pcg, 'mixed' on the gpu, sparse_direct as the stationary / time_dependent default); the 2D binding (inverse node
  blocks, workspace, CUDA-graph check blocks, float32 copies of 'mixed', or the vouched-symmetric direct factor) is made
  by the first `solve` / `solve_homogeneous` after an assembly (`ElasticSystem._bind_if_stale`), so modal,
  frequency-response and piezo runs hold none of it (the estimate's `pcg_bound`), and a re-assembly releases the old
  A_solve and binding first (`_release_binding`): a new reader of the binding goes through `_bind_if_stale`.
- Reactions are K u - f of the last solve (`load_full` of the last `_build_rhs`): every load change sets
  `_loads_dirty` (it also drops the frequency response's kept `_harmonic_load`), so loads never change between a solve
  and a read. n_solves doubles as the couplings' revision counter.
- 2D ElasticSystem keeps no full K on the device, only A_solve and the float64 K rows of the held dofs
  (`_held_row_block`, the reactions' rows; `reaction` refuses a mask over free dofs): a new reader of K rows or K u
  extends that block or rebuilds from the stencil, never re-keeps the full operator (one value array per entry).

## Mirror planes (feature symmetry, the linear and the nonlinear solids)
- `symmetry` (`definition_common.SYMMETRY_FEATURE`) = the Roller apply / result whose faces are model mirror planes
  (s = +1). It is in `SUPPORT_FEATURES` and `ROLLER_FEATURES`: code testing `feature.type == 'roller'` for the normal
  hold tests ROLLER_FEATURES instead.
- Nonlinear solids: `definition_nonlinear_solid.symmetry_feature` / `mirror_rules` for both types; field parities in
  their FIELD_INFOS (a new signed output needs one, or unfolding raises). Contact does not see the mirror image.
- Validation (`definition_common.symmetry_issues`): errors for piezoelectric, materials failing
  `mirror_violation`, uniform shear initial stress with a normal index; 2D generalized plane strain bending terms
  across the plane, a 3D optomechanical_coupling with em_fdfd_bor optics (ring sampling: em_fdfd_3d optics take half /
  quarter models) and a squeeze film gap side on the plane. Physics level: `own_mirror_face_conflicts`,
  `model_mirror_issues` (warning per model mirror plane no Roller / Symmetry / Fixed holds).
- A PML on a face of another axis crosses the plane (`pml_crossing_issues`, a warning): `hold_face` covers the window
  face only, so the ring / shell's own edge on the plane is traction free, for a Symmetry as for a Roller.
- Results the solid reports itself stay those of the drawn part (support / harmonic reaction tables, squeeze-film c /
  k); the optomechanics m_eff and the brillouin_scattering psd are the unfolded body's (a solid symmetry face forces
  the optics to mirror it; em_fdfd_bor / em_fdfd_3d optics: `OptomechanicalCoupling.mirror_factor` from
  `mirror_faces(ctx.spec)`;
  BrillouinDrive's mirror_factor likewise). Parity sectors raise (no odd solid feature). A vented squeeze-film rim on
  a plane raises in `_vent_edges`.
- Axis: `AXIS_UNFOLD_TYPES` +1 is right for every renderer field of `solid_mechanics` at azimuthal_order 0 and of
  `nonlinear_solid`.
- Loads, supports, springs, contacts, slide films and 2D squeeze films on objects act on the surface only
  (`fem/object_surfaces.py`, shared with heat; all four solids): facets inside an absorbing layer, on a periodic side,
  the axis or a mirror plane of the whole model (`core.mirror.mirror_faces`: whichever physics makes it, in any feature
  order) are cuts through the body and dropped; none left raises. A new feature on object outlines takes its facets from
  `selected_facets` (outer faces whole) or `object_facets`, and its type joins
  `definition_object_surfaces.OBJECT_SURFACE_FEATURES`. A Roller face is no mirror and stays surface:
  `roller_cut_issues` warns where the solid part of a selected object has a width on it and the feature acts there
  (`_acts_on`: a rigid contact only if its obstacle meets the object near that face). Electrodes, reduced-model
  interfaces and the 3D squeeze film (one flat side of it, checked against the planes) still take the whole outline.
- Contacts (`definition_contact.contact_facets`): a facet on the cut would add its lumped weight to the nodes the
  contact zone has on the plane (same force, pressure there about halved; a P2 node of a thin contact pair loses its
  cover and carries nothing). One cut stays: a rigid plane lying on a mirror plane that only another physics makes,
  where it stops the body. A new contact feature takes its facets from there.

## Anisotropic stiffness (`stiffness.py`, c_ij entries)
- Voigt conventions, the Lame fallback per component and the formulations: `stiffness.py` header; which entry
  allocates which arrays: `materials.OPTIONAL_STIFFNESS_SCHEMA`. c11 / c12 / c22 / c66 / c16 / c26 are elastic_waves'
  arrays (its kind / unit / bounds; an allocated c16 / c26 switches its monoclinic kernel on in a shared model).
- solid = c11 > 0, so a c_ij-only cell is solid and must set every entry its formulation reads (a crystal entry expands
  to all: no youngs_modulus needed).
- Plane stress condenses T_3 = 0 only (`operator_coefficients`): the 2D arrays carry no c_I4 / c_I5, so a crystal with
  anti-plane couplings (c14 of quartz / lithium niobate in its z plane) is too stiff there (T_4 = T_5 = 0 left out;
  Z-cut quartz ~16 %). The fix needs those arrays plus the {3, 4, 5} Schur complement in the operator, thermal and
  strain rules.

## Eigenfrequency study, 2D (`modal.py`)
- Pencil, ranking, rigid modes, several shifts, band search and merge: `modal.py` header. Every solver (tensor 2D,
  triangles, tetrahedra; not the matrix-free solver3d) builds its pencil in `_modal_pencil(lowest_target)` ->
  (ModalPencil, finish), shared by `solve_eigenfrequencies` and `modal.MultiShiftModes`: a new pencil variant goes
  there once (finish = piezo expansion, gas films). Estimators read `modal_kept_count` and
  `definition_helpers.eigen_search_counts`.
- Modal (and frequency-response) operators are host float64 rebuilt from the ElementStiffness
  (`_build_harmonic_operators`), never the solve-precision device CSR: a single-precision 'linear' node must not
  perturb the pencil.
- `select_resonance(k)` shows the mode without a static solve: n_solves stays 0, so support reactions raise
  `core.solver_base.ResultNotSolved`: the GUIs show its text as a note table (`result_views.fetch_feature_results`),
  run reports and sweep tables leave the result out with one info line (any other exception: a warning), a derived
  value of it fails. A new result that a study may not define raises the same class.
- ModalPencil vouches its terms symmetric (`symmetric_known`, no check; see `_pencil`): a new term that breaks symmetry
  must drop the vouch. Hermitian (Bloch) counts on cuDSS / MUMPS / PARDISO: `arpack_shift_invert.count_below`.

## Piezoelectric solids (`piezo.py`: tensor plane strain; `piezo_triangles.py`; `piezo_fem3d.py`; setting piezoelectric)
- Unknowns, signs, electrodes, the column map G and its scaling: `piezo.py` header; every G^T X G goes through
  `fem.assembly.congruence`.
- The 2D static solve (`_solve_system`) is a private host SuperLU of G^T A G (counted as piezo_*, outside any role):
  A_solve is still assembled, the 'linear' solver never bound. The harmonic system is kept while mass and loss are the
  same objects (`PiezoSystem.harmonic_system`): callers cache them, a new object is a new reduction.
- Electromechanical coupling (`electromechanical.py`, tensor plane strain and tetrahedra): reads the modes with every
  voltage electrode at 0 V; the charge and modal mass share one mode shape, so its scale drops out of every rate. 2D
  charge, mass and capacitance are per metre x the feature's `length`. `PiezoSystem.clamped_capacitance` solves with u
  held (one factor per electrode and call). A mirror plane is an error (the potential's parity depends on the crystal).
- Optomechanics of a piezoelectric solid: the g0 evaluators take u only through `optomechanics.displacement_resonances`
  (a new evaluator must too: the mode vector interleaves the potential). The electro-optic part of g0 is not modelled.
- Pyroelectricity (plane strain and tetrahedra, static solves only): D = e S + eps E + p dT with the dT of the thermal
  strain (every window element, void ones too). `solve_static(potential_load=)` returns A x minus that load, so
  electrode charges stay -sum int grad N . D; whoever recomputes them must subtract it too. p is the constant-strain
  coefficient: the secondary effect is solved. Modal and harmonic systems are linear about that state and omit it.
- Triangles (`PiezoSolidFEMPhysics`, fem/piezo2d.py; planar plane strain and axisymmetric): x = [u | phi], phi on the
  full map, u on the solid map; the electrode features and their rules: `definition_piezo.py` (both 2D mesh kinds).
- Two operators: `PiezoSystem.operator` (triangles; tetrahedra `system.static_operator`) is the real static one,
  `set_pencil` gives the modal / driven one (stretched in a PML, + K_sigma). A new term of the coupled equations goes
  into both; charges and reactions of a driven solve are read from the pencil, else a PML cell loses charge balance.
- PML: coupling, permittivity and dielectric loss take the same stretch as K and M. The outer side of the shell clamps u
  and leaves phi free (no charge): no hidden ground. Electrodes stop at the PML faces.
- Bloch cell: u and phi carry the same tie, an electrode's Q folds as sum conj(phase) (A x). A complex phase makes a
  general complex pencil (`BlochHarmonicSystem`: LU per frequency, no reduced sweep). Voltages are those of this cell's
  fingers, the next period has them x exp(-j k L). Y(k) is the harmonic admittance per period; its poles are the shorted
  modes at k, its zeros the open ones.
- K_sigma holds the linear stress c S - e^T E only: no third-order constants, electrostriction or Maxwell stress.
- Time steps: phi rows are massless and take the operator's weight (1 - alpha_f), so J stays symmetric. The recorded
  current is dQ / dt over the step (its sum is the charge), not a nodal rate.

## Frequency response (`frequency_response.py`, `bvd.py`; study frequency_response, model/study_frequency_response.py)
- In Hz (the EM frequency_domain study stays wavelength-based); convention, losses and the factor routes:
  `frequency_response.py` header and `HarmonicSystem`. 2D tensor solids use a private SuperLU outside the roles
  (counters harmonic_* / piezo_harmonic_*; A_solve assembled, the 'linear' solver never bound): elastic ones on one
  HarmonicSystem of runtime None kept per harmonic operators (`_kept_harmonic`, direct and reduced sweeps, with or
  without physics drives: section "Spontaneous Brillouin"; dropped wherever `_harmonic_operators` is, through
  `_drop_harmonic_operators`, so the old pair never lives beside a new assembly; its factor dropped after each
  frequency's readouts, `_drop_harmonic_factor`), piezoelectric ones on the PiezoSystem's; triangles and tetrahedra
  their 'linear' sparse_direct runtime (3D operator class 'spd' is nominal there).
- Real stays real: HarmonicSystem keeps K real without a loss term, so a lossless pencil without a resistive load, a
  frequency term (FrequencyTerm coefficients are complex) or an elastic PML (stretched, complex K / M) factors real
  (half the factor, the complex rhs split by solve_host / solve, drive columns of `solve_columns` included): a new
  per-frequency term adds out of place (never `+=` a complex term into the real values; the host route casts the
  summed values once before the frequency terms), and the estimators book complex terms / factor only with
  `LOSS_ARRAYS` set, a resistive_load, a PML or viscoelastic terms (definition `_harmonic_complexity`, definition3d
  `_lossy_response` / `_complex_response_factor`). Every solver hands HarmonicSystem a loss operator only for loss
  values != 0 (an allocated all-zero array gives None: a material set to 0 allocates it, and the estimate books it
  real). A host SuperLU factor is dropped inside `_factorize` before the next one is made (nothing reuses it; a
  reduced model's training would hold two). Its pencil terms are vouched symmetric (`symmetric_known`: K, L,
  M, the frequency terms' slots, the mixed saddle point and the stretched terms are complex symmetric): a new
  unsymmetric term must drop the vouch.
- Shown fields are the real parts with dT = 0 and no sigma0 (`_write_outputs(thermal=False)` on every mesh kind;
  solid_frequency_response_bar's 'heated' run pins it on the tensor mesh). On the tensor mesh support reactions and
  electrode tables raise and probes record nothing (FEM meshes: section "Prestress, damped modes, complex records").
- Reduced sweeps (fem sub file "Reduced sweeps") and rows-only direct solves: after `HarmonicSystem.set_output_rows`
  `solve(fields=False)` is exact ONLY at the registered rows, so a solver's records read only rows it registered
  (supports, probes, `PiezoSystem.electrode_rows`). Fields only at `wants_fields` frequencies; a skipped last one is
  shown by `publish_frequency_response`. Readouts of a whole-field weight (physics drives) are HarmonicSystem
  functionals instead (`set_functionals`: `last_functionals` = W^H x on every solve route, reduced models included;
  `solve_columns` for more right-hand sides on the last direct factor), never rows of x.
- Triangles: `harmonic_coupling` (None) / `harmonic_parts()` are the only hook of the acoustics' structure_coupling
  (acoustics sub file): set, solve_frequency_response takes (x, A x) from it instead of `_harmonic_solve` and keeps x
  as `_unpublished_solution`. Keep both additive; the monolithic solve lives in physics/acoustics. Its time-domain
  twin `transient_coupling` (None) makes step() delegate to `transient_coupling.solid_step(t, dt)`, which publishes
  through `show_dynamic_state()` (accept_solution with the dynamic residual, outputs, probes); before it step() calls
  `_check_transient_coupling()` (section "Structural dynamics"). Tetrahedra carry the same four hooks (acoustics
  structure_coupling3d; piezoelectric solids refuse `harmonic_parts()`); a coupled frequency keeps x in
  `_unpublished_solution` there too, and the 3D step() has the same order (handover with the check, then
  `_dynamic_step`). The acoustics coupling validation refuses the dynamics settings that check refuses, so a model
  fails at check time, not at the first step.
- azimuthal_order m >= 1 (triangles) is driven by prescribed displacements or a physics drive only (cos(m phi) loads
  are refused); a support's F_x is sum R_r - sum R_phi at m = 1 (the net force along phi = 0), both components 0 at
  m >= 2; its W = sum R u_held takes every component. Triangles: record rows and the residual are solid-map rows, `held` /
  `held_values` full-mesh ids (index them by `dofs.global_ids[rows]`); tetrahedra: both full-mesh.
- A reaction of a fully held stiff domain in a soft / viscous medium carries its own K rows' round-off (a rigid
  translation cancels in K X only to ~1e-16 E per entry): a polystyrene bead in water at 1 Hz has Re F ~1e-4 of the
  drag (E / (omega mu) ~ 6e11), above its physical inertia; grade only the dominant part (bead_wall_brenner example).

## Viscoelastic moduli and the N-term harmonic system (`viscoelastic.py`, `definition_viscoelastic.py`; FEM meshes)
- Law, routes, member masks and groups: `viscoelastic.py` header. Displacement formulation: groups only over the
  omega-dependent members, each adding its excess G*(w) - G0 (1 + j eta) on unit-modulus D_g / V_g (the relaxed part
  stays inside K + j L); mixed: every member is a group (the pressure zones). At most MAX_GROUPS (validation V20 for
  plain numbers, the solver for expressions): a spatially varying modulus is an error, not N groups.
- Group terms are `frequency_response.FrequencyTerm`s added at fixed slots of the summed pattern per frequency (pencil
  `extra=`, host route `values[positions]`), never pencil terms of their own nor re-assembled per frequency; reduced
  sweeps refuse any term without a `power` of omega (`_refuse_reduced`; validation V7 / V7b). A `SchurScaleTerm` only
  enters the equilibration
  diagonal: A, its products, residual rows and every solution handed out (solve, `_rows_solve`, last_solution) stay
  unscaled.
- `terms=()` / `scale_terms=()` stay bit-identical to the plain pencil (solid_harmonic_terms compares the bits): every
  new branch of HarmonicSystem is guarded by `self._terms` / `self._scale_terms` (functionals: `self._functionals`).
- Every study but frequency_response reads the relaxed G0, K0 alone (V16 warns for user-set values). Shown harmonic
  stresses on FEM meshes (responses and damped modes) are Re(C*(omega) eps) with the loss part (`_harmonic_moduli`);
  energies stay the storage part; tensor meshes unchanged.
- viscosity is laminar_flow's property too: a viscosity-only cell joins the solid only with formulation mixed (void in
  the displacement formulation: V15 warning, not an error, since library water carries it). The viscoelastic arrays
  are not STIFFNESS_ARRAYS (a T-dependent laminar_flow viscosity must not re-assemble the solid in the displacement
  formulation): their change drops the kept harmonic operators (and the element moduli); with formulation mixed it also
  sets `operator_dirty` (membership follows the viscosity), so the next solve re-assembles.

## Mixed u-p formulation (setting formulation; `solver_common.mixed_harmonic_operators`, fem `mixed_elasticity*`)
- x = [u; p], u in the system's numbering (2D the solid map, 3D the full map); the system's static K (relaxed moduli:
  the full lambda of E / nu and K0 members, deviatoric where K0 is unset, liquids 0) carries the dof map and the rigid
  check only and is never factorised. Reactions are the u rows of A x - f,
  so they include -B^T p; a record reads u rows only (`_split_harmonic`).
- Pressure zones: one P1 space per parameter group, duplicated where groups meet (the pressure jumps there); at m >= 1
  the axis pressure dofs are held at 0 (a cos(m phi) pressure is regular there only when 0).
- Gauge pin: the constant pressure of an incompressible region enclosed by held displacements is a null vector, so one
  dof is pinned (`_pressure_gauges`), which drops the region's volume equation 1^T B u = 0. Regions are connected over
  the UNION of the incompressible groups (fem `pressure_regions(space, groups)` joins their duplicated dofs at shared
  nodes): at an interface of two incompressible groups the B^T 1 terms cancel, so e.g. an oil drop in water in a held
  container is one enclosed region though neither group alone is (per-group detection left it singular). Held
  displacements that change that volume make the system unsolvable: `HarmonicOperators.check_held_volumes` refuses
  them per solve (from `_harmonic_fixed`: a new solve path takes its held vector from there). A region of one group
  with every displacement held is refused at assembly. Both rely on the exact row sums B^T 1 (fem sub file "Mixed u-p").
- Held regions (*_domain supports) sharing a compressible solid's material share its P1 pressure and drag it toward 0
  (div u = 0 there; rigid_inclusion_compressible_frequency_response: 2.5e-3 vs 1.2e-5 at K = G): own material.
- Stored zeros vs zero-coefficient terms: an incompressible group's zero pressure block stays in the pattern (PARDISO
  symmetric types need every diagonal stored): as stored zeros of the operator without a column map, but through the
  m = 1 axis-tie column map a congruence drops exact zeros, so there it is a FrequencyTerm of coefficient 0, which makes
  reduced sweeps refuse that system (V7b).
- The pressure display is nodal and averages the groups meeting at a node (a jump smears over one element, like
  stresses); stresses at element points take the per-zone values (`pressure_at`), so derived integrals of stresses see
  the jump.
- Saddle-point equilibration: symmetric scaling only (R A R with d = |diag| + on the pressure rows the SchurScaleTerm
  proxy sum_j B_pj^2 / d_j of the u diagonals, per frequency: every scaled B row has norm <= 1 whatever h or the
  viscous / inertial balance; a fixed weight diag M_p / |G*| is ~(h / delta)^2 too large where w^2 rho h^2 dominates
  |G*| in d_u). It reaches every back end, host SuperLU included (`scale_superlu`, the private SuperLU too; solvers sub
  file "sparse_direct"): unscaled, SuperLU's diagonal pivot test compares u rows against p rows and loses the pressure
  field while reactions survive (max |p| of solid_stokes_second_problem's cpu variant, the sphere pressure of
  solid_oscillating_sphere_drag). Never a row-only scale or a sign flip of the pressure rows, which would break the
  complex symmetry cuDSS / PARDISO LDL^T and the lower-stored DevicePencil rely on.

## Guided (2.5D) modes (`guided_modes.py`, setting axial_wavenumber)
- Formulation (u_z = -i w, isotropic cells only): `guided_modes.py` header. The optomechanics study creates the solid
  `guided_by_study` for backward scattering (`definition_optomechanics.backward_scattering`, read by create, validate
  and the estimator) and calls `set_axial_wavenumber(2 Re beta)` after the optical solve; `modal_overlap_data` then
  carries 3 dofs per node.
- Group velocity / propagation loss (both mesh kinds): the pencil's finish (`guided_modes.with_group_velocities`) adds
  info['group_velocity'] = Re[u^T K'(k) u / (2 omega u^T M u)] (Hellmann-Feynman; conjugated products for Hermitian
  Bloch pencils), and `modal.modal_table_result` appends GUIDED_TABLE_COLUMNS (loss_db_per_cm = 20 log10(e) Im omega /
  |v_g|; 0 undamped, NaN at v_g = 0, so k_z = 0 gives v_g = 0 and NaN loss). The slope is a callable so it is only
  assembled when the solve converged. Tensor: K'(k) = (K(2k) - K(0)) / (2k) (K is quadratic in k); triangles:
  `assemble_guided_stiffness(..., derivative=True)` and the K_sigma / loss terms the same way.
- Triangles (`SolidMechanicsFEMPhysics(axial_wavenumber=...)`, fem/elasticity.py "guided" section): plane strain
  only; the static system stays 2-component (prestress, thermal rows, PML), the modal pencil is 3-component
  (GUIDED_COMPONENTS interleaved). While a guided mode is shown, `system.unknown` / the written displacement has 3
  columns and `_output_wavenumber` routes `_strains` to `guided_element_strains` (6 rows, GUIDED_ROWS); a 2-column
  static state still writes u_z = 0. Holds on faces / cells also hold W (`_held_axial`, also the clamped PML ring);
  rollers leave W free. Rigid motions are always allowed in the guided pencil (`_guided_rigid_motions`: 0 at k_z > 0;
  at k_z = 0 the plane rigid motions + one W translation per region without a held W). The prestress
  (`_guided_field`) keeps sigma_zz of plane strain; K_sigma adds k^2 sigma_zz N N. Refused: geometric_nonlinearity,
  periodic axes, anisotropic c_ij (no c44 / c55 in 2D), frequency response, the optomechanical overlap, TED.
  The elastic PML stretches x, y only and is tuned for the bulk wave at the target: modes near cutoff (small
  in-plane wavenumber) need a thicker layer.

## Bloch cells, 2D (`bloch2d.py`, `definition_bloch2d.py`; settings periodic_x / _y, bloch_kx / _ky)
- One machinery with the tetrahedra cells: a 2D cell is a `bloch3d.BlochCell3D` with z never periodic (convention and
  rigid-motion rules: bloch2d / bloch3d headers). Every interleaved layout (plane strain 2, guided 3, piezo 3) takes
  `vector_masters(components)` (piezo: `potential=True`) and P = `fem.dofs.bloch_prolongation`. Tensor cells are built
  once in prepare (`tensor_bloch_cell`); triangles rebuild `bloch` at every assembly (`ElasticFEMSystem.periodic`).
- Every assembly narrows the displacement ties to pairs of solid dofs (`BlochCell3D.between_solid` / `on_solid_map`):
  `bloch_prolongation` holds a dof whose image is not free, so a solid face opposite a void, a free surface, would
  silently be clamped. Any new user of the ties takes `system.bloch` after the assembly, never a fresh cell.
- Rigid motions go by body (`periodic_bodies`: pieces joined through the ties, their windings), not by the phase of the
  cell: an island keeps all of them at any k.
- Which studies / settings run: periodic_x help text and `bloch_issues_2d`. Why the gaps stay: tensor statics (the PCG
  has no P), frequency_response except piezoelectric triangles (HarmonicSystem's output rows assume no column map; those
  put P in the PiezoSystem's own map), prestress / generalized plane strain / axisymmetric (no periodic prestate /
  superposition / axis rule).
- Triangles + an elastic PML on the other axis (surface-wave cell): a complex P reduction of the damped (complex
  symmetric) pencil is neither complex symmetric nor Hermitian, so `ModalPencil._pencil` asks a general ShiftPencil and
  `eigs_shifted` factors it by LU.
- ARPACK can return only some copies of an exactly degenerate band (the Q1 square cell's 4-fold c_T 2 pi / a band at
  Gamma came back 3-fold with n = 4; guided at k_z = 0 its 8-fold band 4-fold even with n = 10): cases ask a few more
  modes than they grade, or grade at a k off the symmetry point.

## Eigenfrequency study, 3D tensor meshes (`ElasticSystem3D.lowest_modes`; tetrahedra: section "Tetrahedron meshes")
- LOWEST n modes only (`eigen_search_issues(tensor_mesh_3d=True)`): there is no CSR in 3D (a 3D elastic SuperLU fills
  host memory at ~30-40^3 cells), and K - sigma M is indefinite above omega_1^2, which neither the inner CG of the
  shift-invert Lanczos at sigma = 0 nor LOBPCG (block_eigen) handles. Interior targets would need MINRES / a direct
  factor, free-free a negative shift + rigid filter.
- block_eigen (opt-in, tensor grids only): `ElasticSystem3D._lowest_modes_block`. Each block callback is ONE launch
  for all rows: the kernels' `_rows` entries share the one-vector __device__ body, while `multigrid3d.BlockCycle`
  repeats `BrickMultigrid._cycle` / `_smooth` / transfers on rows (change them together). Estimators switch by
  `definition3d._block_eigen_values(context)`.
- Exact roller-box modes need pairwise coprime cell counts per axis (9 x 5 x 4: equal phases on two axes give
  degenerate pairs); odd N_x has no node at the mode-1 sine peak (expected shape divides by max_i sin(pi i / N_x)).

## Optomechanical g0 (`optomechanics.py`, `optomechanics_fem.py`, `optomechanics_3d.py`, `optomechanics_open.py`)
- Open or lossy resonances: `optomechanics_open` (derivation, signs: exp(+j omega t), kappa = +2 Im omega). An overlap
  is the closed |E|^2 form; `overlap.open` (None: not used, `open_reason` why) is the same class with unconjugated
  products and U = eps0 x^T M x of the solver's own unknowns. A new overlap needs both: `squared` / `doubled_product`
  with `conjugate`, never a bare `np.abs(E) ** 2`, and only the unknowns the norm counts (cells and faces of pec / pmc
  wall images are copies inside the 2D window: `without_image_cells`, `without_image_faces`). Body of revolution: the
  partner is the order -m, so E_phi^2 enters with a minus sign.
- `integral_pairs` and the samplers' `photoelastic` take a list of overlaps (forms of one resonance, one strain
  evaluation). `finish_table` ends every table path. New table columns go at the END of OPTOMECHANICS_TABLE_COLUMNS
  (models and examples read columns by name, but rows by position exist).
- dkappa_dx is the change of the TOTAL linewidth; its split over ports and absorption is not a first-order overlap of
  one field and is not reported. The quantum_noise study therefore keeps kappa constant and says so in a note.
- Conventions, face rule, overlaps (ez / hz / cross-section / backward / crystal), normalisation, m_eff, Brillouin gain
  and the subpixel staircase: the three module headers; the solid hands its data only through `modal_overlap_data()`.
- `OptomechanicalCoupling.evaluate` dispatches on the optics first: `type_label` em_fdfd_3d (either mesh) ->
  `optomechanics_3d.coupling_table_3d`; em_fdfd_bor or any non-tensor solid -> `optomechanics_fem`; else the 2D Yee
  path. optomechanics_3d reads `FDFDPhysics3D.cell_permittivities()` / `.system` / `.eigen_solve` and
  `FEMResonancePhysics3D.fem` (system, dofs, element_materials): an em3d change of the stacked-face layout, the live
  unknowns or the resonance field storage must follow there.
- Yee grid beside PEC cells: the normal E face there carries the whole link to the PEC cell's centre in U, so every
  overlap integral splits faces onto cells by the PEC rule (`yee_overlap`: diagonal kernels, `line_squares`). A plain
  centre mean x cell width drops half a cell per wall (om_3d_slab_yee: g_om 1 / 7 low). That case is the only one with
  PEC cells; mirrors, D_n, photoelastic terms and m_eff are graded by the examples
  `multiphysics/analytic_optomechanics_slab_cavity_3d` (tetrahedra optics) and `.._yee_3d` (Yee) (selftest --examples;
  two models because the EM physics of one model share one mesh).
- em_fdfd_3d optics locate the tetrahedra solid at their samples, so the feature declares `located_refs`
  (optical_physics -> em_fdfd_3d) and the solid may run on its own tetrahedra mesh beside a Yee grid (model
  validate: the feature-ref and one-mesh study rules skip that pair). The 3D solid on a tensor mesh stays refused.
- om_integrand (`requires_study=OPTOMECHANICAL_STUDIES`: both run `solve_mechanical_stage`, whose coupling evaluate
  fills the integrands) is not in `state_fields` (`state()` has no such array): a new
  study-only renderer field must stay out too. Tensor meshes only: `SolidFEMRenderer` drops it from its `field_infos`,
  since default snapshots store every listed field (`_stored_field_keys`) and a listed field the renderer cannot read
  fails the study. For the same reason a tensor solid lists it only when its own study evaluates one of its couplings
  (`optomechanics.integrand_refusal`: an enabled coupling and `optomechanics_study`, which create sets from
  `solid_study`, so a background solid of solved_physics has none); an uncoupled or background solid of such a study
  drops it (`field_info` raises the reason) and validate refuses it as a stored field (definition
  `_stored_integrand_issues`): change the rule in both.
- Case gotcha: a sin(pi j / N) roller mode is even about the centre, its S_yy odd: zero overlap with TE0
  (om_forward_brillouin_gain uses sin(2 pi j / N)).

## Spontaneous Brillouin (feature brillouin_scattering; `brillouin.py`, `brillouin_drive.py`, `definition_brillouin.py`)
- Math, conventions, references and fit: `brillouin.py` header; constructor values, flow, sampling, eps per point,
  interfaces and references of the runtime: `brillouin_drive.py` header; FEM loads: fem `elastic_drives.py` (fem sub
  file). The drive is the transpose of the optomechanics overlap (non-conjugated E_c E_i, the same Nye / Johnson
  forms): change both together (Q1 cell / face drives are the transposes of `element_strains` /
  `face_displacements`: brillouin_tensor_transpose). Moduli laws are `viscoelastic.ModulusLaw.at` (the one formula),
  called once per omega array (`brillouin.modulus_values`; the scalar path of `at` / `excess` stays the Python-number
  one the harmonic terms use).
- Flow: the apply adds a BrillouinDrive (constructor = the frozen contract) in every study, inert outside
  frequency_response (validation warns); that study binds it through `solver_hooks.PhysicsDriveSolver` after the
  background stage and the static states, before `reset_frequency_response` (model sub file "Physics drives"), never
  at apply. Bind returns ONE read-only complex W (n_positions x n_parts, n_unknowns; mixed: pressure rows 0): row 0 is
  the harmonic load and every row a HarmonicSystem functional, so the spectrum is `last_functionals` /
  `solve_columns` (section "Frequency response"). It reads the optics through `solver_hooks.DriveOpticsSolver` (em
  `fdfd_2d` / `fdfd_bor`) as the background left them and never re-solves them (a changed optical system raises in
  `solve_moved_beam` / `drive_fields`). Each solid binds on its own: the m = 0 + m = 2 pair repeats the optical scan
  solves.
- The drive must be the only load (the FDT reads -Im(w^H u) of the drive alone): validation (`_other_load_issues`:
  load features, holds != 0, couplings into body_force slots), bind and every driven solve (`refuse_drive_loads`)
  refuse the same; a temperature change stays a static prestate. Reduced sweeps take one column
  (`refuse_reduced_drive_columns`, validation `_sweep_issues`).
- Both solid solvers call the module functions of `solver.py` (`checked_physics_drive`, `refuse_drive_loads`,
  `bind_drive_columns`, `refuse_reduced_drive_columns`, `record_drive_columns`); inside the drive the mesh kinds differ
  only in its geometry object (`_ElementGeometry` / `_CellGeometry`).
- optical_physics / collection_physics are kind 'str', not 'ref': a 'ref' physics Param must share the feature's mesh
  (`validate._check_physics_refs`) and the optics run on their own tensor mesh, so `definition_brillouin` checks
  name, type, beams, wavelength and grid itself (`_optical_issues`, `_collection_issues`, `_same_optical_grid`).
- Tensor (Q1) solids: planar plane strain, mechanical_loss_factor only, the optics on the SAME mesh (`_tensor_issues`;
  bind compares the centres): the drive reads the optical cells as its own (no interpolation, no window hull rule).
  Their drives use the solid's kept HarmonicSystem (runtime None, private SuperLU; section "Frequency response") for
  the functionals and column solves: one factor alive (`factor = None` before each solve), dropped after each
  frequency's readouts and in reset / publish (`_drop_harmonic_factor`), since that host factor lives outside numpy
  and no ledger sees it.
- Mirror planes count x 2 (mirror_factor): each must be held by a solid Roller / Symmetry (the even mirror of u), no
  scan offset along its normal, none with em_fdfd_bor, none with reference 'homogeneous' (the FFT needs the unfolded
  drive) (`_mirror_issues`, errors; the planes it reports skip the generic `model_mirror_issues` warning, which counts
  Fixed as a holder: `brillouin_issues(reported_planes=)`).
- Overridable (texts shared by validation and bind, `brillouin.*_CONSEQUENCE`): other sources or beams in the optics
  solve, another collection wavelength or other collection boundaries, a drive region upstream of the beam line, an
  active readout (0 there), and for reference 'homogeneous' several materials (the one with the most drive cells) or
  uneven cells (their mean spacing).
- Window rule: a sampler covers the hull of its sample coordinates plus one spacing (`brillouin.bilinear_weights`
  raises beyond), so validation keeps the drive box inside the first / last window cell centre on every face but the
  mirror planes and the BOR axis x_lo (`_window_issues`): change the clamp and the check together. Along the beam the
  drive box starts at the downstream edge of the line cell (em `focused_beam_lines` total_field_from, both solid kinds:
  the line cell's samples and stencils reach the scattered-field side), and the beam's end-level warnings are re-run
  at the corners of the scan box (`_scan_issues`, em `focused_beam_scan_messages`).
- Sampling bias: a face mean along the beam (psd low by cos^4(k h / 2)) biases the values both references read, plain
  bilinear interpolation (~(q h)^2 / 12) the local reference too, so a reference comparison misses such a bias: pin a
  new sampling path against an analytic case (selftests_brillouin_spectrum water cases).
- formulation mixed (triangles): the stress drive projects its mean normal stress onto the solid's P1 pressure space
  (`HarmonicOperators.drive_projection` -> `SolidDriveInputs.projection`, fem elastic_drives header). Unprojected,
  its non-P1 part drove the modes that only 4/3 G* and inertia hold (water: viscosity alone), a broadband background
  ~(q h)^4 / Omega^2 (brillouin_water_2d_hz at 30 nm: psd +1.6 % at the peak, +25 % at 5.9 GHz). The mixed
  HarmonicOperators therefore keep B, M_p,g and the free-pressure mask; the tensor (Q1) and displacement solids
  have no such modes.
- Moving boundary (triangles): never side samples (they reach across the staircase into the other material), the
  continuous E_par and D_n at the Gauss point itself (`brillouin_drive.py` header). Q1: the two-sided face mean (open:
  ~1.5 % low in the moving-boundary part at 10 nm glass).
- Homogeneous reference: the zero padding per axis follows the phonon attenuation (`brillouin.reference_padding`; a
  fixed padding 2 would leave a ~12-15 % image share in the 2D water cases); MAX_REFERENCE_CELLS raises at run and in
  validation (`homogeneous_padding` in both).
- Axisymmetric: two order-1 optical fields drive the solid orders 0 and 2 only, so the full co-polarised spectrum is
  two solid physics on one triangle mesh, each with a brillouin_scattering on the same optics (the one azimuthal-order
  split: `definition_helpers.ORDER_SPLIT_READERS`, root "Physics definitions"); their psd add in a derived curve (no
  combined result). Odd parity is the even solve rotated by pi / (2 m); the m = 0 torsion is dropped (its share warned
  above TORSION_WARNING). Ring weights ring_angle(m) against the BOR standing-wave power (em sub file).
- Elastic PML: drive points and reference cells on window elements only (`_drive_inputs`); the ring's absorbed power
  is part of -Im(w^H u).
- Memory: n_positions x n_unknowns x 16 B of W (a 100-position map of a 5e5-dof solid: 0.8 GB host); a streaming
  option (re-solving the optics per frequency) is open. A bind of more than one photoelastic column also keeps the
  strain operator of every drive point until it returns (fem `DrivePoints.kept`, size in its comment), which the bind
  estimate counts from the first stress drive on (`_kept_operator_bytes` in `_bind_peak`, not during the set-up) and
  the time recipe as one build per bind. The drive's `_Optical` values alias the DriveFields arrays (complex128), which
  the optics book (em `brillouin_drive_items`): the bind books only its centred copies (`_centred_copies`) and, with
  several positions, the previous position's field arrays beside the next read. `result()` is built once per bind and
  records and kept (references and peak fits), handed out as a deep copy.
- Quantum statistics need no option here (heat's thermorefractive_noise has one): psd is the classical high-T value
  per sideband, psd_stokes / psd_anti_stokes the quantum sidebands (`sideband_factors` = quantum
  `fdt_sideband_prefactors` / (2 k_B T), pinned by brillouin_fdt_oscillator); change both together.
- Not built: 3D (em_fdfd_3d has no driven solve or 3D focused source; a water focal volume is ~5e7 Yee unknowns and a
  P2 phonon side ~1e7 dofs, beyond a direct factor; brillouin.py already works on six Voigt components, so a
  `fem/elastic_drives3d.py` twin plus a solid_mechanics_3d registration would be additive, an analytic Debye
  illumination without an optical solve first); a co-moving collection beam (scans move the illumination only); an
  m = 0 torsion solid (cross-polarised shear peaks of solids); reduced sweeps of several columns (block moment
  matching); anisotropic interface eps (sides isotropic); spatially varying materials (staircase eps fallback).

## Gas films (`gas_film.py` coupling, `squeeze_film.py` / `slide_film.py` runtimes; numerics fem sub file)
- Equations, signs and the pressure scaling: `gas_film.py` header. A film is a `GasFilm` with `parts(geometry)` = a
  `FilmBlock` (own pressure unknowns: Reynolds) or an `ImpedanceTerm` (j omega Z X on the displacement: sliding,
  free-molecular), registered by `add_squeeze_film` of the mixin `GasFilmSolver` (both FEM solids).
- Driven: every HarmonicSystem of a FEM solid is built by `gas_film.harmonic_system(gas, ...)` (also PiezoSystem's); gas
  None gives the plain system, bit for bit. `GasFilmSystem` appends the pressures but keeps the structure's n unknowns
  in and out of every call: a new HarmonicSystem method taking or giving dof vectors needs its padded override there.
  Film rows are recorded right after each solve (`_record_gas`), from `film_pressures`.
- Reduced sweeps: a frequency term with a `power` stays (Reynolds films, constant Z), any other refuses (Stokes);
  'modal' refuses pressure films. `harmonic_parts` (acoustic couplings), Bloch / periodic cells, guided modes and
  azimuthal_order >= 1 refuse films; time_dependent ignores them (validation warning).
- Modal: films are evaluated in the `_modal_pencil` finish (on the merged list after a search), so every modal path
  keeps that finish. The Resonance table totals exist on tetrahedra only.
- Params and checks: `model/definition_gas_film.py` (gas state, etch holes; shared with the membrane), film models, the
  triangle feature and slide_film_damping: `definition_gas_film.py`. A new choice Param goes into its `_CHOICES`.
- Not built: films in a driven membrane, plate or shell, a moving counter wall (two solids facing each other), pressure
  in front of comb-finger tips. An incompressible film with finite gap changes under a plate (stationary, quasi-static):
  section "Fluid film under a plate".

## SolidMechanics3DPhysics / ElasticSystem3D (solid_mechanics_3d)
- Matrix-free (no CSR): `kernels3d.BrickKernels` products, every CG step a `FusedBrickIteration` and the gpu check
  blocks CUDA graphs; captured arrays and the reaction scratch: `ElasticSystem3D` comments (`_fused_operator`,
  `_reaction_key`). CG iterations scale with the longest edge: keep 3D self-test strips short.
- ElasticSystem3D keeps no u_fix / K u_fix vectors: `held_values` exists only once a hold writes a value other than a
  scalar 0 (`_held_values_for`; None = every held value 0), K u_fix is one product per `build_rhs` on the CG unknown
  (`_solution`, which also resets `_reaction_key`), and `solve` rewrites the fixed dofs of unknown
  (`_write_fixed_values`). `applied_body_force` / `applied_load` likewise wait for the first body force
  (`body_force_target`) / traction (the load kernel's has_applied_* flags skip them). A new
  writer of held values goes through `_held_values_for`; the estimate books both by feature (`_PRESCRIBING_FEATURES`,
  body_force). The reduced inverse node blocks are float32 at every solve precision (`kernels3d.PRECONDITIONER_DTYPE`,
  its error argument at the constant): formed / inverted in the solve dtype in a transient, every kernel reading them
  takes `const float*` (a new one too; block_precondition3 takes its real type from the residual, `_DTYPE_ARGUMENTS`),
  and the mixed / block-eigen float32 operator sets share the array.
- Outputs are computed on read (`SolidMechanics3DPhysics.output`; state() is a Mapping, probes and the renderer read
  through it; MechanicsFields3D holds the inputs only): `_write_outputs` only records the shown solution
  (`_ShownSolution`: the live unknown, the assembly's lambda / mu, and once a temperature input was written its free
  thermal strains alpha_i dT, so later in-place changes of dT / alphas never reach the shown outputs). Code that
  changes the unknown without a new show calls `_freeze_unknown()` first (assembly, warm start) or `_drop_shown()`
  (a solve, a selected mode, `step` before a re-assembly its solve follows: no unknown copy beside the assembly
  transients, which the estimate does not book); a new temperature input writer sets `_thermal_inputs`. One computed output is kept (the
  latest); a reader of several keeps its own references. The elastic_output kernel and its numpy twin change together.
- pcg preconditioner 'multigrid' (opt-in): design and known weakness in the `multigrid3d.py` header, the fallback guard
  in `_guarded_solve`. Self-tests `solid_3d_multigrid` and `solid_3d_multigrid_void` fail on a fallback, so the guard
  cannot hide a weak cycle.
- No optical-force coupling into the 3D solid. Strain-optic in 3D: `strain_optic3d.py` (law, strain definition, cell
  map; its header) behind solid_em_strain_optic_3d. The strain it uses is elastic_strain_* + `initial_elastic_strain()`
  (C^-1 sigma0, tetrahedra): the elastic_strain_* outputs alone leave out the strain that holds an initial stress. The
  2D solid_em_strain_optic reads the outputs, so it does not see the initial stress itself, only its relaxation.

## Triangle meshes (`solver_fem.py`, `system_fem.py`, fem/elasticity.py)
- solid_mechanics dispatches on the mesh kind (`_create_solid` -> SolidMechanicsFEMPhysics); shared with tetrahedra:
  `solver_common.FEMSolidCommon` / `HostInputCache` (a new mutation of alpha / dT / sigma0 / beta / rho calls
  `_drop_host_inputs`). What runs and what is refused: the type help and `_triangle_issues`.
- One field table (`SolidRenderer.field_infos`, class level: definitions, validation) for both mesh kinds; each
  renderer instance drops its `absent_fields` (tensor: the triangle-only Im / pressure fields; triangles:
  om_integrand), since a study without stored_fields stores every field the instance lists.
- Why the gaps stay open: the planar optomechanics overlap is written on Yee faces (needs em_modes on triangles);
  solid_em_strain_optic has no mesh_transfer (the optical force reaches a triangle solid through
  em_solid_optical_force's mesh_transfer).
- cuDSS verdict: static K gains little (2D SuperLU is fast to ~1e6 dofs); eigen (indefinite above omega_1: LDL^T) runs
  on cuDSS double / mixed; frequency response is the best candidate (complex symmetric, one pattern, 100-600
  frequencies: plan reuse). The triangle Automatic on the gpu is cudss_mixed (SOLID_LINEAR_ROLE comment): consumer
  GPUs run float64 at 1/64 rate, so a double cuDSS factor lost 2x to 8-thread PARDISO at the same fill
  (brillouin_water_2d), the mixed one won 3x with 2 refinement steps; a stalled mixed probe (thin film, high Q) falls
  back to double for good. A self-test needing a double cuDSS factor pins a cudss node.
- solid_fem_kirsch sets h_min: the default dx / 100 floored the hole sizes (1 % low stresses).
- An x / y body force is one centroid value per element (`ctx.eval_field`), so it caps P2 convergence at O(h^2)
  (sphere_breathing_viscoelastic_frequency_response).
- Pressure along the normal (`edge_pressure.py`, `boundary_load` `pressure`; the 3D rule in 2D): kept beside the
  tractions, applied only on edges with the solid on exactly one side, with the undeformed normal. A rule that asks where
  a load acts reads `solver.loaded_edges()`, not `_tractions`. On an outer face both meshes turn it into a traction.
  `fixed`, `displacement` and `boundary_load` take object outlines on triangles only (`_tensor_outline_issues`);
  which part of an outline they act on: "Mirror planes". Tractions act on interior edges too.
- Elastic PML ring (`pml2d.py` header): eigenfrequency and frequency_response, one stretch at 2 pi target_frequency in
  both (a sweep's reference: validation infos / warns on the reflection R^(f_min / target) below it). Every pencil
  term of the ring is stretched through `ElasticFEMSystem.stretch_arguments` (K via `_pencil_stiffness`, K_sigma,
  loss, mass, the viscoelastic groups, mixed D_g / B / M_p,g): a new harmonic term on the solid map takes them too, or
  the ring reflects. FrequencyTerm X and the pencil's mass are then complex (DevicePencil term bytes (16, 16)). The
  axis rule continues through the y rings (`_axis_ids`, PML only: the window-only `face_edges` would leave the ring's
  axis free). Physics drives act on window elements only (`_drive_inputs`); modal reduced sweeps refused (complex
  pencil), adaptive fine. Tetrahedra: the same rule (`pml3d.py` header, section "Tetrahedron meshes").

## Tetrahedron meshes (solid_mechanics_3d; `solver_fem3d.py`, `system_fem3d.py`, fem/elasticity3d.py)
- `_create_solid_3d` builds SolidMechanicsFEMPhysics3D on 'tetrahedra' (every feature declares both grids); what runs
  only there: the type description and validation. Conventions per topic: the headers of `solver_fem3d`, `stiffness3d`,
  `piezo_fem3d` / `piezo`, `bloch3d`, `pml3d`, `mode_shapes`, `frequency_response`, `modal`.
- Curved elements (MeshSpec.geometry_order 2, fem sub file "Curved tetrahedra"): a quadratic solid's `system.full` is
  isoparametric (`DofMap3D.isoparametric`), a linear one stays on the straight elements. A reader of the solid map at
  located points converts the locator's affine coordinates (`curved3d.p2_located`; `sampling3d.evaluate_lagrange_3d`
  does) and takes J^-1 per point (`sampling3d.lagrange_inverses_3d`), never `element_inverse_jacobians_3d` alone.
  Newton tangents are host-assembled then (`device_tangent` False, `_curved_estimates` in definition3d). Still
  straight: the fluid side and areas of the acoustics coupling, squeeze-film footprints, coupled surface tractions
  (ale); SAFE port planes and nonlinear_solid_3d refuse curved faces / meshes.
- A pressure (`add_surface_pressure`) acts on faces with the solid on exactly one side, along the undeformed normal;
  an outer face's pressure is a traction (`_apply_boundary_load`), so the tensor solid has it too.
- Outputs are lazy (`_OUTPUT_GROUPS`, both FEM solids): `_write_outputs` only marks the groups pending. Code that
  changes unknown / potential / stiffness / inputs without a new `_write_outputs` calls `_ensure_outputs()` first, and
  a new reader of `_nodal` or the per-element outputs goes through it.
- The point groups share `_point_values` (read-only: copy before subtracting alpha dT; dropped by
  `_release_point_values`): a new output at element points takes its strains from there (rows of a solid subset by
  searchsorted), never a fresh `element_strains_3d`. A new per-solve value an output group reads joins
  `_shown_solution` (snapshot solutions: `FEMSolidCommon.solution_state`).
- Piezoelectric: K_uu is the system's CSR (`system.assemble` still builds holds / active set / rigid check; its K
  factor is never made). Electric outputs are allocated per element on tetrahedra even without piezo (0); the tensor
  solid keeps them out of state_fields (its renderer returns zeros).
- Elastic PML shell: eigenfrequency and frequency_response (displacement formulation), one stretch at 2 pi
  target_frequency in both. Every harmonic term of the shell is stretched: K and loss via `_stiffness_loss`, mass, the
  viscoelastic groups (`assemble_elastic_stiffness_groups_3d(stretch=)`); a new harmonic term on the solid map takes
  the stretch too, or the shell reflects. Mixed + PML stays refused (V22: `mixed_elasticity3d` has no stretched form);
  modal reduced sweeps refused (complex pencil). The sweep reflection check is `definition_common.pml_sweep_issues`
  (both definitions); the estimators count K / M complex with a PML (`_complex_response_factor`, `stretched=`).
- Not built: stationary / time_dependent steps of a Bloch cell or a PML (`step` refuses them; only the unit strains of
  effective_properties run on a cell: section "Effective properties of a unit cell"); piezoelectric with periodic axes
  and a PML together, stress_stiffening, driven Bloch cells or time steps (triangles have them).
- Static state of a PML / Bloch cell (only `solve_static_state`, the prestress of the pencils): every static path goes
  through the `DirectElasticSystem` hooks `_static_matrix()` (PML: `static_operator`, the unstretched real K of every
  solid element; `operator` stays the stretched pencil K) and `_periodic_layout()` (Bloch, any k: the phase-1 cell
  P^T K P, gauge pins on the free rigid motions by `_gauge_columns`, pin reactions checked: unbalanced loads raise).
  A new static solve must use `_static_correction` / these hooks, never `operator` or `_solve_free` directly, and its
  factor is never handed to a pencil (another pattern). geometric_nonlinearity keeps that state linear there
  (`_linear_static_only`): a phased / stretched pencil has no tangent form.
- mode_shapes (a GUI Compute adds one in the modal studies: model sub file "GUI run features") has no memory estimate:
  r x n_surface x 24 B per value, a fraction of the eigenvectors the eigen items count (a sweep keeps one per value in
  results.npz). A new derived quantity belongs on the page (viz mode_player), a new linear field (e.g. E / D) in
  `mode_surface_tensors`. Its `window` (mesh.window, no PML shell) places the page's mirror planes, never the node
  bounds. solid_fem3d_bloch_mode_shapes pins the phase convention (the opposite sign fails by O(1)).
- Free bodies (`definition_common.free_body_allowed`, also triangles): `rigid_motions_allowed` counts the rigid motions
  (`n_rigid_motions`) instead of refusing; static solves raise while any is free (a Bloch cell: gauge pins instead),
  the frequency response does not;
  mode solvers ask them on top of n + EXTRA_EIGENVALUES and drop them below RIGID_EIGENVALUE_FRACTION. Tensor meshes
  refuse free bodies.
- Iterative static solve (a pcg 'linear' node with multigrid; `iterative_solid3d.py`, `definition_iterative_solid.py`,
  solvers sub file "elastic_multigrid"; opt-in, no size limit): real positive definite static states only. A new
  setting whose matrix is not that, or that asks `system.runtime` for a factor, goes into `refused_settings` and
  `_refused_settings` (build and validation); a new feature is refused until it is in `_COMPATIBLE`. `system._solution`
  then holds three values per kept node, not the free dofs.

## Waveguide ports (feature waveguide_port; `driven_terms3d.py`, `safe_modes3d.py`, `ports_fem3d.py`, `definition_ports3d.py`)
- Overridable refusals of a port: a solid section that changes behind the plane, ill-conditioned launch loads
  (LAUNCH_CONDITION) and excitation amplitudes (MAX_EXCITATION_CONDITION); from SINGULAR_CONDITION on they stay errors.
  A term reads the policy from `ElasticTermInputs.model_check`.
- Conventions (SAFE operators, pairing, 1 W reciprocity normalisation R(U_+, U_-) = 4 j / omega, phase rule,
  ranking, launch, amplitudes, S = B A^-1): the module headers; `selftests_ports3d` pins them (a uniform bar gives S21 =
  e^{-j k L} only because both ports use the same phase rule on translated trace meshes: change both or neither).
- Contract: `driven_terms3d.ElasticBoundaryTerm3D` (prepare / load / wave_amplitudes per frequency, one solve column
  per excitation on the frequency's factor: `HarmonicSystem.solve_block`). `matrix()` must stay None: a term adding to
  the pencil (impedance boundaries, DtN) is not built and `_solve_boundary_terms` refuses it. Terms run only in the
  direct elastic displacement sweep (no reduced sweep, piezo, mixed, prestress, periodic axes, harmonic coupling);
  `definition_ports3d` validation twins those refusals.
- A port needs pml_<face> on: the launched backward wave and the outgoing waves leave through it, and S = B A^-1
  removes its residual reflection only when every channel of every port is excited (else leakage is reported).
- The SAFE solve is dense (2N companion eig, N = 3 x plane dofs <= SAFE_DENSE_UNKNOWNS); its small-|k| accuracy comes
  from the two-sided refinement, not the eig (K_FLOOR / PAIR_RTOL are loose on purpose). A sparse shift-invert SAFE is
  the route for larger sections.
- The 3D traction comes from the device-side slab rows (K + j eta K - omega^2 M, unstretched): a port plane inside a
  PML or under a hold is refused. Runtime warnings (tracking, extra propagating modes, bi-orthogonality, leakage) go
  to `solver.runtime_warnings` and the port result's `warnings`.
- The launch zeroes every outgoing SAFE mode, evanescent ones included (`SectionModes.*_basis`, one N x N LU): a
  min-norm launch over the propagating modes only leaves an evanescent near field on the launch plane, read through
  the 3D-vs-SAFE mismatch at first order, which lifts |S_ii| above a 1e-3 PML target. A reorder of the kept pairs must
  carry `forward_slots` / `backward_slots` (`ports_fem3d._reordered`).
- Validation beyond the selftests: `examples/mechanics/phononic_stub_resonator_ports.py` (eigen pole of a side stub
  against the pole fitted to S(f); two dependent runs, so a script, not a selftest: physics never imports api).

## Prestress, damped modes, complex records (triangles and tetrahedra only)
- initial_stress_* (`materials.PRESTRESS_ARRAYS` / `_3D`, each allocated when set): static outputs add sigma0
  (`_output_prestress`), modes and responses show none; 2D columns map to fem rows by `_stress_rows()`.
- stress_stiffening / geometric_nonlinearity: the studies call the PrestressSolver hook `solve_static_state(with_loads)`
  after their background stage (`study._solve_static_states`); the kept `_prestress` enters every pencil through
  `_pencil_stiffness` (a new pencil path reads it there) until the next `_assemble` / `materials_changed` /
  `inject_source`. The hook ends by releasing the static factor or (tetrahedra, `_pencil_handover`) handing it to the
  modal pencil: one factor at a time, which the memory phases ('static state', then the eigen ones) assume.
- Complex records: frequency_probe -> `HarmonicProbeRecord` (`_record_harmonic`); while a response is shown a support's
  result is `frequency_response.reaction_table`. u_*_im fields are `requires_study` frequency_response, not in state().

## Accelerated and turning frames, superposed modes (`rotating_frame.py`, `modal_superposition.py`, `random_vibration.py`, `shock_spectrum.py`, `definition_rotating_frame.py`, `definition_modal_response.py`; FEM solids)
- Equations and signs: file headers. Displacements are relative to the frame, whose supports move with it; the value
  entered is the acceleration of the FRAME (gravity along -y is a_y = +9.81), the force is -M times the nodal
  acceleration field.
- `_external_load` adds `inertial_loads.vector()`: every study that reads the external load (static, harmonic drive,
  time steps, Newton, prestress) has it at once. `InertialLoads` keeps its own mass until the assembly or the density
  changes (`forget_mass`). The features enter through `add_frame_load` / `add_modal_result`, which refuse what is not
  modelled; `definition_rotating_frame.refused_settings` is the validation twin.
- Spin softening and the Coriolis force are in no stiffness, pencil or time step: centrifugal_load stays refused in
  every study with inertia until they are. Only `gyroscope_coupling` has them, projected on the solved modes.
- Superposition works on undamped real modes with one damping ratio. Never square-root a sum over modes by hand:
  second moments go through `covariance_columns` + `combined_fields`, which keep the cross terms (degenerate modes
  come in arbitrary combinations, only the cross terms make the result independent of them).
- The random_* / shock_* fields are on_request, computed at the first read and kept per eigenfrequency solve
  (`ModalResult.current` compares the solve object); a renderer lists them only with their feature
  (`shown_modal_fields`).

## Reduced models (features reduced_model, component_reduction; `reduced_model.py`, `reduced_model_export.py`, `craig_bampton.py`, `definition_reduced_model.py`; FEM solids)
- Equations, signs and the scaling of the circuit files: file headers. Both work on the undamped real modes and the
  pencil the modes were solved with (`_pencil_stiffness(with_loads=True)`, piezoelectric `pencil_operator`), so
  stress_stiffening, geometric_nonlinearity and a constant-voltage transducer come in through it alone.
- Computed when the result is read and kept per eigenfrequency solve; the static columns cost one factorisation then,
  which no study estimate counts.
- The left-out modes enter as K^-1 b minus the kept modes' share, never as "the high modes": any subset of modes is
  exact at rest. `left_out_frequency` is a weighted mean, not the lowest left-out mode.
- theta_i is both the charge of mode i at 0 V and the modal force per volt. Whatever scales one (depth, mirror images:
  `field.scale` x `_duffing_depth()`) scales the other, the masses and the capacitance, or the port turns active.
- A `loads` input and a prestressed solid or one with process steps exclude each other: the loads are then the static
  state (component_reduction then leaves its load vector out).
- The files hold only what `core.circuit_netlist` and `photonic_link.selftests_verilog_a.VerilogModule` read: these two
  are the only check of the text, no circuit simulator is. Element names start with the kind letter and stay unique
  without case; pins are fixed names (p, n, acceleration, loads, u<k>_<axis>).
- Craig-Bampton interfaces are rigid. Nothing here reads the matrices back: a frame joint (x, y, z, rx, ry, rz) has the
  same dofs, except that the interface centre must sit on the joint. An interface may not touch a held node (at a mirror
  plane its free rotation would be wrong).

## Process steps (features process_step, process_history; `process_steps.py`, `definition_process_steps.py`; linear FEM solids)
- Equations and the free choice in the displacement at birth: file header. Presence is decided in one place only,
  `FEMSolidCommon._keep_present_elements` in every `_assemble`: `_solid` = the elements of the running step, outside a
  solve those of the finished process (so modes, reactions, outputs see the final structure). Absent elements are not
  assembled; never give them a small stiffness instead.
- The displacement at birth is kept per element (`_birth`), not per node, and enters three times: the load of the static
  solve, the strains of a static state (`_strains`, `_point_values`: the strain fields count from the deposit) and
  K_sigma. Whatever computes a stress from `system.unknown` alone is wrong here; the feature whitelist `_COMPATIBLE`
  keeps such features out, so check a new feature against this before adding it.
- T - T_birth is written into the slot `temperature_rise_ext`: nothing else may write it (temperature_change, thermal
  couplings are refused).
- Every step re-assembles, so a solution state of an earlier solve cannot be restored: reuse_build is refused.
- Holds and tractions live on nodes and faces, not on domains: on a domain that comes or goes they would act on its
  neighbour, hence only on outer faces and lasting domains.
- The shown displacement of a film counts from the drawing and contains the extension at birth, a free choice away from
  the face it was laid on: test stresses, or the shape of a lasting domain or of that face.

## Effective properties of a unit cell (feature effective_properties; `effective_cell.py`, `definition_effective_cell.py`; tetrahedra)
- Equations, the two choices at open faces and Levin's shortcut for the expansion: file header. `EffectiveCell.solve`
  replaces the whole static solve (`_static_solve`), so no load, support or initial stress of the solid enters; the
  feature whitelist `_COMPATIBLE` and `_refused` keep them out. A new kind of load needs an entry there.
- Averages are over the box (`mesh.window`), voids included, and are nodal work `load . (E x)`, never sums over element
  volumes: only that is exact on curved elements and equals the mean stress.
- A piece that does not continue into the neighbouring cells along two directions can turn:
  `EffectiveCell._check_pieces` refuses it (`bloch3d.periodic_bodies`; the modes count its rigid motions instead).
- The exported file has the material's property names; shear expansion has none and is left out with a warning.
- Not built: triangles (a plane cell gives only part of C: draw a slice one or two elements thick, periodic along it),
  piezoelectric constants, viscoelastic or temperature-dependent cells.

## Rigid connectors (feature rigid_connector; `rigid_connector.py`, `definition_rigid_connector.py`; triangles and tetrahedra)
- Exact elimination x = P x_r + prescribed motion: `system.prolongation` (free dofs, then the free motions of each
  connector) with `system.free` already without the connector nodes. Whoever solves on the system takes both:
  `_static_correction` (through `_periodic_layout`), `ModalPencil(prolongation=)`, `HarmonicSystem(column_map=)` with
  free = every column. Code that slices K by `system.free` alone would drop the connector without a word: refuse
  (`_refuse_connectors`) or use P.
- `prolongation` is also the axis tie of azimuthal orders and exclusive with it and with Bloch cells; the refused
  settings are listed twice, `connector_issues` (validation) and `refused_by_solid` (every `_assemble`).
- A node follows one body: nodes shared with a support, a symmetry plane or another connector raise in `attach` (faces
  that only touch along an edge too). So a connector cannot reach a mirror plane.
- The unknowns are scaled (rotations by the rms distance); `basis`, `scale` and the reference point belong to one
  assembly. Loads and point masses are spread over the nodes so that the resultant is exact, and in 2D divided by
  `depth` (the thickness), as the system is per metre.
- Point masses are in `system.mass`, so modes, frequency response and acceleration_load see them; a spinning mass would
  need the spin softening too: refused with centrifugal_load.
- stress_stiffening and buckling are refused: nodal forces that turn with the body add a second-order term that
  K_sigma of the elements does not have.

## Linear buckling (study linear_buckling, `buckling.py`, `definition_buckling.py`; triangles and tetrahedra)
- `FEMSolidCommon.solve_buckling` runs `solve_static_state(True)` (whatever stress_stiffening says) and reads K_sigma
  from `_prestress[1]`, so the kept prestress is the buckling one afterwards (an eigen pencil would read the same).
  K is `system.operator` (never `_pencil_stiffness`: with stress_stiffening that would add K_sigma twice).
  Per-class hooks `_buckling_refused` / `_show_buckling_shape`; a new FEM solid needs both.
- Load factor = every load, prescribed displacement, initial stress and thermal strain scaled together, but the constant
  ones (next section). Only positive factors are reported (ARPACK 'LA' on -K_sigma x = mu K x): a new caller wanting the
  reversed load negates the loads.
- Estimates: `with_buckling_memory` / `with_buckling_time` wrap the type's estimators, which price the static solve as
  a stationary one (study type not in MODAL_STUDIES); a branch that starts to special-case linear_buckling there must
  drop the wrapper's static double count. The wrapper replaces the static method by
  `definition_methods.buckling_method` (static steps, K_sigma, K factor, Lanczos, modes): the base method must be one
  with the static keys (assemble / loads / factorise / solve / fields, ValueError otherwise).

## Constant and scaled loads of linear buckling (`buckling_loads.py`, `definition_constant_loads.py`; every type)
- (K + K_sigma(constant) + lambda K_sigma(scaled)) phi = 0, K_sigma(scaled) = K_sigma(every load) - K_sigma(constant)
  (`split_pencil`): the static state shown stays that of every load (lambda = 1), one more solve on the same K factor
  gives the constant one. Without constant loads nothing of this runs. K + K_sigma(constant) must be positive definite
  (`require_stable`: pivot signs; solids: `eigsh_buckling(unstable=)`), else the refusal of `unstable_text`.
- Marking: the switch `constant_load` on each load feature and on supports that prescribe displacements; a physics
  setting for what no feature makes: `constant_coupled_loads` (source slots), `constant_initial_stress` (solids), the
  plate's `constant_n_xx / _yy / _xy`, which add to the prestress in every study. Springs belong to K; the pressure in a
  crack always scales. BucklingMode.text, the solve info and the table say what the factor multiplies.
- Solids, beam and frame (`SplitLoads`): `with_constant_loads` applies a ticked feature a second time with the solver's
  load attributes swapped (`ConstantLoads.active`). So a new load type of these solvers adds the attribute it writes to
  `_empty_loads` (a source slot also to `_coupled_inputs`), or its constant part lands in the scaled loads too and
  counts twice; and it must not alter anything there that a second application may not repeat. A later support that
  sets a dof's value takes it out of the constant part (`drop_constant_hold`). `prepare` drops `constant_loads`.
- The mechanical loads of beam and frame also keep a `constant` flag each (last entry of the load lists), which
  load_path (frame) and frequency_response read, not the swapped inputs.
- Shell: no swap, each load keeps its `constant` flag, which the frequency response and load_path read too;
  layers and thermal loads have one for buckling only (`LayerStack.constant_conditions`).
- `constant_coupled_loads` of the shell holds in all three studies: `_external(constant=True)` takes the source slots
  and `_driving_loads` leaves them out. A coupled temperature is constant outside buckling anyway, so whoever counts
  couplings as loads asks `force_couplings`. The plate has no such setting (a constant transverse force does not change
  its linear vibration): validation warns that the force is a drive.

## Electrostatic bias (feature electrostatic_transducer; `electrostatic_bias.py`, `definition_electrostatic_bias.py`; FEM solids)
- `solid.electrostatic_bias` (one per solid, None in prepare, set by the feature) couples solid and electrostatics
  inside the solid's own solves; no moving_mesh physics. The partner is found by name at the first solve and used by
  duck typing (`electrode_field(name)`): mechanics never imports physics.potential. Never combine it with
  electrostatic_solid_force on the same solid (validation refuses: the force would count twice).
- Force = exact derivative of the discrete field energy (`fem/shape_derivative.py`) pulled back by the transpose of
  the mesh motion (`fem/mesh_extension.py`): u -> vertices (`BodyTrace`) -> gap (`MeshExtension`). Force, K_e and eta
  are consistent only while all three use the same two maps; a change of one side needs its transpose.
- Signs: F = +dU/dX at fixed voltage; pencil K - K_e (K_e > 0 softens), + eta eta^T / C_0 at constant charge; eta =
  dQ/du = dF/dV; q = C_0 v + eta . u, i = j omega q (exp(+j omega t)). Capacitance, charge and eta are kept for the
  drawn half and per metre; `field.scale` x `_duffing_depth()[0]` is applied once, in the records and results.
- Equilibria are solved at a given deflection of one control vertex, the voltage follows: a solve at a given voltage
  (stationary, modes) searches along that curve, which is how it knows it is above pull-in. The iteration stalls near
  the fold at fixed voltage: do not replace it by a Picard loop.
- `_static_solve`, `solve_static_state`, the harmonic load (+ ac_voltage eta), its output rows, the frequency record
  and `_dynamic_step` each have one bias branch; `prestressed` is True with a bias, so ask `stress_stiffening or
  geometric_nonlinearity` where the stress itself matters. A new solve path of the FEM solids needs its own branch or
  a refusal (buckling, Duffing coefficients and waveguide ports refuse).
- The electrostatics is left solved at the shown position with its electrode voltage put back to the nominal value
  (the bias): its scalars read the live operator, so a point is shown again by a new solve, not by restore_solution.
- frequency_response linearises about the field, initial stress and thermal strain only (as stress_stiffening there):
  a static load that matters for the bias point is not in it.
- Dynamics: `ElectrostaticBias.step` repeats `LinearDynamics.step` from saved attributes until the force is that of the
  end position; an attribute added to LinearDynamics that step() changes must join its `names`.
- K_e is dense over the displacements the field acts on (`MAX_FORCE_DOFS`): a dielectric solid counts every node.
- Release voltage: rigid frictionless plane, linear solid, voltage over the total contact force; no adhesion. The path
  starts at the first touch, so it needs that open state to exist: a face whose own ripple is softer than K_e there
  diverges ("no release voltage" warning). No contact in time: a closing gap ends the run.
- Surface vertices on an outer face of the window neither move nor carry force along its normal (`MeshExtension.walls`,
  applied to motion, force and K_e alike): the field energy grows with the window, which would pull the corner outwards.

## Structural dynamics (setting time_integration; `structural_dynamics.py`, `definition_dynamics.py`; FEM solids)
- `DynamicSolid` is the FIRST base of SolidMechanicsFEMPhysics / SolidMechanicsFEMPhysics3D. A mixin cannot override a
  method the solver class defines itself, so each solver calls the hooks explicitly: `_init_dynamics(dynamics)` before
  prepare, `_reset_dynamics()` at the end of prepare, `_dynamics_materials_changed`, `_reset_dynamic_state` in
  reset_records, `_dynamic_counters` in work_counters, `_check_rate_field` in the field lookups, and in step()
  `if self._dynamic_step(t, dt): return`. In step() any transient_coupling handover stays FIRST (it calls
  `_check_transient_coupling()`, which refuses what its own Newmark step does not carry); `_dynamic_step` comes
  after it. Per-solver hooks: `_refuse_dynamic_settings`, `_dynamic_held_index`, `_dynamic_nodal`, `_initial_dofs`,
  `_initial_vector`, `_dynamic_depth` (2D thickness).
- create passes `dynamics` (definition_dynamics.dynamics_settings) only in a time_dependent study the solid takes:
  dt_limit is then time_step, and a background physics must keep an infinite dt_limit. `steps_in_time` follows the
  setting; the runner's end flush step(t, inf) only records probes.
- `LinearDynamics`: generalised-alpha form (`nonlinear_solid.time_parameters`; newmark = alpha_m = alpha_f = 0). One
  linear correction per step from the held-value predictor; J_FF is factorised per step size (cached for one dt,
  released and refactorised when dt changes). A material or held-set change rebuilds the operators (same layout or
  RuntimeError). Reactions are the end-of-step residual on the held rows (`accept_solution(residual=)`).
- Its estimate (`with_dynamics_memory`) replaces the static method by `definition_methods.dynamics_method` (assemble
  K / M / C, start acceleration, J_FF factorised per step size, generalised-alpha steps): the base must hold exactly
  one method with the static keys; the wrapper's items join through `with_methods(given=)`.
- Feature values of t: Params flagged `time_dependent` (definition_dynamics.timed). The applies route them through
  `time_values` + `follow_time_loads` / `follow_time_held` (solver followers evaluated at the END of a dynamic step,
  at t in a quasi-static one), never through BuildContext.follow_time (evaluated at the step start: wrong for an
  implicit step). A value of t replaces the reused-sweep follower of that feature. Tensor meshes refuse them.
- Refused (validation and runtime): mechanical_loss_factor (no causal time form), relaxation branches (internal
  variables), piezoelectric on tetrahedra, stress_stiffening, geometric_nonlinearity (nonlinear_solid has its own
  dynamics), mixed, PML, periodic, azimuthal order, generalized plane strain, plane stress with a viscosity, free bodies. Viscosity /
  bulk_viscosity enter as the Kelvin-Voigt V from `_unit_group_stiffness`.
- Rate fields v_* / a_* live in `_nodal` (probes, snapshots via solution_state / restore_solution);
  kinetic_energy_density stays the static / harmonic output (0 in a transient). Energies are `scalars()` (scalar
  outputs, 2D x thickness).

## Geometric nonlinearity (tetrahedra, triangles)
- The 'when_slow' held tangent factor (`TangentPolicy`) lives only inside one `_nonlinear_state` (reset there and
  before a cold ramp): any other factorisation on the 'linear' runtime replaces it, so never reuse it across solves.
- Factor / solve layer of both FEM systems: `system_fem.DirectElasticSystem`. 3D geometric nonlinearity (not piezo)
  defers K (`assemble(defer_operator=True)`: built at the first read of `operator`): "assembled?" checks go through
  `_operator_missing()`, never `operator is None` (that read assembles K).
- Device tangents (3D: gpu backend and a cuDSS 'linear' back end): held `policy.data` is device data, so code using the
  assembler's data goes through its methods (`full_product`, `solve_tangent_device`), never
  `assembler.full(data) @ host_vector`. Memory and the shared K / tangent block pattern (counted once, under the
  stiffness): fem sub file "Device tangents", "Block patterns". `newton_proposer` drops the full tangent data before
  each factorisation (only the free-free copy reaches the factor) and modified Newton holds only the host held-dof
  rows (`tangent_update.HeldRows`), dropped as soon as an iteration refactorises: the estimate books the full values
  in the 'Newton tangent assembly' phase. The reused factor's lift is rows^T correction, exact only for a symmetric
  tangent: a non-symmetric term (follower loads) must keep the held columns instead.
- Robustness (`nonlinear_start.ramp`): every Newton step is taken in full (DampingSettings min_relaxation 1). No line
  search on the free residual norm: on a thin body (solid_fem_nonlinear_curled_film) a correct bending step raises that
  norm 10^2 - 10^4 x through the membrane strain of its rotation and the next correction removes it, so Armijo on it
  (or the relaxation halving) stalls Newton at a few % of the load where full steps converge; globalise by the load
  increment instead. A cold ramp brings sigma0 - beta dT in with the loads (`scaled_stress`: a new
  StressField object per increment, so the 3D device assembler re-uploads S0 once per increment), and an increment that
  does not converge is retried from the last converged state at half size (`MAX_STEP_CUTS` per ramp, growing back
  after each success). `latest` carries the stress fraction: a force kept from a partial-stress increment is never the
  final residual. `solve_static_state` refuses an unconverged state (`_require_converged_state`; overridable: the
  pencils then linearise about the last iterate; a non-finite one always raises); a stationary solve keeps the
  warning path. duffing_coefficients passes `max_cuts=0` (its amplitude search retries smaller itself).
- Case gotcha: prescribed_displacement_domain on every node of a 3D selection locks cross-section rotation; a deflection
  hold on a whole end face of a thin structure adds a spurious quartic energy (Duffing alpha + 2 .. 5 %): the Duffing
  self-tests hold mid-plane / mid-line nodes through the API and take k from a linear-load solve (fitting k too trades
  ~1 % against alpha).

## Topology optimisation (`solid_design.py`, `definition_solid_design.py`, fem `element_work.py`; study optimization; FEM solids)
- Equations, signs and the self-weight choice: header of `solid_design.py`. J is maximised, so the stiffest structure
  has compliance at weight -1. Compliance needs no adjoint solve; every other objective shares one
  (`solve_homogeneous` on the held factor).
- What the gradient covers is the allow-list `_COMPATIBLE` / `_COMPATIBLE_SETTINGS` (validation, which every build
  runs): a new feature or setting of the solids is refused until its term is in `_design_gradient` (or it does not
  depend on the design); then it joins the list and the gradient self-tests. `SolidDesign._refuse_design` lists the
  known solver states that reach the solid without a feature of its own (couplings): a new kind of coupled load or
  strain is added there.
- The design scales youngs_modulus and rho of the drawn material and body forces through `_designed_body_force`
  (every body load goes through it before assembly). Drawn void, c_ij, the moduli route and viscoelastic elements under
  a design are refused at build: there is no youngs_modulus to scale.
- The drawn youngs_modulus and rho are read once (`SolidDesignRegion.kept_arrays`), and `materials_changed` cannot tell
  a repaint from the design's own write. So one of a state field or t under a design is refused at build, and a reused
  sweep build that would repaint one builds every value (`sweep_reuse.design_repaints`). poisson_ratio, alpha and
  materials beside the design may change.
- `design_density()` is that of the shown solution (`solution_state` 'design'); restoring one never writes the regions'
  design variables.
- `ElementWork` repeats the quadrature degrees of the assembler: change them together, or the gradient is no longer
  that of the assembled matrix.
- Triangles have one density per element and no `map.layout`: no minimum widths, no layout export. Tetrahedra get both
  with extrude_axis 'z' (columns on a planar grid).
- Mirror planes: compliance counts the unfolded solid (`touch_factor`), displacement and stress means the drawn part.

## Nonlinear solid (type nonlinear_solid; `nonlinear_solid.py`, `constitutive.py`, `material_points.py`, `contact.py`, `contact_pair.py`, `contact_search.py`, `inelastic_laws.py`, `inelastic_data.py`, `viscoelastic_laws.py`, `cure.py`, definition_nonlinear_solid.py, definition_material_laws.py, definition_contact.py)
- Separate 2D type on triangles only (P1 / P2, plane strain or axisymmetric; no plane stress, no tensor meshes; 3D is
  the type nonlinear_solid_3d, last bullets):
  a material law per domain (`constitutive.LAWS`): the physics settings give the law of every element no
  `material_model` feature names (the last feature wins); the constants are Params of settings and feature
  (definition_material_laws), E / nu / rho / alpha material properties. Plasticity, creep, anand and
  viscoelastic are small strain (F -> eps = sym(F) - I, P = sigma); neo_hookean / mooney_rivlin are total Lagrangian.
  Equations, sign conventions and the generalised-alpha residual: module headers.
- Material models take reduced F rows (fem sub file "Total-Lagrangian kernels") and return (P, A, trial history,
  Cauchy); history is committed only by `_commit`, so a failed or cut increment never touches it. A new model returns
  a symmetric A (the 'linear' factor is the symmetric one) or the factorisation must change; it raises
  FloatingPointError on a local failure (Newton turns it into a step cut), never returns NaN.
- A new law = one `constitutive.Law` entry (respond, constants, history layout, equivalent strain, finite, factors,
  check) + its Params in `definition_material_laws` (LAW_CONSTANT_PARAMS with visible_if, choice label,
  the help's formula). `respond(F rows, Parameters, history, LawStep)`: LawStep has dt and the point temperatures [K] at
  the start and end of the step; a new constant is a field of `Parameters`; every inelastic law keeps
  `inelastic_work` [J/m^3] in its history (the solid_average feature reads it). A law without E / nu sets
  elastic_constants False; one that needs T itself (anand; viscoelastic for some constants: a function of them) sets
  reads_temperature, so the reference-temperature checks judge it like a law with a factor (ask
  `constitutive.reads_temperature`, not the field). Constants that are no plain floats (tables, choices) come from
  Law.convert, history arrays sized or started by the constants from Law.start. Nothing in the solver, the assembler or
  the features names a law; use the tuples CREEP / RATE_DEPENDENT / INELASTIC, not lists of names.
- `inelastic_laws.py` holds the point equations of anand and chaboche_plasticity (derivation, tangents and their proofs
  in its header) and `falling_root`, the bracketed Newton for a new scalar return. Laws that flow along the trial
  deviator (creep, anand) only supply d(q_trial) and its slope to `constitutive._radial_flow`. The Armstrong-Frederick
  tangent is unsymmetric; its symmetric part is returned (positive definite for constants >= 0), so Newton converges
  linearly where the loading direction turns: compare it with symmetrised differences, never raw ones. The kept state is
  the back STRAIN (X_i = 2/3 C_i a_i), so that C_i(T) needs no rate term.
- `viscoelastic` (viscoelastic_laws.py, cure.py) uses the frequency-domain convention: E, nu are the RELAXED moduli, the
  relaxation_branches add on top (its own table Param, any number of rows with a pair G_i, K_i per time; the material
  properties shear_ / bulk_relaxation_modulus_i belong to the linear solids). A stationary increment sets
  LawStep.relaxed and gives the relaxed response (omega -> 0); dt = 0 alone is the instantaneous one (starting state of
  dynamics, Rayleigh K0). All stress is kept incrementally per branch (row 0 = the relaxed part): that is what lets the
  moduli grow with the cure without making stress. What does not depend on the strain is computed once per increment
  (LawStep.cache, keyed by the committed history object): never mutate a committed history. The strain is linear over
  the step: a load applied at once is seen as a ramp over the first time step, so resolve that step where its fast
  branches matter. T at the START of a step counts too (rise_start), unlike the temperature factors. The contact
  penalty scales with youngs_modulus, here the relaxed one: raise penalty_factor for a glassy contact.
- Published constants: `inelastic_data.INELASTIC_DATA`, chosen by material_model 'library' + library_law. Read a law
  through `resolved_law` / `law_assignment`, never `values['material_model']`: 'library' is no constitutive.LAWS name.
  A record holds only published numbers, their reference and what is not known about the fit; its numbers
  show in the help and in a validation info. An Arrhenius rate A exp(-Q / (R T)) is creep_coefficient A with the
  creep_rate_factor exp(-Q_R / T): no second form.
- `MaterialPoints` dispatches by group (points of one law with one set of constants); history = a tuple of one dict per
  group. One group runs without gather / scatter; keep it so. `linear_elastic` there means EVERY group with constant
  moduli (the kept-K path).
- Temperature: `TemperatureInput` = temperature_change features (delta_T x factor(t)) + the coupled slot temperature_rise,
  dT per element above the stress-free state. Small-strain laws subtract alpha_i dT from the diagonal strain
  (viscoelastic with expansion_above_transition: the two-slope strain of `transition_strain`, formed in
  `MaterialPoints.step`);
  hyperelastic laws split F = F_e diag(1 + alpha_i dT) (P and A pulled back in `MaterialGroup.respond`, so a law never
  sees the thermal part). Temperature factors multiply constants (`Law.factors`: constant -> factor name) at the END
  temperature, once per increment; T = reference_temperature + dT, so heat's T0 must equal it
  (`stress_free_temperature_issues`, build backstop `check_stress_free_temperature`). The factor Params are kind 'str'
  because of the name T: nothing tracks a swept or renamed parameter inside them.
- Stiffness of the temperature: `constitutive.ELASTIC_FACTORS` (youngs_modulus_factor, poisson_ratio_factor) in
  `Law.factors` of every law that forms sigma = C(T) : (eps - eps_in) from kept inelastic STRAINS; that total form is
  what makes a closed temperature cycle stress free. A law that keeps stresses (viscoelastic) or has no E
  (mooney_rivlin) must not list them: `MaterialGroup` and the validation refuse. A library law takes them from the
  settings (`resolved_law`). Fixed references: contact penalty and cohesive zone read youngs_modulus without the factor,
  Rayleigh K0 the moduli at reference_temperature. Ask `definition_material_laws.constant_stiffness` for "K is kept"
  (estimates, load ratios), `linear_elastic_only` for "no inelastic strain".
- c_ij elements (`anisotropic_elasticity.py`, crystal entries included) belong to linear_elastic alone:
  `_assign_materials` splits a law's points into an isotropic and an anisotropic group, any other law on them raises
  (validation: `_anisotropic_issues`, per domain). An element counts as c_ij when a material sets one entry, E and nu
  fill the unset ones; without any the isotropic path is unchanged. Read `self._elasticity`, not
  `materials.youngs_modulus`, which is 0 on a c_ij-only cell: `.solid`, `.modulus` (largest Young's modulus along an
  axis: penalties, cohesive zone). Planar needs c13, c23, c33 too (stress_zz), unlike solid_mechanics' plane strain. No
  shear_modulus / bulk_modulus route (`definition_common.CIJ_ONLY`).
- Stationary with a slot that changed after a solve starts again from the reference state (the answer depends on the last
  temperature only). time_dependent: the slot of the last tick, linear over the step, one step behind heat; the state
  dynamics start from holds the slot's value. A quasi_static run ends with `_solve_last_step`
  (`final_temperature.FinalTemperature`): the last step again from the state at its start (`_step_start`), in two
  halves, to the temperature it first ended at and on to the final one (reasons in the header of
  `nonlinear_solid.py`). New state that an accepted increment changes must be restored there: `_u` and `_history` are
  replaced, never written in place (keep it so), contacts and interfaces are copied by their attributes (`_held`).
- Laws of both kinematics in one body share the weak form int P : grad du; a small-strain law is not objective, so
  `_commit` warns above ROTATION_LIMIT in a mixed body.
- `strain_*` outputs are total (thermal part included), `inelastic_work_density` counts the energy stored by kinematic
  hardening; for viscoelastic it is the dissipated energy alone. Heat from it: solid_heat_inelastic_work
  (coupling sub file), which reads `element_history` and `time`; none from cure or friction.
- Time functions: features hand callables of t evaluated at the END of each step (`_time_function`, Param
  time_dependent), never follow_time setters (those set start-of-step values, wrong for an implicit step).
- Stationary: everything at t is ramped over load_steps (load factor scales loads, held values and plane motions);
  creep is inactive there. time_dependent: dt_limit = time_step; history and creep advance with t; dynamics adds
  M / Rayleigh C; `_march` halves an increment up to max_cuts deep (work counter step_cuts).
- The deformation history cannot survive a re-assembly: `materials_changed` after a solve and `_assemble` after a
  solve raise, except for a change of alpha alone (secant: it counts from the next increment on). A sweep must
  rebuild the physics; a state- or time-dependent E / nu / rho material expression is refused this way (validation
  warns and names youngs_modulus_factor).
- Contact: `RigidPlaneContact` (feature rigid_contact: plane, disc or bore, moving) and `MortarContactPair`
  (contact_pair: segment-to-segment mortar between two bodies of the physics, multipliers at slave nodes), both with
  optional Coulomb friction, share one protocol (contact.py header: bind, groups, evaluate -> (force, tangent, record),
  needs_rounds / round_update, save / restore, accept, refresh_candidates, table_row, curved). `tangent()` returns
  (members, blocks) per group and is called only where `_newton` factorises: keep Hessians and outer products in it,
  for the loaded members alone (a pair's W x W node rows over every slave node cost more than the force). `_newton`
  never looks inside a contact: a new contact kind implements the protocol. The features and their validation live in
  definition_contact.py; `RigidPlaneContact` keeps its name and argument order (subclassed elsewhere).
- A body held only by contact fails the rigid-motion check at assembly (validation asks for a support): hold the
  tangential direction (roller) and drive the normal one by displacement or contact motion. Rigid contact points are
  the edge nodes (lumped weights int N_a ds), never Gauss points: more points than gap values per edge stalls the
  augmented-Lagrangian rounds at the contact front. eps uses the local edge length (graded meshes).
- Friction (Laursen-Simo, symmetrised): the bound mu pbar is frozen within a Newton solve and updated by the rounds
  (`_increment`), so any friction runs rounds even with the penalty method; stick needs a bound > 0 (no tangential
  spring off contact). Committed state (s_n / u_n, lambda_T) moves only in `accept`; save / restore wrap the rounds
  of a failed increment. A stationary study ramps every load at once: sequenced loading (press, then shift) needs
  time_dependent ramps.
- Curved obstacles and pairs add p H_g / q H_s: the tangent is indefinite, `_assemble` sets
  `linear_solver.positive_definite = False` (LDL^T). A new curved contact sets `curved = True`.
- Pairs: the two bodies must not share nodes; touching bodies are drawn apart by a void clearance (elements of
  youngs_modulus 0), which the mesher fills (a thin strip can get slivers or a fine boundary split there: the
  slave-side edge lengths set eps_A, so the penalty patch test needs even slave edges). Candidates (contact_search,
  facing threshold FACING) are refreshed at the start of every increment and the pattern rebuilt only then
  (`_refresh_contacts` -> FiniteStrainAssembler.set_extra_groups; the elastic K and the dynamic M / C are recomputed,
  and the factor needs a new plan: `SolverWork.plans` in the estimate); a node moving more than
  search margin / 2 within an increment raises ContactSearchStale, which `_newton` turns into a step cut, never a
  mid-Newton rebuild. m_A and eps_A count only slave edges with a candidate (a side edge at a corner adds nothing).
  MAX_MASTERS_PER_NODE bounds the node rows (distinct dofs of a node's candidate pairs): strongly graded meshes need an
  explicit search_distance, and so does an outline with long edges far from the contact (the default margin follows
  the longest outline edge). Outline edges along a thin clearance can be about half the requested size.
- Self-contact (`self_contact.py`, feature self_contact, 2D only): `MortarContactPair` with one edge set as slave and
  master. Each opposing edge pair is used in one direction (rank along the outline, slave = lower), never both: two
  directions constrain one gap twice. `_select_pairs` also drops shared-node neighbours and wall pairs (each edge behind
  the other: the two faces of a thin wall have opposed normals too); an accepted overlap beyond `_THROUGH` raises, since
  the next search would read it as a wall. The outline's origin moves only until the first touch (multipliers sit on
  the slave nodes). P2 cover is frozen within a Newton solve and settled by the rounds (live cover flips at slot ends
  and costs iterations). Faces that land all at once (seen on a flat elliptic hole, P2) take many step cuts.
- Mortar segments: a slave segment is cut by the master segment ends projected along the averaged master vertex
  normals, except at a master corner (normals more than 30 deg apart), which keeps each edge's own normal (an averaged
  corner normal tilts the end and puts a 6e-5 relative pressure error on a patch). P2 corner basis functions are
  negative on half their edge, so a partly covered P2 node can get a weighted gap of the wrong sign: such nodes are
  active only when their master coverage is complete (`_COVER_TOLERANCE`) and open points are never cut from the
  segment. Make the smaller (or more finely meshed) surface the slave.
- linear_elastic with constant moduli (2D and 3D) keeps K per pattern (`_elastic`, set by `_elastic_stiffness` in
  `_assemble` and at every pattern rebuild, before `_dynamic_matrices`): f_int = K u, tangent = K + contact blocks, and
  `_newton` returns no point values (`_commit` evaluates F and sigma once). Thermal strain stays on it: f_int = K u -
  f_th, f_th assembled once per increment (`MaterialStep.thermal_force`), no part in the Jacobian. Surface terms add
  blocks to the pattern through the contact protocol; a volume term that changes the Jacobian must leave this path, as a
  stiffness factor of T does (`MaterialGroup.constant_stiffness`; it also ends the 3D factor reuse).
- Newton (`_newton`): the force scale keeps the first residual of the solve (rigid motion before contact has a
  round-off external force), the solve also ends when the update falls below ROUND_OFF_STEP x the mesh extent (stiff
  penalty contact has a round-off residual floor above tolerance x scale: tolerance 1e-9 is the practical floor with
  contact), and a bisection line search on the potential's slope R . du (curvature condition LINE_SEARCH_CURVATURE,
  at most LINE_SEARCH_BISECTIONS points, not counted as iterations, work counter line_search_steps) breaks the
  two-cycles of frozen-bound friction and of a contact set flipping between iterations.
- Pressure on the surface (`pressure_load.py`, feature pressure_load of both types, definition_pressure_load): runs on
  the `contacts` list; `follows` = normal and area of the deformed surface. The factor path is symmetric, so tangent()
  returns the symmetric part of the load stiffness and `_newton` completes the step for the rest by GMRES on the held
  factor (`_with_load_stiffness`; it vanishes unless the rim of the loaded surface is free). Code that adds a second
  linear solve between `solve_tangent_reduced` and that call breaks it. `follows` False (dead) adds no block and keeps
  the 3D factor reuse, whose test reads `getattr(contact, 'follows', True)`; small-strain laws take only this form
  (refused otherwise, override). Facet rules must stay exact for the polynomials, else closed surfaces lose their
  balance and symmetry. solid_mechanics(_3d) with geometric_nonlinearity has no such load.
- Estimates (2D and 3D `_counts`): unknowns, elements and points are the stiff materials' share of the mesh
  (`definition3d._solid_fraction`), since contact models surround the body with void; `_build_time_estimate` prices the
  assemblies of `_assemble` (2D: the linear K and the tangent pattern, 3D: the pattern only, K is deferred).
- Reactions are the end-of-step residual at held dofs (inertia and damping included; `ElasticFEMSystem.accept_solution`
  with `residual=`), never K u - f.
- 3D (type nonlinear_solid_3d; `nonlinear_solid3d.py`, contact*3d.py, definition_nonlinear_solid3d.py, registered by
  definition_nonlinear_solid.register): a subclass of the 2D physics on tetrahedra (fem.finite_strain3d). Only
  `_assemble`, features, outputs and probes are 3D; `_newton`, `_march`, `_increment`, `_dynamic_increment` and
  `_commit` are the 2D ones (edit them dimension-free: loads are (unit vector, factor) pairs, `system.components`,
  the layout of F from its columns). The material models take full 9-row F there (`constitutive` picks the layout).
- 3D state, holds and outputs live on the FULL-mesh map (ElasticFEMSystem3D: no solid map); dofs of no solid element
  are neither free nor loaded (tractions keep only faces beside a solid element; a traction on none raises). The
  system subclass turns a failed tangent factorisation into a step cut and reuses the factor of the constant
  linear-elastic Jacobian (no contact, no pressure that follows) while dt is unchanged (module header): a new
  state-dependent term in the Jacobian of linear_elastic must disable that reuse. No mean dilatation / F-bar: P1
  locks for J2, creep and nearly incompressible hyperelasticity (validation warns).
  Curved (P2 geometry) meshes are refused.
- 3D contact points are the face nodes with lumped area weights (P2: A / 12 corners, A / 4 edge nodes, not the
  consistent 0 / A / 3: inert corners would leave the front unconstrained); pressure_max is the recovered corner
  pressure, so the P2 corner / edge split never reads as an oscillation.
- 3D contact follows the 2D contact protocol: `RigidPlaneContact3D` (contact3d.py, planes and round shapes) and
  `MortarContactPair3D` (contact_pair3d.py, search and clipping in contact_search3d.py; `groups` = the pair blocks, then
  the slave-vertex rows by width). `groups` hold SCALAR dofs (block 3; 2D: vector dofs), blocks are 3 r wide; springs
  and interface layers on the `contacts` list follow the same rule (interface_terms). A pair makes the pattern come from
  all groups (`coupling_groups`) and lets `set_extra_groups` rebuild it. Features: definition_contact3d.
- 3D friction is a vector return map (`coulomb_return_3d`, frozen bound): its tangent is symmetric in slip too (D = (b /
  |q_trial|)(I - e e^T)), so no unsymmetric factorisation; the pressure dependence of the bound stays with the rounds.
- 3D round obstacles (`round_obstacles3d.py`: sphere, socket, cylinder, bore): the friction force is J^T q of a slip
  vector w(y), never a traction projected afterwards: only the gradient of a potential of w keeps the tangent symmetric.
  `accept` carries lambda_T to the new tangent plane; `tangential` and the record's 'traction' are in the coordinates
  of w ('friction' is the vector on the solid). A pressed point beyond a quarter turn round a sphere in one increment is
  a step cut (ContactSearchStale). F_n / F_t of round shapes are sums of nodal sizes, of a plane the parts of the sum.
- 3D pairs: multipliers sit on the slave face VERTICES (linear hats) for P1 and P2, and the mean gap divides by the
  COVERED weight, not the lumped one: a partly covered vertex keeps the pressure of its covered part (2D switches such
  nodes off). Slip and friction vectors live in the master's reference tangent plane; `accept` carries lambda_T over.
  Every force term must stay the gradient of a rigid-motion invariant, that is what balances the moment. The mortar
  cells are frozen in the tangent: finite-difference checks set `frozen_points`.
- 3D pair geometry: draw a void clearance about one element thick and give it as `contact_offset` (the gap is counted
  from it). The offset acts like a rigid layer: where the master surface turns by an angle, the bodies slip by offset x
  angle, so keep it thin with friction. The faces are flat (no averaged normals): the facet sagitta h^2 / (8 R) must be
  small against the approach. A true overlap beyond the search margin is not seen (it can be the far side of a thin
  body); an offset larger than the drawn gap by more than the margin stops the solve.
- Other physics read a pair through `contact_points()` (per integration point: slave / master mesh face and element,
  their corner nodes and barycentric coordinates, weight, gap, pressure) and `nodal_state()`; both describe the last
  converged solve of the run and are not part of `solution_state`. `drawn_points()` is the same table before the first
  solve, pressure 0. Heat and current through a pair: `contact_conduction.py` (law, signs, limits in its header; its
  coupling types: `coupling/definitions_contact_conduction.py`).

## Springs, interface layers, cohesive interfaces (`interface_terms.py`, `interface_solids.py`, `cohesive.py`, `definition_interface_layer.py`; triangles / tetrahedra)
- Laws, signs and the constrained-film assumption: headers of interface_terms.py and cohesive.py. Side 0 = the
  selected object, normal from side 0 to side 1, reported force = on side 0 (springs: on the solid).
- Doubled dofs: `with_interface_layers` wraps the types' create and calls `split_interfaces` ONCE, before any feature
  (holds, probes and loads see the split map); it needs the materials applied and the solid mask final (a stiffness
  reaching 0 later raises). Copies are the last ids of the full map; mesh nodes are never doubled. Collect facet dofs by
  `system.global_ids_of_edges` / `dofs_of_faces`, never by `full.face_dofs` (every side): a support ending on an interface
  must hold its own side only. Node-based displays and node probes show the first side.
- One term list `system.surface_terms`, two routes: linear solids sum `term.matrix()` into `system.operator` at
  assemble (so modes, buckling, responses and dynamics carry it; loss operators and the output stresses do not),
  nonlinear solids run the same objects through the contact protocol (`contacts`, no rounds). Without a term every
  hook returns at once: keep the matrices of such models bit-identical.
- The linear solids' Newton tangents (geometric_nonlinearity, duffing, electrostatic_transducer), mixed u-p,
  piezoelectric, periodic, PML and guided formulations refuse springs and layers in the solver AND in
  `_refused_settings`: a new formulation decides in both places.
- Cohesive: damage moves only in `accept`; the mode ratio of a damaged point is the committed one, which keeps the
  tangent symmetric and exact. The tangent is indefinite (`curved`: LDL^T). Points are the trace nodes (Lobatto),
  Gauss points let the traction oscillate at the crack front (P2 faces fall back to them: corner weights are 0).
- `crack_area` / `interface_area` are plain lengths / areas (axisymmetric too), energies and forces are whole rings.
- The error indicators take springs and elastic layers as known tractions; cohesive layers on P2 faces are left out
  with a warning (section "Error indicators").

## Cracks (`fracture.py`, `definition_fracture.py`; triangles, linear solid)
- Integrals, tip axes and signs: header of fracture.py. The slit is the interface split without a layer:
  `with_interface_layers(create, facets_of)` puts the crack edges into the one `split_interfaces` call; `solver.cracks`
  are no surface terms (no matrix), they add the pressure to `_external_load`.
- `_assemble` ends with `crack.bind`: tips (ends the split left shared) and ring radii follow the solid, the supports
  and the line loads, so what a ring must not reach raises at the build. Whatever new input puts a force, a strain or a
  stiffness jump into the solid must enter the integrals (`_body_force`, `_edge_part`, `_obstacles`) or be refused:
  without its term J depends on the ring. Inertia and process steps are refused.
- Free strain and initial stress are piecewise constant: their gradient is a jump on the element edges, not an element
  term. Keep these sums on the values of the elements, never on nodal averages.
- Not in 3D (no drawable sheet between tetrahedra to split, no front integral), not in the nonlinear solids.

## Error indicators (`traction_jumps.py`, `solid_indicators.py`, `section_jumps.py`; hooks `error_indicator`)
- Formulas, weights and what is left out: the module headers. eta^2 per mesh element, energies; face pairing and facets
  are `fem/indicators.edge_sides` / `indicators3d.face_sides`. Solids (triangles, tetrahedra, nonlinear solids, 3D
  bricks interior faces only) jump sigma . n, or P . N on the reference faces; plate and shell jump edge moments and
  forces, facets paired by the dof-owning nodes (`_node_map`: a closed seam is an interior edge, a joint of shell
  pieces one with any number of facets; lines of a joint with hanging nodes count nothing, `_left_out_edges`).
- A new load, support or surface law on a solid must enter `KnownTractions` (add_traction / add_pressure /
  add_surface_term / add_contact), else its traction reads as an error; one that cannot be evaluated goes to `left_out`
  (that surface counts nothing, warned once: every indicator ends with `KnownTractions.report_left_out`). An
  unknown contact class raises. A new shell edge load goes to `_edge_loads`; the plate has none.
- Loads that depend on t are taken at `_load_time` (set by the static solve): a new solve path must set it.
- Refused (ValueError): modes, buckling shapes and frequency responses shown, piezoelectric, Bloch cells, process steps,
  rigid connectors, effective cells, electrostatic transducers.
- Self-tests: `selftests_error_indicators.py`.

## Beam (type beam; `beam.py`, `definition_beam.py`; 1D models)
- Beam, plate and shell constructors end with `self.prepare(domain)`: features apply right after create (supports
  write `held`), before finalize.
- Straight in-plane beam on the cells of a 1D model (tensor domain, size_y null): dofs (u_x, u_y, theta) per node,
  node-major, so every operator is banded and solved by `fem.line_fem` (band_solve / line_eigenpairs, equilibrated);
  no solver roles. Element formulas, internal-force signs (M = E I dtheta/dx, V = dM/dx, N tension > 0) and the
  in-cell bubbles: module header. A new load type gives its exact consistent element vector AND its bubble, or the
  centre / probe outputs stop being exact.
- Timoshenko = the interdependent interpolation element (exact statics, no locking); its mass and geometric stiffness
  are the Hermite forms (+ rho I): its frequencies and buckling loads are exact only as h -> 0 up to O(phi (r/L)^2).
- Supports are end holds at zero (fixed / pinned / roller); `_check_supports` and the definition's `_validate` apply
  the same rigid-motion rule (u_x somewhere, u_y twice or u_y + theta once): change both together.
- linear_buckling reuses buckling.BucklingSolve / BucklingMode (shapes normalised to a peak translation, not by
  `peak_normalised`, which would mix rotations in); eigenfrequency returns its own BeamEigenSolve.
- Loads are callables of t evaluated at the end of each step (as nonlinear_solid); the dynamic step reuses
  `nonlinear_solid.time_parameters`. Not built: interior supports (frames with joints, torsion and interior
  supports: type frame below).

## Thermal strain of beam and frame (`line_thermal.py`, `definition_line_thermal.py`)
- `solver.temperature` (LineTemperature) holds the thermal_load terms and the injected `temperature_rise`; its
  resultants (N_th, M_th) travel with the element loads (beam `_cell_loads`: 4 rows; frame: columns 3 to 5 of the (m, 6)
  loads) into the end vectors, the shown state and `solution_state`. Whatever recovers N or M must subtract them
  (`ends = K u - f` does); a mode shape shows none.
- An injection marks `temperature.changed`, not `_dirty`: the stiffness and its factor stay.
- Time runs of heat -> beam, frame, plate, shell and all solids, and of moisture -> solids (heat_beam_, heat_layered_,
  heat_solid_thermal_strain, moisture_solid_swelling; one term `coupling.StrainTerm`): one transfer before the first
  step. Targets that step in time (beam, frame, plate, shell, nonlinear solids) take the temperature at the start of
  each step (one coupling interval old). Their `dt_limit` is finite, so the runner's flush does not step them: the
  term's own `flush` has a quasi_static target solve its last step again and replace its samples (mixin
  `final_temperature.FinalTemperature`); steps with inertia never do. A new target type takes the mixin and says in
  `_temperature_changed` when a solve is due; other loads injected at the flush alone start no solve. Linear solids
  without inertia (`dt_limit` inf) solve at every tick with the value of that time and again in the runner's flush; the
  term re-solves them only when the source changed after that. Self-tests `selftests_thermal_timing.py`,
  `laminate_heat_in_time`, `line_thermal_heat`.
- alpha arrays are optional (allocated when a material sets `alpha`): read them through `material_cells`, 0 otherwise.
  Frames refuse unequal alpha_xx, alpha_yy, alpha_zz on a member.

## Prescribed support displacements of beam and frame (`line_settlement.py`, `definition_line_settlement.py`)
- Only `_solve_static` puts the prescribed values on the held dofs (stationary, quasi_static, the static state of
  buckling and prestress); every other solve holds them at 0. Two supports with different values on one dof raise.
  Refused in dynamic steps and with large_rotation, by the definition and by `add_support`.

## Vibrations of beam and frame (`line_dynamics.py`)
- prestressed_modes: K + K_sigma of the static state of every load, checked by the pivot signs of its free block
  (`prestressed_stiffness`); `_external(t, part)` picks the loads: EVERY, DRIVING or STATIC.
- frequency_response (`LineFrequencyResponse`, a base class of both solvers): the mechanical loads at t = 0 without
  constant_load are the drive; constant loads, temperature changes and settlements are static (they act only through
  K_sigma of prestressed_modes, an error without it for the loads). A new load needs its `constant` flag. `_shown_u`
  holds Re u, `_shown_imaginary` Im u (None in every other state, which is what `_shows_harmonic` reads). Element forces
  take Re u - eta Im u and the bubbles q / (1 + j eta): a new output must do the same. The beam solves banded, the frame
  through `frequency_response.HarmonicSystem` (its column map is the equilibration). No reduced sweeps.
- An undamped resonance is refused by the relative residual, with the limit and text of the plate and shell
  (`frequency_response.check_response_residual`); about 2000 elements per wave reach the limit without a resonance.

## Frame (type frame; `frame.py`, `definition_frame.py`; 2D plane and 3D space frames on tensor meshes)
- The members are geometry, not cells: lines / member_table rows in model coordinates [m] (2D: z = 0); the tensor
  mesh only supplies (E, nu, rho) at each element midpoint cell and the window the fields are rasterised on (a cell
  several members cross shows the last one). Element formulas, local axes, signs and section-force formulas: module
  header. Host numpy / scipy on every backend.
- Topology (`_build_topology`): member ends and every support / load / probe point within NODE_TOLERANCE x frame size
  are one node; a node inside another member splits it (T joints, interior supports); crossing members are NOT joined.
  Points find their node by `id(position)` of the tuple stored at add time (`_node_of`): keep passing the same tuple.
- Releases are static condensation per element (`condensation`: T_c and the recovery W); a new element matrix or load
  goes through it (K, M, K_G and the load vectors), or a pinned end carries moment. Nodes whose every element end is
  rotation-free (truss ends; pinned ends in 2D) get their rotations held (`_auto_held`): those rows are not reactions
  and a nodal moment there raises.
- Mechanisms fail loudly in `_factor`: an unsupported connected part, a zero diagonal, or a pivot ratio below
  PIVOT_FLOOR (the inverse-iteration null vector names the nodes). Keep all three when changing the factorisation.
  The factor is `plate_shell_dynamics.equilibrated_superlu` (shared with plate and shell; the floors differ).
- member_load names drawn members (line names) or member groups (`add_members`: member / member_table feature names,
  `_groups`); the definition validates the feature names, the runtime resolves both at assembly.
- Mode shapes (eigen, buckling) are scaled to a peak translation of 1; a mode that barely translates (torsion of a
  straight member) to a peak rotation of 1 rad (`_translation_normalised`).
- frame_shape's extras (figure 'frame', nodes, segments, displacement, local_axes, truss; large_rotation:
  deformed_axes, end_rotations) are what `viz/frame_figure.py` draws (Hermite curves, node rotations even at released
  ends); change both together.
- Not built: rigid offsets / eccentric connections, warping torsion, tapered members,
  member loads other than uniform (point loads go on a point node).

### Large rotations (setting large_rotation, `frame_large_rotation.py`; stationary, quasi_static, load_path)
- `LargeRotation` subclasses the shell's `LargeDeflection` and shares its load steps, halvings, messages and stability
  check: a change there reaches both. Only the element quantities, `_moved` (the update of u) and `_line_search` differ.
- Space-frame rotations in u are rotation vectors of finite rotations: never add, average or interpolate them; go
  through `_moved` / `composed`. The tangent is by spins about the fixed axes, not by the vector's components.
- It works on the uncondensed blocks (`local_stiffness`, `local_geometric`): a pinned end of a plane frame has its own
  rotation unknown behind the n_dofs nodal ones (space frames refuse pinned ends). `accepted[0]` holds all of them,
  `_u` only the nodal ones. Section forces and reactions come from `state_forces`, not from `ends = K u - f`.
- The member loads turn with the elements, so they reach Newton as element loads (m, 6), only nodal loads as a vector.
  A new load type needs its term in `_element_forces` and its derivative in `tangent_data` (the self-test differentiates
  numerically: put the load there).
- The undeformed frame must be stable (the linear factor is checked first), so cable nets are refused.

### Load path beyond limit points (load_path study; `arc_length.py`, `load_path.py`, `definition_load_path.py`)
- Shared by the shell (large_deflection) and the frame (large_rotation). `arc_length.follow_path` knows only a
  `PathProblem` (equations, root choice, scaling: its header) and never adds an update itself: it calls `advance`, so
  rotation vectors stay composed. `load_path.LoadPathFollowing` lists the hooks a physics gives.
- What the load factor scales is decided in `_path_loads` (frame) and `_driving_loads` / `_path_start` (shell): all
  loads at t = 0 but those with `constant_load` (coupled forces: `constant_coupled_loads`), film stress, temperatures
  and bias voltages. A new load type needs its `constant` flag there and its name in the definition's `_SCALED_LOADS`.
- Only the constant part goes through the ordinary static solve and its refusal of unstable states. A point of the path
  is handed over by `LargeDeflection.show`, after which the next static solve starts from the unloaded structure.
- A moment on a space frame makes the tangent unsymmetric: unstable_motions is then only 0 or 1 (the sign of det K), so
  two unstable motions read as none, and flutter is not seen.

## Plate (type plate; `plate.py`, `definition_plate.py`; Reissner-Mindlin MITC3 on triangles)
- Flat plate in the x, y plane only: dofs (w, beta_x, beta_y) per mesh point (P1, corners of mesh.triangles; P2
  geometry nodes unused), beta the normal's in-plane tilt (thin limit beta = -grad w). No membrane dofs (the shell
  type has them). Shear interpolation (Nedelec edge tying = MITC3) and sign conventions: module header. The element
  block is `mitc3_blocks` (module level, shared with the shell): change it there and both types move together.
- Supports' rotation holds are per outer face (beta_y on x faces for 'hard' simply supported, beta_x for symmetry);
  object outlines hold w only (soft) or everything (clamped): a tangential hold along a slanted outline needs a
  rotated dof pair (not built). Nodes no plate element touches are held (`_unused`).
- Host scipy, no solver roles: static solves keep one SuperLU factor of K_ff (`plate_shell_dynamics.host_superlu`,
  BLAS-limited; quasi_static steps reuse it), modes by `shift_invert_modes`; the estimates use the 2D SuperLU
  heuristics x 3. `_dirty` (features, materials) drops every kept factor.
- Singular systems (plate and shell): SuperLU factors a K singular to round-off without complaint and the solve
  returns an arbitrary null-space part, so every `host_superlu` (static, buckling, mass, effective dynamic matrix)
  factors the equilibrated matrix (symmetric mode: unequilibrated, translation and rotation rows of other units
  defeat the pivot test, and the fill is 2 - 3x) and refuses (overridable) a smallest / largest pivot below
  PIVOT_FLOOR. That floor is a backstop (the round-off pivot of a free motion grows with the mesh): the static and
  buckling solves first run `_check_rigid_motions` (the 3D solid's Gram rank test per connected part on the held
  dofs, naming the motion). The
  dynamics and eigen solves skip it (a free body is valid there; the eigen solve refuses omega^2 <= 0). Modes
  (`shift_invert_modes`, both types): at target 0 the pivot floor and negative pivots refuse; at a target > 0 K - sigma
  M is indefinite and the pivots prove nothing, so the modes' residuals are checked and a target sitting on a mode
  moves the shift by ~1e-4 (the ranking stays about the target). Never call eigsh without OPinv: scipy would factor
  the unscaled matrix itself. Validation
  catches the common cases without a mesh: a shell with no hold on some translation (no symmetry face), a plate held
  only by simply_supported on one straight face. Rigid motions in the dof conventions: `_check_rigid_motions`.
- Prestress (settings N_xx, N_yy, N_xy) is a given uniform membrane force, not solved: its K_sigma (on w only) is in
  `stiffness` for every study (eigenfrequencies and dynamics see it), while linear_buckling pencils the elastic
  `_elastic` (+ `_constant_geometric`, of the constant part) against `_geometric`. No prestress = no buckling
  (validation error); transverse loads never enter.
- Plate and shell dynamics share `plate_shell_dynamics.LinearDynamics` (the beam's Newmark / generalised-alpha scheme
  and `nonlinear_solid.time_parameters` on sparse host operators: free-dof blocks, one effective-matrix factor per
  dt, at most two kept) and `definition_structural_dynamics.py` (time settings, time functions, initial_values,
  energy_monitor, energy scalars, mass validation, estimate items): change a setting name there and both types move.
  The beam keeps its own banded `_dynamic_step` (same formulas). The state (u, v, a) is separate from the shown
  vector; a re-assembly restarts the acceleration from M a = f - K u - C v; held dofs start at 0 whatever the
  initial values say; reactions include inertia and damping. Not `structural_dynamics.py` (the FEM solids' dynamics,
  its own `LinearDynamics` on the 'linear' solver role): the two schemes share only `nonlinear_solid.time_parameters`.
- Coupled loads (plate slot coupled_pressure, shell coupled_load_x / _y / _z): `plate_shell_dynamics.CoupledLoads`,
  force per area of the drawn mesh in global axes. They join `_external` (statics, dynamics, reactions, the shell's
  buckling pre-state) without touching a kept factor; no array exists before a first injection, and only then do the
  coupled_force_* scalars. A new slot goes into the solver's COUPLED_LOAD_SLOTS and the definition's _SLOT_DOCS.
- Its eigen solve shares the beam's resonance_table feature (`definition_beam.resonance_table_feature`): a change of
  either eigen-solve record (frequency, omega, info target_frequency) changes both.

## Fluid film under a plate (`plate_film.py`, `definition_plate_film.py`; features of the plate type)
- Two-way fluid-structure interaction for micropumps, valves and flow sensors: incompressible Reynolds film, gap
  h = g0 + s w (s = +1 film below, -1 above), one Newton system with the plate; equations, signs, ports and scaling:
  module header. Not `fem/squeeze_film.py` (compressible, linearised about a fixed gap, harmonic).
- Pressures are relative to the other side of the plate; a load on the plate stays the `pressure` feature. Port flows
  are consistent nodal residuals, so they balance the volume change to the Newton tolerance: keep one mass matrix for
  the pressure load and the volume (another quadrature breaks that and the power balance).
- `MindlinPlatePhysics._static_solve` hands over to `PlateFilm.solve` when `film` is set; no kept factor then (every
  Newton iteration factors plate and film), so layer_charge leaves out its linear capacitance. `film.bound` is dropped
  by every re-assembly; port volumes and the last deflection survive it. The end-of-run flush never re-solves, but for
  a new temperature from heat: then the last step is taken again from the film state at its start (`step_back`), since
  another solve on top would let its volume in twice.
- quasi_static starts from the drawn gap, not from initial_values. newmark / generalized_alpha are errors, not
  overridable: the added mass of the liquid is not modelled and usually exceeds the plate's.
- Not built: contact (a closing gap ends the run; a valve that closes is the port's `valve`), inertia of the fluid,
  compressible film, films on both sides, a film under the shell or membrane types, flow around bodies in a wide
  channel (no FEM flow in the project: `physics/fluid/sub_structure_conventions.md`, "Triangles / cuDSS").

## Driven vibration of plate and shell (`plate_shell_response.py`, `definition_plate_shell_response.py`)
- The mixin `FrequencyResponse` holds the study hooks, the records and one kept `frequency_response.HarmonicSystem`
  (runtime None, congruently scaled); equation, loss and what is left out of the shown moments: module header. The two
  solvers only give `_response_operators` (K, L, f), `_show_response`, `_response_charge`; a new effect goes there,
  never into a second harmonic system.
- Constant and driving parts: every load, coupled load and layer `voltage` at t = 0 is an amplitude; film stress,
  temperature, `bias_voltage` and, on the shell, loads ticked `constant_load` and coupled loads with
  `constant_coupled_loads` are not and enter only through the tangent
  stiffness (plate: its prestress settings; shell: prestressed_modes, large_deflection). `Conditions.driven` marks the
  drive's values: a new part of the initial stress must decide its side in `LayerStack.conditions` /
  `drive_conditions` and in `LaminateSection.initial_resultants` / `stress`, or the drive carries a constant.
  `_constant_terms` runs parallel to the shell's `_load_terms`: append to both (linear buckling and load_path read it
  too).
- Losses: `mechanical_loss_factor` of the drawn material, `loss_factor` per layer; `LaminateSection.loss_section` is
  first order in eta for D* and H (exact for one eta). L is assembled from the loss moduli by the stiffness code itself
  (`mitc3_blocks`, `ShellElements`), so a new stiffness term needs its loss twin. The modes and time steps do not read
  the loss factor. The geometric stiffness is lossless, but Rayleigh beta multiplies it.
- The shown state is Re u with `shown_response` (Im u, frequency) next to it; every other `_show` clears it. Support,
  layer_charge results switch to complex tables on it; energies are not given. With large_deflection the shown vector is
  linearised about `_u`, the static state of the constant parts. plate_probe / shell_probe / energy_monitor record
  nothing (warned): frequency_probe does.
- An undamped pencil factors real; on a resonance the residual of the solve against the load is the error of the
  amplitude and refuses above `frequency_response.RESIDUAL_LIMIT`. Reduced sweeps report their own residual instead.
- base_acceleration is an ordinary load -M a in every study, displacements relative to the supports.
- Not built: a driven plate over its fluid film (error), prescribed motion of single edges, dielectric loss, complex
  (damped) eigenmodes, noise.

## Shell (type shell; `shell.py`, `definition_shell.py`; flat facets on a mapped surface)
- The 2D triangle mesh is a parameter domain mapped onto the surface (`surface_points` / `surface_frames`: 'flat', a
  cylinder about Y with x the arc length, a sphere with x, y the longitude / latitude arcs, or 'explicit' Z = f(x, y)
  with central-difference slopes); there is no 3D surface mesh. A new surface needs both functions and
  counterclockwise parameter triangles mapping to the outward normal; the symmetry plane normal is the tangent across
  the face, so a symmetry face needs a parametrisation orthogonal there (explicit: zero slope across it). The sphere
  parametrisation degenerates at its poles (|y| = pi R / 2, refused): caps go through a hole or 'explicit'.
  Tetrahedral-model sheets (`fem/sheets3d.py`) are planar EM conditions, not shell meshes.
- Closed seam (cylinder, sphere; setting closed_seam -> domain_requirements periodic x): `_node_map` sends each x_hi
  node to its x_lo partner (`fem.mesh.periodic_node_partners`). Element dofs, loads, supports, point constraints and
  initial values use the partner (`_fold`); geometry and outputs keep the original corners; the x_hi nodes have no
  element dofs (held via `_unused`) and get their partner's values only in the shown vectors (`_expand`). State
  vectors (u, v, a) stay unexpanded: K and M have zero x_hi rows, so energies and reactions are unaffected.
- Six global dofs per node, element blocks built in the facet frame and rotated (T^T K T, R rows e1 e2 e3); e1
  follows the mesh x direction, so N_11 / M_11 are hoop quantities on the cylinder. Mass and K_sigma are isotropic in
  the three components and are written straight in global dofs: a non-isotropic term must be rotated like K.
- The drilling penalty integrates (theta_3 - omega)^2 with theta_3 P1 (edge-midpoint rule): a per-element mean of
  theta_3 would leave the three-colour checkerboard of a regular triangulation singular. alpha is small; a pure
  drilling mode in an eigen / buckling result means a support leaves theta_n free on a flat patch.
- A closed seam removes the symmetry planes of a sector model: the in-plane rigid motions (two translations and the
  rotation about the axis) need three tangential point holds (two only constrain two combinations: the rigid-motion
  check refuses the run, section Plate "Singular systems"). Thin closed tubes (R / h = 100) on an unstructured mesh
  also pick up a few % of inextensional ring modes (n = 2, 3), which a sector's symmetry planes suppress.
- Symmetry needs an axis-aligned mirror plane on every node of the face (else ValueError); 'constraint' holds any
  global dofs (diaphragms, hard simple support). Flat + pinned + the along-edge rotation held = the plate exactly
  (`selftests_shell` compares them to 1e-6).
- Fields are drawn on the unrolled parameter mesh (FEMFieldRenderer, P0 per element); u_normal uses the exact surface
  normal at the nodes. Linear buckling: own ARPACK mode-2 solve (host_superlu of the scaled K, 'LA'), not the 'eigen'
  runtime. Time dependence, loads as callables of t and the shown / state split: as the plate (section Plate).
- Loads are kept as (vector, factor(t)) terms built per assembly with `scatter_local` (one term per global component
  of an edge / point load): a new load type adds terms in `_build_load_terms`, never a fixed load vector.
- Large deflection (setting large_deflection, `shell_large_deflection.LargeDeflection`; formulation in its header):
  static solves, the load_path study and dynamics. The solver is rebuilt by every `_assemble` and then starts from the
  unloaded shell; otherwise it starts from its accepted (u, external load, initial resultants), which solution_state /
  restore carry. `_external` leaves the initial-stress load out there (it goes in as s0 = (N0, M0)). The curvature is
  linear in the rotations (error 1 - cos phi, warned above 0.3 rad); loads are dead. The strain is quadratic in u, so f_int is
  cubic: the line search and `shell_large_deflection_tangent` rely on that; a richer curvature measure breaks both.
- Large deflection with inertia (`shell_large_dynamics.LargeDynamics`; scheme, damping and energy in its header):
  `_loads0` then holds external less internal forces at the end of the step, not the loads as in the linear steps. The
  Rayleigh stiffness is that of the undeformed shell, never the tangent (indefinite in a snap-through, it would feed
  energy in). Unstable states are not refused there. Its line search needs `LargeDeflection._slope_terms`, exact only
  for the cubic f_int: a richer strain measure breaks it too.
- CST facets lock when a slope change per element stretches them in two directions (unstructured or coarse meshes at
  deflections of many thicknesses): the membrane force is then too high; refine until it settles.
- Prestress enters modes only with prestressed_modes (K + K_sigma of the linear static state, refused past buckling) or
  large_deflection (K_T of the deformed state); the linear static solve itself never sees K_sigma. linear_buckling
  scales every load of the static state, film stress, thermal strain and voltages included, with lambda, but the
  constant ones.

## Shells of several pieces (`shell_patches.py`, `definition_shell_structure.py`; features patch, joint)
- Pieces are domains of the one parameter mesh, separated by strips without material; formulas, joint rules and what is
  refused: header of shell_patches.py. `ShellPhysics.structure` is None without patches and joints: keep that path free
  of their cost. The two features have no `apply`: `placement` reads them in `_create`, because supports, loads and
  probes fold onto `_node_map` while features apply. What needs the material (which elements are shell) waits for
  `ShellStructure.check` in `_assemble`; symmetry faces are held there too (`_hold_mirrors`, one plane per piece).
- Joints with matching nodes are `_node_map` classes (owner = the lowest node), so every solve, the Newton solver
  included, sees one shell. `_seam_nodes` are all nodes without own dofs that copy their owner's values.
- Joints with other nodes: `_ties` (E). Every matrix goes through `reduce_matrix` and every load vector through
  `_tied` after its assembly; a new matrix or load that skips them leaves force on unused dofs, i.e. silently lost. Read
  nodal values from `_expand`ed vectors only. The Newton solver assembles by itself and has no ties (refused).
- The mesher promises no matching nodes: two lines of equal length on a uniform mesh usually match, a line inside a
  piece or near a small gap may be split once more, and a circle is meshed by its curvature too. So hanging nodes
  appear in ordinary models; for large_deflection leave gaps of at least the element size and keep the lines simple.
  On curved lines hanging nodes lie off the chords; `Ties.offsets` carries them rigidly.
- A node of a fold has one `_node_normals` (the first piece's), a corner of an element its own piece's
  (`corner_normals`): element fields use the latter, nodal values and probes of u_normal the former.
- Boundary selections hold faces and whole outlines; one edge of a piece is a line object (line_constraint, line_load).
- The magnetic couplings refuse pieces placed in space (their forces are computed in the drawn plane); a new coupling
  that uses the drawing as geometry must do the same. Slots coupled_load_x / _y / _z stay global.
- Curved pieces: flat facets on an uneven mesh are wavy; a pressurised cylinder needs about 24 elements per quarter turn
  for 1 % in every element (the mean is far better).

## Ribs of the shell (`shell_ribs.py`; feature rib)
- Beams on mesh edges of line objects, welded to the shell nodes with a rigid offset along the normal; element matrices
  and section forces come from `frame.local_blocks` / `section_forces` / `frame_section` (a change of their signs or
  arguments changes the ribs). What is exact and what is O(h^2) against the facets: header of shell_ribs.py.
- `_rib_sums` (None without ribs) adds K and M in `_assemble` before the joints are eliminated, K_sigma in
  `_geometric_stiffness` and the loss operator in `_loss_stiffness`: call those two, never `_geometric` or
  `_facet_loss_stiffness`, for a total. The Newton solver has no ribs (refused); a rib there is a piece on a joint.
- A rib on one side couples bending and stretching: in-plane supports of the shell then change its bending stiffness, and
  the resultants N, M of the shell alone do not balance the load (the rib table has the rest). The error indicator
  leaves out the edges under ribs.

## Layered sections of plate and shell (`laminate.py`, `definition_laminate.py`)
- `LayerStack` (layers, thermal loads, injected temperature; falsy without a layer) and `LaminateSection` (integrals
  per structural element) serve both types; formulas, signs and the plate's in-plane assumption: header of laminate.py.
  Without a layer feature both solvers take the homogeneous branch: keep it free of layer arrays, fields and cost.
- Feature order = stacking order, upwards along the element normal. Under a layer the settings thickness and
  shear_correction are unused; elements no layer covers are one homogeneous layer of the drawn material. The
  structural elements are the window elements with E > 0 or under a layer, so mass and stiffness checks go through
  `_surface_density` / the section, never through the material arrays; code reading `solver.thickness` (the magnetic
  shell force) must refuse a layered target.
- V = potential(top) - potential(bottom), E_3 = -V / h, poling along +z; film stress = stress of the unstrained section.
  The initial stress is a load vector (never a stiffness change), so a voltage or temperature step reuses the factor.
- The values the stresses need (voltages, temperature) are kept as `Conditions` of the last solve and of the shown
  state (None = a mode shape: no initial stress). Every new time- or coupling-dependent part of the initial stress
  goes into `Conditions`, or snapshots show it with the live value.
- Plate: no membrane dofs, stiffness D - B A^-1 B, film forces relax completely (edges free in the plane); a stack
  without a common neutral plane is reported at build. Films stretched between held edges need the shell.
- Layer stress fields (`LAYER_FIELD_INFOS`) are in PhysicsType.output_fields of both types but only in the renderer of
  a layered instance; stresses are per element (constant), no interlaminar or free-edge stress.
- Coupling heat_layered_thermal_strain (definition_laminate, registered by definition_shell after both types): slot
  temperature_rise, separate from heat_solid_thermal_strain; time runs: section "Thermal strain of beam and frame".
  Not here: temperature-dependent layer constants, viscoelastic or plastic layers, delamination, pyroelectricity,
  electrodes over part of a layer (use two layers).
- deposition_table (plate) is laminate theory of its own (`blanket_states`): films keep the strain and bow of the wafer
  at their deposit, while the solved plate puts every layer on a flat plate at once; they agree for one film only.

## Thermoelastic damping (`thermoelastic.py`, feature thermoelastic_damping; definition_common)
- Formula, sign convention and discretisation: module header; the help text is the user contract (keep both in step).
- It reads `modal_mass` of the same solve (stored energy omega^2 Re(u^H M u), never K: complex PML / loss pencils) and
  the solver's beta of the last assembly (`_thermal_coefficients` / `_thermal_stress`): a new solid variant listing
  the modal studies keeps both, or the feature's validation refuses it.
- One private host `SparseDirectSolver('scipy_splu', 'cpu')` per mode, like the squeeze films: no solver role, not in
  work_counters, host memory in the feature's memory_estimate.
- The source reads the small-strain mode strain B_L u: after a geometric_nonlinearity static state the B_NL(u0) u part
  is left out (validation warns); adding it needs a fem strain source about u0.
- k / k_xx / k_yy / k_zz / cp are allocated only with an enabled feature (or a heat physics): code reading them
  outside the feature must not assume they exist.
- Accuracy vs Lifshitz-Roukes (selftests_thermoelastic.py): planar tensor 0.4 % at 16 cells over h (8: 1 % off the
  Debye peak), tensor axisymmetric +5 / +1.4 / +0.45 % at 4 / 8 / 16 cells, P2 triangles / tetrahedra ~0.3 % at 4 / 2
  elements over h; slender-beam theory itself is (h / L)^2 off (~0.5 % at L / h = 20).

## Mechanical bath (`bath.py`, `definition_quantum_mech.py`; Params / table helpers in model/definition_quantum.py)
- The 2D tensor, triangle and tetrahedra solids are `MechanicalBathSolver`s (`mode_weights`, `resonance_quality`) and
  carry `quantum_features`; 3D tensor solids have neither (matrix-free modes; the feature is tetrahedra-only there).
- Weights are quadrature points of the solid window cells / elements in model coordinates (PML excluded,
  axisymmetric x ring_angle r); the bath temperature reads them through `Session.values_at` on the heat physics' mesh
  (same mesh by the 'ref' rule; a tensor read clamps to the window centres, a point outside a FE mesh is NaN -> error).
- 'dissipation' is eta x strain density and falls back to the strain density when no solid cell sets
  mechanical_loss_factor; the tensor weights refuse guided and piezoelectric modes, tetrahedra piezoelectric solids.
- `resonance_quality`: tensor = 1 / q_factor + u^H (eta K) u / (omega^2 u^H M u) (the tensor pencil drops eta; guided
  / piezo + eta raise), triangles = the damped pencil, tetrahedra + squeeze-film gas. Q <= 0 raises.
- Q priority (definition_quantum.mode_quality): override, TED q_total of a coupling's quality_from (read straight
  from `thermoelastic_dampings[...].rows(solver)`), damped pencil, coupling mechanical_quality_factor, else ValueError.
  It applies in eigenfrequency / optomechanics too (result evaluated at the first read, cached per eigen_solve).
- quantum_noise eigen-solves only solids with an enabled optomechanical_coupling: a bath on another solid is a
  validation error there; the bath stage fills `record.result` (staged records are cleared at run start).
- With a cavity_drive the bath tables gain `COOLING_COLUMNS` (filled by the drive stage, not the bath stage).
  feedback_cooling (`definition_quantum_mech`) is a quantum record on the solid; it reads an em quantum_readout by name
  (empty = the only one) and sweeps the feedback damping (empty list = `quantum_seam.default_feedback_dampings`).
- Mode numbers of the quantum features (mechanical_mode, the bath's first_mode) count in the eigen-solve's order:
  ranked by |omega - omega_target| from the solid's target_frequency, so mode 1 may be a mode the light does not
  couple to (g0 ~ 0: no cooling, a readout that carries nothing). Templates and examples pick the coupled mode from
  the g0 table (target_frequency on it, or mechanical_mode) and say so.
- feedback_cooling through a cavity readout needs a bad cavity: at a readout phase atan(2 Omega_m / kappa) above 60
  degrees little of the feedback damps (a run warning with the share; only zero transduction is refused: quantum sub
  file "Feedback"), so a resolved-sideband cooling model and a feedback
  model use different linewidths (examples `multiphysics/analytic_quantum_noise_disk_*`).

## Duffing models of the modes (`duffing.py`, features duffing_coefficients / duffing_response; definition_common)
- Method, formulas and references (implicit condensation, kappa, a_c, the multiple-scales response): `duffing.py`
  header; the help texts are the user contract (keep both in step). Triangles and tetrahedra only, eigenfrequency
  study only (elsewhere validate warns and the result raises), geometric_nonlinearity required.
- Template method `FEMSolidCommon.solve_duffing_coefficients` (hooks `_solid_dof_points`, `_duffing_depth`) runs in
  stage 'Nonlinear mode coefficients' of model/study_eigenfrequency.py (`solver_hooks.ModalNonlinearitySolver`) after
  the resonance snapshots, so the shown resonance, the modes and `system.unknown` must stay as they are: the solves go
  through `_nonlinear_state(extra_load=..., load_steps=1, cold_fallback=False)` (never writes the unknown; one load
  step from the warm start, the increments being small already; no cold ramp, which may land on another equilibrium
  branch: a failed warm start, or a raising Arithmetic / RuntimeError, is a failed sample) and the finally block restores
  `_nonlinear_start.last`, `_nonlinear_record` and releases the factor. A new solid variant implements both hooks.
- k is pinned to omega0^2 m (exact: K_T^-1 M phi = phi / omega0^2 about u0); fitting k as well trades ~1 % against
  alpha. The linear pair is only a check (`linear_stiffness_error`), never fed back. Modes must be real (no loss
  factor, PML, Bloch phase): a complex mode raises. Failed search solves restore `newton.n_unconverged` and shrink
  the search 4x; a ramp failure raises (a softening mode hits its limit point under force control: lower
  nonlinear_ratio). The search judges the larger share of +f and -f (a beta mode nears its limit point on one side).
- Units: planar triangles without thickness are per m of depth (kg/m, N/m^2 ..), with thickness the fits are
  multiplied by it; axisymmetric and 3D are whole-body. `duffing.units(per_depth)` names them; table and response
  read it, never a local copy.
- Results are cached in the runtime per `eigen_solve` identity (`DuffingCoefficients.current_fits`): a re-solve or
  another study reads as stale and raises. duffing_response reads the coefficients runtime by name at result time.
- Above MAX_BACKBONE_SHIFT (peak shift 0.5) `driven_response` evaluates the same equation and `DuffingResponse.result`
  warns once per build (`ModelCheck.warn`); a softening shift <= -1 has no peak above 0 Hz: peak_frequency None.
- Estimates: the Newton time item counts `1 + duffing_static_solves(context, load_steps)` (the one-step Duffing
  solves in units of load_steps-step static solves; no separate time label); memory is a host item under the
  feature (`_duffing_memory`, memory_estimate_context for the P1 / P2 dof count), the tangent / factor are the
  static-state items reused after the eigen pencil is released. The solve flow lists the step for the features in
  `definition_helpers.MODAL_NONLINEARITY_FEATURES` (DUFFING_FEATURE is derived from it) of solved physics only.
- Mirror planes: m, k, beta, alpha, the samples and drive_force are those of the drawn part (x 2 per plane unfolded;
  kappa, a_c unaffected): SYMMETRY_HELP own_results of both definitions and the feature help say so.
- Self-tests: `selftests_duffing.py` (clamped-clamped beam vs the Galerkin alpha; `fixed` on the whole end faces is an
  exact clamp, unlike the deflection-only face hold of "Geometric nonlinearity"); `pinned_duffing_fit` lives in
  duffing.py and the string / membrane cases import it from there.

## Band dispersion and Kerr coefficients (`band_dispersion.py`, `kerr.py`, `definition_band_kerr.py`; tetrahedra)
- Formulas, conventions and refusals: the module headers; the feature help texts are the user contract (keep both in
  step). Both are tetrahedron-only post-processing of the last eigenfrequency solve, evaluated on the first result
  read and cached per `eigen_solve` identity (no solve stage, no solver hook): a re-solve recomputes.
- Bloch convention as `fem.dofs.bloch_prolongation`: an image crossing n periods is master x e^{-j n k L}, i.e.
  e^{j(omega t - k x)}; group_velocity > 0 runs toward +axis. The k-derivatives are exact (commutators [N, K] with
  N = crossed periods per dof from `crossings`, read from dof points; a mesh whose periodic sides are no whole period
  apart raises). Only images crossing 0 / 1 periods are supported by kerr (a cell one element thick would cross more).
- `modal_operators` is the one gate (piezo, elastic PML, mechanical_loss_factor, complex K refused). The pencil
  stiffness is re-read at result time: a residual check (RESIDUAL_LIMIT) catches modes that no longer match it.
- `BorderedFactor` equilibrates (1 / sqrt|a_ii|, border columns to unit max): K and M-weighted constraints differ by
  ~1e20 in SI and SuperLU's pivot test fails unscaled. A real factor solves complex rhs as re / im blocks, so keep
  real q-spaces real (`_Space.real`, `_in_space`): a complex mode in a real space raises.
- Kerr is about the stress-free state: the pencil stiffness must equal `system.operator` (prestress refused). The
  static condensation excludes rigid motions (from six candidates, RIGID_TOLERANCE) and the in-play modes; in-play
  modes return as dynamic terms 1 / (m (omega_n^2 - Omega^2)) and warn near internal resonance. Degenerate pairs drop
  the phase-sensitive terms (NaN phase_coefficient). Mirror planes unfold the energy (x 2 per plane), not kappa.
- gamma_nls = -shift_per_energy / (|v_g,i| |v_g,j|) (Agrawal's sign: a hardening mode, kappa > 0, has gamma < 0).
- Estimates: `band_kerr_time` adds the per-resonance bordered factors / per-q condensations to the modal time; memory
  is a host item per feature (heuristic fill factors). Self-tests: `selftests_band_kerr.py` (rod analytic, exactness
  vs centred differences, travelling vs standing rod); the clamped beam's Kerr row vs its ICE Duffing backbone is in
  `solid_fem3d_duffing_beam`.

## Reused sweep builds (SweepSpec.reuse_build; model sub file)
- Followed values: `definition_common.FOLLOWING_LOAD_NAMES` through `following`; their applies add the build value and
  wire `follow_load` / `follow_held_values`. Only the FEM solids are RerunSolvers (`reset_records`), so a tensor solid
  is rebuilt per value. A follower's changed held value wins over a later overlapping hold of another feature.

## Couplings and optics hooks
- Slot `swelling_strain` (`fields.SWELLING_SLOT`, written by moisture_solid_swelling): an isotropic free strain per
  element added to alpha dT, on the FEM solids and the nonlinear solids; tensor solids do not have it, piezoelectric
  ones refuse it. FEM solids: every load and output takes `_free_strain()` / `_free_stress()` (alpha dT + swelling and
  C : that); `_expansion()`, `_thermal_coefficients()` / `_thermal_stress()` stay per kelvin and `_temperature_change()`
  the true dT for what means temperature (thermoelastic damping, pyroelectricity, interface openings, process steps).
  The array exists from the first transfer on (`_slot_array`) and is no state() field; `solution_state` keeps it.
  Nonlinear solids: a second `TemperatureInput`, handed to `MaterialPoints.step(swelling=)`.
- heat_solid_thermal_strain, solid_em_strain_optic(_3d) and em_solid_optical_force: formulas, writers and limits in
  their CouplingType descriptions (definition.py, coupling/definitions_mechanics.py, definitions_strain_optic3d.py).
- `crystal_photoelastic_tensor` gives p in the axes of the entry's plane, as the stiffness ('full' in 3D models:
  FULL_AXES); a new reader of p never picks the axes itself.
- `material_params.py`: Params used verbatim by elastic_waves (edit the help there). `strain_optic_index_shift` is
  public (acousto-optic reuses it); `photoelastic_tensor_index_shift` / `photoelastic_shear_permittivity_shift` and
  their rows serve only acoustics: the solid coupling stays isotropic and writes no eps_xy.
- Triangles: `SolidMechanicsFEMPhysics.set_coupled_traction(edges, t_x, t_y)` (per mesh edge, replaced by each call)
  is a coupling hook outside the slots (pde_solid_electrostatic_force, electrostatic_solid_force,
  coupling/definitions_ale.py); it joins the dead loads in `_external_load` and is refused with an azimuthal order
  like the feature tractions. Tetrahedra: `SolidMechanicsFEMPhysics3D.set_coupled_traction(faces, t_x, t_y, t_z)`
  (per mesh face), added to the feature tractions on faces beside a solid element. Both solids expose
  `solid_elements` (read-only, None before the first assembly), which the electrostatic force reads.

## Memory estimates (definition.py, definition3d.py, definition_estimates.py; model sub file "Memory estimate parts")
- Every FEM solid estimator books its factors through the shared helpers of `definition_estimates.py`, never items of
  its own: `linear_factor_items` (the 'linear' K_ff / tangent factor, kept or phase 'static state'),
  `eigen_basis_counts`, `eigen_device_items` (the ModalPencil phases in the order arpack_shift_invert allocates),
  `harmonic_pencil_items`, `factor_fill`, `host_factor_items` / `eigen_host_direct` (MUMPS / PARDISO); the run-time
  recipes take the host assembly price (`FEM_ASSEMBLY_BYTES_PER_COO` / `_CALLS`) and `pattern_sum_stream` from there.
  What each item holds and why: their comments. Both definitions import it at module level (definition imports
  definition3d, so a piece both need never lives in either definition). Term dtypes follow the code: ShiftPencil keeps
  a real M float64 in a complex pencil (`mass_bytes`: 16 only with a PML stretch or a Bloch phase), its device M is
  `device_matrix_bytes`; a frequency-response pencil and its factor are real or complex by the rule of section
  "Frequency response" ("Real stays real").
- Factor time: tetrahedra take the counted fill (`definition3d._tetrahedra_factor_scales`, periodic cells included); the
  2D tensor solid its Q1 scale (a host factor's; cuDSS prices from the stored entries). Hermitian 3D pencils are priced at
  LANCZOS_APPLICATIONS_PER_BASIS (one pass).
- The 2D ElasticSystem binds its cuDSS solver at the first solve: the index maps and value copies are run items, not
  memory kept by the build.
- Viscoelastic group terms and mixed u-p blocks: `definition_viscoelastic` (`viscoelastic_counts`,
  `viscoelastic_memory_items`, `viscoelastic_time_items`), shared by both estimators. The factorised pencil of mixed is
  the saddle point: every frequency-response item takes `ViscoelasticCounts.unknowns` / `entries`, the factor fill is
  the u-block fill times `fill_scale` ((dofs per node)^2: `scaled_fill` on a counted FactorFill, the SuperLU heuristic
  alike), and 3D `_tetrahedra_unknowns` / `_entries` include the pressure, so the size rule and the time recipe see it.
  Member shares (`_solid_fraction`, the pressure nodes) count the moduli route and, mixed, the liquids.
- An elastic PML in the 2D frequency response makes those matrices complex: `viscoelastic_memory_items(stretched=)`
  and the frequency-response branch of `_fem_memory_estimate` (complex loss / mass, the kept stretched K of the
  displacement formulation, pencil term bytes) switch on it; a new stretched allocation follows the same flag.
- brillouin_scattering items: `definition_brillouin.brillouin_memory_items` / `brillouin_time_items`, called by both
  2D estimator branches (triangles, tensor), mirror bind / record / result and the HarmonicSystem column path (one W,
  bind transients, local-reference bins, cuDSS device weights only on cuDSS: the caller passes `device`, False on the
  tensor solid's private SuperLU); a new allocation there updates them. The MaterialGrid arrays the bind copies come
  from `context.mesh_material_arrays()` (meshing.material_array_names, optional arrays included), the triangle drive
  elements from `context.selection_cells`, a tensor solid's optical cells from its own MeshEstimate (a triangle
  solid's context has no estimate of the optics' mesh: base-dx approximation). Their `*_GUESS` constants are
  uncalibrated.
- Solve methods (`definition_methods.py`; model sub file "Solve methods"): each of the four estimators collects the
  item tuples of every solve step in a `parts` dict beside its item lists and hands them to its method builder
  (definition `_tensor_method` / `_fem_method`, definition3d `_tensor_method` / `_tetrahedra_method`), which composes
  the shared builders (static_method, modal_method, lowest_modes_method, block_modes_method, response_method; the
  solver jobs' steps from `solvers.solve_steps`). A new item joins the part of the step that allocates it, else it
  shows "in no step". Shared items are classified by their label constants (`split_eigen_items`, `split_linear_items`,
  `split_viscoelastic_items`, `eigen_host_parts`, the index order of `frequency_response_host_items` and
  `reduced_sweep_memory_items`): renaming or reordering one moves it to another step. Recipe labels a step names are
  constants (definition_methods, definition_viscoelastic `VISCOELASTIC_WORK`, definition_brillouin
  `brillouin_work_labels`), used by the recipes too, never a literal. Combined estimates attach the method by
  `with_method` (checks the labels as from_items does); MemoryContext has no `name`: `coupled_solid`, never
  `coupling_target`. 2D piezoelectric solves are unpriced (`unpriced`). Feature items (thermoelastic damping, squeeze
  films, supports, mode shapes) are booked under the feature, outside the physics' method. Teaching fields (solve-flow
  equations) live in definition_methods too: the builders add them (`_with_teaching` for the governing equations, the
  `element=` keyword picks the elastic_element picture: q1 / brick / p1 / p2 / tet1 / tet2, ValueError otherwise).
  The variants come from `formulation=formulation_of(...)` (a `Formulation`: piezoelectric, guided, ring -1 / 0 /
  azimuthal order, mixed and viscoelastic from the estimators' viscoelastic facts, response only): `_governing`
  rewrites the material law found in `_LAWS` (it raises when the law text is gone, so keep `_SOLID_EQUATIONS` and
  `_LAWS` in step), the assemble step takes `_piezo_assembly` / the guided strains / the u-p blocks.
  `prestress_steps(ring=)` adds the hoop terms of K_sigma, `newton_steps(tangent_update=)` the modified-Newton rule.
  `prestress_steps` follows `solve_static_state`: `refused=` (definition / definition3d `_static_refusal`: the initial
  stress alone, no static solve), `solved=False` (nothing to solve), `nonlinear=True` (Newton ramp and tangent K_T
  instead of K + K_sigma; on tetrahedra only `_newton_static`: a Bloch cell or an elastic PML keeps the linear step). `cg_steps(refreshed=True)` when the 2D tensor block-Jacobi pcg is rebound after every
  assembly (stiffness follows the state).
- Unverified against counters (no gpu run in selftest_out): the static 'linear' cuDSS items, solid DevicePencils,
  device Newton tangents. Open lead (brillouin_water_2d gpu, mixed u-p frequency response with brillouin_scattering,
  cudss double and cudss_mixed alike): the pool held 1.49 GiB against 1.14 estimated (+31 %, 'unaccounted'), the
  cuDSS factors 13 % below their item.

## Self-tests (`selftests.py`)
- Shared case helpers live in selftests.py, selftests_3d.py, selftests_fem3d.py, selftests_eigenfrequency.py,
  selftests_formulations.py and selftests_nonlinear.py (the 3D nonlinear twins reuse its helpers): reuse, never a local
  copy. Case notes are in the case descriptions.
- A frequency_response run with several frequencies keeps only the last one live: derived field values read that one,
  earlier frequencies are checked through frequency_probe series and support reaction tables (selftests_viscoelastic).
- Template modules (mechanics entries of `TEMPLATE_SOURCES`, model/import_contracts.py) import no non-template sibling
  at module level: get_registry loads them, and contract selftests_lazy does not follow their imports.
