# open_sol/physics/mechanics: conventions and gotchas
Read "Read always", then the sections whose headings name the files you touch (`grep '^#'`). Equations, signs and
discretisations are in the module headers and are not repeated here.

## Read always
- Names: "FEM solids" are the linear solids on triangles and tetrahedra, "tensor solids" those on tensor meshes,
  "nonlinear solids" nonlinear_solid(_3d), "structural types" beam, frame, plate and shell.
- Functions of t are callables evaluated at the END of each step, never `BuildContext.follow_time` setters, which give
  the start of the step (wrong for an implicit step). Injected temperatures are the exception: section "Temperature in
  time".
- Many refusals have a twin: one in the validation, one in the solver at build, for models that come past it. The memory
  and time estimates are twins of the allocations and solves. Look for the other one when you change one.
- A new feature, load or support decides about each list. `_COMPATIBLE` (design, iterative solve, process steps, unit
  cell, rigid connectors) refuses what is not in it. The others are silent when it is forgotten: `KnownTractions` (its
  traction reads as an error of the mesh), `_SCALED_LOADS` (the validation of load_path and of a driven shell or frame
  does not count it), `OBJECT_SURFACE_FEATURES` (no warning at a Roller face).
- A term that breaks symmetry or positive definiteness drops the vouch for it (`symmetric_known`, `curved`,
  `_maybe_indefinite`): the solver does not check.
- Reactions are residuals at the held dofs. Whoever adds a force, an initial stress or inertia adds it there too.
- Results computed at read time belong to one solve (`eigen_solve` identity) or to the shown solution: after another
  solve they raise or are computed again, never return the old value.
- Material values: the relaxed moduli are youngs_modulus / poisson_ratio or, on the linear FEM solids, shear_modulus /
  bulk_modulus; c_ij entries replace them. Void is an element with none of these: ask the solver's solid mask, never
  `youngs_modulus > 0` alone. An array that few features read is allocated only with them.

## Layout (2D and 3D)
- Solvers: `solver_common.SolidMechanicsBase` under `solver.py` / `solver3d.py` (tensor meshes);
  `solver_common.FEMSolidCommon` under `solver_fem.py` / `solver_fem3d.py` (triangles, tetrahedra: "FEM solids").
- What both FEM solids do is a template method of `FEMSolidCommon` with a small hook per dimension, never a copy in each
  solver. A fix for one mesh kind goes there or into its hook.
- A tensor solver writes outputs only through `_show_outputs`, or calls `_extend_into_pml` after its own extra writes: a
  bare `_write_outputs` leaves the PML ring stale.
- Couplings of a solid with EM types register in `coupling/definitions_mechanics.py`, not here: a physics register sees only the packages before it. The 2D self-test loader reads the EM types when it
  runs.
- A solid that `StudySpec.solved_physics` leaves out is a stationary background. Validation and estimators rebind their
  context by `definition_common.background_context`, create reads `solid_study`. A new study check goes through them,
  never through `spec.study.type` of an unbound context.
- `material_params.py` holds the Param objects that elastic_waves shares (E, nu, photoelastic). alpha / alpha_xx /
  alpha_yy and their arrays are heat's: its thermo-optic coupling reads them too.
- An exact self-test (1e-8 .. 1e-9) needs float32-exact constants (`selftest_helpers.float32_value`). An E / nu pair is
  not exact even then (its lambda and mu shift frequencies by ~7e-9), so exact roller boxes use orthotropic c_ij.

## Principal stresses and safety factors
- `stress_measures.py` holds every formula. The fields are computed from the components where they are read (cell, node,
  integration point). Never store, average or interpolate principal values or directions: the direction is a unit axis
  with a sign rule and is 0 where the largest stress is double or, in 2D, out of plane.
- `safety.py` judges each element with its own stress and strength, so an interface never mixes materials. A solver with
  the feature needs `stress_samples()`, `safety_checks` and `checked_fields(self)` in its renderer.
- FEM samples belong to the shown solution. Whatever shows another one resets `_points_current` / `_kept_samples`; a
  restored state holds output fields only, so safety factors raise there.

## Fatigue (`fatigue.py`, `fatigue_laws.py`, `definition_fatigue.py`)
- No life constant has a default or a library entry. A new one needs its source, temperature, joint and, for energy
  laws, the element thickness and the constitutive law of the fit.
- A solid with the features calls `record_fatigue(self, t)` first in `_record_probes`, after an accepted step only (the
  histories cannot go back in time), and `reset_fatigue(self)` in `reset_records`. `cycle_fatigue` also needs
  `element_history` and `element_volumes`.
- Fatigue fields belong to the run, not to the shown snapshot: they are neither in `solution_state` nor cached with the
  outputs. Triangles and tetrahedra only: stresses at staircase outlines are no fatigue stresses.
- Never count an unsigned or accumulated scalar (von Mises, equivalent inelastic strain).
- `load_ratio` cycles a static state only where the stress is proportional to the load (`_not_proportional`).

## Overridable refusals (`core.model_check`)
- A solver checks a value that has a soft range through `plate_shell_dynamics.validated_check(domain)`: silent on an
  overridden model build, because the validation has reported it. A refusal the validation cannot foresee uses
  `model_check_of(domain)`, with a `key` when its text holds numbers that change per step or frequency.
- poisson_ratio is soft up to 0.499, hard up to 0.99. Only plates, shells, frames and beams compute beyond 0.5; solids
  refuse at every level. A new reader of lambda = E nu / ((1 + nu)(1 - 2 nu)) needs its own check.
- Rayleigh coefficients, hardening moduli, Mooney constants and frame springs may be negative when overridden: switches
  test `!= 0`, never `> 0`, and an operator that can turn indefinite is never declared positive definite
  (`_maybe_indefinite`).
- A negative diagonal c_ij stays an error, not a refusal: scalings take its root.

## Backends (gpu and cpu)
- Modal, guided and piezoelectric solves run on the host on both backends.
- Every RawKernel of `kernels3d` / `multigrid3d` is a twin; the per-iteration ones have numba twins. A numba twin that
  needs another kernel calls its registered twin (`_TWINS[name]`), never its factory, which would compile it again.
- `selftests_backend.solid_parity_case` grades a field relative to the largest field of its kind (u / strain / stress).
  Name a NONZERO field of each kind; a zero one is graded by its own round-off.

## SolidMechanicsPhysics / ElasticSystem (tensor 2D)
- Every coefficient goes through `stiffness.ElementStiffness` (E / nu or c_ij), never lambda / mu directly.
- A new load goes through `add_stress_load`, `add_volume_load`, `face_node_lengths` or `segment_node_lengths` (they hold
  the ring weights), never through `element_area` products. x = r counts from the x_lo window edge, without padding.
- Bilinear cells are too stiff in bending by ~c / n^2 for n cells over the depth, c = (1 - nu) / 2 + nu^2 / (1 - 2 nu):
  3.5 % at nu = 0.3, n = 4. Mesh films with 4 cells or more.
- A fixed_domain cell holds all four corners, which suppresses its free strain: displacements far away carry a rigid
  offset, stresses do not.
- Regions that touch in one corner count as joined in `_check_rigid_modes`, so a mechanism through a corner shows as an
  unconverged CG, not as a refusal.
- The binding of A_solve is made at the first solve by `_bind_if_stale`, so modal, frequency-response and piezo runs
  hold none of it (estimate: `pcg_bound`). A new reader of the binding goes through that method.
- Reactions are K u - f of the last solve, so every load change sets `_loads_dirty` and loads never change between a
  solve and a read. `n_solves` is also the revision counter of the couplings.
- The device keeps A_solve and the float64 K rows of the held dofs (`_held_row_block`), no full K. A new reader of K
  rows extends that block or rebuilds from the stencil.

## Mirror planes and cuts (feature symmetry; surfaces of objects; linear and nonlinear solids)
- `symmetry` is a Roller whose faces are model mirror planes. Code that means the normal hold tests `ROLLER_FEATURES`,
  never `feature.type == 'roller'`.
- A new signed output needs its `FieldInfo.parity`, else unfolding raises.
- Tables the solid reports itself stay those of the drawn part (reactions, squeeze-film c / k). m_eff of the
  optomechanics and the Brillouin psd are those of the unfolded body (`mirror_factor` from `mirror_faces(ctx.spec)`).
- A mirror plane goes on through an elastic PML of other axes: `hold_in_layers` (Symmetry, a Roller on any mirror plane
  of the model, a Roller with continue_in_pml) holds the mesh's outer face there, as the PEC mirrors of em_fdfd_3d on
  tetrahedra do. Every other hold, load and the reaction regions keep the window face (`face_faces`, `face_edges`). A
  new condition of a mirror plane must reach the layer too.
- An outline facet inside an absorbing layer, on a periodic side, the axis or a mirror plane of the whole model is a cut
  through the body, not a surface. A new feature on object outlines takes its facets from
  `fem.object_surfaces.selected_facets` / `object_facets` and joins
  `definition_object_surfaces.OBJECT_SURFACE_FEATURES`. A Roller face stays surface (`roller_cut_issues` warns).
- Accepted: electrodes, reduced-model interfaces and the 3D squeeze film still take the whole outline.
- A contact takes its facets from `definition_contact.contact_facets`: a facet on a cut would add its lumped weight to
  the nodes on the plane (same force, about half the pressure there). A rigid plane that lies on a mirror plane made
  only by another physics keeps its cut, because it stops the body there. Contact does not see the mirror image.

## Anisotropic stiffness (`stiffness.py`, c_ij entries; `materials.OPTIONAL_STIFFNESS_SCHEMA`)
- c11 / c12 / c22 / c66 / c16 / c26 are elastic_waves' arrays: an allocated c16 / c26 switches its monoclinic kernel on
  in a shared model.
- Solid means c11 > 0, so a cell with c_ij only must set every entry its formulation reads. A crystal entry sets all.
- Open: plane stress condenses T_3 = 0 only, and the 2D arrays carry no c_I4 / c_I5. A crystal with c14 in its plane
  (Z-cut quartz) is ~16 % too stiff there. The fix needs those arrays and the {3, 4, 5} Schur complement in the
  operator, thermal and strain rules.

## Eigenfrequency study (`modal.py`)
- Every solver but the matrix-free `solver3d` builds its pencil in `_modal_pencil(lowest_target)` -> (ModalPencil,
  finish), which `solve_eigenfrequencies` and `modal.MultiShiftModes` share. A new pencil variant goes there once
  (`finish`: piezo expansion, gas films) and passes `with_loads=self.modal_loads` on (False only in
  `solve_window_resonances`: about the static state of the drive).
- Modal and frequency-response operators are rebuilt in host float64 from the ElementStiffness
  (`_build_harmonic_operators`), never taken from the solve-precision device CSR: a 'single' linear node must not
  perturb the pencil.
- `select_resonance` makes no static solve, so n_solves stays 0 and reactions raise `core.solver_base.ResultNotSolved`,
  which the GUI and reports show as a note. A new result that a study may not define raises the same class; any other
  exception is a warning.
- ModalPencil vouches its terms symmetric (`symmetric_known`) without a check: a term that breaks it drops the vouch.

## Eigenfrequency on 3D tensor meshes (`ElasticSystem3D.lowest_modes`)
- Lowest n modes only: there is no CSR in 3D (host SuperLU fills the memory at 30-40^3 cells), and K - sigma M is
  indefinite above omega_1^2, which neither the inner CG nor LOBPCG handles. Interior targets would need MINRES or a
  direct factor, a free body a negative shift plus a rigid-motion filter.
- `multigrid3d.BlockCycle` repeats `BrickMultigrid._cycle`, `_smooth` and the transfers on rows: change them together.
- Self-tests with exact roller-box modes need pairwise coprime cell counts per axis (9 x 5 x 4), else pairs are
  degenerate; with odd N_x no node sits at the peak of mode 1.

## Piezoelectric solids (`piezo.py`, `piezo_triangles.py`, `piezo_fem3d.py`, `electromechanical.py`)
- Every G^T X G goes through `fem.assembly.congruence`.
- `PiezoSystem.harmonic_system` keeps its system while mass and loss are the same objects: callers cache them, a new
  object means a new reduction.
- There are two operators: the real static one (`PiezoSystem.operator`, tetrahedra `system.static_operator`) and the
  modal / driven one (`set_pencil`: PML stretch, K_sigma). A new term of the coupled equations goes into both. Read
  charges and reactions of a driven solve from the pencil, else a cell with a PML loses its charge balance.
- The mode vector interleaves the potential: a g0 evaluator takes u only through
  `optomechanics.displacement_resonances`. The electro-optic part of g0 is not modelled.
- `solve_static(potential_load=)` returns A x minus the pyroelectric load. Whoever recomputes electrode charges
  subtracts it too. p is the constant-strain coefficient, because the secondary effect is solved; modal and harmonic
  systems are linear about that state and omit it.
- K_sigma holds the linear stress c S - e^T E only: no third-order constants, electrostriction or Maxwell stress.
- Mirror planes (`piezo_mirror.py`: theory and circuit factors in its header; `definition_piezo_mirror.py`: rules,
  table of cuts): the crystals make phi even or odd about a Symmetry face; the solid has no choice. A new outer
  condition of phi leaves an odd plane at 0 V, the absorbing layer included (`_plane_potential_dofs`).
- `PiezoSystem.electrode_values` gives the charge of the whole electrode that a plane cuts. A new circuit on an
  electrode takes `drawn=True` and the factors of `planes.circuit(name)` (mass x copies, charge, voltage), else the
  images across the planes are left out. A new electric field output needs parity 'scalar' or 'polar_*' and a name that
  starts with `electric_`: `potential_infos` gives it the signs of an odd plane.
- A piezoelectric solid needs its own Symmetry on every mirror plane of the model (error, no warning as elsewhere).
- The recorded current of a time step is dQ / dt over the step, so that its sum is the charge; it is no nodal rate.
- Y(k) of a Bloch cell is the harmonic admittance per period: its poles are the shorted modes at k, its zeros the open.

## Frequency response (`frequency_response.py`, `bvd.py`, model/study_frequency_response.py)
- The study is in Hz; the EM frequency_domain study is in wavelengths.
- 2D tensor solids use a private host SuperLU outside the solver roles: A_solve is assembled, but the 'linear' solver is
  never bound (counters harmonic_* / piezo_harmonic_*). Drop the kept system only through `_drop_harmonic_operators`,
  else the old pair lives beside a new assembly.
- Real stays real: a lossless pencil without resistive load, FrequencyTerm or PML factors real, at half the size.
  - A per-frequency term is added out of place, never `+=` a complex term into the real values.
  - Hand a loss operator over only for loss values != 0: a material that sets 0 allocates an all-zero array.
  - Estimators decide the same way (`_harmonic_complexity`, `_lossy_response`, `_complex_response_factor`).
- The pencil terms are vouched symmetric (`symmetric_known`): a new unsymmetric term drops the vouch.
- Shown fields are the real parts with dT = 0 and no sigma0 (`_write_outputs(thermal=False)`) on every mesh kind. On the
  tensor mesh reactions and electrode tables raise and probes record nothing.
- After `set_output_rows`, `solve(fields=False)` is exact ONLY at the registered rows, so a record reads only rows its
  solver registered. Whole-field weights (physics drives) are `set_functionals`, never rows of x. Fields exist only at
  `wants_fields` frequencies; `publish_frequency_response` shows a last one that was skipped.
- `terms=()` and `scale_terms=()` stay bit-identical to the plain pencil (a self-test compares the bits): guard every
  new branch of HarmonicSystem by `self._terms`, `self._scale_terms` or `self._functionals`.
- `HarmonicSystem.driven_powers` (check `driven_power_balance`) reads the inputs of the last whole-field `solve`: a new
  term of the pencil belongs in `_power_parts`, a new right-hand side in its work.
- `harmonic_coupling`, `harmonic_parts()`, `transient_coupling` and `show_dynamic_state()` are the only hooks of the
  acoustics' structure couplings, on triangles and tetrahedra alike (the first two also of a driven film,
  `superfluid/driven_wall.py`; a transient_coupling with `whole_solid`, `superfluid/wall_in_time.py`, moves the solid
  itself, also at m >= 1). Keep them additive; the joint solves live in physics/acoustics and
  physics/superfluid. What `_check_transient_coupling` refuses, the validation of the coupling refuses too, so that a
  model fails at check time.
- azimuthal_order m >= 1 is driven by prescribed displacements or a physics drive only; cos(m phi) loads are refused.
- Row numbers: on triangles record rows and the residual are solid-map rows and `held` / `held_values` full-mesh ids
  (index by `dofs.global_ids[rows]`); on tetrahedra both are full-mesh ids.
- The reaction of a fully held stiff body in a soft medium carries round-off of its own K rows (~1e-16 E per entry): a
  polystyrene bead in water at 1 Hz has Re F ~1e-4 of the drag, above its inertia. Grade only the dominant part.

## Viscoelastic moduli, harmonic (`viscoelastic.py`, `definition_viscoelastic.py`; FEM solids)
- In the displacement formulation a group holds only its excess G*(w) - G0 (1 + j eta) over the omega-dependent members;
  the relaxed part stays in K + j L. In the mixed formulation every member is in a group (the pressure zones).
- There are at most MAX_GROUPS groups: a modulus that varies in space is an error, not N groups.
- Group terms are FrequencyTerms at fixed slots, never pencil terms and never re-assembled per frequency. Reduced sweeps
  refuse a term without a power of omega.
- Every study but frequency_response reads the relaxed G0, K0 alone; only newmark / generalized_alpha steps also take
  viscosity and bulk_viscosity (Kelvin-Voigt). Shown harmonic stresses are Re(C*(omega) eps), loss part included
  (`_harmonic_moduli`); energies stay the storage part.
- viscosity is also laminar_flow's property, so a cell with only a viscosity is void in the displacement formulation (a
  warning, since library water carries it) and joins the solid in the mixed one.
- The viscoelastic arrays are no STIFFNESS_ARRAYS, so that a T-dependent viscosity does not re-assemble the solid. Their
  change drops the kept harmonic operators; with formulation mixed it also sets `operator_dirty`.

## Mixed u-p formulation (`solver_common.mixed_harmonic_operators`, fem `mixed_elasticity*`)
- x = [u; p]. The static K of the system carries the dof map and the rigid check only and is never factorised. Reactions
  are the u rows of A x - f, so they include -B^T p; a record reads u rows only (`_split_harmonic`).
- One gauge dof is pinned per enclosed incompressible region. Find regions over the UNION of the incompressible groups
  (`pressure_regions(space, groups)`): per group, an oil drop in water in a held container stayed singular.
- The pin drops the volume equation of its region, so a new solve path takes its held vector from `_harmonic_fixed`,
  which runs `check_held_volumes`. Both rely on the exact row sums B^T 1 (fem sub file "Mixed u-p").
- A held region (*_domain support) that shares the material of a compressible solid shares its P1 pressure and drags it
  toward 0: error 2.5e-3 instead of 1.2e-5 at K = G. Give it a material of its own.
- The zero pressure block of an incompressible group stays in the pattern (PARDISO needs every diagonal stored): stored
  zeros without a column map, else a FrequencyTerm of coefficient 0, because a congruence drops exact zeros. The latter
  makes reduced sweeps refuse the system.
- The displayed pressure averages the groups at a node; stresses take the per-zone values (`pressure_at`).
- Equilibrate symmetrically only (R A R with `SchurScaleTerm`), on host SuperLU too: unscaled, its pivot test compares u
  with p rows and loses the pressure field while the reactions survive. Never scale rows only or flip the sign of the
  pressure rows: that breaks the complex symmetry the LDL^T factors rely on. A fixed weight diag M_p / |G*| is ~(h /
  delta)^2 too large where inertia dominates.

## Guided (2.5D) modes (`guided_modes.py`, setting axial_wavenumber)
- For backward scattering the optomechanics study creates the solid `guided_by_study` and sets the wavenumber 2 Re beta
  after the optical solve; `modal_overlap_data` then carries 3 dofs per node.
- The slope K'(k) of the group velocity is a callable, so that it is assembled only when the solve converged.
- Triangles: the static system stays 2-component, the pencil is 3-component. While a guided mode is shown,
  `system.unknown` and the written displacement have 3 columns and `_output_wavenumber` routes `_strains` to
  `guided_element_strains` (6 rows).
- Holds on faces and cells also hold w (`_held_axial`), rollers leave it free.
- Anisotropic c_ij are refused: 2D has no c44 / c55.

## Bloch cells, 2D (`bloch2d.py`, `definition_bloch2d.py`)
- Every assembly narrows the displacement ties to pairs of solid dofs (`between_solid` / `on_solid_map`). Any user of
  the ties takes `system.bloch` after the assembly, never a fresh cell: `bloch_prolongation` holds a dof whose image is
  not free, so a solid face opposite a void would silently be clamped.
- Period vectors are the rows of `BlochCell3D.lattice`: on a slanted cell (`shift`) y has an x part, `extents` do not.
- Rigid motions go by body (`periodic_bodies`), not by the phase of the cell: an island keeps all of them at any k.
- Why the gaps stay: the PCG of tensor statics has no P; the output rows of HarmonicSystem assume no column map
  (piezoelectric triangles put P into the map of the PiezoSystem); generalized plane strain and axisymmetric have no
  periodic superposition or axis rule, the Newton tangent no ties.
- Static solves of a periodic cell (2D and 3D share `bloch3d.CellGauge` and `system_fem.periodic_layout`): always at
  phase 1. Pins carry no force only because the net load is taken out first (`balanced`), so never pin without it. A
  solver sets `system.dead_load` with each load: a net body force must not hide behind a large initial stress.
- The mean strain along the periodic axes is 0. A cell that relaxes to zero mean stress is not built: it needs the mean
  strains as extra unknowns (unit strain loads: effective_cell).
- A cell with a PML on the other axis gives a pencil that is neither complex symmetric nor Hermitian: general LU.
- ARPACK can miss copies of an exactly degenerate band (4-fold at Gamma came back 3-fold with n = 4). A case asks for a
  few more modes than it grades, or grades at a k off the symmetry point.
- `band` is the last column of `resonance_table`: insert new columns before it. It counts from zero frequency, the rigid
  motions of Gamma included (not listed there: table extra `rigid_modes`). Join a sweep by it (`analytic.band_rows`),
  never by the row number. Where the modes below cannot be counted it is NaN with a note, never a guess.

## Optomechanical g0 (`optomechanics.py`, `optomechanics_fem.py`, `optomechanics_3d.py`, `optomechanics_open.py`)
- A new overlap needs both forms, closed |E|^2 and open unconjugated (`overlap.open`): take `squared` /
  `doubled_product` with `conjugate`, never a bare `np.abs(E) ** 2`, and only the unknowns the norm counts
  (`without_image_cells`, `without_image_faces`: pec / pmc wall images are copies inside the 2D window).
- `finish_table` ends every table path. New columns go at the END of OPTOMECHANICS_TABLE_COLUMNS.
- Scattering counter_propagating (order 2 |M|) fills no g_om or g0 (NaN, table 'dispersive' False) but
  counter_propagating_rate, and `coupling.turning` for the film on it. Its mass is that of the running wave, 2 Q^T M Q.
- dkappa_dx is the change of the TOTAL linewidth; its split over ports and absorption is no first-order overlap. The
  quantum_noise study therefore keeps kappa constant and says so in a note.
- The solid hands its data over only through `modal_overlap_data()`. `OptomechanicalCoupling.evaluate` dispatches on the
  optics first: em_fdfd_3d -> `optomechanics_3d`; em_fdfd_bor or any non-tensor solid -> `optomechanics_fem`; else the
  2D Yee path.
- optomechanics_3d reads `FDFDPhysics3D.cell_permittivities()`, `.system`, `.eigen_solve` and
  `FEMResonancePhysics3D.fem`: an em3d change of the stacked-face layout, the live unknowns or the resonance field
  storage must follow there.
- Yee grid beside PEC cells: the normal E face carries the whole link up to the PEC cell's centre in U, so every overlap
  splits faces onto cells by the PEC rule (`yee_overlap`). A plain centre mean loses half a cell per wall: g_om 1 / 7
  low in om_3d_slab_yee, the only case with PEC cells.
- `other_resonances.compare_resonances` evaluates copies of a coupling (`light_only`): `evaluate` must not write to
  shared state or start a solve when that is set. It only warns; no code picks an optical_mode by its coupling, since
  that could switch modes between meshes.
- The feature declares `located_refs` for em_fdfd_3d, so the tetrahedra solid may sit on its own mesh beside a Yee grid.
  A 3D solid on a tensor mesh stays refused.
- Light and solid on two meshes: point location loses the samples at curved surfaces, on every mesh size, and a lost
  sample counts 0 without a word. Whatever takes samples of one mesh into a body of another goes through `mesh_gap.py`
  (the body by region, the nearest surface point within the facets' sagittas, the share that found nothing). Its share
  of lost light is an error above 2 %; a body the solid leaves out must not enter it. On one mesh the code of the gap
  never runs (`overlap.mesh is mesh`), so results stay identical to the bit.
- Light from a file (light_source file; em3d sub file "Saved light"): `typed_light` is an `em3d.saved_light.SavedLight`
  and `optical_physics` the name of the file. Who asks a coupling's raw params for its light physics takes
  `definition_helpers.coupled_optical_name`: a hidden optical_physics may still hold a name.
  - `light_placement.light_placements` alone decides where the mirror images lie and by what the energy counts. m_eff
    keeps `mirror_factor`. Every image reuses the samples and kernels; a new sum over them goes into `_ImagedSolid`.
  - Products E_a E_b on an image need no parity (R_a R_b), so a wrong parity shows in no coupling:
    `saved_light.mirror_plane_problem` asks the field on the plane. Keep that check for every new kind of light.
  - What needs light and solid on one mesh (light_heating) refuses it in words.
- om_integrand is not in `state_fields`: `state()` has no such array. A new field that exists only in one study stays
  out too. Default snapshots store every field a renderer lists, and a listed field that cannot be read fails the study,
  so a solid lists it only when its own study evaluates one of its couplings (`optomechanics.integrand_refusal`).
  Validation refuses it by the same rule (`_stored_integrand_issues`): change both.
- Self-tests: a sin(pi j / N) roller mode is even about the centre and has no overlap with TE0; take sin(2 pi j / N).

## Spontaneous Brillouin (`brillouin.py`, `brillouin_drive.py`, `definition_brillouin.py`)
- The two runtime headers hold the math, sampling and flow. The drive is the transpose of the optomechanics overlap (Q1:
  of `element_strains` / `face_displacements`): change both together.
- The study binds the drive after the background stage and the static states and before `reset_frequency_response`,
  never at apply. Bind returns ONE read-only complex W: row 0 is the harmonic load, every row a HarmonicSystem
  functional.
- The drive reads the optics as the background left them and never solves them again; a changed optical system raises.
- The drive must be the only load, because the FDT reads -Im(w^H u) of the drive alone. Validation
  (`_other_load_issues`), bind and every driven solve (`refuse_drive_loads`) refuse the same. Reduced sweeps take one
  column.
- Both 2D solvers call the module functions of `solver.py` (`checked_physics_drive`, `bind_drive_columns`,
  `record_drive_columns`, ...); in the drive the mesh kinds differ only in `_ElementGeometry` / `_CellGeometry`.
- optical_physics / collection_physics are 'str', not 'ref' (a 'ref' must share the mesh), so `definition_brillouin`
  checks name, type, beams, wavelength and grid itself.
- A sampler covers the hull of its samples plus one spacing (`brillouin.bilinear_weights` raises beyond), so validation
  keeps the drive box inside the outer cell centres (`_window_issues`): change the clamp and the check together.
- Each mirror plane counts x 2 and must be held by a Roller or Symmetry (`_mirror_issues`). The planes reported there
  skip `model_mirror_issues`, which accepts Fixed.
- Sampling bias: a face mean along the beam makes the psd low by cos^4(k h / 2), and both references read the same
  biased values. Pin a new sampling path against an analytic case (selftests_brillouin_spectrum), never against a
  reference.
- Mixed formulation: the stress drive goes through `HarmonicOperators.drive_projection`. Unprojected, it drives modes
  that only viscosity holds (water at 30 nm: psd +1.6 % at the peak, +25 % at 5.9 GHz).
- Moving boundary: triangles read the continuous E_par and D_n at the Gauss point, never side samples, which reach into
  the other material. Open: the two-sided face mean of Q1 is ~1.5 % low in that part at 10 nm.
- Axisymmetric: two order-1 fields drive the orders 0 and 2 only, so the full co-polarised spectrum is two solid physics
  on one mesh with the same optics (`ORDER_SPLIT_READERS`), added in a derived curve. The m = 0 torsion is dropped, its
  share warned about.
- Memory: W takes n_positions x n_unknowns x 16 B (100 positions of 5e5 dofs: 0.8 GB). `_kept_operator_bytes` and
  `_centred_copies` mirror what the bind holds besides.
- The `_Optical` values alias the DriveFields arrays, which the optics book: do not book them twice.
- Quantum sidebands (`sideband_factors`) equal quantum `fdt_sideband_prefactors` / (2 k_B T): change both together.
- Not built: 3D (no driven em_fdfd_3d solve; a water focus is ~1e7 phonon dofs, beyond a direct factor), a co-moving
  collection beam, the m = 0 torsion solid, reduced sweeps of several columns, anisotropic interface eps.

## Gas films (`gas_film.py`, `squeeze_film.py`, `slide_film.py`, `definition_gas_film.py`; numerics fem sub file)
- A film is a `GasFilm` whose `parts(geometry)` is a `FilmBlock` (own pressure unknowns) or an `ImpedanceTerm`; the
  mixin `GasFilmSolver` of both FEM solids registers it.
- Every HarmonicSystem of a FEM solid is made by `gas_film.harmonic_system(gas, ...)`; gas None gives the plain system
  bit for bit. `GasFilmSystem` appends the pressures but takes and gives the structure's n unknowns: a new
  HarmonicSystem method with dof vectors needs its padded override there.
- Films per mode are evaluated in the `finish` of `_modal_pencil`, so every modal path keeps it. Resonance table totals
  exist on tetrahedra only.
- `model/definition_gas_film.py` holds the gas state and etch holes shared with the membrane, `definition_gas_film.py`
  here the film models. A new choice Param goes into its `_CHOICES`.
- Not built: films in a driven membrane, plate or shell, two moving walls, pressure at the tips of comb fingers.

## 3D solid on tensor meshes (`solver3d.py`, `system3d.py`, `kernels3d.py`, `multigrid3d.py`)
- CG iterations grow with the longest edge: keep 3D self-test strips short.
- There are no u_fix vectors: a writer of held values goes through `_held_values_for` (None = every held value 0), a
  body force through `body_force_target`. The estimate books both by feature (`_PRESCRIBING_FEATURES`, body_force).
- The inverse node blocks are float32 at every solve precision (`kernels3d.PRECONDITIONER_DTYPE`): each kernel reading
  them, a new one too, takes `const float*`.
- Outputs are computed on read; `_write_outputs` only records the shown solution (`_ShownSolution`).
  - Code that changes the unknown without a new show calls `_freeze_unknown()` or `_drop_shown()` first.
  - A new writer of a temperature input sets `_thermal_inputs`.
  - One computed output is kept: a reader of several keeps its own references.
  - The elastic_output kernel and its numpy twin change together.
- `solid_3d_multigrid` and `solid_3d_multigrid_void` fail on a fallback, so that `_guarded_solve` cannot hide a weak
  cycle.
- The strain of solid_em_strain_optic_3d is elastic_strain_* plus `initial_elastic_strain()` (C^-1 sigma0): the outputs
  alone leave out the strain that holds an initial stress. The 2D solid_em_strain_optic reads the outputs and so sees
  only the relaxation of an initial stress.
- No optical force acts on the 3D solid.

## Triangle meshes (`solver_fem.py`, `system_fem.py`, `edge_pressure.py`, `pml2d.py`)
- A new writer of alpha, dT, sigma0, beta or rho calls `_drop_host_inputs` (`HostInputCache`, both FEM solids).
- `SolidRenderer.field_infos` is one table for both mesh kinds; an instance drops its `absent_fields`, because a study
  without stored_fields stores every field the instance lists.
- Gaps: the planar optomechanics overlap is written on Yee faces (needs em_modes on triangles); solid_em_strain_optic
  has no mesh_transfer.
- A solid_fem hole case sets h_min: the default dx / 100 floored the hole sizes (stresses 1 % low).
- An x / y body force is one centroid value per element, which caps P2 convergence at O(h^2).
- A rule that asks where a load acts reads `solver.loaded_edges()`, not `_tractions`: pressures are kept beside them.
  Tractions act on interior edges too, a pressure only on edges with the solid on exactly one side.
- `fixed`, `displacement` and `boundary_load` take object outlines on triangles only.
- Elastic PML ring: every pencil term goes through `ElasticFEMSystem.stretch_arguments`; a new harmonic term on the
  solid map takes them too, or the ring reflects. The axis rule continues through the rings (`_axis_ids`); the
  window-only `face_edges` would leave the ring's axis free. Physics drives act on window elements only. Modal reduced
  sweeps are refused (complex pencil), adaptive ones are fine.

## Tetrahedron meshes (`solver_fem3d.py`, `system_fem3d.py`, `pml3d.py`, `mode_shapes.py`, `iterative_solid3d.py`)
- Curved elements (geometry_order 2, fem sub file "Curved tetrahedra"): a quadratic solid's `system.full` is
  isoparametric, a linear one stays straight. A reader of the solid map at located points converts the locator's affine
  coordinates (`curved3d.p2_located`) and takes J^-1 per point (`sampling3d.lagrange_inverses_3d`), never
  `element_inverse_jacobians_3d` alone.
  - Newton tangents are host-assembled then (`device_tangent` False).
  - Still straight: fluid side and areas of the acoustics coupling, squeeze-film footprints, coupled surface tractions.
    SAFE port planes and nonlinear_solid_3d refuse curved meshes.
- Outputs are lazy on both FEM solids (`_OUTPUT_GROUPS`): `_write_outputs` only marks groups pending. Code that changes
  unknown, potential, stiffness or inputs without a new `_write_outputs` calls `_ensure_outputs()` first, and so does a
  new reader of `_nodal` or of the per-element outputs.
- `_nodal` mixes the two sides of an outline: it is for pictures. A number reads `one_sided_field` (2D), the renderer's
  `sample` (3D) or, at a point, `probe_side_value` (`solid_outlines.py`).
  - A new nodal output group calls `_keep_own_values` with its element point values; a new input that makes a stress
    jump joins `SolidOutlines.outline_materials` (nonlinear solids: `NonlinearSolidOutlines`).
  - A measure (von Mises, principal) is formed from an element's own components, never from the measure's node values.
  - A superposition of modes takes its stresses at `ModalResult.places`: nodes, and elements at outlines.
- A new output at element points takes its strains from `_point_values`, never from a fresh `element_strains_3d`. The
  arrays are shared and read-only: copy before subtracting alpha dT.
- A new per-solve value that an output group reads joins `_shown_solution` (snapshots).
- Elastic PML shell: every harmonic term of the shell is stretched (K, loss, mass, viscoelastic groups with `stretch=`);
  a new one takes the stretch too, or the shell reflects. Mixed + PML stays refused (no stretched form).
- Static state of a PML or Bloch cell (the prestress of the pencils): use the hooks `_static_matrix()` and
  `periodic_layout()` or `_static_correction`, never `operator` (the stretched pencil K) or `_solve_free` directly. Its
  factor is never handed to a pencil, which has another pattern. geometric_nonlinearity stays linear there: a phased or
  stretched pencil has no tangent form.
- A mode with Q < 0, or a Q that follows the PML settings, in a plate or beam that runs into the shell: backward
  evanescent guided waves grow in a strong layer (beta ~ 10 and more), in the whole model as in the reduced one. It is
  no assembly error; a thicker layer cures it (triangles too).
- Not built: stationary / time_dependent steps of a PML; geometric_nonlinearity in those of a periodic cell; piezoelectric with periodic axes plus a PML,
  stress_stiffening, driven Bloch cells or time steps (triangles have them).
- Free bodies (triangles too): the rigid check counts motions (`n_rigid_motions`) instead of refusing. Static solves
  then raise (a periodic cell takes its gauge), the frequency response does not. Tensor meshes refuse free bodies.
- mode_shapes: a new derived quantity belongs on the page (viz mode_player), a new linear field in
  `mode_surface_tensors`. Mirror planes of the page come from its `window`, never from the node bounds. No memory
  estimate, on purpose: it is a fraction of the eigenvectors.
- Iterative static solve (pcg with multigrid): real positive definite static states only. A setting whose matrix is not
  that, or that asks `system.runtime` for a factor, goes into `refused_settings` and `_refused_settings`; a feature is
  refused until it is in `_COMPATIBLE`. `system._solution` then holds three values per kept node, not the free dofs.

## Waveguide ports (`driven_terms3d.py`, `safe_modes3d.py`, `ports_fem3d.py`, `definition_ports3d.py`)
- Conventions are in the headers. Both ports use the same phase rule on translated trace meshes, which is why a uniform
  bar gives S21 = e^{-j k L}: change both or neither.
- `matrix()` of an `ElasticBoundaryTerm3D` stays None: a term that adds to the pencil is not built and
  `_solve_boundary_terms` refuses it. The validation of `definition_ports3d` twins the refusals of the solver.
- S = B A^-1 removes the reflection of the PML only when every channel of every port is excited; else the leakage is
  reported.
- The SAFE solve is dense (N <= SAFE_DENSE_UNKNOWNS). Its accuracy at small |k| comes from the two-sided refinement, not
  from the eig: K_FLOOR and PAIR_RTOL are loose on purpose. Larger sections would need a sparse shift-invert.
- The launch zeroes every outgoing SAFE mode, evanescent ones included. A min-norm launch over the propagating modes
  leaves a near field that lifts |S_ii| above a 1e-3 PML target.
- A reorder of the kept pairs carries `forward_slots` / `backward_slots` (`ports_fem3d._reordered`).
- Runtime warnings go to `solver.runtime_warnings` and to the `warnings` of the port result.

## Prestress and complex records (triangles and tetrahedra)
- Static outputs add sigma0 (`_output_prestress`), modes and responses show none. 2D columns map to fem rows by
  `_stress_rows()`.
- The studies call `solve_static_state(with_loads)` after their background stage. The kept `_prestress` enters every
  pencil through `_pencil_stiffness`; a new pencil path reads it there. Whoever writes a load, a held value or a slot
  sets `_loads_dirty` and `_prestress = None` (tetrahedra `_drop_prestress()`), else the pencils keep K_sigma of the old
  state.
- That hook ends by releasing the static factor or handing it to the modal pencil (`_pencil_handover`): one factor at a
  time, which the memory phases assume.
- u_*_im fields are `requires_study` frequency_response and are not in state().

## Turning frames, superposed modes (`rotating_frame`, `modal_superposition`, `random_vibration`, `shock_spectrum`)
- The value entered is the acceleration of the FRAME: gravity along -y is a_y = +9.81.
- `_external_load` adds `inertial_loads.vector()`, so every study that reads the external load has it. Features enter by
  `add_frame_load` / `add_modal_result`, which refuse what is not modelled; `definition_rotating_frame.refused_settings`
  is the validation twin.
- Spin softening and the Coriolis force are in no stiffness, pencil or time step, so centrifugal_load stays refused in
  every study with inertia. Only `gyroscope_coupling` has them, projected on the solved modes.
- Superposition works on undamped real modes with one damping ratio. Never square-root a sum over modes by hand: second
  moments go through `covariance_columns` + `combined_fields`, which keep the cross terms (degenerate modes come in
  arbitrary combinations).
- A renderer lists the random_* / shock_* fields only with their feature (`shown_modal_fields`).

## Reduced models (`reduced_model*.py`, `craig_bampton.py`, `definition_reduced_model.py`; FEM solids)
- Both work on the undamped real modes and on the pencil these were solved with (`_pencil_stiffness(with_loads=True)`,
  `pencil_operator`): prestress and a constant-voltage transducer come in through it alone.
- They are computed when the result is read; no study estimate counts that factorisation.
- The left-out modes enter as K^-1 b minus the share of the kept ones, never as "the high modes": any subset is exact at
  rest. `left_out_frequency` is a weighted mean, not the lowest left-out mode.
- theta_i is both the charge of mode i at 0 V and the modal force per volt. Whatever scales one (depth, mirror images)
  scales the other, the masses and the capacitance, or the port turns active.
- A `loads` input excludes a prestressed solid and one with process steps: the loads are then the static state.
- Circuit files hold only what `core.circuit_netlist` and `photonic_link.selftests_verilog_a.VerilogModule` read, the
  only check of the text. Element names start with the kind letter and are unique without case; pin names are fixed.
- An interface may not touch a held node: at a mirror plane its free rotation would be wrong. Its rotations are about
  `centre` (the middle of its bounding box): a frame joint that takes the matrices must sit there.

## Process steps (`process_steps.py`, `definition_process_steps.py`; linear FEM solids)
- Presence is decided only in `FEMSolidCommon._keep_present_elements`, in every `_assemble`; outside a solve `_solid` is
  that of the finished process. Absent elements are not assembled: never give them a small stiffness instead.
- The displacement at birth is kept per element (`_birth`) and enters the load, the strains and K_sigma. Whatever
  computes a stress from `system.unknown` alone is wrong here: check a new feature for that before adding it to
  `_COMPATIBLE`.
- Nothing else may write the slot `temperature_rise_ext` (it holds T - T_birth).
- Every step re-assembles, so an earlier solution state cannot be restored: reuse_build is refused.
- Holds and tractions live on nodes and faces, so they are allowed only on outer faces and lasting domains: elsewhere
  they would act on the neighbour.
- The shown displacement of a film contains a free choice. Test stresses, or the shape of a lasting domain.

## Effective properties of a unit cell (`effective_cell.py`, `definition_effective_cell.py`; tetrahedra)
- `EffectiveCell.solve` replaces the whole static solve, so no load, support or initial stress enters. `_COMPATIBLE` and
  `_refused` keep them out: a new kind of load needs an entry there.
- Averages are nodal work `load . (E x)` over the box, voids included, never sums over element volumes: only that is
  exact on curved elements.
- A piece that does not continue into the neighbouring cells along two directions can turn; `_check_pieces` refuses it.
- Not built: triangles (a plane cell gives only part of C: draw a thin slice), piezoelectric, viscoelastic or
  temperature-dependent cells.

## Rigid connectors (`rigid_connector.py`, `definition_rigid_connector.py`; triangles and tetrahedra)
- Elimination x = P x_r: `system.free` is already without the connector nodes, `system.prolongation` holds P. Whoever
  solves on the system takes both. Code that slices K by `system.free` alone drops the connector without a word: use P
  or refuse (`_refuse_connectors`).
- `prolongation` is also the axis tie of azimuthal orders, so connectors exclude those and Bloch cells. The refused
  settings are listed twice: `connector_issues` (validation) and `refused_by_solid` (every `_assemble`).
- A node follows one body: nodes shared with a support, a symmetry plane or another connector raise in `attach`.
- `basis`, `scale` and the reference point belong to one assembly. In 2D loads and masses are divided by `depth`.
- Refused because a term is missing: centrifugal_load (spin softening of a point mass), stress_stiffening and buckling
  (nodal forces that turn with the body add a second-order term that K_sigma does not have).

## Linear buckling, constant and scaled loads (`buckling*.py`, `definition_buckling.py`, `definition_constant_loads.py`)
- FEM solids read K_sigma from `_prestress[1]` after `solve_static_state(True)`. K is `system.operator`, never
  `_pencil_stiffness`, which would add K_sigma twice with stress_stiffening. A new FEM solid needs `_buckling_refused`
  and `_show_buckling_shape`.
- Only positive factors are reported: a caller that wants the reversed load negates the loads.
- `with_buckling_memory` / `with_buckling_time` wrap the type's estimators, which price the static solve as a stationary
  one. A branch that special-cases linear_buckling there drops that double count. The base method keeps the static keys
  (assemble / loads / factorise / solve / fields).
- Solids, beam and frame apply a ticked feature a second time with the load attributes swapped (`ConstantLoads.active`).
  A new load type adds the attribute it writes to `_empty_loads` (a source slot also to `_coupled_inputs`), else its
  constant part counts twice; and it must alter nothing there that a second application may not repeat. A later support
  that sets the value of a dof takes it out of the constant part (`drop_constant_hold`).
- Beam, frame and shell also keep a `constant` flag per load: load_path and frequency_response read that, not the
  swapped inputs. Layers have one for buckling only; a thermal load of the shell also keeps its value on a load path
  that raises the temperature.
- `constant_coupled_loads` of the shell holds in buckling, load_path and frequency_response. A coupled temperature is
  constant outside buckling and a load path with load_path_scales temperature / all, so whoever counts couplings as
  loads asks `force_couplings`.
- Springs belong to K; the pressure in a crack always scales. `constant_n_xx / _yy / _xy` of the plate add to the
  prestress in every study.

## Electrostatic bias (`electrostatic_bias.py`, `definition_electrostatic_bias.py`; FEM solids)
- The feature couples solid and electrostatics inside the solid's own solves, without a moving mesh. mechanics never
  imports physics.potential: the partner is found by name and read by duck typing (`electrode_field(name)`). Never
  combine it with electrostatic_solid_force: the force would count twice (validation refuses).
- Force, K_e and eta are consistent only while all three use the same two maps (`BodyTrace`, `MeshExtension`): a change
  of one side needs its transpose.
- Capacitance, charge and eta are kept for the drawn half and per metre; `field.scale` x `_duffing_depth()[0]` is
  applied once, in the records and results.
- Equilibria are solved at a given deflection and the voltage follows. Do not replace this by a Picard loop at fixed
  voltage: it stalls near the fold.
- `_static_solve`, `solve_static_state`, the harmonic load, its output rows, the frequency record and `_dynamic_step`
  each have a bias branch. A new solve path of the FEM solids needs its own or a refusal.
- `prestressed` is True with a bias: ask `stress_stiffening or geometric_nonlinearity` where the stress itself matters.
- The scalars of the electrostatics read its live operator, so a point is shown again by a new solve, never by
  restore_solution.
- frequency_response linearises about the field, initial stress and thermal strain only: a static load that matters for
  the bias point is not in it.
- `ElectrostaticBias.step` repeats `LinearDynamics.step` from saved attributes: an attribute of LinearDynamics that
  step() changes joins its `names`.
- K_e is dense over the displacements the field acts on (`MAX_FORCE_DOFS`); a dielectric solid counts every node.
- The release path starts at the first touch and needs that open state to exist: a face whose ripple is softer than K_e
  diverges (warning "no release voltage"). No contact in time: a closing gap ends the run.
- Surface vertices on an outer face neither move nor carry force along its normal (`MeshExtension.walls`): the field
  energy grows with the window and would pull the corner outwards. The rule holds for motion, force and K_e alike.

## Structural dynamics (`structural_dynamics.py`, `definition_dynamics.py`; FEM solids)
- `DynamicSolid` is the FIRST base of both FEM solids. A mixin cannot override what the solver class defines, so each
  solver calls the hooks itself: `_init_dynamics` before prepare, `_reset_dynamics` at its end,
  `_dynamics_materials_changed`, `_reset_dynamic_state`, `_dynamic_counters`, `_check_rate_field`, and in step() `if
  self._dynamic_step(t, dt): return`. A transient_coupling handover stays before that line.
- create passes `dynamics` only in a time_dependent study the solid takes: dt_limit is then time_step, and a background
  solid must keep an infinite one.
- Feature values of t go through `time_values` + `follow_time_loads` / `follow_time_held` (END of a dynamic step, t of a
  quasi-static one), never through BuildContext.follow_time, whose start-of-step value is wrong for an implicit step.
- `with_dynamics_memory` replaces the static method: the base holds exactly one method with the static keys.
- Refused by theory, not by effort: mechanical_loss_factor (no causal time form). Not built: relaxation branches
  (internal variables), piezoelectric on tetrahedra, mixed, PML, periodic. geometric_nonlinearity: nonlinear_solid.
- kinetic_energy_density stays the static / harmonic output, 0 in a transient; the energies are `scalars()`.

## Geometric nonlinearity (`tangent_update.py`, `nonlinear_start.py`; tetrahedra, triangles)
- The held tangent factor lives inside one `_nonlinear_state`: any other factorisation on the 'linear' runtime replaces
  it, so never reuse it across solves.
- 3D defers K (`assemble(defer_operator=True)`): ask `_operator_missing()`, never `operator is None`, whose read
  assembles K.
- Device tangents (cuDSS): `policy.data` is device data. Use the methods of the assembler (`full_product`,
  `solve_tangent_device`), never `assembler.full(data) @ host_vector`.
- The lift of a reused factor is rows^T correction, exact only for a symmetric tangent: a non-symmetric term (follower
  loads) must keep the held columns instead.
- Every Newton step is taken in full. No line search or relaxation on the free residual norm: on a thin body a correct
  bending step raises it 10^2 - 10^4 x and the search stalls. Cut the load increment instead (`nonlinear_start.ramp`).
- `latest` carries the stress fraction: a force kept from an increment with partial stress is never the final residual.
- `solve_static_state` refuses an unconverged state, because the pencils linearise about it; a stationary solve warns.
- Self-tests: holding a deflection on every node of an end face locks the cross-section and adds a spurious quartic
  energy (Duffing alpha + 2 .. 5 %). Hold mid-plane or mid-line nodes and take k from a linear solve.

## Topology optimisation (`solid_design.py`, `definition_solid_design.py`, fem `element_work.py`; FEM solids)
- J is maximised, so the stiffest structure has compliance at weight -1.
- The gradient covers the allow-list `_COMPATIBLE` / `_COMPATIBLE_SETTINGS`: a new feature or setting of the solids is
  refused until its term is in `_design_gradient` or it does not depend on the design. `SolidDesign._refuse_design`
  lists the states that reach the solid without a feature (couplings): a new kind of coupled load or strain is added
  there.
- Every body load goes through `_designed_body_force` before assembly.
- The drawn youngs_modulus and rho are read once (`kept_arrays`), and `materials_changed` cannot tell a repaint from the
  design's own write. So values of a field or t are refused under a design, and a reused sweep that would repaint them
  builds every value (`sweep_reuse.design_repaints`).
- `design_density()` is that of the shown solution; restoring one never writes the design variables.
- `ElementWork` repeats the quadrature degrees of the assembler: change both, or the gradient is that of another matrix.
- Triangles have no `map.layout`: no minimum widths, no layout export.
- With mirror planes compliance counts the unfolded solid, displacement and stress means the drawn part.

## Nonlinear solid (`nonlinear_solid.py`, `nonlinear_solid3d.py`, their definitions; triangles, tetrahedra)
- `nonlinear_solid_3d` subclasses the 2D physics: `_newton`, `_march`, `_increment`, `_dynamic_increment` and `_commit`
  are shared, so write them dimension-free (`system.components`, the layout of F from its columns).
- History is committed only by `_commit`, so a failed or cut increment never touches it. `_u` and `_history` are
  replaced, never written in place: `_solve_last_step` starts again from the old objects. New state that an accepted
  increment changes must be restored there too (contacts and interfaces: `_held`).
- A stationary study ramps everything at once and creep is inactive there: press-then-shift needs time_dependent ramps.
- The history cannot survive a re-assembly: `materials_changed` and `_assemble` after a solve raise, except for a change
  of alpha alone. A sweep must rebuild the physics.
- Kept-K path: `linear_elastic` with constant moduli in EVERY group keeps K per pattern (`_elastic`). Thermal strain
  stays on it as a load. A volume term that changes the Jacobian must leave this path, as a stiffness factor of T does
  (`MaterialGroup.constant_stiffness`), and must end the factor reuse of 3D.
- Reactions are the end-of-step residual at the held dofs, inertia and damping included, never K u - f.
- Newton converges also when the update falls below ROUND_OFF_STEP: with stiff contact 1e-9 is the practical floor of
  the tolerance. The line search bisects R . du of the potential; it breaks the two-cycles of friction and of a flipping
  contact set.
- Tangents of the finite laws are closed forms (`hyperelastic_laws.py`, F in 5 or 9 columns), evaluated in blocks of
  points that stay in the cache. A new finite law brings its own; check it against a complex step.
- `nonlinear_state.py` is the part that other physics and the runner see: published fields, coupled traction, start of a
  motion, steps taken back. Every coupled input that arrives between steps is a slot (`_slots`), a `TemperatureInput`
  that ramps from the committed to the present value; an input kept elsewhere is missed by the start from the static
  equilibrium, by the retake and by the search for a snap.
- `step_state` keeps the arrays by reference, which rests on the rule above (replaced, never written in place). State
  that a step changes joins `_static_state` or `_STEPPED`, else a repeated step differs silently: compare a run in which
  every step is taken twice with a plain one, the difference must be 0.0.
- A step with inertia starts Newton at the predicted displacement only where that is the better start (`_PoorStart`):
  the acceleration of small elements that ring after a shock turns them inside out. Elements that invert at every
  halving point to the start, not to the scheme: check the energy first (Newmark kept it within 4 % over 15 periods).
- Fields are functions of the material point. A physics in the space the body moves through takes `solid_moving_mesh`,
  never `structure_u_x` in an expression.
- A sudden start is told from the inputs at t = 0 against those one step later (`_tell_sudden_start`), so a load that
  begins at zero is silent. A load kind that is not in `_external` needs its own line there.
- Tangents are factorised as symmetric. An unsymmetric remainder (`pressure_load`) is completed by GMRES on the held
  factor in `_with_load_stiffness`: put no second linear solve between `solve_tangent_reduced` and that call.
- Rayleigh damping is beta K0 (undeformed solid) without contact stiffness: a new contact pattern gives the same C.
  Like the shell's, it brakes a large rigid rotation (stress beta C : sym(grad v), rate ~ sin^2 of the angle turned).
  `turning_loss.py` sums that energy (hyperelastic points) and `runtime_warnings` (here a property: the text now, not a
  list that grows) reports it from 1 % of the largest kinetic + strain energy.
- `pressure_load` with `follows` False adds no block and keeps the 3D factor reuse, which tests `getattr(contact,
  'follows', True)`. Its facet rules stay exact for the polynomials, else closed surfaces lose their balance.
- 3D state, holds and outputs live on the FULL-mesh map. No F-bar: P1 locks for J2, creep and nearly incompressible laws
  (validation warns). Curved meshes are refused.
- Generalized plane strain (`axial_strain.py`, 2D): the terms of eps_zz are unknowns of Newton beside u (`_axial`, a
  border on the held factor). Whoever evaluates F on his own adds them (`AxialStrain.add_to`), or refuses `_axial`, as
  `solid_load_path` does. It leaves the kept-K path. Settings shared with solid_mechanics: `definition_out_of_plane`.
- A step is divided at the corners in time of its features (`corner_times`, `_pieces`): march through `_pieces`, never
  over [start, end] at once. A new time-dependent input typed as a feature parameter is covered by itself.
- Estimates count unknowns, elements and points of the stiff materials only (`definition_common.solid_share`), since
  contact models surround the body with void.

### Snap-through (`snap_through.py`; shells and frames in `shell_large_deflection.py`, linear solids in `solver_common`)
- Told are jumps that a bisection of the increment proves (`locate_jump`) and unstable equilibria. Suspicion (a step
  far beyond its linear prediction, a curvature that fell, a descent of the wrong sign) only starts the bisection, so a
  new law or contact that stiffens, slides or flows raises no alarm. The bisection evaluates increments between
  blended inputs: a new load kind joins `EquilibriumInputs`, else the search misses it.
- Unstable equilibria are found with back substitutions on the factor of the last tangent (Lanczos on K^-1), never with
  the inertia of a back end, which not all of them tell. It needs a symmetric tangent without contact jumps.
- `_tell_jump` is called by the owner of the march, not by `_watched`: a continued sweep first redoes the jump.
- An increment that left an equilibrium which still exists (`Jump.left`) is halved, not told.
- An unstable state is told when it is kept (`_tell_unstable`), not when an attempt meets it.

### Continued sweep (`continued_solid.py`, model `sweep_continue.py`)
- The state handed on is the committed one with the inputs it balances, so the ramp starts at the previous loads,
  held values and temperature. A new state array joins `_STATE` / `_static_state`; one that cannot be carried is
  refused in `_refuse_changes`.
- Coupling iterations of one value start from the previous value's state each time, or history would count twice.
- Newton never picks the branch behind a snap: damped steps (sigma M beside K) go there downhill, refused where the
  damped tangent is not positive definite.
- A quasi-static time step passes a snap the same way (`_step_march`), outside of time. The repeats of a threshold
  switch need its end again and again: `_known_snap` goes there in one motion, never for laws with a rate. The one that
  stays is searched for its own moment afterwards (`accept_step`).
- Close to the end of an equilibrium of a thin body the forces nearly balance: with a loose Newton tolerance it stays
  too long (snap disc: 2 K at 1e-6, 0.03 K at 1e-8, exact to 5 digits at 1e-10).

### Points held in place (`point_hold.py`, `definition_point_hold.py`: point_constraint of FEM and nonlinear solids)
- A feature of its own, as in the shells: a `FeatureType` has one selection kind, so `fixed` cannot take faces and
  points.
- The held dofs of a point count in `point_hold_warnings`: its reaction against the larger of the sums of the nodal
  loads and internal forces (`_force_sizes`). A new force kind that enters neither makes the warning false.

### Load path of the solids (`solid_load_path.py`, `definition_solid_load_path.py`)
- `response_at` is the one public evaluation at a given displacement and temperature; the path uses nothing else. It
  has the exact derivative over the temperature (`MaterialPoints.free_strain_rate`), checked against differences to
  1e-9: a finite law that is no isotropic split F = F_e theta needs its own.
- A surface term without memory whose force depends on an input gives its derivative in `SolidPathProblem.equilibrium`;
  every other contact is refused. A new load kind joins `_split_inputs`, and its feature `LOAD_FEATURES`.
- Always the host SuperLU, whatever the 'linear' solver is: only its signs count the unstable motions.

## Material laws (`constitutive`, `material_points`, `*_laws`, `cure`, `inelastic_data`, `anisotropic_elasticity`)
- A new law is one `constitutive.Law` entry plus its Params in `definition_material_laws` (LAW_CONSTANT_PARAMS, choice
  label, formula in the help). Nothing in the solver, the assembler or the features names a law: use the tuples CREEP,
  RATE_DEPENDENT, INELASTIC.
- A law returns a SYMMETRIC tangent and raises FloatingPointError on a local failure (a step cut); it never returns NaN.
  Every inelastic law keeps `inelastic_work` in its history.
- A law that needs T itself sets reads_temperature; ask `constitutive.reads_temperature`, not the field. A law without E
  / nu sets elastic_constants False.
- The Armstrong-Frederick tangent is returned as its symmetric part: compare it with symmetrised differences.
- ELASTIC_FACTORS only in laws that form sigma = C(T) : (eps - eps_in) from kept inelastic STRAINS; that is what makes a
  closed temperature cycle stress free. Laws that keep stresses (viscoelastic) or have no E must not list them.
- The glass transition of the thermal strain (`viscoelastic_laws.TRANSITION`) belongs to every law: `checked_constants`
  adds it, `has_transition` asks for it. It makes a law read T, and the thermal strain is then not alpha dT.
- The kept back STRAIN of chaboche needs no rate term for C_i(T).
- viscoelastic: E and nu are the RELAXED moduli and the branches add on top.
  - `LawStep.relaxed` gives the relaxed response, dt = 0 alone the instantaneous one.
  - `LawStep.cache` is keyed by the committed history object: never mutate a committed history.
  - A load applied at once is a ramp over the first time step: resolve that step where fast branches matter.
  - The contact penalty scales with the relaxed modulus: raise penalty_factor for a glassy contact.
- Annealing (`material_points.py` header) is done by `MaterialGroup` around the law, decided once per increment from the
  end temperature, never inside Newton. A law only lists its hardening constants (`Law.hardening`, which may then be
  (N,) arrays) and names its strain tensor as `equivalent` without 'equivalent_'. Accumulated strains may fall there,
  inelastic_work never. The loss of strength is a jump that is no snap (`_watched` asks `MaterialPoints.anneals`).
- Read a law through `resolved_law` / `law_assignment`, never `values['material_model']`: 'library' is no name in LAWS.
- A record of INELASTIC_DATA holds only published numbers, their reference and what is unknown about the fit.
- Temperature factors apply at the END temperature of the step. T = reference_temperature + dT, so heat's T0 must equal
  it (`stress_free_temperature_issues`). Their Params are 'str' because of the name T: nothing tracks a swept or renamed
  parameter inside them.
- The contact penalty and the cohesive zone read youngs_modulus without its factor. Ask `constant_stiffness` for "K is
  kept", `linear_elastic_only` for "no inelastic strain".
- c_ij elements belong to linear_elastic alone. Read `self._elasticity` (`.solid`, `.modulus`), not
  `materials.youngs_modulus`, which is 0 on a c_ij-only cell. Planar needs c13, c23, c33 too, unlike solid_mechanics.
- A small-strain law is not objective: `_commit` warns above ROTATION_LIMIT in a body that mixes both kinematics.
- `strain_*` outputs are total. `inelastic_work_density` counts the energy stored by kinematic hardening; for
  viscoelastic it is the dissipated energy alone.
- One group runs without gather / scatter: keep it so.

## Contact (`contact*.py`, `self_contact.py`, `round_obstacles3d.py`, `definition_contact*.py`)
- A new contact kind implements the protocol in the header of contact.py; `_newton` never looks inside a contact.
  Pressure loads, springs and layers run on the same `contacts` list.
- `tangent()` is called only where the owner factorises: keep Hessians and outer products in it, for the loaded members
  alone. Committed state moves only in `accept`, multipliers only in `round_update` / `restore`.
- A contact with an indefinite tangent (curved obstacle, pair, cohesive layer) sets `curved = True`: LDL^T.
- Rigid contact points are the nodes, never Gauss points: more points than gap values per edge stall the
  augmented-Lagrangian rounds at the contact front.
- Friction freezes the bound mu pbar within a Newton solve, so it needs rounds even with the penalty method.
- The candidates of a pair change only at the start of an increment. A node that moves too far raises
  ContactSearchStale, a step cut: never rebuild the pattern mid-Newton.
- Drawing a pair: the bodies share no node and are drawn apart by a void clearance (youngs_modulus 0).
  - A body held only by contact fails the rigid-motion check: hold its tangential direction and drive the normal one.
  - eps_A follows the slave edge lengths, so the penalty patch test needs even slave edges.
  - Set search_distance on strongly graded meshes and on an outline with long edges far from the contact.
  - Make the smaller or finer surface the slave.
- 2D pairs: at a master corner (more than 30 deg) each edge keeps its own normal, because an averaged one tilts the
  segment end (6e-5 relative pressure error on a patch). A P2 node is active only when its master cover is complete.
- Self-contact uses each opposing edge pair in ONE direction, else one gap is constrained twice. An accepted overlap
  beyond `_THROUGH` raises, because the next search would read it as a thin wall. Faces that land all at once take many
  step cuts.
- 3D groups hold SCALAR dofs (block 3), 2D ones vector dofs; springs and layers follow the same rule.
- 3D contact points have lumped weights (P2: A / 12 corners, A / 4 edge nodes), not the consistent 0 and A / 3, which
  leave the front unconstrained. `pressure_max` is the recovered corner pressure.
- 3D pairs: the mean gap divides by the COVERED weight, so a partly covered vertex keeps its pressure (2D switches such
  nodes off). Finite-difference checks set `frozen_points`, because the mortar cells are frozen in the tangent.
- Forces stay gradients: of a potential of the slip vector w for round obstacles (J^T q, never a traction projected
  afterwards), of a rigid-motion invariant for pairs. That keeps the tangent symmetric and the moment balanced.
- 3D pair geometry: draw the clearance about one element thick and give it as `contact_offset`. It acts like a rigid
  layer (slip of offset x angle), so keep it thin with friction. The sagitta h^2 / (8 R) must be small against the
  approach. A true overlap beyond the search margin is not seen.
- Other physics read a pair through `contact_points()` and `nodal_state()`: the last converged solve, not part of
  `solution_state`. `drawn_points()` is the same table before the first solve, with pressure 0.

## Springs, interface layers, cohesive interfaces (`interface_*.py`, `cohesive.py`, `definition_interface_layer.py`)
- `with_interface_layers` calls `split_interfaces` ONCE, before any feature, with the materials applied and the solid
  mask final. Mesh nodes are never doubled, the copies are the last ids of the full map.
- Collect facet dofs by `system.global_ids_of_edges` / `dofs_of_faces`, never by `full.face_dofs`, which gives every
  side: a support that ends on an interface holds its own side only. Node probes and displays show the first side.
  Dofs collected by mesh node (contact edges) go through `interface_layers.solid_side_dofs`.
- Only a node with copies is ambiguous (`doubled_nodes`): refuse that one, never the whole solid. The drawing tells it
  before the build: `points_on_split`, which a new feature that selects points asks in its validate.
- Linear solids sum `system.surface_terms` into `system.operator` (modes, buckling, responses and dynamics carry them),
  nonlinear solids run the same objects as contacts. Models without a term stay bit-identical.
- Formulations without them (linear solids' Newton tangents, mixed u-p, piezoelectric, periodic, PML, guided) refuse
  them in the solver AND in `_refused_settings`: a new formulation decides in both.
- Cohesive damage moves only in `accept`, and a damaged point keeps its committed mode ratio, which keeps the tangent
  symmetric. Points are the trace nodes: Gauss points let the traction oscillate at the crack front.
- `initial_crack` belongs to `InterfaceLayer` (`debonded`, `closes`); G at its fronts is the work per area of the
  layer there (`crack_fronts.py`, header). A new law in the layer gives it in `accept` (`front_history`, one row per
  front); linear solids record it in `_record_probes`.
- `crack_area` / `interface_area` are plain lengths or areas, axisymmetric too; energies and forces are whole rings.

## Cracks (`fracture.py`, `definition_fracture.py`; triangles, linear solid)
- The slit is the interface split without a layer (`with_interface_layers(create, facets_of)`). `solver.cracks` are no
  surface terms: they have no matrix and add the pressure to `_external_load`.
- Whatever new input puts a force, a strain or a stiffness jump into the solid enters the integrals (`_body_force`,
  `_edge_part`, `_obstacles`) or is refused: without its term J depends on the ring.
- Free strain and initial stress are constant per element, so their gradient is a jump on the edges: sum over element
  values, never nodal averages.
- Not in 3D (no sheet to split, no front integral), not in the nonlinear solids.

## Error indicators (`traction_jumps.py`, `solid_indicators.py`, `section_jumps.py`; hooks `error_indicator`)
- A new load, support or surface law on a solid enters `KnownTractions` (`add_traction`, `add_pressure`,
  `add_surface_term`, `add_contact`), else its traction reads as an error. One that cannot be evaluated goes to
  `left_out`, warned once by `report_left_out`. A new shell edge load goes to `_edge_loads`.
- Loads of t are taken at `_load_time`: a new solve path must set it.
- Shell facets are paired by the nodes that own the dofs (`_node_map`), so a closed seam and a joint are interior edges.

## Time and constant loads of beam, frame, plate, shell (structural types; shared rules)
- Constructors end with `self.prepare(domain)`, because features apply right after create and supports write `held`.
- Every load of beam, frame and shell keeps a `constant` flag; the plate has none (each load is a drive). For
  frequency_response and load_path the loads at t = 0 without it are the drive; film stress, temperature, settlements
  and bias voltages are constant and act only through the tangent stiffness. A new load decides its side everywhere:
  `_external(part)` of the line types, `_constant_terms` beside `_load_terms` of the shell, `LayerStack.conditions` /
  `drive_conditions` and `LaminateSection.initial_resultants` / `stress` of layers, and the name in `_SCALED_LOADS` for
  load_path. Else the drive carries a constant part.
- An undamped resonance is refused by the relative residual (`frequency_response.check_response_residual`). About 2000
  beam elements per wave reach the limit without a resonance.
- A new stiffness term needs its loss twin (`loss_section`, `_facet_loss_stiffness`, `_rib_sums`). Prestress stores
  without loss; modes and time steps do not read the loss factor.
- Element forces and bubbles of a shown response use Re u - eta Im u and q / (1 + j eta): a new output of beam or frame
  does the same. `_shown_imaginary` / `shown_response` is None in every other state.

## Temperature in time (`final_temperature.py`, `coupling.StrainTerm`)
- One term, `StrainTerm`, carries heat -> beam, frame, plate, shell and all solids, and moisture -> solids. Targets that
  step in time (finite `dt_limit`) see the temperature of the START of the step; linear solids without inertia
  (`dt_limit` inf) are solved at every tick.
- The flush of the runner does not step a target with a finite `dt_limit`: the term's own `flush` lets a quasi_static
  one solve its last step again (mixin `FinalTemperature`); steps with inertia never repeat. A new target type takes
  the mixin and says in `_temperature_changed` when a solve is due.

## Beam (`beam.py`, `definition_beam.py`; 1D models)
- Operators are banded and solved by `fem.line_fem`; there are no solver roles.
- A new load type gives its exact element vector AND its in-cell bubble, or the centre and probe outputs stop being
  exact.
- `_check_supports` and `_validate` apply the same rigid-motion rule: change both together.
- Buckling shapes are normalised to a peak translation, never by `peak_normalised`, which would mix rotations in.
- Eigen-solve records (frequency, omega, info target_frequency) feed the resonance_table that beam and plate share
  (`definition_beam.resonance_table_feature`).

- A probe that `_record_probes` samples has `record_reactions(self, t)` beside it: a new solver class calls it too, and
  its definition wraps the features in `with_reaction_history` after `with_constant_loads`.

## Thermal strain and settlements of beam and frame (`line_thermal.py`, `line_settlement.py` and their definitions)
- The resultants (N_th, M_th) travel with the element loads. Whatever recovers N or M subtracts them, as `ends = K u -
  f` does.
- An injected temperature marks `temperature.changed`, not `_dirty`: the stiffness and its factor stay.
- alpha arrays exist only when a material sets `alpha`: read them through `material_cells`.
- Prescribed support values enter in `_solve_static` and, with large_rotation, as the last load of `LargeRotation.solve`
  (the held values); every other solve holds these dofs at 0.

## Frame (`frame.py`, `definition_frame.py`; 2D and 3D tensor meshes)
- Members are geometry, not cells: the mesh only supplies E, nu, rho at element midpoints and the window of the fields.
- Points find their node by `id(position)` of the tuple stored at add time (`_node_of`): keep passing the same tuple.
  Crossing members are NOT joined.
- A new element matrix or load goes through the `condensation` of the releases, or a pinned end carries moment.
- Rotations of nodes with only rotation-free ends are held (`_auto_held`): these rows are no reactions.
- `_factor` refuses an unsupported part, a zero diagonal and a pivot ratio below PIVOT_FLOOR. Keep all three.
- `viz/frame_figure.py` draws the extras of frame_shape (nodes, segments, local_axes, ...): change both together.
- Not built: rigid offsets, warping torsion, tapered members, member loads other than uniform.

### Large rotations (`frame_large_rotation.py`; setting large_rotation)
- `LargeRotation` subclasses the shell's `LargeDeflection`: a change of load steps, halvings or the stability check
  reaches both.
- Rotations of a space frame are vectors of finite rotations: never add, average or interpolate them; go through
  `_moved` / `composed`. The tangent is by spins about the fixed axes.
- It works on the uncondensed blocks; a pinned end of a plane frame has its own unknown behind the nodal ones.
  `accepted[0]` holds all of them, `_u` the nodal ones. Section forces and reactions come from `state_forces`, not from
  `K u - f`.
- `accepted` is (u, *loads); the loads have a third part, the held values, only when a support prescribes one. Write
  `solve(*loads)`, never two names. Held unknowns move by `held_rate` (spins in space), not by a difference of values.
- Stops and force-travel springs (`frame_links.py`) act along a fixed direction and need a curve with a continuous slope
  (kinks end a load path early). Their stiffness at no travel is in `self.stiffness`, for the mechanism check only.
- A new load type needs its term in `_element_forces` and its derivative in `tangent_data`; put it into the self-test
  that differentiates numerically.

### Load path beyond limit points (`arc_length.py`, `load_path.py`, `definition_load_path.py`)
- `load_path_scales` (loads, temperature, all) is a setting of the physics, not of the study: each type splits its
  inputs into a constant and a scaled part itself. Film stress and bias voltages are always constant.
- `LoadPathFollowing` asks its problem for start, tolerance, max_iterations, scales_nothing, show and finish beside the
  PathProblem; shell and frame give them through `NewtonPathProblem`, the solids through `SolidPathProblem`.
- A support that a path moves has its rate in the drive, at the held unknowns; `_PathFactor.solve` passes it on, so the
  arc counts the motion of the support. `NewtonPathProblem.placed` sets the held values after every `advance`.
- `load_cycle.py` only evaluates a computed path. It works on the work-conjugate pair of what the factor scales (scaled
  loads: factor and work; moved supports: displacement and force), never on a probe, which gives names and units to
  the travel; `work(state, load_factor)` of a problem returns what the pair is made of.
  Loads and support motions scaled together have none and are refused.
- `arc_length.follow_path` never adds an update itself: it calls `advance`, so that rotation vectors stay composed.
  It compares states by `difference`. Its tests against jumps (header "Jumps to a neighbouring branch") assume a path
  with a continuous tangent; a kink (a stop that closes) has to be smoothed over a small travel.
- The constant part goes through the ordinary static solve and its refusal of unstable states. After `show` the next
  static solve starts from the unloaded structure.
- A moment on a space frame makes the tangent unsymmetric: unstable_motions is then only the sign of det K, so two
  unstable motions read as none, and flutter is not seen.

## Plate (`plate.py`, `plate_shell_dynamics.py`, `definition_plate.py`, `definition_structural_dynamics.py`)
- A probe of a moment, force or layer stress on a line where the section changes takes one side (`section_side_value`):
  new section data that make them jump join `section_columns` (plate and shell). Folds still give the mean.
- `mitc3_blocks` is shared with the shell, `LinearDynamics` and `definition_structural_dynamics.py` too: a change moves
  both types. The FEM solids have a `LinearDynamics` of their own in `structural_dynamics.py`; beam and frame each keep
  a `_dynamic_step` with the same formulas. A change of the scheme goes into each of them.
- Host scipy, no solver roles. `_dirty` drops every kept factor.
- SuperLU factors a singular K without complaint and returns an arbitrary null-space part (plate and shell alike):
  - Every factor goes through `host_superlu`, which equilibrates and refuses a pivot ratio below PIVOT_FLOOR.
  - The floor is only a backstop: static and buckling solves first run `_check_rigid_motions`. Dynamics and eigen solves
    skip it, because a free body is valid there.
  - At a target > 0 the pivots prove nothing, so `shift_invert_modes` checks residuals.
  - Never call eigsh without OPinv: scipy would factor the unscaled matrix.
- Object outlines hold w only, or everything: a tangential hold on a slanted outline needs a rotated dof pair.
- The prestress N_xx, N_yy, N_xy is given, not solved, and is in `stiffness` for every study; linear_buckling pencils
  `_elastic` against `_geometric`.
- A re-assembly restarts the acceleration from M a = f - K u - C v. Held dofs start at 0 whatever the initial values
  say.
- A new source slot of plate or shell goes into COUPLED_LOAD_SLOTS and the definition's `_SLOT_DOCS`. Coupled loads
  touch no kept factor.

## Fluid film under a plate (`plate_film.py`, `definition_plate_film.py`)
- Not `fem/squeeze_film.py`, which is compressible, linearised and harmonic.
- Pressure load and volume use one mass matrix: another quadrature breaks the volume and power balance.
- `film.bound` is dropped by every re-assembly; port volumes and the last deflection survive it.
- The end-of-run flush re-solves only for a new temperature, from the film state at the start of the last step
  (`step_back`): another solve on top would let the volume in twice.
- newmark / generalized_alpha are errors, not overridable: the added mass of the liquid is missing and usually exceeds
  the plate's own.
- Not built: contact (a closing gap ends the run), inertia of the fluid, a compressible film, films on both sides or
  under the shell or membrane types.

## Driven vibration of plate and shell (`plate_shell_response.py`, `definition_plate_shell_response.py`)
- A new effect goes into `_response_operators` (K, L, f), `_show_response` or `_response_charge` of the solver, never
  into a second harmonic system.
- With large_deflection the shown vector is linearised about `_u`, the static state of the constant parts.
- plate_probe, shell_probe and energy_monitor record nothing in this study (warned); frequency_probe does.
- Not built: a plate over its fluid film, prescribed motion of single edges, dielectric loss, damped eigenmodes.

## Shell (`shell.py`, `shell_large_deflection.py`, `shell_large_dynamics.py`, `definition_shell.py`)
- The 2D triangle mesh is a parameter domain. A new surface needs `surface_points` and `surface_frames` and
  counterclockwise triangles that map to the outward normal. A symmetry face needs a parametrisation orthogonal there.
- Closed seam: x_hi nodes have no element dofs (`_node_map`, `_fold`). They get values only in the shown vectors
  (`_expand`); the state vectors stay unexpanded.
- Mass and K_sigma are isotropic and written in global dofs: a non-isotropic term is rotated like K.
- The drilling penalty integrates (theta_3 - omega)^2 with P1 theta_3: a mean per element would leave a singular
  checkerboard. A pure drilling mode in a result means that a support leaves theta_n free on a flat patch.
- A closed tube has no symmetry planes, so its in-plane rigid motions need three tangential point holds, not two.
- A new load type adds terms in `_build_load_terms` (vector, factor(t)), never a fixed load vector.
- Large deflection: the initial-stress load goes in as s0, so `_external` leaves it out. The curvature is linear in the
  rotations (warned above 0.3 rad). f_int is cubic in u, and the line searches of `LargeDeflection` and `LargeDynamics`
  (`_slope_terms`) rely on that: a richer strain or curvature measure breaks them.
- Large dynamics: `_loads0` holds external less internal forces at the end of the step. The Rayleigh stiffness is that
  of the undeformed shell, never the tangent, which would feed energy into a snap-through.
- CST facets lock at deflections of many thicknesses on coarse or unstructured meshes (membrane force too high): refine
  until it settles.
- The linear static solve never sees K_sigma; modes see it only with prestressed_modes or large_deflection.

## Shells of several pieces (`shell_patches.py`, `definition_shell_structure.py`)
- `ShellPhysics.structure` is None without patches and joints: keep that path free of cost. The two features have no
  `apply`: `placement` reads them in create, because supports, loads and probes fold onto `_node_map` while they apply.
  What needs the material waits for `ShellStructure.check` in `_assemble`.
- Hanging nodes (`_ties`): every matrix goes through `reduce_matrix`, every load vector through `_tied`. A new one that
  skips them leaves force on unused dofs, silently lost. Read nodal values from `_expand`ed vectors only.
- The mesher promises no matching nodes, so hanging nodes appear in ordinary models. For large_deflection, which refuses
  them, leave gaps of at least the element size and keep the lines simple.
- Element fields use the normals of the element's own piece (`corner_normals`), nodal values `_node_normals`.
- A coupling that uses the drawing as geometry refuses pieces placed in space, as the magnetic ones do.
- A pressurised curved cylinder needs about 24 elements per quarter turn for 1 % in every element.

## Ribs of the shell (`shell_ribs.py`)
- Matrices and section forces come from `frame.local_blocks` / `section_forces` / `frame_section`: a change of their
  signs or arguments changes the ribs.
- For a total call `_geometric_stiffness` and `_loss_stiffness`, never `_geometric` or `_facet_loss_stiffness`, which
  leave the ribs out.
- A rib on one side couples bending and stretching: in-plane supports then change the bending stiffness, and N, M of the
  shell alone do not balance the load.

## Layered sections of plate and shell (`laminate.py`, `definition_laminate.py`)
- Without a layer both solvers take the homogeneous branch: keep it free of layer arrays, fields and cost.
- Feature order is stacking order. Under a layer the settings thickness and shear_correction are unused. The structural
  elements are those with E > 0 or under a layer, so mass and stiffness checks go through `_surface_density` / the
  section, never through the material arrays. Code that reads `solver.thickness` refuses a layered target.
- The initial stress is a load, never a stiffness change, so a voltage or temperature step reuses the factor.
- Every new time- or coupling-dependent part of the initial stress goes into `Conditions`, or snapshots show it with the
  live value (None: a mode shape).
- Films stretched between held edges need the shell: the plate has no membrane dofs, so film forces relax completely.
- LAYER_FIELD_INFOS are in the output_fields of both types, but only in the renderer of a layered instance.
- deposition_table keeps the strain and bow of the wafer at each deposit, the solved plate puts every layer on a flat
  plate at once: they agree for one film only.
- Not built: temperature-dependent constants, viscoelastic or plastic layers, delamination, partial electrodes (use two
  layers).

## Structural mode shapes (`structural_modes.py`: beam, frame, plate, shell)
- `mode_shapes_feature` (definition_beam) needs a solver with `mode_surface()` and an `eigen_solve` whose resonances
  hold full solution vectors. The surface is a drawing (tubes, slabs), closed and outward: the mode self-tests check its
  enclosed volume, and its displacement against the exact shapes.
- `DISPLAY_HALF_WIDTHS` clips the drawn member width only; never read a section constant back from the surface.
- `slab_surface` closes one body per piece of a shell and per section (underside, upper side): nodes that a fold, a
  joint or a step of the layers shares are drawn once per body. Heights and density of a layered section come from
  `LaminateSection`, never from `thickness` and `rho`.
- The body rests on the unloaded shape, also for modes about a prestressed or largely deflected state.
- Truss bars turn with their chord, not with the node rotations (`line_fem.member_curves(truss=)`, shared with
  frame_figure).

## Energy and loss per material (`mode_energy.py`, `definition_mode_energy.py`; both 2D meshes and tetrahedra)
- The identity in the header holds with the kinetic energy at Re omega as denominator, for any damping. Strain energy
  there would be wrong by the dilution of a tension and by 1 / (4 Q^2).
- `material_inverse_q` is what the pencil lacks: everything of a piezoelectric solid, nothing of an elastic one on
  element meshes. `bath.resonance_quality` adds it, so a new loss in a pencil must leave it, else it counts twice.
- A new material loss goes into `lost` of `ElementEnergies`; losses at surfaces and of whole modes (gas, thermoelastic,
  resistors) stay outside and add as 1 / Q.

## Thermoelastic damping (`thermoelastic.py`, feature thermoelastic_damping in `definition_common.py`)
- It reads `modal_mass` of the same solve (stored energy from M, never from K, because of complex pencils) and the beta
  of the last assembly. A new solid variant that lists the modal studies keeps both, or the validation refuses the
  feature.
- `ThermalProblem` is shared with `photothermal.py`, which reads source, conductance, capacity, active and, on element
  meshes, solid.
- One private host SuperLU per mode, no solver role, so it does not show in work_counters.
- After a geometric_nonlinearity state the B_NL(u0) u part of the source is left out (warned).
- k_xx / k_yy / k_zz / cp are allocated only with an enabled feature or a heat physics: other code must not assume them.
- Mesh for 0.5 % against Lifshitz-Roukes: 16 cells over the thickness on tensor meshes, 4 (triangles) or 2 (tetrahedra)
  P2 elements.

## Heat of absorbed light (`photothermal.py`, feature light_heating in `definition_light_heating.py`)
- Signs, mirror planes and the second reading (index) are in the header. zeta is relative to the WHOLE g_om (moving
  boundary + photoelastic): a new term of g_om changes zeta with it, the force of the heat stays.
- `add_heat` runs after `finish_table`, on the finite-element table paths only (`OptomechanicalCoupling._heated`). The
  Yee and planar paths never call it: validation refuses the feature there, so a new path needs both.
- `quantum.photothermal` and the study read `definition_quantum.LIGHT_HEATING_COLUMNS` by name, which films fill too;
  'heat_stated' True with zeros means "nothing absorbed", a missing key means "not modelled", which the drive says in a note.
- The mean heating changes no number, it only warns, by one rule for solids, films and drives
  (`definition_quantum.noticed_heating`, `heating_warning`, `onset_heating`).
- A half model has the light of ONE parity: a disk holds two resonances of opposite parity about its middle plane, often
  less than a linewidth apart but with g0 13 % apart (silica test disk). Compare a pec and a pmc wall with the full
  model by omega before calling a difference an error; on mirrored meshes they agree to round-off.
- The heat is handed over per element, so light and solid must share the mesh object. The skin of the heat wave is far
  thinner than an element at MHz and above: right for zeta (it is an integral), wrong for a picture of theta.
- Without the feature `say_heat_left_out` puts the size kappa_abs / omega x Grueneisen number into the table's notes.
- The solid alone. Under a superfluid film (solid_superfluid_motion) the film's light_heating does it, with
  `thermoelastic.thermal_stress` for the strain; this feature is refused then.
- Not built: tensor meshes, plane strain, azimuthal_order >= 1, counter-propagating light, heat at the surface.

## Mechanical bath and feedback (`bath.py`, `definition_quantum_mech.py`; model sub file for the quantum features)
- Triangles, tetrahedra and 2D tensor solids are `MechanicalBathSolver`s; 3D tensor solids are not (matrix-free modes).
- The bath temperature is read at the quadrature points through `Session.values_at`: a point outside an element mesh is
  NaN and raises, a tensor read clamps to the window centres.
- `resonance_quality` differs per mesh: the tensor pencil drops eta, so Q adds it as a perturbation; triangles take the
  damped pencil; tetrahedra add the gas films; a piezoelectric solid adds `mode_energy.material_inverse_q`. Q priority:
  `definition_quantum.mode_quality`.
- Staged quantum records are cleared at run start; the bath stage fills `record.result`, the drive stage the
  `COOLING_COLUMNS`.
- quantum_noise eigen-solves only solids with an enabled optomechanical_coupling: a bath on another solid is an error.
- mechanical_mode and first_mode count in the eigen-solve's order, ranked by the distance to target_frequency. Mode 1
  may not couple to the light (g0 ~ 0: no cooling, a readout that carries nothing): pick the mode from the g0 table.
- feedback_cooling needs a bad cavity (warned above a readout phase of 60 deg), sideband cooling a good one: the two
  models use different linewidths.

## Duffing models of the modes (`duffing.py`, features duffing_coefficients / duffing_response; FEM solids)
- Header and help hold the method; keep both in step. k is pinned to omega0^2 m: a fitted k trades ~1 % against alpha.
- `solve_duffing_coefficients` runs after the resonance snapshots, so the shown mode, the modes and `system.unknown`
  must stay as they are. It solves through `_nonlinear_state(extra_load, load_steps=1, cold_fallback=False)`; its
  finally block restores `_nonlinear_start.last` and `_nonlinear_record`. No cold ramp: it may land on another branch.
- A new solid variant implements `_solid_dof_points` and `_duffing_depth`.
- Units differ (planar without thickness: per m of depth): take them from `duffing.units(per_depth)`.
- Results are cached per `eigen_solve` identity: after a re-solve or another study a read raises.
- With mirror planes m, k, beta, alpha and drive_force are those of the drawn part; kappa and a_c are unaffected.

## Band dispersion and Kerr coefficients (`band_dispersion.py`, `kerr.py`, `definition_band_kerr.py`; tetrahedra)
- Post-processing at the first result read, cached per `eigen_solve` identity; no solve stage.
- `modal_operators` is the one gate for refused operators. The stiffness is read again at result time, so a residual
  check catches modes that no longer match it.
- `BorderedFactor` equilibrates, because K and the M-weighted constraints differ by ~1e20 in SI. Keep real q-spaces
  real: a real factor solves re / im blocks, and a complex mode in it raises.
- kerr supports images that cross 0 or 1 periods: a cell one element thick would cross more.
- Mirror planes unfold the energy (x 2 per plane), not kappa. gamma_nls has Agrawal's sign: hardening gives gamma < 0.

## Reused sweep builds (`definition_common.FOLLOWING_LOAD_NAMES`; SweepSpec.reuse_build)
- Only the FEM solids are RerunSolvers; a tensor solid is rebuilt per value.
- `sweep_state.SweptSolid` keeps the static state of a linear solid over a rerun while nothing marks it stale. A new
  input, load or material read must mark it (`_loads_dirty`, `_drop_prestress`), or reused sweeps return old results.
- `set_bloch_k` is the follower of bloch_k<axis>: new phases on the kept partners, no assembly. Anything new that
  depends on k is made in `_set_cell_phases` or per solve; a matrix equal at every k goes through `_per_sweep`.
- A new time item of the static state or the assemblies asks `static_state_kept(context)`.
- A new followed value adds its build value and wires `follow_load` / `follow_held_values`. The changed held value of a
  follower wins over a later overlapping hold of another feature.

## Coupling hooks and slots (`coupling.py`, `fields.py`, `solver_fem*.py`, `strain_optic3d.py`)
- Swelling (`fields.SWELLING_SLOT`): every load and output of the FEM solids takes `_free_strain()` / `_free_stress()`
  (thermal + swelling). `_expansion()` and `_thermal_coefficients()` stay per kelvin, and what means temperature takes
  `_temperature_change()`. Tensor solids have no such slot; piezoelectric ones refuse it.
- `crystal_photoelastic_tensor` gives p in the axes of the entry's plane, as the stiffness: a reader of p never picks
  the axes itself.
- `strain_optic_index_shift` is shared with the acousto-optics. The 2D solid coupling stays isotropic and writes no
  eps_xy.
- `set_coupled_traction` (per edge or face, replaced by each call) is a hook outside the slots, refused with an
  azimuthal order. It and `solid_elements` (None before the first assembly, which `assemble_start`
  makes) serve the electrostatic force couplings.

## Memory estimates (`definition.py`, `definition3d.py`, `definition_estimates / _methods / _viscoelastic.py`)
- Every FEM solid books its factors by the helpers of `definition_estimates.py`, never by items of its own. `definition`
  imports `definition3d`, so a piece that both need lives in neither.
- Matrices and factors count the solid's elements (`_fem_solid_counts`, `solid_scalar_dofs`, `factor_fill` with
  `solid_part`), element fields the whole mesh. The fields a run stores are an item of their own
  (`definition_helpers.shown_field_items`, 2D triangles).
- Term dtypes follow the code: ShiftPencil keeps a real M float64 in a complex pencil; a frequency-response pencil is
  real or complex by the rule of "Frequency response".
- A search counts modes for the band numbers and in every band search (`counts_vibrations`): what that holds beside or
  after the factor is `shift_count_items`, the twin of `ArpackShiftInvertSolver._factorize_shift(counted=True)` and
  `own_count`.
- An elastic PML makes the 2D harmonic matrices complex: a new stretched allocation follows the `stretched` flag.
- Mixed u-p: the factorised pencil is the saddle point, so take unknowns and entries from `ViscoelasticCounts`.
- A new allocation in brillouin_scattering updates `brillouin_memory_items` / `brillouin_time_items`, which both 2D
  estimator branches call.
- Solve methods: a new item joins the part of the step that allocates it, else it shows "in no step".
  - Shared items are classified by label constant and by index order (`split_*_items`, `eigen_host_parts`,
    `frequency_response_host_items`, `reduced_sweep_memory_items`): a rename or a new order moves them to another step.
  - Feature items (gas films, thermoelastic damping, supports, mode shapes) are booked under the feature, outside the
    method.
  - Step labels are constants that the recipes use too, never literals.
  - `_governing` rewrites texts found in `_LAWS` and raises when one is gone: keep `_SOLID_EQUATIONS` in step.
  - `prestress_steps` mirrors `solve_static_state`: change both.
- MemoryContext has no `name`: use `coupled_solid`, never `coupling_target`.
- Not checked against counters: static 'linear' cuDSS items, solid DevicePencils, device Newton tangents.
- Open: brillouin_water_2d on the gpu (mixed u-p) held 31 % more than estimated, 'unaccounted'; its cuDSS factors were
  13 % below their item.

## Self-tests (`selftests*.py`)
- Shared case helpers live in selftests.py, _3d, _fem3d, _eigenfrequency, _formulations and _nonlinear: reuse them.
- A frequency_response run keeps only the last frequency live. Check earlier ones through frequency_probe series and the
  reaction tables of supports.
