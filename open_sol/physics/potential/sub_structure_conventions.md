# open_sol/physics/potential — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Potential gotchas; DiffusionSystem (assembly, PCG,
held cells, anchors, metric, cut cells, azimuthal order, phi wrap) is in `open_sol/core/sub_structure_conventions.md`
("DiffusionSystem", "Coordinate metric"), the nonlinear-electrolyte Newton loop of rectangular cells in its "Damped
iteration" (triangles / tetrahedra: header of `electrolyte_fem.py`), the FEM systems in the fem sub file ("Scalar
diffusion", "Scalar diffusion on tetrahedra"). What each feature, setting and validation rule does: their help texts
and Issue messages in `definition.py`; held fluxes, driven terminals, electrolytes, snapshots and sweep reuse: the
docstrings of `solver.py`, `solver_fem.py` and `solver_fem3d.py`.

## Solvers
- Four solvers share the `solver.KINDS` vocabulary (KindSpec: arrays, slot, field and flux names, units), the feature
  API, held regions and scalar outputs: `PotentialPhysics` (2D tensor meshes, `solver.py`), its subclass
  `PotentialPhysics3D` (3D box cells, electrostatics only, `solver_3d.py`), `FEMPotentialPhysics` (triangles) and
  `FEMPotentialPhysics3D` (tetrahedra), both on `solver_fem.FEMPotentialMixin`. Apply callbacks branch on
  `ctx.domain.grid_kind`. Rules both mesh kinds follow are module functions of `solver.py` (`_face_held_by`,
  `held_face_bc`, `ionic_medium`, `electrolyte_scalars`, `faces_touch_mirror`, `HELD_SCALAR_PREFIXES`): call them, never
  a copy.
- `PotentialPhysics3D` exists so that the 3D EM types (box grids only) read E on their own cells: no field transfer in
  the Pockels coupling. It inherits held regions, drives, electrolytes and the terminal matrix unchanged, so code of
  `PotentialPhysics` stays dimension-free (`mirror_factor`, masks by `ndim`, `math.prod(mesh.window_axis_cells)` in
  estimates, never `window_cell_count`, which is the xy plane); each 2D-only entry point (cut cells, waveforms,
  infinite elements, designs) must raise in the subclass. Electric currents stay on tetrahedra in 3D.
- 3D (box cells and tetrahedra) reads a diagonal eps_dc only: a non-zero xy, yz or xz (a crystal turned off the axes)
  is a validation and build error (`_off_diagonal_text`), never dropped.
- `stored_energy` is a scalar of both 3D electrostatics solvers and of no 2D one: `scalar_outputs` sees the model's
  dimensions, not its mesh kind, so a scalar only one of the two reports would break derived values on the other.
- Pockels arrays: `POCKELS_Z_ARRAYS` (response to E_z) are a trigger group of their own. 2D never reads them (E_z = 0),
  and the double-count check of r beside the tensor counts them in 3D only.
- eps_dc and its components come from `model.definition_helpers.static_permittivity_param` in every folder that declares
  them (> 0, below 1 overridable). Below 1 nothing needs a refusal of its own, transient types included: C (eps_inf > 0)
  is positive definite and the steps are implicit.
- The material vocabulary always carries the `_dc` infix (sigma_dc, eps_dc), never the optical sigma_e / eps_r; the
  electrostatics charge field is `rho_free` (`rho` is heat's density, which would force qualified names). Heat ->
  currents feedback is a state-dependent `sigma_dc` expression of `heat_T` (a DynamicMaterialUpdate), not a coupling.
- Outputs are edge-extended into the PML ring like heat's T, so a field-dependent 'all' material or an eps
  field_transfer sees no step at the CPML.
- Probes sample only after a re-solve or at dt = inf (`step` = `core.solver_base.quasi_static_step`; the driven
  terminals path samples every call): sampling every finite-dt tick would store one copy per EM step.
- Mirror planes: every solver gets `set_mirror_faces(mirror_faces(spec))` at create (EM mirror faces and every
  MIRROR_FEATURES face, its own `symmetry` included); `held_flux` alone scales by `mirror_factor(region)`, the region
  fluxes and driven basis fluxes stay drawn-half values. The plane tests on element meshes are one class,
  `solver.ElementMirrorPlanes` (`_mirror_factor_of`, `_facet_mirror_factor` of films / shells, `window_mirror_factor`
  of window totals, `_refuse_mirror_shell`), used by `FEMPotentialMixin` (`mirror_factor`: `_held_points`) and by
  `solver_ac_fem.MirrorHost` (AC / transient); `_plane_tolerance`: MERGE_TOLERANCE / fem.mesh3d PLANE_TOLERANCE. The
  `symmetry` feature has no apply (the unset face is already the insulated even mirror); a voltage / current_density
  / surface_charge / ground / terminal on the type's own symmetry face errors (`own_mirror_face_conflicts`),
  `mirror_face_issues` warns only on other physics' planes.
- AC / transient mirror planes (`MirrorHost`, set before any feature: RuntimeError after): a ground / terminal
  reaching a plane (a dof point on it) gets `mirror_factor` (2 per plane) and every current of it is the unfolded
  one, `_unfolded_scale` = scale x factor: reactions, a current drive's load (I / that), a circuit port (column 1 /
  that, voltage_scale that: the port voltage stays the terminal potential, the transient port flux scales and
  `set_port_start` use the same). Window quadratics x `total_scale`, the infinity current stays drawn (x
  `window_mirror_factor` in the scalars), volume sources x their element factor. The current balance runs on drawn
  values (each current / its factor) and the transient input power is the drawn one x window factor, so
  `numerical_dissipation` stays exact. A circuit terminal missing a plane raises at finalize (its image is another
  electrode); periodic conditions on a plane / a rotation beside one raise in `add_periodic_condition`. Summed
  terminal powers equal joule_loss only when every terminal reaches every plane (an off-plane image is not
  reported).
- Held-region reactions on element meshes (`FEMPotentialMixin._held_reaction`) sum only the held dofs that region's
  own condition owns (`system._dof_owner` against the outline / hold handles): a dof two regions share (a corner)
  counts once, for the later condition, so the terminal currents keep KCL. A new held region passes its handle.
  Voltage regions only: tied electrodes take `_drawn_flux` (held_flux of both kinds goes through it).
- Nonlinear electrolytes clip the Boltzmann exponent at `electrolyte.MAX_BOLTZMANN_EXPONENT` (float32 rho_ion stays
  finite); a Newton state reaching the clip warns (the charge there is capped).
- Electrolytes on element meshes (`electrolyte_fem.py`: `ElectrolyteMixin`, `ElectrolyteNewton`; method and round count
  in its header; host only):
  - Linear media are the system's loss term, written whole by `_set_ionic_loss` before each assembly (nothing else may
    write `loss_coefficient` / `loss_drive` of an electrostatic system with ions). Nonlinear elements carry the loss
    1e-300 only to count as anchored; their operator is `extra_operator`, so a field law beside them is refused.
  - With a nonlinear medium every solve goes through `ElectrolyteNewton.solve`; the kept matrix is the last tangent,
    so nothing may superpose on it (waveforms, terminal matrices, designs are refused, `solver.nonlinear`).
  - rho_ion is the linearised charge of the last round, not the Boltzmann charge of the published V: that is what
    balances the held charges to round-off. An element-mean V put through exp() is neither.
  - Restarts continue from the kept linearisation only when the first change stays below 1 V_T; `solution_state`
    carries V and `seed` relinearises there.
  - A new term that rescales elements or the operator (infinite elements) must reach the ion term too: infinite
    elements refuse nonlinear ions, a BEM exterior is a linear block and composes.
- Electrode reactions (`electrode_reactions.py`: `ReactionKinetics`, `ElectrodeNewton`, `ElectrodeReactionMixin`; law,
  signs and method in its header; feature `definition_electrode_reactions.py`; electric_currents on triangles and
  tetrahedra, host only):
  - i > 0 flows from the electrode into the electrolyte, eta = V_m - V - E_eq. The surface term is `extra_operator`
    plus a load through `_linear_solve(law_load)`; one user of `extra_operator` per system, so no field law beside it.
  - The faces / outline carry a Robin marker (h = 1e-200): it only makes the regions count as anchored. A reader of the
    system's conditions that needs the real flux must go through `_linearised_reactions` (the error indicator does).
    The marker anchors galvanostatic electrodes too: `ElectrodeNewton._check_solvable` / `_check_response` refuse a
    missing reference, not the system.
  - Selected objects are the metal: `prepare` zeroes their elements in the operator tensor before every assembly, so
    `_tensor` is not sigma_dc there; V = V_m is written into them after the solve.
  - Each point of a facet has its own linearisation state, not the values of a nodal V. All reported currents are the
    linearised ones of the last round (balance to round-off); i(eta) of the published V differs by the tolerance
    squared.
  - The activation loss is a scalar, not in q_joule. `model.conservation` counts the electrode currents as terminals.
- Tensor meshes hand `DiffusionSystem.assemble` float32 coefficients (`PotentialPhysics._coefficients`: MaterialGrid
  views, eps0-scaled float32 temporaries for electrostatics), never solve-dtype copies: assemble makes its own, and
  the caller's references live through the factorisation / multigrid setup (the estimate books the scaled windows).
- Drive units (tensor meshes): every waveform and every non-voltage held region (drive floating / charge / current,
  `add_drive_region`, never `add_held_region`) is a unit; a unit owns its faces (`_driven_faces`, by BCSide identity)
  and holds (`_cell_holds`), None the undriven rest. A superposition state scales each owner's declared value
  (`_hold_state`); the live assembly's face values are tracked in `_face_scales` (reset by `_assemble`,
  `set_face_value`), so a state change is re-eliminated in place, never assembled, unless the operator is dirty.
  Swapped BCs never stay on `self.bcs`: flux ownership compares the declared ones.
- Waveforms present (electrostatics, `_step_superposed`): one stored (5, window) float32 basis per unit + the base,
  superposed in place into the fields' window views (`_superpose`: no work buffer); non-voltage potentials come from
  the per-step `UnitSolve` on host fluxes (no sync per step); held fluxes superpose the host float64 basis fluxes,
  never the float32 fields. Electrolytes are refused there (rho_ion is not a superposed plane).
- Snapshots (tensor): solution_state adds the published `_amplitudes`, `_drive_time` and the host `_basis_fluxes` to the
  fields (voltage() and the superposed held_flux read them); never `_drive_amplitudes` / `_drive_fluxes` (the next
  drive solve's start). Without waveforms held_flux still reads the live system (FieldSnapshots convention).
- Non-voltage regions without waveforms (`_solve_drives`, both kinds): no stored bases; unit solves give the drawn-half
  response once per operator change, then a real held solve (regions at their potentials), the Schur correction and
  a last held solve: fields, q_joule (quadratic, not superposable) and rho_ion stay exact. A linear electrolyte with
  bulk_potential != 0 has its bulk drive cancelled in the unit solves (`_unit_source_density`). A floating region
  needs a voltage reference (`_check_voltage_reference`); a nonlinear electrolyte is refused. Non-voltage regions
  publish `voltage_<feature>` (`DRIVE_VOLTAGE_PREFIX`, `PotentialPhysics.voltage`) beside their flux scalar.
- Non-voltage drives on element meshes (`electrodes.py`, `FEMPotentialMixin.add_drive_region`, same API as tensor):
  no superposition: each region's dofs (outer faces set Neumann 0, outlines / interfaces, elements) are tied +1 to
  one root (`system.add_periodic_pairs`), so one solve is exact and a target change is a new load on the same factor.
  The root is a surface dof (3D reduces on the full numbering: an inactive ROOT raises), the load (drawn-half target,
  per radian on (r, z)) sits on one free class member (`ElectrodeTies.place` after every assembly, through the
  mixin's `_assemble`: never call `system.assemble` directly), the potential is that member's value, the flux the
  applied load + `system.class_reaction` (signed class residual). Refused loudly: a dof of two electrodes
  (`electrode_pairs`), a class fixed at assembly (a dof shared with a held condition: shorted; a zero class of an
  antiperiodic cut), two regions in one class (periodic images), no voltage reference (`has_voltage_reference`
  before assembly), a later feature re-setting an electrode face (checked per solve), a Stern layer. Drive elements
  count as held for electrolytes (`_held_elements`: no ions inside a conductor). Cost: no extra solves; memory
  = the tie arrays plus what any tie costs the system (PeriodicConstraints full-numbering root / sign arrays, the 2D
  per-assembly restriction, the MasterSlaveReduction and its P^T K P slot map).
- Help texts are shared by both kinds and formatted per kind (`_KIND_NAMES`, `_COMMON_DESCRIPTION`, `_XY_HELP_TEXTS`,
  ...): an edit must read right for both (electrostatics has no q_joule and every cell conducts).
- Solve method (`definition._with_potential_method` over `fem.diffusion.diffusion_solve_method`): what repeats mirrors
  `PotentialPhysics._re_solve` / `_step_superposed` (nonlinear electrolyte: Newton, each mesh kind its own step limit;
  coefficient following a state: re-assembly; coupled source only: re-solve on the same matrix; driven terminals:
  basis solves, superposed per step; non-voltage drives: one unit solve each per operator change + two held solves per
  change; on element meshes none, the electrode is tied: `definition_terminals.drive_solve_text`; a field law:
  Newton). A change of those branches changes the repeat text; optimization studies declare no method yet.
- Field laws (sigma_dc(|E|) of electric_currents, eps_dc(|E|) of electrostatics on triangles / tetrahedra): solved
  inside the solver by `field_law_newton.FieldLawNewton` (method and argument in its header), never by the study loop.
  `model.field_laws` is the one rule for what is taken over (a value of the own `E_abs`; not on rectangular cells,
  beside component properties, another physics reading the property, infinite elements, Seebeck, motional or
  piezoresistive couplings: those stay in the outer loop, with a validation warning). `field_law.FieldLaw` /
  `FieldLaws` know no mesh or solver and serve any solver with one |E| per element. The iteration is the base class
  `field_law_iteration.FieldLawIteration` (its hooks: one linear solve, what the state is, when it stops); a change of
  it acts on the static, the transient and the AC solver (own sections below) alike.
  - One c per element at its rms |E|: operator, J, q_joule and the material arrays use that c (`solver._tensor`, host
    float64), so a new per-element quantity reads `operator_tensor()`, not the float32 arrays. Until the first solve
    the arrays hold the placeholder 1.
  - With laws every operator change goes through `FieldLawNewton.solve` (it assembles, `_linear_solve` solves); the
    kept matrix is the last tangent, not the operator of c: anything that solves on the kept factor
    (`terminal_matrix`) must call `_linear_operator_only`.
  - A new drive or tensor that multiplies the coefficient belongs in `_refresh_base` (refused there) and in
    `field_laws._loop_reason`. `FEMDiffusionSystemCommon.extra_operator` is taken by the tangent.

## Terminal networks (`terminal_network.py`)
- Every terminal-matrix / floating-terminal algebra (principal pivot hybrid <-> Maxwell, mutual convention, the Schur
  solve of free basis amplitudes `UnitSolve`, mirror scaling, `matrix_table`) goes through this numpy module, never a
  local copy; it is shared by the tensor, triangle, tetrahedron and AC solvers (complex values pass through).
- Pivot and Schur solves run on drawn-half fluxes; rows are scaled to unfolded totals only at the end
  (`mirror_rows`), and unfolded targets enter as `mirror_drawn`. Mixed mirror factors make the Maxwell matrix
  nonsymmetric by convention.
- `UnitSolve` orders bases known first, then one free basis per target row (its terminal's own 1 V basis): keep that
  order when building the response. A singular block raises (a floating terminal coupled to nothing).
- Matrix features use `model.definition_helpers.apply_matrix_marker` (shared with magnetic) and `matrix_table`, whose
  rows / keys match the magnetic inductance / impedance tables (magnetic cannot import this package). Several matrices
  in one result go through `definition_matrices.matrix_tables` (every full-matrix key named after its quantity, never
  'matrix'), a SPICE export through `definition_matrices.node_subckt_export` (on the shared
  `model.definition_helpers.subckt_export`, which magnetic uses too; export_file / export_text, written into
  the run directory by results_io; export_note when the network has a negative branch or the names do not fit SPICE:
  the matrices stay, no raise).

## DC terminal matrices (`terminal_matrix.py`)
- Solver methods `terminal_matrix` / `capacitance_matrix` / `conductance_matrix` (PotentialPhysics imports the module
  per call: it imports solver.py). Terminals = every held region in add order (voltage and non-voltage drives
  alike); unit `terminal_matrix_unit`
  (held_flux unit per volt). They read the operator of the last solve and leave no trace: tensor through
  `DiffusionSystem.value_state` (fields, bases, unit responses, `_face_scales` untouched), element meshes through
  `solve_state` plus the restored voltages (set_held_voltage, sequence-stable), `_source_dirty` and the published V.
  A new piece of solve state (a field the column solves write) must join those states.
- Tensor: the unit state of a terminal is built from the DECLARED BCs (`_holds_face` ownership) and region masks
  (later regions win shared cells), against the live face values (declared x `_face_scales`), so it works in any
  superposition state; a value-only refresh that is refused raises (no assembly fallback). FEM: difference columns
  (base solve with no source and no targets, then +1 V / unit load), hybrid -> Maxwell by `maxwell_from_hybrid`
  (tied = flipped); difference columns of an iterative linear role are only as good as its tolerance against the
  full rhs (direct back ends preferred). No block solve: each column is one system.solve on the kept factor.
- A face held by two voltage regions at once raises (it would count for both); a stale model (dirty operator /
  sources / drive target), a nonlinear electrolyte or an optimization study is refused. Cost: n (tensor) / n + 1
  (elements) solves, no assembly or factorisation.

## Drive choice and matrix features (`definition_terminals.py`)
- The voltage / terminal features carry `drive` (HELD_DRIVES of the kind) and the target Param (`charge` /
  `current`, TARGET_PARAMS); `_apply_voltage` / `_apply_terminal` hand a non-voltage drive to `apply_drive_region`
  (add_drive_region on every grid kind, `set_drive_target` follows sweeps: never set_held_voltage) before touching any
  voltage path. Code asking "does this feature fix the level" uses `anchors(feature)` (drive voltage only), never the
  feature type: `_has_anchor` (plus electrolytes, infinite elements, an antiperiodic wrap) mirrors the solvers'
  voltage-reference checks. Raw-param reads (`drive_of`, `drive_features`) serve validation and estimates.
- Held results put `held_voltage` in the voltage column (the solved potential of a non-voltage drive, the set
  amplitude of a voltage drive with a waveform); scalar outputs add `voltage_<feature>` (DRIVE_VOLTAGE_PREFIX) per
  non-voltage drive in `_make_scalar_outputs` (declared names must match solver.scalars()).
- `capacitance_matrix` / `conductance_matrix` use `apply_matrix_marker`; the convention is read from the raw params
  at result time (a choice), it only orders the table (keys `<quantity>` = Maxwell and `mutual_<quantity>` always).
  The subcircuit is of the Maxwell matrix: planar 2D per metre written for 1 m (`_export_scale`: the DC types have no
  depth setting), 1D slab for 1 m^2, axisymmetric / 3D totals.
- Estimates: `terminal_memory_estimate` (ties, unit source, matrix columns) is a part of the physics estimate (the
  feature estimate has no physics_spec); `terminal_time_estimate` prices the extra unit / column solves with
  `solver_work(factorizations=0)`; the tensor waveform bases count one basis per drive in `_make_memory_estimate`.
  A change of the drive solve recipe (solver.py `_solve_drives`, electrodes.py) changes these counts and
  `drive_solve_text`.
- Validation: drive rules in `drive_issues` (waveform / Stern / nonlinear electrolyte / periodic cuts errors, contact
  warnings by bounding boxes: element meshes refuse a shared node at build), matrix rules in `_validate_matrix`,
  optimization refusals through `design_refusal` (reported at the design features). Self-tests:
  `selftests_terminals.py` (the three-electrode chain on cells, triangles, tetrahedra; `potential_matrix_reciprocity`:
  three unequal conductors on P2 triangles, C, G and Y against runs driving one conductor at a time).

## Forces (`forces.py`, the shared force_calculation of `model.definition_force`)
- electrostatics (every mesh kind), electric_currents_ac and electric_currents_transient (per step, a ForceSeries
  step recorder: the solver's `add_step_recorder`, called once per step() after `_publish`, not per sub-step) carry
  the feature; electric_currents has no permittivity, no D and no feature (`definition._force_refusal` says why).
  `electric_stress_fields` reads the public state (D_*, E_*) on tensor / FEM solvers, the host float64
  element means on the AC solver with D = eps0 eps_dc E (the real permittivity: the time-averaged dielectrophoresis
  stress; conduction only shapes E) and on the transient solver (`displacement_fields`: D = eps0 eps_inf E + the
  ferroelectric P + the Debye / Lorentz pole polarisations `TransientPoles.polarisation_terms`, the D of its charge
  balance), both times the thickness in planar 2D (whole-device totals like its terminal currents). The stress is
  taken beside the body (core sub file "Forces"), so held electrodes (E = D = 0) need no special case. Refused
  in a model with an electrolyte (osmotic pressure missing; with model_check 'warning' only for a body touching it:
  `forces._refuse_touching_electrolyte`) and on a moving mesh (the surface is the reference mesh's; ALE has
  its own electrostatic force).
- electrostatics_bem carries the same feature on its panel charges, without a stress surface (section
  electrostatics_bem, `forces_bem.py`; self-tests `selftests_bem_forces.py`).
- Self-test `selftests_forces.py` (parallel plates, tensor / triangles / mirrored half) and the magnetic
  `magnet_force_gap`: the shared surface path; the AC and transient electric readers are not separately checked.
- The force types run in 2D and 3D: `scalar_outputs_dimensions=True` on electrostatics / electric_currents,
  electric_currents_ac and electric_currents_transient (planar 2D declares force_x / _y, torque_z only; model sub
  file). A new wrapper around their scalar_outputs must pass dimensions= through to `with_force_scalars`' function
  (it is the outermost one).

## Motional EMF / inductionless MHD (`mhd.py`; couplings in `coupling/definitions_mhd.py`)
- Tensor-grid planar electric_currents (`enable_motional_emf`, called by the EMF coupling's create, refuses the
  rest: axisymmetric, polar, electrostatics, sigma_dc_xy != 0, drive_regions). The in-plane u x B is a
  face drive (core.fv_diffusion_3d face_drive_terms_3d, 2D windows): the rhs divergence and the published J use the
  same face terms (recomputed in add_centre_flux, so nothing window-sized lives through the solve); changing one
  without the other breaks div J = 0 at the walls.
- J_z = sigma_zz ((u x B)_z + E_z) is post-processed, not solved: 'open' shifts E_z to zero net current weighted by
  sigma_zz x geometric_cell_area over the window (all conducting cells: walls with sigma_dc carry return current, the
  conducting-wall Hartmann case). With the motional drive q_joule = |J|^2 / sigma per axis (centres, J_z included),
  not the default face dissipation; joule_loss integrates it.
- An in-plane J crossing an in-plane B (or B_z with in-plane B) gives f_z the planar flow cannot take: raised in
  `_check` when > 1e-3 of the in-plane force. Non-finite stats raise (diverging loop). The Rm warning goes once into
  runtime_warnings. lorentz_force_x / _y and J_z are renderer fields only while the drive is enabled.
- Tetrahedra (`MotionalCurrentsFEM3D`, FEMPotentialPhysics3D.enable_motional_emf: electric_currents only,
  circuit 'open', no mirror_faces): the slot is (6, n_elements) per-element u x B and B. The drive is a Seebeck-like
  gradient load sigma (u x B) . grad v (`system.gradient_load`, element-constant vectors through `operator_tensor()`);
  the published J uses the same flux, so floating / current-driven electrode reactions include it like the Seebeck
  EMF. Motional and Seebeck on one physics raise (one extra load); the infinite-element layer raises. q_joule there
  is the exact element mean of |J|^2 / sigma (dissipation density + 2 (sigma e) . E + e . sigma e), lorentz_force_x
  / _y / _z = J x B per element, zeroed in the infinite layer. Fluid elements (stats, Rm) are those with the painted
  partner viscosity > 0. solution_state carries `solution_arrays()` (host copies: the force; triangles also J_z).
- Triangles (`MotionalCurrentsFEM2D`, a subclass of the tetrahedra one: FEMPotentialPhysics.enable_motional_emf,
  planar electric_currents only, no mirror_faces; both circuits): rows 0-1 are the gradient load as on tetrahedra (the
  shared FEMPotentialMixin path), row 2 gives J_z = sigma_zz ((u x B)_z + E_z) in `load` (it does not depend on V), so
  J_z and its Joule term exist even when the in-plane load is None: `_publish_fields` adds `joule_terms` whenever it
  is not None, never only with an in-plane flux. 'open' weights sigma_zz x element area over the window elements
  outside an infinite layer (areas taken at the first load after allocate). The dropped f_z check is the tensor one.

## Breakdown integral (`breakdown.py`, `breakdown_time.py`, over core.field_lines)
- One criterion for three types: `breakdown.LineCriterion` (start points, tracing, K, inception scale on one
  FieldSampler) knows no solver; `line_start_args`, the Params, `validate_breakdown`, `report_table` and the estimates
  are shared. electrostatics reads its field in `breakdown.py`, electric_currents_ac / _transient in `breakdown_time.py`
  (AC_PARAMS / TRANSIENT_PARAMS derive from BREAKDOWN_PARAMS: a new shared Param goes there).
- electrostatics (every mesh kind, Cartesian 2D / tetrahedra): a ScalarFeature evaluated on read, kept per digest
  of the host field and stop mask (tensor: E window; element meshes: the nodal V), so repeated scalar reads and the
  table result trace once per changed field. definition.py only wires it (feature tuple, `with_breakdown_scalars`,
  `with_breakdown_time`): rules and texts stay in breakdown.py.
- Start points on curved element boundaries lie on the P2 geometry (`element_surface`: midside node / face point),
  never the chord midpoint: inside a convex curved conductor the chord point sits in the field-free body. Tensor
  start points are the staircase faces (`core.maxwell_stress.grid_surface`); both moved SEED_OFFSET x the window
  diagonal outward.
- Tensor lines stop in held cells (`system.fixed_user`) and interpolate around them; element-mesh lines read the FE
  gradient per element and stop by the weak field inside conductors (voltage outlines hold only the outline, the
  interior is solved field-free), in the PML ring and infinite-element layers. Both stop at cells / elements whose
  eps_dc of the last assembly exceeds gas_permittivity_max (solids, liquids): ionisation counts in the gas only, and a
  gap behind a barrier needs start points of its own.
- The inception scale multiplies every source of the linear problem (held voltages, surface / space charges);
  reference_voltage 0 = the spread of the held voltages at the time of the field (`solver.voltage`, never
  `region.voltage`, the amplitude of a waveform; refused at a zero crossing, model_check overridden: the amplitudes).
  Electrolytes are not refused (E is E) but make the problem nonlinear in the nonlinear model, where the scale is no
  longer exact.
- AC and transient lines also end where sigma_dc > gas_conductivity_max (drawn conductors carry their conductivity,
  eps_dc 1); outer-face electrodes have no body: seeds 'segment'. K(E) = K(-E) (it depends on |E|, surface lines
  always leave the body), so half a period / one sign is enough.
- AC (`ACBreakdown`): a field at phase p is the real nodal vector Re(V e^{jp}); start points and field floor are fixed
  over the phases by the largest |E(p)|. One evaluation where `standing_phase` finds the gas swinging in phase, else
  scan and parabolas on log(margin). inception_voltage is a peak value, NaN (warned) with field laws or nonlinear
  circuits: the field is then not proportional to the sources.
- Transient (`TransientBreakdown`): a step recorder, so it sees the end of each step(), not the sub-steps nor the
  initial state. Its records are in solution_state ('recorders': recorder_state / restore_recorder, optional
  for recorders); a nodal vector that is a multiple of the last traced one reuses its lines. No inception voltage by
  design (the field also depends on the charge history).

## Element meshes
- Moving mesh (moving_mesh_deformation, physics/ale): the FEM solvers re-assemble on the deformed view
  (fem sub file "Diffusion systems on a moving mesh"); held fluxes / charges come from the deformed assembly.
  `operator_tensor()` (sigma or eps0 eps_dc of the last assembly) feeds electrostatic_solid_force.
- `electrode_field(name)` (`electrode_field.ElectrodeField`) is what the solids' electrostatic_transducer reads: the
  potential split V0 + v V1 on the moved mesh, charge and capacitance of the drawn half, the response at held drives.
  It needs a potential linear in the voltages: a new nonlinear or charge-carrying feature joins its `_refuse` list.
- Moving mesh in the AC and transient solvers (`moving_geometry.MovingMeshHost`): `set_mesh_displacement` only stores
  the displacement; the next host build replaces `self.dofs` by a map on the deformed view (same numbering), so results
  read after a run still belong to the geometry they were solved on. Whatever is cached per geometry must be keyed by
  the `self.dofs` object or be reset in `_set_geometry` (film matrices, SourceRegion loads); display reads
  `reference_dofs`. Self-tests: `selftests_moving_currents.py` (not covered: axisymmetric, films, shells, sources,
  periodic cuts, circuits, the refusals, a restore on another geometry).
- Tetrahedra: a voltage on an object that touches the window also holds the object's faces on the window planes, so
  draw conductors that meet the window as such (a coax outer conductor as 'window minus cylinder').
- Direct back ends of the 'linear' role: `model.definition_helpers.CG_DIFFUSION_LINEAR_ROLE` /
  `DIFFUSION_DIRECT_BACK_ENDS` (shared with heat and magnetic). Element meshes re-factor only on material, BC-kind or
  held changes (fem sub file "Scalar diffusion"), so a coupled sigma(T) loop is where the cuDSS plan / analysis reuse
  pays.
- Seebeck current (electric_currents on element meshes; coupling heat_currents_seebeck): the 'temperature_gradient'
  slot (float32 (d, n_elements), buffer allocated at the first inject) times the optional `seebeck` array
  (`OPTIONAL_SEEBECK_SCHEMA`, no trigger property: only the coupling allocates it, so a library seebeck costs nothing
  elsewhere) gives the load -int sigma S grad T . grad v per solve (`_seebeck_load`, after the assembly that sets
  `_tensor`); `_publish_fields` subtracts sigma S grad T from J and from q_joule (J . E, so the V I balance stays
  exact). The tensor-grid PotentialPhysics has no such slot. terminal_matrix difference columns omit the load (they
  are the operator's). A seebeck change (S(T)) marks the source dirty, not the operator.
- Piezoresistivity (electric_currents on element meshes; coupling solid_currents_piezoresistive, rules in
  `piezoresistive.py`): the 'resistivity_change' slot (Delta, float32 (6, n_elements)) marks the operator dirty; both
  `_operator_tensor`s pass their base tensor through `FEMPotentialMixin._coupled_tensor`, so `_tensor` (J, q_joule,
  the Seebeck load, terminal matrices, `operator_tensor()`) is the strained one. A new assembly path must go through
  it too. 3D tetrahedra then assemble a full 3 x 3 tensor although their sigma_dc arrays are diagonal. The base must
  be isotropic where Delta != 0 (raises); renderer material fields still show the unstrained sigma_dc.
- Hall effect and anisotropic magnetoresistance (electric_currents on element meshes; law, signs and spaces in
  `hall.py`, features `hall_effect` / `anisotropic_magnetoresistance` in `definition_hall.py`, coupling
  magnetic_currents_hall): `GalvanomagneticMaterials` folds both and the piezoresistive change into one resistivity
  tensor per element in `_coupled_tensor`. With a Hall region the tensor is unsymmetric (sigma_ij(B) = sigma_ji(-B)):
  nothing downstream of `_tensor` may symmetrise it or read one triangle; `system.set_unsymmetric` asks for LU
  factors (fem sub file) and refuses pcg. J . E stays the symmetric part, so q_joule needs no term. B components are
  model axes (x, y, z), axisymmetric (r, z, phi): the right-handed third axis of the drawn (r, z) plane is -phi, so
  the last one flips sign inside `tensor()`. New symmetry-using features (mirror planes, sectors) go through
  `check_boundaries`: a tensor that couples across a mirror plane is refused, since the image half would carry the
  opposite field. Not on rectangular cells (two-point fluxes), field laws, an MHD drive or the AC / transient types.
- Piezoresistivity and Seebeck on the AC / transient types: `piezoresistive.strained_conductivity` turns their per-axis
  sigma (n, d) and the slot's Delta into the (n, d, d) tensor (None while Delta is 0 everywhere: the diagonal path
  stays as it was); their `_stretched` / `_stiffness`, J / q_joule (`_TransientHost.conduction_current` /
  `conduction_density`, the AC `_publish` / probe) and the transient loss window take either form. A new per-axis
  formula there must branch on the tensor too. AC: admittivity tensor, the Drude factor scales it; transient: a change
  on a Drude element raises (its conduction is the pole term). Seebeck is electric_currents / _transient only (AC: a
  static drive has no phasor); the transient's load, refusals, Peltier window and cadence: `solver_transient_fem.py`
  header "Thermoelectric ports". The transient Seebeck load is a stored rhs vector, not part of the factor.

## Pyroelectric effect and electrostriction (`pyroelectric.py`, `definition_pyroelectric.py`, `electrostriction.py`)
- P = p dT (material `pyroelectric_x / _y / _z`, model axes, allocated by their own properties) adds the load
  +int P . grad v and D += P in electrostatics on element meshes and electric_currents_transient; dT = the
  'temperature_rise' slot (coupling heat_electric_pyroelectric, host float64: float32 T cannot resolve mK) plus the
  `temperature_change` features. The rows' reactions subtract the load, so held charges and terminal currents include P;
  capacitance matrices are the operator's and omit it. The renderer / state field `P` stays the ferroelectric part.
  Tensor meshes and electrostatics_bem do not read p; inside an infinite-element layer it raises.
- In time (`PyroelectricDrive`) the start state is screened, a transferred dT is a ramp over the next interval (one
  interval late, the charge exact), and dP/dt follows the step's own scheme (`polarisation_rate`), so a new time scheme
  or history slot must carry the PolarisationPoint of each past step. BDF2 overshoots the first step after the slope of
  P changes at a transfer (its history straddles the kink); the sum stays exact. The work of heating a polarised
  medium counts in input_energy.
- The mesh error indicator does not know P: like the Seebeck drive, a jump of p dT at an interface reads as an error.
- Which coefficient: the electric physics solve no strain, so theirs is the coefficient of the actual mounting
  (constant stress for a free crystal); piezoelectric solids take the constant-strain one (mechanics sub file). One
  Param text says both (`definition_helpers.pyroelectric_params`, shared by registry rule).
- Not built: electrocaloric heat (T p dE/dt), pyroelectricity in electric_currents_ac.
- Electrostriction (coupling electrostatics_solid_electrostriction): solids balance the TOTAL stress, because the
  electrostatic force couplings load their surface with the field-side Maxwell stress alone. Any new field-induced
  stress of a dielectric solid must keep that convention (header of `electrostriction.py`); then a coefficient
  measured on a free sample and the force couplings never count the electrode pull twice.

## Open boundaries (`open_boundaries.py`: infinite_elements, periodic_condition)
- Both features run on triangles and tetrahedra for electric_currents, electrostatics, electric_currents_ac and
  electric_currents_transient; on tensor meshes periodic_condition never (polar `angle_wrap` covers sectors there)
  and infinite_elements only for `TENSOR_KINDS` (electric_currents, electrostatics) as a 'cartesian' frame on planar
  Cartesian cells (below). One factory per
  feature (`infinite_elements_feature(kind)`, `periodic_feature(kind)`, kind 'currents' / 'electrostatics' / 'ac' /
  'transient'): texts, validation and memory items live there, the definitions only list them and call
  `apply_periodic_conditions` at create (after the mirror faces, before the contact layers and any face / electrode
  feature).
- The AC and transient solvers share one implementation, `solver_ac_fem.OpenBoundaryHost` (add_periodic_condition,
  set_infinite_elements, the layer checks, `_stiffness` stretched in the layer): a rule changes there, never in a
  copy. The transient solver stretches sigma and eps0 eps through the same map, so C = tau G holds in the layer for a
  homogeneous exterior; its totals are quadratic forms of the full stretched G / C (the exterior included, no
  separate layer matrices as in AC), its element fields read 0 in the layer and beyond, the current to infinity
  (conduction + displacement reactions on `_infinite_dofs`) joins `conservation_records`, and current sources in the
  layer raise at the host build (`_check_layer_boundaries` override).
- The infinite apply passes `axis=` / `pole_distance=` by keyword: the shared `model.definition_infinite` 2D apply
  passes pole_distance positionally, which is `axis` of `FEMDiffusionPhysicsCommon.set_infinite_elements`.
- The layer is ground at infinity: its outer surface (`fem.diffusion.layer_outer_surface`, shared by the DC and AC
  solvers) and the elements beyond it are held at 0, so it counts as a voltage reference (`_has_anchor`,
  `definition_ac._has_reference`, the matrix features' reference), as does an antiperiodic cut (`antiperiodic_cut`).
  Held regions, outline conditions, grounds / terminals, sources and electrolytes may not reach into it
  (`check_layer_contents` per DC assembly, AC / transient `_check_layer_boundaries` per host build, the fem systems
  for volume and point sources, `_infinite_issues` in validation; transient planar 2D at pole_distance 0: the
  current targets must balance per waveform). DC / AC element fields read 0 in it and beyond; the AC totals
  add the layer's share as V^H K V of real stretched layer matrices (`_HostSystem.layer_terms`), the AC current to
  infinity enters `conservation_records`.
- A radial layer's inner surface must be nodes on one circle / sphere (`fem.infinite_elements.infinite_element_map`
  raises otherwise), so on builtin Kuhn tetrahedra (curved objects a staircase) only a 'cartesian' layer works; a
  spherical one needs gmsh. Beside mirror planes the cartesian layer leaves them unstretched (no centring rule).
- Planar 2D with pole_distance 0 has no solution for a net line charge / current (ln r): validation errors for
  sources and unbalanced charge / current targets, a warning for voltage electrodes (converges like 1 / ln size);
  scripts calling `set_infinite_elements` directly are not checked.
- Rectangular cells (`PotentialPhysics.set_infinite_elements`, `fem.infinite_elements.TensorInfiniteLayer`): the
  window minus one inner box of cells, stretched in the FV geometry (`DiffusionSystem.set_coordinate_stretch`,
  re-bound in `prepare`); reached faces held at V = 0 (ground at infinity; only insulation / Neumann 0 accepted
  there afterwards, `_layer_face_bc`); one layer per physics; refused beside conformal boundaries (cut cells),
  motional EMF, a mirror face it would reach, a driven face it would reach, and polar / axisymmetric / 3D
  (validation `definition_infinite._tensor_issues`). Contents checked before each changed solve
  (`_check_infinite_layer`: held cells, sources, ions). E, flux, q_joule read 0 in the layer; the exterior scalar
  (`EXTERIOR_SCALAR_NAMES`) is minus the inward face flux of the reached faces (`_live_exterior_flux`), with
  waveforms superposed from per-basis values (`_basis_exterior`, saved with the solution state).
- Periodic ties join the electrode tie classes (one reduction); a stretch must repeat across every cut
  (`check_stretch_periodic`, in both orders of adding the two), and periodic faces refuse any other face condition
  (`set_face_bc`, the shared periodic validation; non-voltage drives on cuts in `drive_issues`).

## Contact layers (`contact_layers.py` solver side, `definition_contact_layers.py` feature)
- contact_layer (film d / sigma_film / eps_film, or contact_resistance R_c) on interior edges / faces of triangles and
  tetrahedra, or on an outer face under its electrode (next item), for all four FEM kinds. It applies at create (after
  periodic conditions, before every other feature) because it splits the dofs: DC through `system.add_interface_layer`
  (must precede the first assembly), AC / transient through `ContactLayerHost._split_contact_layers` (split_interface +
  split_dof_map on the full map, then `interface_coupling_matrix` added to the operator; G in conduction, C in
  capacitance for transient).
- Film under an electrode (fem "Electrode sides"): the electrode holds or ties its own copies of the facet's dofs,
  the film couples them to the one solved element, so drives, reactions, circuits and matrices need nothing of their
  own. `_electrode_numbers` reads the electrode of each facet off the feature list before those features are applied
  (last one wins, as at apply; a new electrode feature type must join `_BOUNDARY_ELECTRODES`); a declared electrode
  that then does not hold its copies raises (`_film_anchors`, `ContactLayerHost._check_film_electrodes`). Outer faces
  take a film only when selected by name; an object outline's part on the window edge never does. An electrode body
  inside the window counts where its elements are unsolved (electric_currents without sigma_dc).
- Rim of such a film: a dof shared with a facet without film is the solved element's own, held by that facet's
  electrode: the jump tapers to 0 over one element under the same electrode, and a neighbouring electrode does not
  touch the film's copies (no short circuit through the corner). Copies are per electrode.
- Orientation (positive film current): out of the first selected object that holds the facet; on a named outer face
  from the electrode into the model (inner = -1 marks the electrode side), so it equals the terminal current.
  Facets without two solved sides or one and an electrode carry no film (`ContactLayer.dropped`): an outline's part on
  the outer surface is a finalize_note, unsolved neighbours and named faces without electrode a finalize_warning
  (`contact_layer_notes` / `_warnings`); no facet kept raises (`film_sides`).
- DC solved mask (window & diagonal coefficient > 0) is fixed at create: a material change that makes a film side
  insulating later is not re-checked. A swept film parameter rebuilds the session (no sweep reuse).
- Refused on entities of a film between two regions: voltage outlines, grounds / terminals (AC, transient), periodic
  ties and the infinite layer (raise at add; validation refuses the shared objects first). Tied DC electrodes (floating
  / charge / current drives) next to a film hit fem's NotImplementedError for ties on split entities; validation
  refuses non-voltage terminals sharing objects. On an outer face: mirror planes, periodic faces, a Stern layer (the
  same Robin condition), electrode reactions (their film_resistance), shells and prescribed currents; a face without an
  electrode.
- Callable coefficients are wrapped by `checked_coefficient` (every evaluation must be real, finite, >= 0). AC at 0 Hz
  and a transient stationary start need a conducting film (an insulating film leaves a floating island).
- Heat: the G part of the film loss is put into q_joule half in the inner, half in the outer element of each facet,
  whole in the one element under an electrode (DC `FEMPotentialMixin._film_heat` over element_integrals' measure; AC /
  transient `ContactLayerHost._film_heat` over `_film_measure`, the q_joule rule's measures kept per dof-map object)
  and into the transient loss window, exactly as the shell heat: the q_joule integral stays joule_loss (DC: sum V I).
  The film mass and the measure share the axisymmetric x r weighting (no ring / mirror factor: those are the scalars'
  only). A heated element without measure raises (`film_heat_density`), never drops the heat.
- AC tetrahedra: the admittivity SplitCoefficient whose constant part is an (n, 3) diagonal is accepted by
  `assembly3d.tensor_coefficient_at` (complex included); the film coupling itself is a scalar per facet.
- Self-tests of films under electrodes: `selftests_outer_contact_layers.py` (series closed forms; not covered: P2 or
  AC / transient tetrahedra, floating / circuit electrodes, axisymmetric models).
- Self-tests (`selftests_contact_layers.py`): the series stack (V linear per layer, exact) in electric_currents (P1 / P2
  triangles and P1 builtin Kuhn tetrahedra), electrostatics, electric_currents_ac and electric_currents_transient. The
  transient case switches the stack on from rest with eps / sigma equal in every layer and the film (C = tau G), so
  the first backward-Euler step lands on the DC state: a film missing from C or G would show at that step. The same
  trick serves the transient shell case (`selftests_shells.py`); keep the material values float32-exact there
  (MaterialGrid arrays), else C = tau G holds only to ~1e-7.

## Current shells (`shells.py` solver side, `definition_shells.py` feature)
- current_shell (one layer d / sigma_shell / eps_shell, or a layers table) on boundary selections (outer faces and
  object outlines) of triangles and tetrahedra for all four FEM kinds: the tangential term of fem.surface_stiffness
  with the sheet coefficients G_s = sum d sigma [S], C_s = eps0 sum d eps [F]. Applied by the ordinary feature apply
  (shells do not renumber): DC through `system.add_shell` (DCShellMixin of FEMPotentialMixin), AC / transient through
  `ShellHost` (K_G, K_C kept per dof-map object: a later contact-layer split rebuilds them; added in `_build_host`).
- Heat: the conductance part of the shell loss is put into q_joule of the elements beside it (half each side of an
  interior facet; 3D DC heated insulators use their mesh volumes) and into the transient loss window, so the heat
  couplings need no change and the q_joule integral stays joule_loss. Contact-layer film losses are in q_joule the
  same way (section "Contact layers").
- DC 2D over an insulator: carriers join the active map (fem gotcha); their centroid V mixes shell values with held
  orphan values (cosmetic). A shell lying in a model mirror plane is refused (`_refuse_mirror_shell`, every type);
  shells and films reaching one count x 2 per plane (`_facet_mirror_factor`). Scalars: DC shell_loss_ / shell_energy_<feature>, AC / transient <feature>_loss / _energy.
- Shell + contact layer on one facet = one film whose potential is linear across d (h = sigma / d normal, G_s =
  sigma d tangential, cross blocks K / 6): the exact energy of that profile, consistent to the thin-layer order, so
  not refused. Pinned only as a sum (`selftests_shells.py` stack cases: equal tangential fields on both traces); no
  exactly representable field separates the 1/3 : 1/6 split (V1'' = V2'' wherever the jump is polynomial).
- Self-tests (`selftests_shells.py`): the shell beside the bulk in electric_currents (P1 / P2 triangles, P1 Kuhn
  tetrahedra), electrostatics (layered), electric_currents_ac and electric_currents_transient (C = tau G start, as the
  contact-layer case), the shell on a contact layer (DC, AC).

## electric_currents_ac (`definition_ac.py`, `solver_ac_fem.py`, `fields_ac.py`)
- A separate complex solver (`PotentialACFEMPhysics`, triangles planar / axisymmetric and straight tetrahedra), not
  on the DiffusionSystem: admittivity sigma(omega) + j omega eps0 eps(omega) per axis (diagonal only), host complex LDL^T via
  `magnetic.circuit.RecycledFactor` (the potential package may import magnetic, never the reverse). Its material
  Params are definition.py's own objects (schema `_require_matching_material_properties`), so definition_ac imports
  definition at module level and definition.register imports definition_ac inside the function (no cycle).
- Unknowns: one `fem.periodic_constraints` reduction (`_build_host`): a current / floating / circuit terminal is an
  electrode class (`electrode_pairs`, root = its lowest dof), and `add_periodic_pairs` (list `_periodic_pairs`, for periodic
  conditions) joins the same union-find; never build a second P by hand. Reduced columns are ordered by class root
  (a terminal's column is `MasterSlaveReduction.column_of(dofs[0])`, stored as `host.columns`: circuit ports and
  current loads use it, not an index after the free dofs). Ground / voltage-terminal dofs and untied dofs no window
  element touches are held; a class with a held member (or an antiperiodic zero class) is held as a whole, its values
  propagated per solve (`host.seed`), and a floating terminal in such a class raises. Constraints are kept until a
  floating terminal or pair is added; `ReducedSplit` + `reduce` keep slot maps, so a material / frequency rebuild is
  value gathers on one pattern. Grounds and terminals must not share a dof (`_claim` raises at add time, covering
  grounds and voltage terminals too): a shared node would short them silently. Currents are reactions of the full operator x
  scale (2D planar: thickness, axisymmetric: 2 pi, 3D: 1), so terminal + ground + prescribed source currents sum to zero
  exactly (`conservation_records`, 'terminal_current_sum'), terminal + source powers equal joule_loss. The transient
  solver judges the last step's sum against the largest gross current of the accepted steps (`_peak_gross_current`): a
  quiet last step (after a pulse) holds round-off currents only, whose own gross would read a residual ~1.
- Drive 'floating' is a tied terminal with value 0 that is no circuit port (its reaction current is the solve
  residual, its impedance NaN). Code testing "tied" tests `drive != 'voltage'`, "current-loaded" `== 'current'`, "port"
  `== 'circuit'`.
- `admittance_matrix()` columns are the operator's own unit responses built directly (lift / unit load, every other
  input 0, prescribed currents off, so no difference from a base solve is needed) on the kept factor
  (`_block_solve`: one `solve_host_block` when the factor is the current revision, else recycled GMRES per column with
  the GMRES start restored), on the field factor alone: circuit terminals count as current-driven, the circuit is
  open. It never touches `values`, the terminal phasors or the solve count. A source term in `_solve` (`_source_load`)
  must stay out of `_hybrid_matrix` (or the columns become differences).
- `admittance_matrix` feature (`definition_matrices.py`): one block of columns per result request, after the run (the
  memory estimate books its host block and, on cuDSS, its own transient phase `MATRIX_SOLVE_PHASE`; the time estimate
  adds one solve per terminal). Z is `principal_pivot` of that Y, never `impedance_matrix()` (a second block solve).
  0 Hz: real conductance / resistance only (no 1 / omega split). 2D planar matrices are whole-slab values (x
  thickness, like the terminal results; the result names its `thickness`, which photonic_link.line_from_fields divides
  by); the subcircuit exports them per length with the thickness as its length (no
  separate length setting).
- `line_parameters` (`line_parameters.LineProblem`, equations in its header): own host factors on the physics' dof map
  and materials, so nothing of the live solve is read or changed; Y comes from `admittivity_at(omega)`, which keeps no
  state (`_admittivity` does). Both parts share the outer boundary: a ground on the window's edge or without metal is V
  = 0 and A = 0, every other edge natural; never hold one alone. Without such a ground the ground's metal and the
  passive conducting materials are one column more, and the difference to it is formed after the inverse (`_loop`). A
  new feature that changes the operator (film, shell, tie, law) goes into `_refuse_model` and the feature's `_REFUSED`.
- External circuits use the port protocol `circuit_ports(host)` / `circuit_solve(rhs)` and the solver attribute
  `circuit` (n_rows, drives, operator_changed, solve_harmonic / solve_stationary); circuit-driven terminals need an
  external_circuit feature (validation and finalize refuse them otherwise).
- Field laws (sigma_dc of the own |E|, `field_law_ac.ACFieldLaws`; model, equations and guarantees in its header). The
  law is written with the instantaneous |E|, `E_abs` is the peak amplitude, and the coefficient solved, stored in the
  sigma_dc arrays and used for the losses is the describing function sigma_eff (`DescribingLaw`; 0 Hz: sigma itself).
  - |E| of a phasor has no complex-linear tangent: the iteration solves for (Re V, Im V) as one real vector of twice
    the size, with a real nonsymmetric LU of its own per iteration beside the complex factor.
  - `_build_host` builds the system without the laws (`_admittivity` holds sigma 0 there: `linear_part`), kept by the
    laws as the linear rest; `_re_solve` then swaps `_host` for the one with the solved sigma, and `_solve` runs on it
    as for any linear material. So currents, losses, circuits and films need nothing of their own, and a new drive term
    belongs in `_right_hand_side`, which both solves use.
  - A new factor or tensor on sigma is refused in `linear_part` and needs its reason in `field_laws._loop_reason`.
    Refused: `admittance_matrix`, an external circuit at 0 Hz, nonlinear netlists. eps_dc(|E|) stays in the study loop.
  - The base class's energy line search needs a symmetric operator; the override works on the residual norm.
- frequency 0 is stationary DC conduction (`stationary`): sigma_dc > 0 is required in every window element (an
  insulator would leave its potential undetermined: `_admittivity` raises), the values are DC values, so the squared
  magnitudes are not halved (`_mean_square`: q_joule = sigma E^2, power = V I, w_e from the kept `_permittivity`), and
  the circuit solves its DC values (`solve_stationary`).
- Dispersion (`core.dielectric_dispersion`, pure numpy, exp(+j omega t): lossy Im eps < 0): eps_dc and sigma_dc stay
  the STATIC values (eps_inf = eps_dc - sum of strengths, must stay > 0: refused by validation and
  `_admittivity`; model_check 'warning' runs it here, never on the transient type). An active medium (negative
  eps_dc_loss, strength or Lorentz gamma) is a soft range of the Params: overridable here, refused by the transient
  type without override (`fields_ac.ACTIVE_POLE_TEXT`: validation and `transient_poles`, as its terms are built from
  strengths > 0 only). Scalar models are optional MaterialGrid arrays (`fields_ac.OPTIONAL_DISPERSION_SCHEMA`:
  eps_dc_loss, the relaxation_* group under one trigger, drude_tau; allocated only when a material sets one, so a model
  without dispersion costs nothing); the model is picked by which properties are set (no material 'choice' Param
  exists). Pole lists are per-region 'table' properties (debye_poles, lorentz_poles) read at create from
  `ctx.material_regions` (`apply_pole_tables` -> `add_dispersion_poles`): not per-element arrays, not state-dependent
  (a sweep inside them rebuilds). The pole regions and `_dispersion` (ElementDispersion of the window) are
  `solver_ac_fem.DispersionHost`, shared by the AC and transient solvers; validation is
  `dispersion_issues(vctx, time_domain)` for both types.
- With dispersion every frequency re-assembles the operator (`_build_host`, same slot maps) and needs a new factor:
  a factor is never exact for another frequency (a kept one is only a GMRES preconditioner). The admittivity must
  be finite (an undamped Lorentz pole at its omega_0 raises).
- Losses: q_joule / joule_loss = Re(Y) |E|^2 / 2 = conduction (Re sigma(omega)) + dielectric (omega eps0 (-Im eps)),
  so the terminal powers still equal joule_loss; `dielectric_loss` is the dielectric part alone (`_dielectric_loss`
  per element, plus the infinite-element layer's own matrix: `layer_terms` is a 3-tuple). w_e / electric_energy use
  eps0 Re eps(omega) (`_permittivity`), as does the force feature's D. Im sigma (Drude) is reactive: in neither.
- Stationary study only (one frequency per build, a parameter sweep follows `frequency`). Mirror planes: section
  "Solvers" (`MirrorHost`); `admittance_matrix` pivots drawn values and scales rows by the terminal factors. Its
  couplings: currents_ac_heat_joule (`coupling/definitions_acdc.py`: q_joule into heat, a 'value' term right after
  each solve) and solid_currents_piezoresistive (static strain: the admittivity tensor, refactorised per
  transfer); a sigma_dc expression of heat_T closes the loop (no coupling).

## Prescribed currents, AC and transient (`definition_boundary_currents.py`, `boundary_currents.py`)
- `current_density` on boundaries (both types) and `current_source` in domains (AC; the transient's feature is
  definition_transient's) are one solver mixin, `CurrentSourceHost`: a frozen `SourceRegion` (unit-density load on its
  dofs, `drawn` / `total` current per unit density) times the solver's own level (AC phasor, value x waveform).
  Right-hand side only: a value change sets `_source_dirty` (AC) or nothing (transient), never the host. The density is
  the TOTAL current; the solvers subtract the load's share from every reaction (electrodes, infinity).
- They are no reference and no equipotential: `finalize_checks` still asks for a ground / voltage terminal / layer.
- Facets already claimed (ground, terminal, contact layer, periodic face, another current density) are refused per host
  build by facet (`_check_sources`), not by dof: touching along an edge is sound. Current shells may share them.
- Outer faces go in as `solver.outer_facets(faces)`, object outlines as `outlines`: only outlines lose their facets on
  mirror planes and periodic faces (the object continues there), a named face keeps its load.
- Reported voltage = the load-weighted mean of V, so current x voltage is the work int V J_n dS exactly.

## electric_currents_transient (`definition_transient.py`, `solver_transient_fem.py`, `fields_transient.py`)
- Field laws (sigma_dc and eps_dc of the own |E|; `field_law_transient.TransientFieldLaws`, method in its header) are
  solved in every attempt. `_TransientHost.conduction` / `capacitance` hold 0 for a law's coefficient, `sigma` /
  `permittivity` its last accepted value (written in place at accept): a new term of the currents, the energy or the
  element fields that uses G or C must add `_Step.law`'s share, one that uses the host arrays must not.
  - An eps_dc law keeps its history as the local charge (`LawPoint`, last entry of the `_past` tuples), committed from
    the linearised flux of the last iteration, not from eps(E) E: this keeps the terminal currents summing to
    round-off and the charge free of drift. It has no `_carry_charge` defect.
  - Attempts store nothing; failures raise FieldNotConverged (shorter sub-step, then the run stops). The material
    arrays follow in `_publish`: read them through `state` / `fem_field`, or publish first.
  - What laws do not go with is refused in `TransientFieldLaws.split` / `_seebeck_drive` and needs its reason in
    `model.field_laws._loop_reason` / `_relaxation_reason`, else validation passes what the build refuses.
- Any other state-dependent sigma or eps is the value of the previous study step. `DynamicMaterialUpdate.write` tells
  the solver (`note_state_material`), the next `_build_host` (the end of the run: `judge_final_material`) compares old
  and new host values and warns above LAG_LIMIT, once per run; counters `material_lag_steps`, `material_largest_lag`.
  Adaptive sub-steps cannot cure it: the value changes once per study step.
- `PotentialTransientFEMPhysics` (triangles planar / axisymmetric, straight tetrahedra): real G (sigma) + c0 / dt C
  (eps0 eps) on electric_currents_ac's material arrays and terminal vocabulary. Terminal ties, the held / free
  partition, held-value propagation, boundary claims, post-processing rule values, probe location and the host setup
  (window / dof map / boundary lists in prepare, the finalize refusals and warnings, held / free reduction with the
  direct-solver size limit, periodic ties, window materials) are module functions of `solver_ac_fem.py`
  (`claim_boundary`, `terminal_ties`, `terminal_partition`, `propagated_held`, `element_rule_values`,
  `ElementRuleCache`, `locate_window_point`, `prepare_window`, `finalize_checks`, `boundary_dofs`, `add_periodic_pairs`,
  `tie_constraints`, `host_material`, `window_materials`, `held_reduction`) that both solvers call: a terminal or
  setup rule changes there, never in a copy.
- Every step() runs sub-steps of `core.sub_steps.SubStepLoop` (also without a circuit; RESTART_AFTER_FIRST off: every
  restart point's first step is unjudged instead): drive waveforms
  (`core.circuit_sources.SourceSpec` scaled by the terminal / source value) and circuit breakpoints are landed on and
  restart it. A restart point (initial state, landing, switch flip) is followed by two backward-Euler steps (BDF2
  history only from points after it: an ideal edge makes phi jump right after the breakpoint) and its first step is
  not error-judged.
- Adaptive steps work without a circuit (local error of phi at the free dofs, the pole states and P); with one,
  FieldCircuit.step_error is called with flux_scales = scale and flux_atol = ERROR_VOLTAGE_ATOL: the port 'flux
  linkage' is the terminal potential (voltage_scale = scale, not scale / c as for magnetic coils).
- Factors: an LRU (`factor_cache`, default 4) of real LDL^T factors keyed by c0 / dt within SCALE_MATCH (t + dt
  rounding); the time_step operators (BE, BDF2 ratio 1) are evicted last; each landing step is a new factorisation.
  Adaptive steps run on the dt ladder (time_step / 2^k, core sub file "Time stepping"), so their few c0 / dt recur;
  without it every adaptive step would refactorise.
  A material change rebuilds G / C and drops every kept factor (circuit operator_changed()).
- The history of a step is the charge, not the potential (a moving mesh is another C and takes the same path: C on the
  old geometry x phi_k, `_TransientHost.dofs` names it, element-mean D carried by `ElementStretch`; a polarisation kept
  in another form must be refused in `_check_deformed_materials` or learn to follow the strain): when eps_dc /
  relaxation_delta_eps change during the run
  `_carry_charge` keeps each `_past` point's charge defect against the new host (None while they are constant), which
  `_attempt`, `_finish` and `_publish` take into the right-hand side, the reactions and J_disp. Anything new that joins
  C (or replaces the host) must leave `_charge_state` complete, or an isolated electrode loses charge.
- Fields are published lazily (`_fields_dirty`, set per accepted sub-step): the first read after it (state(),
  fem_field / lagrange_field, displacement_fields, an element-valued probe, solution_state) runs `_publish`; step()
  itself never does. A new reader of `_element_values` / `_state` must call `_publish()` first, or it reads a stale
  step. The definition prices the publish at the rate of per-step readers (`_field_read_rate`). The window elements'
  geometry and rule weights are an `ElementRuleCache` keyed by the dof map object (contact layers replace the map at
  create); the loss window indexes it by `_loss_rows` (positions of its elements in `self.elements`).
  J_disp uses the scheme's rate of the last accepted sub-step. Totals are the discrete quadratic forms (joule_loss =
  scale phi.G phi, electric_energy = scale phi.C phi / 2; plus the poles' terms); numerical_dissipation is the
  remainder of the energy balance (the scheme's loss), not a check. Conservation: terminals + grounds + prescribed
  sources (one `_source_currents` entry each) sum to 0.
- initial 'stationary' (DC conduction at t0) needs sigma_dc > 0 in every window element. Beside an external circuit
  `_start` solves on the G operator through `FieldCircuit.start_operating_point` (the operating point at the sources'
  TRANSIENT values at t0, as the field drives' level(t0), never solve_stationary's DC values), which resets the
  circuit and commits that point (charges, fluxes, switch states, port projections; `operating_start` stops `_anchor`
  from moving it). Every path back to 'not started' (reset_records, a restore of an unstarted state, `_dofs_resized`)
  re-enters `_start`, which redoes it: a new rerun path must too, or the circuit steps from its IC= state. IC= in the
  netlist is refused there (validation, `_check_initial`, start_operating_point), as circuit_transient's
  'operating_point'.
- Estimates: `kept_factor_count`, `transient_memory_items` (host / device items besides the factors) and
  `transient_solve_counts` (solves / factorisations) live beside the solver (the definition imports them lazily: the
  solver module imports cupy-backed modules); a change of the solver's allocations, LRU or restart rules changes them
  in the same edit. The definition books kept_factor_count factors (host heuristic or cuDSS items, each x factors)
  and counts the waveform / circuit corners of the study (`_breakpoint_count`: each a landing solve and up to two
  operators) by parsing the raw waveform / netlist text; adaptive sub-steps are not priced.
- Definition: material Params and the optional dispersion arrays are electric_currents_ac's
  (`ELECTRIC_CURRENTS_AC.material_properties`, `OPTIONAL_DISPERSION_SCHEMA`), so definition_transient imports
  definition_ac (registered from definition.register after it). Terminal / ground
  results are 'table's of the `terminal_series()` rows (one per accepted sub-step and the initial state), the latest
  values as top-level keys. The adaptive_time_step / time_tolerance Params are circuit_step_params with this type's
  help (adaptive also without a circuit). Waveforms are SPICE source text (`core.circuit_sources.parse_source`;
  validation parses it, an empty text is the constant value). Open boundaries: section above. Mirror planes: section
  "Solvers" (`MirrorHost`).
- Dielectric dispersion (`dispersion_transient.py`, module docstring = the representation): eps_dc is the STATIC
  permittivity (C uses eps_inf = eps_dc - sum delta > 0). Each relaxation / Debye row / Lorentz row / Drude set is a
  pole term with its own Lagrange dofs: one copy of the field dofs per group of term elements sharing the time
  constants (np.unique of the per-element params), so an element- or state-varying relaxation_tau / drude_tau breaks
  the term into per-element dofs (memory; validation warns). The pole ODEs are eliminated per step (c = beta phi +
  alpha per pole dof): the operator is G + s C + the poles' coefficient(s) stiffness, assembled on G's pattern per
  new operator (`_operator_matrix`, `_split_poles`), so it still depends only on s = c0 / dt (the factor LRU holds).
  Drude elements leave G (their conduction is the Drude term: J = -sigma grad u, tau u' + u = phi); `dc_sigma` keeps
  the static sigma for the stationary check and the DC start (beta = 1). The pole states ride in `_past` beside phi
  (history on the same points and scheme), in `solution_state` and the restore; the adaptive error judges them
  with phi (`TransientPoles.error_states`: q of every pole dof and Lorentz r / omega_0, potential-like, phi's
  weights) and the ferroelectric P (atol FERRO_ERROR_FRACTION x ferro_ps; a P reversal kink shortens the steps
  there). A material change that changes the pole layout (`same_layout`) mid-run raises (the states do not map); poles
  in the infinite-element layer are refused. eps_dc_loss and fractional (alpha != 0 / beta != 1) relaxations have no
  finite pole form: validation errors and the solver raises, unless setting `fit_dispersion` is on (next bullet).
  Totals: joule_loss includes the Drude dissipation,
  dielectric_loss the relaxation / pole losses, electric_energy the polarisation energy, kinetic_energy the Drude
  carriers'; terminal currents include the polarisation (displacement) and Drude (conduction) currents; q_joule and
  the heat loss window include both losses (as the AC q_joule).
- Dispersion fits (`dispersion_fit.py`, module docstring = the method; settings, validation and counts in
  `definition_dispersion_fit.py`): with `fit_dispersion` (off by default: a fit changes the permittivity)
  `_coefficients` replaces eps_dc_loss and fractional relaxations by positive Debye sums over a band [rad/s], which join
  `transient_poles` as ordinary Debye terms; all else stays exact. eps_dc is the static permittivity of a relaxation but
  the permittivity at the reference frequency of a constant loss (eps_s > eps_dc > eps_inf there; the AC type keeps
  eps_dc at every frequency). One fit per distinct (tau, alpha, beta), cached per band; strengths scale per element, so
  delta_eps and eps_dc_loss may vary over elements and with the state (the charge defects carry it), tau / alpha / beta
  not during the run: `same_layout` compares the fits' time constants, and a restore compares `fitted_times` (the
  automatic band follows time_step and the study duration, so another duration is another fit). The terms of one fit
  share one dof map and one assembled stiffness, but each keeps its states and its scaled CSR block: cost grows with the
  relaxation count. A drive repeating outside the band is refused (`fit_refusals`, validation and create).
- Ferroelectric hysteresis (`ferroelectric.py`, module docstring = the model and representation; Params, validation and
  the refusal on the other electric types in `definition_ferroelectric.py`, which imports no definition module): a
  FORWARD electric Jiles-Atherton P(E) (E is the solver's variable), component-wise by default (exact along one axis),
  on the window elements with ferro_ps > 0, eps_dc there being the background permittivity. Setting
  `ferroelectric_model` (`fields_transient.FERRO_MODELS`, default 'component'): 'vector' takes the isotropic
  `ferroelectric_vector.VectorElectricJilesAtherton` (a subclass: the same parameters, rules, sub-increment sizes,
  FerroSubstepError and never-in-place state), whose slopes are (n, d, d) symmetric matrices
  (`FerroelectricTerm.tangent` branches on slope.ndim) and whose FerroState.direction is the last increment's unit
  vector (0 when virgin), so `solution_state` carries 'ferro_model' and a restore into the other kind raises; along one
  axis it equals the component model to round-off. Its tangent across the path direction is the local tensor, not the
  magnetic vector model's central differences: a turning field may cost more Newton iterations. The Langevin function
  and the sub-increment scheme are copies of magnetic.hysteresis (potential imports only magnetic.circuit); each model's
  sub-increment loop exists twice (numpy `_integrate_host` and the numba twin, 'potential.ferroelectric_jiles_atherton'
  / 'potential.ferroelectric_vector_jiles_atherton'): change both together (case
  currents_transient_ferroelectric_numba). The parameter rules live once in `fields_transient.ferro_parameter_problems`
  (solver models and validation), including the feedback bound < 1 that keeps dP/dE >= 0 (symmetric positive tangent,
  real LDL^T; the vector form obeys the same bound on the largest eigenvalue, derived in its docstring); from
  MAX_FERRO_FEEDBACK on `ferro_feedback_refusal` refuses (overridable: sub-increments shorten as 1 - feedback). Material
  points: one per linear element (mean gradient, consistent field / load / tangent), triangle_rule(2) /
  tetrahedron_rule(2) points for quadratic ones. The state is never written in place (evaluate(state, E) returns a
  trial); it rides in `_past` as the 4th entry (BDF2 history of P on the same points; BDF2 is allowed, as on the
  magnetic side), in `solution_state` and the restore.
- With hysteresis every step is a Newton (`_ferro_solve`): the kept operator of c0 / dt lends only its MATRIX, the
  tangent J = A + s K_chi (SPD) gets a new revision every iteration on one RecycledFactor (`_tangent_factor`, revision
  counter; circuit response key per iteration), so `kept_factor_count(hysteresis=True)` books one factor. That factor
  takes the real kept-factor reuse (magnetic sub file bullet "Real kept-factor reuse": CG on the factor of an earlier
  tangent, error <= newton_reuse_tolerance x |x|, refactorised when that fails or stalls; never on cuDSS), so the
  converged phi differs from an exact-solve Newton by <= 1 % of nonlinear_tolerance; the estimators book about one
  factorisation per step plus the CG work off cuDSS (`kept_factor_newton_work`, `kept_factor_krylov_item`). A Newton
  failure or a model evaluation over MAX_SUBSTEPS raises `FieldNotConverged`, which `_sub_steps` turns into a shorter
  retake (newton_failed) with or without a circuit. The port load of the line search is J x' - rhs of the solve (no
  circuit internals). The first iteration's tangent is the upper slope at the committed state (an over-stiff tangent
  never overshoots a reversal).
- Totals: electric_energy stays the eps_inf field energy; `hysteresis_energy` (cumulative trapezoid int E . dP, in
  TRANSIENT_TOTALS for every run, 0 without) is taken out of numerical_dissipation (still >= 0 for backward Euler); the
  displacement reactions and J_disp include dP/dt; the heat window adds the per-step work density (q_joule does not).
  P_x / P_y (/ P_z), |P| are state fields of every run (0 without ferroelectrics); E_* / P_* are probe components
  (z only in 3D: validation and add_probe_at refuse it in 2D). Refused: hysteresis with dispersion poles in one
  element, in the infinite-element layer, and a change of the ferro arrays / hysteretic elements during the run
  (materials_changed marks the host dirty; the rebuild raises).
- Heat (currents_transient_heat_joule, `coupling/definitions_acdc.py`): the coupling's create calls
  `enable_loss_window()` (nothing is accumulated without a reader); each accepted sub-step then adds dt x the element
  means of sigma |grad phi|^2 (one extra grad phi pass over the conducting elements outside the infinite-element
  layer: the time estimate prices it when the coupling exists), `take_loss_power` hands out the window mean and
  restarts it (one reader per physics), and the window is part of `solution_state`. Steady heat gets the same window
  mean (a quasi-static temperature, the window set by the every); there is no 'whole run' mode. Contact-layer film and
  current-shell losses join the window in the elements beside them; the infinite-element layer's share is not
  transferred: the source's integral equals the dissipated_energy gain minus that share.
- Thermoelectric and piezoresistive couplings (heat_currents_seebeck, currents_heat_peltier,
  solid_currents_piezoresistive): the Peltier window is enabled like the loss window (`enable_seebeck_flux_window`,
  one reader, part of `solution_state`) and shares its grad phi pass (`_accumulate_windows`); a transfer of Delta
  rebuilds the host and drops the cached operators (each scale refactorised at its next use). The Seebeck slot is
  filled before `_start` (runner initial transfer), so a new initial-state path must read `_seebeck_drive` too.
  Examples `multiphysics/analytic_peltier_cooler_transient`, `analytic_piezoresistive_silicon_bar_transient`
  (and the AC path in `analytic_piezoresistive_silicon_bar`).
- Self-tests (`selftests_transient.py`): Maxwell-Wagner two layers against the lumped network stepped on the run's
  own times (exact, any scheme / landing / circuit) and the closed form (convergence ratios); a current-charged
  insulator (exact ramp) on triangles and tetrahedra; a dispersive slab (relaxation, Debye, Lorentz, Drude) against
  its lumped 6-state network solved per step by the same scheme (exact; BE, BDF2 with pulse landings, adaptive BDF2
  on tetrahedra); the dispersion fits alone against their closed forms and a constant-loss capacitor (absorption
  current ~ 1 / t, loss per cycle; `selftests_dispersion_fit.py`); a ferroelectric capacitor under a sine voltage
  against the scalar model replayed on the run's own steps (exact: uniform field; the replay calls
  `ferroelectric.ElectricJilesAtherton` itself, the selftest keeps its own copy of the ferro parameter names;
  one run with ferroelectric_model 'vector'); a lossy capacitor behind a diode and resistor (nonlinear
  external circuit, PULSE corners on the step grid) against `core.circuit_transient.
  simulate_transient` with the plates as lumped C || G (fixed backward-Euler steps: the two time grids agree only while
  no corner splits a step and neither engine retakes a Newton failure); the same plates in an R-L-C divider started
  from the coupled operating point (initial 'stationary', adaptive BDF2: every row at the divider; V1 holds 5 V over
  the run but has DC value 0, which pins the start to the sources' t0 values); the point-level models in
  `selftests_ferroelectric.py` (vector = component along fixed axes, |P| constant in a rotating field, the numba
  twins); example `potential/maxwell_wagner_two_layer_transient`. Open
  boundaries: `selftests_open_boundaries.py` (a current-charged sphere in an infinite-element layer: phi_n = a_n
  phi_DC exactly when C = tau G; the periodic column cell); contact layers and current shells: their own modules
  (sections above); heat: `coupling/selftests_acdc_heat.py`.

## electrostatics_bem (`definition_bem.py`, `solver_bem.py`; kernels `fem/bem_laplace.py`)
- Capacitance extraction of conductors in an unbounded dielectric (eps_r setting): the conductor features' domain
  objects are the conductors, every face (edge) between a conductor element and a non-conductor element is a panel; the
  rest of the mesh is display only (fields sampled there). A conductor face on the window boundary (open surface, but
  in a symmetry plane or on the axis) and two touching conductors are refused at finalize.
- Setting `dielectrics`: 'homogeneous' (default) never reads materials (validation warns of an unread eps_dc);
  'materials' solves the bodies of the materials' eps_dc in it (`_dielectric_skeleton`, fem/bem_regions.py). Then:
  dense only ('aca' refused, 'auto' = dense); one isotropic eps_dc per body, at most MAX_REGIONS bodies; background
  eps_r = the window parts of equal eps_dc that reach the outer mesh edge (a body of another eps_dc cut there is refused
  through core.model_check); a body may end on a mirror / ground plane, never cross the ground plane; conductor
  materials are not read; conductors may not even share a mesh point. `density` is the EQUIVALENT charge in the
  background (field sums only), `free_density` the free one: charges, sigma_s and C never come from `density`.
  materials_changed marks the panels stale: regions and matrices are rebuilt before the next solve.
- Mirror planes (features `symmetry` / `antisymmetry`, core.mirror.MIRROR_FEATURES) are image panels like the ground
  plane, one plane per axis (ground plane included; two would need infinitely many images), axisymmetric: z planes only.
  A conductor touching a symmetry plane continues in its image (its faces in the plane are no panels); one touching an
  antisymmetry plane is a short (refused). `solver.capacitance` and the solve are of the DRAWN part; results are of the
  unfolded conductors: charges, charge targets and rows of `capacitance_matrix()` x the conductor's mirror factor
  (terminal_network.mirror_rows, 2 per touched plane), energy x window_mirror_factor. The ground plane is no mirror
  plane: no factor. An untouched conductor's image is another conductor (even: at the same voltage) and is not added.
- Galerkin single layer, P0 charge per flat panel (3D: `fem/surface_triangles.surface_triangles` splits the (curved)
  faces 4^panel_refinement; 2D: 2^panel_refinement chords of the P2 edge). The matrix is assembled as the LOWER triangle
  only and Cholesky-factored in place (`cho_factor(matrix.T, lower=False, overwrite_a=True)` reads it as the upper
  triangle of the F-ordered view): one n x n float64 alive. Setting `method`: 'dense' (that path), 'aca' (an H-matrix,
  fem/bem_hmatrix.py: exact near leaf blocks, ACA far blocks to aca_tolerance, block-Jacobi PCG of all conductor
  columns at once to CG_TOLERANCE_FACTOR x aca_tolerance; a CG that does not converge or meets a non-positive
  curvature raises), 'auto' = dense up to AUTO_DENSE_PANELS. `resolve_method` is the one resolution (finalize,
  estimators); max_panels 0 = the resolved method's MAX_PANELS. The aca block tree is built at finalize (its exact
  near size feeds the host-memory check, the far part the rank model) and handed to conductor_columns; the
  H-matrix is dropped after the solve like the dense factor (Y is kept; the panel cluster tree too). The field on the
  mesh / probes (`evaluate`): dense always the direct elements x panels sum (`point_sums`); aca beyond
  FAST_FIELD_PAIRS points x panels `fem.bem_hmatrix.point_sums_hmatrix` on the kept tree (`fast_field` is the one
  decision: evaluate and the estimators), to aca_tolerance; the few probes stay direct.
- Y = A^-1 B (n x conductors) is kept: changing a conductor's voltage / charge (or drive values in a sweep) needs no
  reassembly; drives go through `terminal_network.solve_units` on the Maxwell matrix (`conductor_solution`).
- Planar 2D gauge: the kernel is -ln(r / R0) / (2 pi eps) with R0 = 2 x the conductors' bounding-box diagonal
  (positive definite); without a ground / antisymmetry plane (`neutral`) the total charge is held at 0 by the neutral
  projection C = C0 - (C0 1)(1^T C0) / (1^T C0 1), and the potential at infinity c = 1^T C0 v / 1^T C0 1 is a free
  level, so >= 2 conductors and a voltage-driven one are required. A single isolated planar conductor is refused (no
  finite C).
- geometry 'axisymmetric' (2D only, `geometry_param`): ring panels (fem.bem_laplace), 3D scaling and units (C, F),
  no gauge / neutral projection (an isolated conductor has a finite C). Outer edges on the axis (both nodes at r ~ 0,
  `_axis_edges`) are no panels: a body drawn against the axis is closed by it. The ground plane is
  z = ground_position. Not in core.mirror.AXIS_UNFOLD_TYPES (no display unfold).
  Estimators price an elliptic K / E evaluation as a share of a te.BesselFunctions argument
  (`model.definition_bem_exterior.elliptic_parts`, also every axisymmetric bem_exterior's) and count RING_RULE_POINTS
  evaluations per pair.
- force_calculation (`forces_bem.py`, kernel `fem/bem_forces.py`): force_feature_type's FeatureType with its own apply;
  F = (eps_m / eps_b) int sigma E_outside dS over the body's panels, sigma the EQUIVALENT charge (`density`, never
  `free_density`), eps_m the one medium around the body: the Maxwell stress in that medium, as the FEM types. The self
  force is left out, never summed (sigma^2 at edges converges badly or not at all). A body is every panel with a
  selected element beside it, so what it holds (coating, enclosed conductor) must be selected with it: touching an
  unselected conductor, two media or the ground plane is refused at finalize (`body_surface`). Own images in planes
  the body touches (by nodes, as the mirror factors) are the body: out of `outside_panels`, added by unfold_totals;
  every other image is an outside body. The `BodySurface`s belong to a panel set: they travel with `_charged` through
  solution_state. `finalize_warnings` names bodies closer to outside charges than a panel. Totals are evaluated on
  read, once per density array.
- ground_plane: image panels with sign -1 in the plane z (2D: y) = ground_position; conductors strictly above it (a
  touching conductor is a short, refused); fields at or below the plane read 0. 3D without it: ground at infinity.
- Compute is host numpy / scipy on every backend (the H-matrix too: nothing runs on the gpu); the fields (V, E,
  sigma_s) are copied to the solver's xp arrays for rendering. sigma_s lives on the conductor elements next to their panels (area mean), V / E on dielectric elements.

## BEM exterior (`definition_bem_exterior.py` feature, FEMPotentialMixin.set_bem_exterior; kernels `fem/bem_coupling.py`)
- Parts shared with magnetostatics and magnetostatics_3d (limit Param, common rules, estimates, solve sentence) live in
  `model/definition_bem_exterior.py`; this folder's module adds the medium, the applied field and the plane rules.
- electrostatics / electric_currents on triangles (planar or axisymmetric (r, z): ring panels) and tetrahedra: the
  selected window faces (none: all) open onto a homogeneous unbounded medium; the dense Steklov block is built in
  `_before_assembly` (`_update_exterior`), BEFORE the voltage-reference check (a 3D or axisymmetric exterior anchors:
  has_voltage_reference and definition `_has_anchor(settings_values)` count it; planar 2D holds the net flux at 0 and
  does not). Kept while the plane signs repeat; a coefficient change re-scales
  the cached unit block (set_exterior_coefficient, follows_parameters).
- Exterior faces: Neumann 0 in the FEM and set_face_bc raises on them (like periodic faces); held / drive regions there
  are refused. The other window faces are infinite planes by images: Neumann 0 (+1) or Dirichlet at the reference (-1)
  only, at most one per axis, no tied electrode. Plane VALUES are re-checked every `_re_solve` (value-only changes skip
  assembly); a kind change re-assembles and rebuilds the block.
- A grounded plane's voltage region: held_flux counts the window part of the plane only; fem_terminal_matrix skips its
  column and fills its row (balance) and column (uniform state) in `_plane_balance`, refusing other references
  (electrolyte, Robin / Stern) and two regions on grounded planes.
- Mutually exclusive with infinite_elements and periodic_condition (both orders raise); not on a moving mesh; every
  trace dof must be active (an insulator beside an exterior face raises at assembly).
- Axisymmetric: x_lo on the axis (`_exterior_axis_face`) is neither an exterior face (set_bem_exterior raises,
  validation errors, the default selection leaves it out: `surface_faces`) nor a plane (`_exterior_planes` skips it;
  a tied electrode against the axis is no plane electrode); planes z = const only (x_hi outside the exterior is
  refused); the applied field is axial only (applied_field_y; its x component raises). The block and the incident
  load are per radian; `_exterior_scalars` multiplies by ring_angle like every flux.
- exterior_flux(): the flux into the exterior from the block's row sums (drawn window, no mirror factor). Scalar
  `exterior_current` / `exterior_charge` (solver.EXTERIOR_SCALAR_NAMES, `_exterior_scalars`) with a bem_exterior or
  an infinite-element layer (minus `system.infinity_reaction()`: the dofs the layer's conditions own), x 2 per model
  mirror plane (the whole window is imaged, not touch-based); AC `exterior_current_re` / `_im`, transient
  `exterior_current` = minus `_infinity_current`. Declared by `has_infinite_elements` / `enabled_exterior`.
- Applied field (`applied_field_*`, `applied_potential`; `set_exterior_applied_field`, followed by reused sweeps): the
  incident load (fem.bem_coupling header) joins `extra` in `_re_solve`, kept per (block object, field); a new field
  only marks the source dirty. The level on a grounded plane is checked at the solve (`incident_plane_problems`;
  validation checks only the components and warns of a planar 2D applied_potential without a grounded plane: the
  net flux held at 0 leaves the constant part of u_inc without load, so it would act on nothing). `exterior_flux`
  subtracts the load sum of the last solve (`_incident_total`, in solution_state). Terminal-matrix solves leave it
  out (columns are differences). Analytic coverage: the examples `dielectric_cylinder_open_exterior_bem`,
  `wire_above_ground_plane_bem` (grounded plane, no field), `dielectric_sphere_open_exterior_bem_3d` (three image
  planes), `dielectric_sphere_open_exterior_bem_axisymmetric` (ring panels: V, K, Maue's W; grounded plane z = 0,
  axial field, sweep over eps).

## Optimization study (`core.fv_adjoint.DiffusionDesignMixin`)
- PotentialPhysics designs the kind's xx / yy coefficient arrays (sigma_dc or eps_dc; the coefficient carries
  `coefficient_scale`, so dJ/d eps_dc = EPS0 dJ/dc); a nonlinear electrolyte or driven terminals are refused at
  solve_design. The xy array stays the material's. `design_density` is a renderer field but not a state() field.

## Self-tests and open items
- Cases: `selftests*.py` (one module per area; each description states what it pins); uniform-mesh and
  axisymmetric / polar checks are the examples in `examples/potential/` (closed forms as their analytic references).
- Open boundaries (`selftests_open_boundaries.py`): infinite elements on axisymmetric triangles (sphere:
  electrostatics, AC, transient) and on builtin Kuhn tetrahedra (an eighth sphere on three symmetry planes in a
  cartesian layer: loose C, tight far field and Gauss); periodic cells on planar triangles (electrostatics, transient,
  and an AC strip cell whose second current path exists only through the cut); on rectangular cells two square
  terminals in a cartesian frame (`potential_tensor_infinite_square_pair`, tolerance uncalibrated).
  Breakdown (`selftests_breakdown.py`): plates (tensor; also under a cw voltage, and with a dielectric barrier on
  tensor and P2), coax (planar P2), concentric spheres (axisymmetric P2, erf closed form); none on tetrahedra.
  `selftests_breakdown_time.py`: AC plate gap, the phase search on a formula field, transient plate gap (PWL, records
  restored). Not covered: a turning field from a solved model, non-uniform gaps, tetrahedra, field laws, the warnings.
- Electrode reactions (`selftests_electrode_reactions.py`): a straight cell against its scalar equation (every kinetics,
  limit, film, given current under a mirror plane), a rod in an annulus, a plate edge (balance and power identities).
  Not covered: the refusals, sweeps that reuse the build, a moving mesh, sigma_dc(T), a reaction beside a voltage face,
  a source, a contact layer or a BEM exterior, the line-search half of the iteration, adaptive refinement.
- Field laws (`selftests_field_law.py`): two layers in series (closed form) for J ~ E^3, E^11, E^31 and eps(E); the
  study loop on rectangular cells must not call the damped J ~ E^21 stack converged; an electrode corner in a pure
  power law, whose current scales with 2^n when the voltage doubles on any mesh (the check for laws in 2D fields). Not
  covered: curved elements, contact layers or a BEM exterior beside a law, a law that also reads another physics.
  In time (`selftests_field_law_transient.py`): the stack to its steady state in steps far above the relaxation time
  (BE, BDF2, a circuit, the stationary start), single steps with sigma(E) and eps(E) against the bisected two-layer
  network, charging by a current, the reported lag. Not covered: adaptive steps, restarts and snapshots, fields in two
  dimensions, axisymmetric or tetrahedral meshes, films, shells and Debye poles beside a law, nonlinear circuits.
  As phasors (`selftests_field_law_ac.py`): the stack against its scalar complex equation (conducting, mixed, through a
  resistor, 0 Hz), a layer under an electrode edge (convergence and balances only), the describing function. Not
  covered: the size of the error by harmonics or elliptical fields, current drives, tetrahedral and axisymmetric
  meshes, films, shells, dispersion and symmetry planes beside a law, warm starts over a sweep, cuDSS.
- Reciprocity (`potential_matrix_reciprocity`): the matrix features build every column by their own solve and never
  symmetrise, but the matrix's own symmetry cannot catch a transposed or relabelled matrix, so the reference is
  runs driving one conductor at a time through plain voltage features (another code path: the ordinary solve and its
  held reactions). Every held flux on element meshes is a reaction K u of the symmetric Galerkin
  operator, so reciprocity, flux balance and matrix-vs-run agreement are round-off identities (1e-9); a flux taken
  as a boundary integral of the field would make them discretisation-limited. Re Y = G and Im Y = omega C hold
  exactly only when every medium has the same relaxation time eps0 eps_dc / sigma_dc (otherwise the Schur complement
  of the complex operator mixes them: Maxwell-Wagner).
- Element-mesh features with an analytic example each (cpu, listed in examples/README.md): capacitance /
  conductance / admittance matrices, force_calculation, infinite_elements, periodic_condition, contact_layer,
  current_shell, breakdown_integral, an external_circuit `.subckt`, 3D tetrahedra with symmetry planes. Matrix
  derived values read the table by row index (`"operation": "at"`, row-major (i, j) in the order of the voltage /
  terminal features): reordering those features moves the references.
- Open: nonlinear electrolytes beside infinite elements (the ion weights need the layer's stretch) or a field law; on
  triangles driven terminals (would fit cheaply: one factor, each basis a lift) and azimuthal_order != 0 (validation
  refuses all of them); a Stern layer on terminals / voltage object perimeters (needs per-face conductance factors on
  held edges). Not checked on tetrahedra: couplings (currents_heat_joule to heat on tetrahedra, Pockels / piezo) and
  the gpu backend. Not on 3D box cells: breakdown_integral (refused), cylindrical sectors (refused), cut-cell
  electrodes (staircased).
