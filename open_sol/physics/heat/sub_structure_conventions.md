# open_sol/physics/heat — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Heat gotchas; DiffusionSystem (assembly, PCG, held
cells, anchors, metric, cut cells, azimuthal order, phi wrap) is in `open_sol/core/sub_structure_conventions.md`
("DiffusionSystem", "Coordinate metric"), the FEM systems in the fem sub file ("Scalar diffusion", "Scalar diffusion
on tetrahedra"). What each feature, setting and validation rule does: their help texts and Issue messages in
`definition.py`.

## Solvers
- Three solvers share the field names, the 'volumetric_power' slot and the feature API: `HeatPhysics` (tensor meshes,
  `solver.py`), `FEMHeatPhysics` (triangles) and `FEMHeatPhysics3D` (tetrahedra), both on `solver_fem.FEMHeatMixin`
  (a change to steps, state, sources, radiation or T0 handling goes there, for both). Rules all three follow (time
  settings, radiation check / linearisation / warning, anchor texts) are module functions and constants of
  `solver.py`. Apply callbacks branch on `ctx.domain.grid_kind`.
- Moving mesh (moving_mesh_deformation): the FEM solvers re-assemble on the deformed view; transient heat has no
  mesh-velocity term, so `FEMHeatMixin._before_mesh_motion` refuses a displacement change after the first step.
  FEM phase change on a mesh moved before the first step takes its lumped masses on the deformed view
  (`row_sum_masses` integrates on `system.geometry`); heat_fluid refuses any mesh motion (`FEMConvectionMixin.
  _before_mesh_motion`: its edge convection reads the reference points and has no mesh velocity), and it is no
  moving_mesh_deformation target.
- Heat balance (`HeatPhysics.conservation_records`, summary.json conservation heat_balance; tensor meshes only):
  `DiffusionSystem.balance_terms` sums the free rows of the last solve by its terms (source, boundary / held inflow,
  losses, stored rate) from the assembly; it assumes the assembled rows sum to the losses + capacity + face
  conductances (as `fixed_region_outflow`), so a new diagonal term that is not a loss in `extra_diag` (or an
  asymmetric coupling) shows as an imbalance. Residual = (|imbalance| - noise) / gross flow (noise: solve dtype eps or
  tolerance x the magnitudes cancelling in each row; skipped when gross <= noise, e.g. a uniform field). A transient
  step's source is the one build_rhs wrote (`rhs_source`): couplings rewrite Q after the step. Skipped after a change
  of the operator (k(T) of the solved state), for an antiperiodic angle wrap and cut-cell held walls.
- Values of t (temperature, heat_flux, heat_source Q, point_heat_source P) are taken at the step start t_n while the
  implicit step solves for t_n + dt: a first-order lag, the convention of every value of t. With every > 1 in a
  multiphysics run heat steps at its window end (coupling sub file "Trailing solvers"), so T is at the runner time.
  A window longer than time_step only warns (`_cadence_issues`: implicit Euler, stable).
- No frequency-domain heat study: the response to modulated heating is a time_dependent run read by derived values
  (integral of 2 f T cos / sin over the last period). T and its probe samples are float32 (3e-5 K at 300 K) at any
  solver precision: drive a linear model hard enough to stand above that.
- Electrothermal feedback on the tensor meshes (sigma(T) and currents_heat_joule, both staggered): the Joule heat of
  a step belongs to the temperature two steps back, so the decay r per step solves r^2 (C/dt + G) = r C/dt + dP/dT; the
  steady state is unaffected (example `analytic_bolometer_feedback_nep`).
- out_of_plane_convection is a volumetric loss (h sides / thickness): in 1D the fin equation (validation warning), in
  3D an error (the model has the faces).
- 3D tensor object surfaces: temperature holds `perimeter_mask` cells; heat_flux, convection (`add_perimeter_loss`,
  an `add_cell_loss` on the weighted cells, not `add_volumetric_loss`) and radiation read the `BoxValues` of
  `perimeter_flux_weights` on its box. A k = 0 neighbour is no wall: the surface is the object union's voxel faces
  wherever the neighbour is outside the selected objects (self-test heat_object_surfaces_3d).
- Conditions and records on objects act on the surface only, one rule (`fem.object_surfaces`: `object_facets`,
  `selected_facets` with the outer faces whole): on element meshes facets on a mirror plane of the model or the axis are
  cuts and dropped, none left raises. An insulated cut face without a symmetry feature looks like a surface: no warning
  (common in ordinary models), only the help text. Tensor meshes: the window edge exposes no perimeter, so a cut is
  never loaded; an object without any perimeter raises (`_perimeter`), except a heat_flux or convection with cut cells
  (their outline). contact_layer takes the whole outline: its one-sided facets are dropped at finalize.
- Radiation: Newton linearisation where T > 0, the secant slope c Ta^3 elsewhere; T <= 0 (or NaN) on a radiating
  cell / boundary raises (`check_radiating_temperature`) at every transient step and at steady convergence. The
  converged steady loop leaves the operator clean (no re-linearisation), so heat_balance runs with radiation.
- Surface law of a coupled physics (`surface_law.SurfaceLawTerm`, elements, steady): Newton-linearised Robin condition per
  edge / face (volumetric loss on a plate drawn in the plane) in the radiation loop, with scalar unknowns of the law (gas
  closed in a cell) eliminated by one extra solve each. Couplings exist only after finalize: `awaits_surface_law` leaves
  the first assembly to the first step, and `_has_anchor` counts the law as an anchor.
- Surface-to-surface radiation (`surface_radiation.py`; one enclosure per solver, built at finalize from every feature):
  patches are host faces (tensor: owner = the solid window cell, `tensor_patches`; FEM: interface edges / faces as a
  Robin condition, `mesh_patches`, which needs a non-conducting medium since entity conditions act on both conducting
  sides). `Enclosure` reduces the radiosity to q = K sigma T^4 - b (dense, `MAX_PATCHES`); only K_ii 4 sigma T^3 goes
  in the operator (the exchange is lagged), so a steady solve iterates in the radiation loop (Anderson on the patch
  T, `SurfaceRadiation.linearise`) and a transient step linearises once at its start. A closed enclosure exchanges
  only: it anchors nothing (`definition._has_anchor`). Mirror planes are refused (no image patches).
- Phase change (`HeatPhysics._solve_phase_change`, tensor meshes, transient only): Newton on the enthalpy with the
  temperature recovered per cell (`invert_phase_enthalpy`), not the plain apparent-capacity chord (which cycles across
  the interval at large steps). The full Newton step cycles too once a step diffuses over several cells (cell Fourier
  number > 1): each step is halved until |F| decreases, F from `_linear_residual` (an A_solve product, so a solver
  whose linear solver adds rows beside A_solve overrides it: heat_fluid's convection). Each iteration refreshes C/dt (latent part in `_capacity_over_dt` via
  `_phase_capacity`, a refactorisation with a direct solver), sets the phase cells' previous unknown to the iterate
  (`build_rhs` reads C/dt x the unknown) and puts -rho V (H_k - H_n) / dt in extra_rhs (`_phase_drive`, removed at the
  next step's start), so heat_balance books the latent storage of the phase cells under losses. On small windows its
  many small device calls and host reads outweigh the solves: the run-time item `PHASE_NEWTON_ITEM` counts them
  (`_PHASE_*_CALLS` / `_READS` in definition.py), change them with the loop.
- Phase change on element meshes (`FEMHeatPhysics._solve_phase_change`, shared by triangles planar / axisymmetric and
  tetrahedra; linear elements only, refused at validation and at add_phase_change): the enthalpy is per NODE, E_i =
  C_i T + L_i alpha(T) with C_i / L_i the row sums of rho cp / rho L over the node's phase elements
  (`row_sum_masses`), lumped on the diagonal (`assemble(lumped=, nodal_capacity=)`), consistent mass elsewhere. P2 row
  sums are not positive, so never lump them. A node shared by two phase_change features needs equal T_pc / dT (one
  alpha per node). Every Newton iteration re-assembles and refactorises (diagonal value scatter on a fixed pattern);
  the step halving reads `system.reduced_residual` plus the alpha nonlinearity. T comes back per node from
  `invert_phase_enthalpy` with cp = C_i, latent = L_i. `phase_indicator` is per element (mean of its nodal alpha).
- Surface-to-surface on triangles / tetrahedra: validation (`_s2s_medium_issues`) judges the material preview (3D:
  `_S2S_PREVIEW_CELLS_3D` z-layers) for a conducting medium / non-conducting owner; mesh_patches still raises at run
  start (parts thinner than a preview pixel escape the check).
- heat_fluid (`definition_fluid.py`, `solver_fluid.HeatFluidPhysics`): heat's features (noise and design excluded),
  validators and renderer on a HeatPhysics subclass; its settings reach the shared feature validators through
  `definition.settings_params` (resolving with heat's `_SETTINGS` would fail on 'stabilization'). The convection rows
  are not in the DiffusionSystem: its linear solver (`ConvectionDirectSolver`) adds them to A_solve and corrects the
  rhs, factorising lazily at the first solve because the system binds the free mask / held values of an assembly only
  after factorize. So it is host SuperLU only (nonsymmetric: no PCG, cuDSS / MUMPS / PARDISO ask for symmetric
  factors), every velocity change is a full re-assembly, and `balance_terms` (symmetric rows) would mis-book it:
  heat_balance is skipped. Advective form, as fluid_heat_convection: exact for uniform T, energy only to div u.
- heat_fluid on triangles / tetrahedra (`solver_fluid_fem.py`: FEMConvectionMixin over FEMHeatPhysics[3D], P1 only):
  edge-based exponential fitting (or upwind) per element edge, added through the system's `extra_operator` hook as a
  host CSR re-built at every assembly (velocity or rho / cp change -> `operator_dirty`). Rows sum to 0, so it anchors
  nothing; nodally exact for uniform u, constant k, no source and insulated faces parallel to u, on any mesh
  (axisymmetric: centroid-r weights, exact for P1, so axial flow is exact too). Nonsymmetric: symmetric_known /
  positive_definite False and host SuperLU ('scipy_splu') only. A flowing element with k = 0 along an edge raises.
  Phase change runs there unchanged (heat_fluid FEM is always P1, so `_validate_phase_change`'s linear-element rule
  checks only types with a discretization setting): its lumped capacity and the convection are separate assembly
  terms, and `reduced_residual` (the step halving) reads the reduced operator including `extra_operator`.
- contact_layer on element meshes (`FEMHeatMixin.add_contact_layer`, fem sub file "Interface layers"): the
  apply only records facets and their 'in' elements; `finalize` registers every layer with
  `system.add_interface_layer` before its first assembly, because the sides are grouped on the window elements that
  conduct after the dynamic material updates' `apply_now` (a k(T) material is not yet painted at apply) and every
  layer must use the same element set. So nothing may read the full numbering (`system.full`, `values` size, P2 /
  copy dof ids) between a contact_layer apply and finalize, and a full-numbering array the solver keeps (the phase
  change `centre` / `width`) is extended by the copies there: a new one must be too. Outline facets on the window
  edge or beside a k = 0 element are dropped at finalize; a layer bordering an element whose k later drops to 0
  raises at assembly (one solved side). A constant h follows a sweep parameter through
  `set_contact_coefficient`; a h(T) re-sets its per-facet values per steady round / transient step (the system keeps the
  term while the coefficient object and version repeat). Its scalars (`ContactLayer.feature_scalars`) read cached
  traces keyed on the assembly map (2D `system.dofs`, 3D `system.full`) and the coefficient version, and take the mirror
  touch_factor of the planes the facets reach. heat_fluid excludes the feature (its convection operator and scalar
  outputs are not wired). A radiating facet that meets the layer at its rim reads T on its conducting element's side
  (`_entity_rise`), never by node id (the originals may be the other block's). Covered by
  `examples/heat/contact_resistance_slabs` (2D flow and jump), `heat_contact_layer_gap_radiation` (both meshes) and
  `heat_contact_layer_slabs` (every mesh kind, h(T)).
- contact_layer on tensor meshes (`contact_layers.ContactDiffusionSystem`, the system of every HeatPhysics; without a
  layer it is DiffusionSystem itself): the layer sits on cell faces; an assembly scales the face area by s = r / (r + R)
  so core's series formula gives A / (r_l + R + r_u), then restores the plain `FaceGeometry` (flux densities divide by
  true areas). Every later reader takes the kept face conductances, so anything new that rebuilds a face conductance
  from k and the geometry (as heat_fluid's `convection_rows`, refused) would lose the layer. The fused re-assembly is
  off (`_fused_pattern`). Held cells: the value sits on the face, so the layer lies outside a held object (element
  meshes: a held outline holds both sides). Refused: k_xy, cut cells, a layer on the angle-wrap seam, design regions.
- A contact resistance of T (`contact_layers.ContactLaw`, both meshes) is read at the mean interface temperature
  (T_in + T_out) / 2 per face / facet, not at cell values: steady rounds share the radiation loop (each has its own
  tolerance and warning), a transient step reads it once, before the capacity refresh. The law validates its own
  values (finite, > 0); the point and the resistances in use are part of `solution_state`.
- The staircase check of tensor contact layers (`definition_contact_layers.staircase_factor`) compares exposed cell faces
  with the smoothed outline of `perimeter_weights`: one cell thin or one cell stepped parts count as aligned.
- The 'velocity' slot value (tensor and FEM) is ONE float32 array (n_axes + 1, *cells): the components, then the
  flowing row (> 0.5 = fluid); one array so relaxed / Anderson stationary loops can mix it (`velocity_slot_parts`).
  `velocity_axes` (2 / 3) is what fluid_heat_fluid_velocity checks against the flow.
- Thermoelectric slot 'thermoelectric_flux' (FEMHeatMixin, element meshes; currents_heat_peltier): S J, one float32
  (d, n_elements) array. The Peltier load int S T_e J . grad w takes the element-mean T of the values BEFORE the solve
  (lagged: a stationary loop converges it, a transient step is explicit in it; phase change takes the step start), and
  goes into `solve(extra_load=)`, so held-face reactions include the Peltier flux. `temperature_gradient()` (element
  means) feeds heat_currents_seebeck. The thermoelectric_junction feature sums gradient_load(S T_e J, S J . grad T_e)
  over its facet dofs: the per-dof Peltier heat is int S J . grad(T phi_i), exact on P1 for a uniform current (no
  Thomson term leaks in from the elements beside it); its heat_flow is the reaction (meaningful on held dofs only).
  heat_fluid excludes the feature.
- Direct back ends of the 'linear' role (`CG_DIFFUSION_LINEAR_ROLE`, shared with potential and magnetic): cuDSS pays
  for long fixed-dt transients above ~1e5 dofs and coupled k(T) re-factors; a small 2D steady solve pays the cuDSS plan
  (and nvmath's first-use start) where host SuperLU takes ms (back_end 'scipy_splu' keeps it on the host).
- Solve method (`definition._with_heat_method` over `fem.diffusion.diffusion_solve_method`; thermal_noise:
  `_noise_method`): the repeat step mirrors `HeatPhysics.step` (transient steps on a kept factor, k(T) re-assembly,
  the steady radiation loop on `refresh_diagonal`, a coupled source on the same matrix). Phase change counts as
  `refactorizes` (its enthalpy Newton refreshes the capacity every round); time-dependent sources are evaluated at the
  step start t_n (b^n in the equation); the steady radiation title says Anderson when S2S runs. The noise steps name the
  heat window operator's run-time items through `_noise_operator_label`, so a new noise operator key (particle_noise:
  its selection's box) has no label the memory side can form: those items stay outside the steps.
- Unbounded quasi-static heat = outer grading (`MeshSpec.outer_dx` / `outer_ratio`: a held far face ~1e3 x the
  structure away on a few dozen cells); arithmetic-metric FV needs bounded neighbour ratios, so there is no rational
  infinite-element layer.
- Open: azimuthal_order != 0 and the thermal_noise study on triangles (refused by validation; would need an m^2 / r
  mass term with held axis dofs, resp. the reduced FEM operator, consistent capacity mass and em_modes weightings on
  triangles); multigrid pcg on P2 (its aggregation counts negative off-diagonals only, P2 stiffness has positive
  ones); 'cudss_mixed' unmeasured (kappa ~ (L / h)^2 x the k contrast; tetrahedra: also 'cudss' on sliver-rich gmsh
  meshes); a 3D heat_source of x, y allocates one window-sized float32 temporary (`DiffusionSystem.add_masked`).

## Thermal networks (`thermal_network.py`, `thermal_impedance.py`, `definition_thermal_network.py`)
- `ThermalSystem` is the one place that reads a heat solver's matrix from outside (free unknowns, unit-power loads,
  solves on the kept linear solver with its record put back): tensor and element solvers differ only there. A source's
  load vector is also its temperature read-out, which makes R symmetric; a new read-out (a maximum, a point) is not
  reciprocal and stays out of the exported network.
- K/W needs the device measure: ThermalSystem.ring_measure (elements assemble per radian, tensor cells hold the whole
  ring) x depth (planar only) x 2 per model mirror plane; 1 W covers a source and its images.
- Any new term of a heat operator that is lagged or nonsymmetric (as surface-to-surface radiation, convection) must be
  refused in `validate_network` and, for scripts, in `_refuse_nonlinear`.
- Reduced model of Z(t): its error is judged by the change of Z(t) itself, never by the residual or the response at the
  real frequencies (those average over time and read 1e-8 where Z(t) near the shortest time is off by 1e-4). The solves
  at the frequencies run on a solver of their own, in double precision.
- `ThermalSystem.capacity` is the consistent mass on elements and the cell volume on the tensor grid, latent heat left
  out; a new storage term of the heat equation belongs there and in `_validate_impedance`.

## Thermal noise (`thermal_noise.py`, features thermorefractive_noise / particle_noise, study thermal_noise)
- Method, operators, weightings and mirror / ghost handling: module docstring and the `_HarmonicDiffusionOperator`,
  `mode_pair_weighting` and `wall_ghost_cells` docstrings; heat's part in the study: the study description
  (`model/study_thermal_noise.py`); time / memory estimates: `definition._noise_time_estimate` /
  `_line_block_noise_estimate`.
- A 'line_block' shifted solver in mixed precision rejects very ill-conditioned shifts (low f on an insulated region:
  the static null mode); rejected shifts go through `spectral_densities` on a private SparseDirectSolver and are
  counted as rejected_shifts.
- statistics 'quantum' (thermorefractive_noise only; particle_noise is number statistics and the monitor refuses it):
  x coth x per frequency on the assembled psd in `solve_noise_monitor`, never in the operator (shared by the monitors;
  its shifts mix frequencies and axial samples). Every psd series takes it; variance, contribution / static variances
  and band_fraction (and the study's band warning) stay classical, since the zero-point part diverges in the f
  integral. The weight comes from `model.quantum_seam` imported inside `quantum_statistics_weight`, so classical runs
  never load open_sol.quantum.
- The elastic counterpart is the solid feature brillouin_scattering (mechanics sub file "Spontaneous Brillouin"): the
  same FDT route (the readout weight as the drive, one solve per frequency), but its psd is per sideband (two-sided;
  2 psd = the one-sided spectrum), thermal_noise's one-sided. They run in different studies on different physics and
  nothing combines them: no model gives a Rayleigh-Brillouin spectrum (the central entropy peak and the doublet
  together).

## Optimization study (`core.fv_adjoint.DiffusionDesignMixin`, features of `model.definition_diffusion_design`)
- HeatPhysics (2D tensor, steady) designs k_xx / k_yy; mean objectives report T (offset T0), p_norm the rise. Radiation
  and transient mode are refused (`_design_refusal`); validation refuses an enabled radiation feature, 3D, polar and
  m != 0. A k(T) or a coupling never reaches the adjoint: the study refuses couplings and state-dependent materials.
  Self-tests diffusion_adjoint_gradient, heat_topology_spreader (model selftests_diffusion_adjoint).

## Self-tests
- Heat cases are discrete FV identities: source-free 1D conduction is exact on any widths, a uniformly heated slab or
  parabola only on uniform widths (graded cases keep Q = 0, or polar Q = q0 / r_c^2), a cell-centred cosine is an
  eigenvector of the insulated operator. Constant-valued faces cannot impose a sloped boundary, so k_xy tests write a
  linear T into `system.unknown2d` after the solve, or check that a uniform box stays uniform.
- The phase-change front on triangles is covered by `examples/heat/stefan_melting_front_triangles`, not a self-test
  (heat_phase_change_fem_stefan runs tetrahedra, heat_phase_change_fem_box both meshes).
- Not covered by self-tests: illumination weightings, particle_noise, values of t on triangles.
