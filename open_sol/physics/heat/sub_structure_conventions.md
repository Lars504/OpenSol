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
- Transient steps on element meshes, gpu backend: `FEMHeatMixin.prepare` sets `system.device_steps`, and `step` asks
  `system.step_on_device(Q_ext, Q)` first (fem sub file, "Device step"); `False` = the host `solve`. Read the unknown
  through `system.host_values`, write it through `system.values`: a read through `values` costs an upload in the next
  step. `_record_probes` keeps every sample of such a run on the device, the host steps' too (a FieldProbe buffer lives
  where its first sample was), so `device_steps` may not change after the first step. The estimates switch on
  `definition._fem_steps_on_device`, the spec-level twin of the system's predicate: a combination leaving or joining the
  device step changes both.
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
- 3D tensor object surfaces: temperature holds `perimeter_mask` cells; heat_flux, convection (`add_perimeter_loss`,
  an `add_cell_loss` on the weighted cells, not `add_volumetric_loss`) and radiation read the `BoxValues` of
  `perimeter_flux_weights` on its box. A k = 0 neighbour is no wall: the surface is the object union's voxel faces
  wherever the neighbour is outside the selected objects (self-test heat_object_surfaces_3d).
- Radiation: Newton linearisation where T > 0, the secant slope c Ta^3 elsewhere; T <= 0 (or NaN) on a radiating
  cell / boundary raises (`check_radiating_temperature`) at every transient step and at steady convergence. The
  converged steady loop leaves the operator clean (no re-linearisation), so heat_balance runs with radiation.
- Surface-to-surface radiation (`surface_radiation.py`; one enclosure per solver, built at finalize from every feature):
  patches are host faces (tensor: owner = the solid window cell, `tensor_patches`; FEM: interface edges / faces as a
  Robin condition, `mesh_patches`, which needs a non-conducting medium since entity conditions act on both conducting
  sides). `Enclosure` reduces the radiosity to q = K sigma T^4 - b (dense, `MAX_PATCHES`); only K_ii 4 sigma T^3 goes
  in the operator (the exchange is lagged), so a steady solve iterates in the radiation loop (Anderson on the patch
  T, `SurfaceRadiation.linearise`) and a transient step linearises once at its start. A closed enclosure exchanges
  only: it anchors nothing (`definition._has_anchor`). Mirror planes are refused (no image patches).
- Phase change (`HeatPhysics._solve_phase_change`, tensor meshes, transient only): Newton on the enthalpy with the
  temperature recovered per cell, not the plain apparent-capacity chord (which cycles across the interval at large
  steps). The full Newton step cycles too once a step diffuses over several cells (cell Fourier number > 1): each step
  is halved until |F| decreases. An iterate sets C/dt (latent part), the phase cells' previous unknown to the iterate
  (`build_rhs(previous=)`) and -rho V (H_k - H_n) / dt in extra_rhs (`_phase_drive`), so heat_balance books the latent
  storage of the phase cells under losses. The first iterate of a step refreshes the whole C/dt
  (`_capacity_over_dt`, latent part via `_phase_capacity`), the later ones only the phase cells
  (`DiffusionSystem.refresh_cells`): the C/dt formula stands in `_capacity_over_dt` and in `heat_phase_start` /
  `heat_phase_linearise`, change both.
- Kernels and arrays of that loop: `phase_change.PhaseNewtonWork` (free phase cells as an index list, kept until they
  change; its `drive` must equal what extra_rhs holds for them, across steps too). A trial costs four launches and one
  host read. A solver whose linear solver adds rows beside A_solve overrides `_linear_residual` (heat_fluid's
  convection): the Newton then takes the norm of what it returns instead of forming A u - b in `heat_phase_residual`.
  `invert_phase_enthalpy` is the array form of the inversion in `heat_phase_trial_cells` (all cells iterate until the
  last settles; the kernel stops per cell) and what the element meshes run: change both. The run-time item
  `PHASE_NEWTON_ITEM` counts launches and arithmetic from the `_PHASE_*` constants of definition.py.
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
- The 'velocity' slot value (tensor and FEM) is ONE float32 array (n_axes + 1, *cells): the components, then the
  flowing row (> 0.5 = fluid); one array so relaxed / Anderson stationary loops can mix it (`velocity_slot_parts`).
  `velocity_axes` (2 / 3) is what fluid_heat_fluid_velocity checks against the flow.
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
- Not covered by self-tests: illumination weightings, particle_noise.
