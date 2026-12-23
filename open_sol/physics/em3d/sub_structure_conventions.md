# open_sol/physics/em3d — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first, incl. "3D models", and the core sub file's "3D
contracts"). em_fdtd_3d (B2) and em_fdfd_3d (eigensolver on tensor Yee and tetrahedral Nedelec meshes, driven
frequency_domain solve on tetrahedra only); 2D EM rules:
`open_sol/physics/em/sub_structure_conventions.md`.

## Engine (engine3d, kernels3d, boundaries3d)
- Layout, step order, edges, PEC, mirrors, Bloch and sector mechanics: `engine3d` header; coefficient, CPML (fused
  into `update_h_3d` / `update_e_3d`, no launch of its own), radius, wrap and precision rules: `kernels3d` header and
  preamble; CPML layers: `boundaries3d` (grading only through `axis_cpml_profile`, an axis view of the 2D
  `cpml_axis_profiles`). Shared 3D EM members: physics3d (`EM3DSlots`, `StaticEM3DContract`, `complex_cell_materials`,
  `check_pole`), `renderer3d.YeeRenderer3D`, `mode_ports3d.axis_permittivity` (E component -> MaterialGrid array),
  `boundaries3d.along`: reuse, never a local copy.
- Step graphs (gpu, `STEP_GRAPHS`; capture rules: root "Performance"): `advance` runs H (Yee + CPML per set +
  conformal faces) and E (Yee + CPML per set + the probe launch) through `_fixed_block`. Fields, psi, material_id,
  face_id and the 1D arrays are rewritten in place only; a new reassignable kernel argument joins the block's key. A
  change of what the blocks hold updates `definition._step_launches` (gpu: weight 1, no probe launches).
- Probes (gpu): FieldProbes are recorded at the end of the E block; a new eager E-side writer after it (source,
  pole, mirror row) joins `_probes_need_resample`.
- Materials: eps_r (= eps_zz), sigma_e, mu_r always; eps_xx / eps_yy / sigma_m only when a material sets them
  (`optional_material_schema`) or an electrostatics_em_pockels / solid_em_strain_optic_3d coupling writes them (eps_xx /
  eps_yy, `CouplingType.target_material_arrays`): never assume them (`engine.material_arrays`, `physics.permittivity_arrays`,
  `axis_permittivity`). The uint16 index (`material_index3d` header: re-quantisation of > 65534 values, error in
  `engine.quantisation_errors`, ~10 full-grid passes per continuous array per material change) is rebuilt only at
  finalize and after a material change (dirty flag in `step`).
- Parked material arrays (model path, gpu): when nothing rewrites them during the run (`definition.
  _parked_material_arrays`: no coupling into the physics, every em material property constant or x / y / z of the
  parameters, no other physics on the mesh registering the name) the first index build parks them on the host
  (`MaterialGrid.park`) and only then allocates the fields (`Fields3D(allocate=False)`): the build peak never holds
  both (~12-24 B per cell less). Readers take `MaterialGrid.device_array(name, index)` (renderer eps_r window,
  harmonic energy per x-slab part (`harmonic3d.ENERGY_CHUNK_CELLS`, it runs at the run peak), state()['eps_r']), mode
  ports upload their layer plane, a rebuild reads parked arrays chunk by chunk (`engine3d._UploadedChunks`:
  material_index3d reads inputs only as `array[chunk]`, keep it so; at most two chunks alive, the estimate's term).
  A new reader of a MaterialGrid array of this engine goes through those, or the rule must exclude its case;
  `PhysicsType.parked_material_arrays` makes meshing leave the arrays to this type's estimate.
- E coefficients are computed per step in the kernels (PEC = the last id, eps -1; subpixel faces via
  `_face_args`): a new consumer (TFSF, mode source, dipole weight; the pole corrections in their kernel) calls
  `face_coefficients` / `engine.face_cb_into` (host: `kernels3d.pec_face_values`), never stores per-cell arrays or its
  own face mean. An
  H-side consumer reads table_mu and table_sigma_m alike (`edge_coefficients`).
- Bloch k != 0: only monitors read the imaginary set (j ph F_im, `em.monitors._field_sets`); probes, renderer,
  state() and couplings read the real set; q_accum and the TFSF plane wave raise; mode ports solve the Bloch mode of
  the port plane (`mode_ports3d.port_boundary`; the source drives the real set; the monitor's unconjugated overlaps
  test with the -k_t partner mode of equal beta, `solve_port_modes(reverse_bloch=True)`: twice the mode solves and
  kept host modes, not in its memory estimate). A centre mean of cell 0 on a phased
  axis needs its wrapped lo face x e^{+j k L} (as DFTPlane3D, harmonic3d), else ~10 % off. Gaps: oblique 3D TFSF, a
  Bloch mode-source model run. Self-tests `selftests_bloch3d`.
- Mirrors: results unfold (root "Arrays, coordinates"): mode ports map them onto cross-section mirrors, flux planes /
  boxes x `monitors3d.mirror_factor`, far field by images (`NearToFar3D(mirrors=)`; mirrors on both faces of an axis
  or a periodic axis raise), a TFSF box face on a mirror only when the incident wave is even about it
  (`core.mirror.plane_wave_mirror_issue`). Half vs full runs agree to float32 round-off only: compare mid-pulse
  snapshots, not fields after the pulse left (`selftests_mirror3d`).
- Poles: the region box rule of `_pole_region` (one cell lo-side, a periodic axis from cell 0 spans the axis) is
  shared by `deposit_pole_work` and `definition._pole_box_cells` (the estimate): change them together. A box stores
  only the pole states (+ face work while accumulating) and a uint8 membership box one row longer per axis: the
  face weights (`kernels3d.pole_face_weights`) and cb are computed in `pole_drive_3d` / `pole_correct_3d` (one launch
  per pole and field set; checked against the stored path by em3d_pole_kernels, the only Lorentz case).
- Losses: q_accum and the last window live on the loss box `engine.q_box` (ohmic box union pole windows union the box
  of two-photon media, grown never
  shrunk by `_fit_q_box`, which every rebuild, enable and add_pole call); the last window is a host (pinned) copy
  filled asynchronously per window reset, read only through `host_last_q_accum` (the event wait), as the 2D engines.
  Readers go through `q_selection` / `q_grid` (full-grid copies: state()['q_accum'], take_absorbed_power), never
  index q_accum by grid slices; a new writer stays inside q_box. sigma_m loss is not
  counted.
- Backends (core sub file "Kernel twins"): every array from `engine.xp`; numba twins only for update_h / update_e /
  ohmic_loss (CPU case em3d_kernels_numba). The cases of `selftests_backend.PARITY_ONLY_CASES` run only inside
  em3d_fdtd_cpu_gpu / _media / _mirrors (both backends, each graded by its own check), not under their own names. The numpy twins cache coefficients by input identity
  (`kernels3d._host_cached`): a new writer of material_id / tables / face_id must also replace the tables, as
  `rebuild_materials` does.
- half_storage (`kernels3d` header, `engine.set_field_scale`, `physics3d.HALF_STORAGE_PEAK`): a new field reader
  converts with `engine.field_scale(component)`, a new writer in physical units refuses (`_require_single`); psi,
  poles, q_accum and DFT stay float32 / complex.

## Cylindrical sectors (engine3d, kernels3d, selftests_cylindrical3d)
- Polar `Domain3D` (scripts only; mechanics, faces and the r_hi CPML approximation: `engine3d` header,
  `_check_cylindrical`). A new curl kernel takes the radial factor arrays (`engine._radial_h` / `_radial_e`; ones on
  Cartesian grids), never a Cartesian-only shortcut; a feature placed by Cartesian widths calls `_require_cartesian`
  (grep it for the refused list). Self-test em3d_cylindrical_sector_cavity.

## Subpixel smoothing (subpixel_smoothing3d, geometry in model/subpixel_geometry)
- Refreshed by every `rebuild_materials` from the current tables; E consumers take it through `_face_args` (Engine
  bullet on E coefficients); mode ports through `mode_ports3d._smoothing_deltas`. Only the uint16 face index stays on
  the device: the geometry is a host copy (`SubpixelSmoothing3D.geometry`, numpy) uploaded one face kind per refresh
  (estimate: `model.subpixel_geometry._memory_estimate_3d`). Not smoothed: TFSF background, the
  stability check, sigma_e / mu / pole membership. Self-test: em3d part of `subpixel_smoothing_cpu_gpu`.
- em_fdfd_3d averages eps + chi(omega_t) of the undamped poles (`fdfd3d.smoothing_deltas`, `em.undamped_poles`), the
  time-domain engine the background only.

## Conformal PEC (conformal_pec3d, kernels3d conformal_h_3d)
- Method and stability floor: `conformal_pec3d` header; wiring: `physics3d.add_conformal_pec_region` (staircase
  cells at once) and `_apply_conformal_pec` (once at finalize). The floor and the eigenvalue check scale by eps margin
  (min eps component - pole term) x mu_r of the box cells (`_conformal_stability_cells`, built once: later material
  changes do not rebuild it); the check ignores mixed staircase / conformal contacts. At the default courant 0.99 ~70 % of cut faces are floored (TM101 9.5e-3 vs
  staircase 5.2e-2): full accuracy needs a smaller courant (`_conformal_pec_note`). numpy twin, no numba; memory:
  `boundary_locator.conformal_memory_estimate`. Self-test em3d_conformal_pec_cavity.

## Frequency-domain eigensolver em_fdfd_3d (operators3d, fdfd3d, fem3d, definition_fdfd3d)
- em_fdfd_3d reuses em_fdtd_3d's grid, faces, mirrors, PEC face rule and material vocabulary (fdfd3d /
  definition_fdfd3d import them from kernels3d / definition): a change of an FDTD rule changes the eigensolver too;
  ring-down and FDFD eigenvalues agree through asin(dt omega / 2) / (pi dt) (em3d_fdfd_vs_fdtd). Any 3D host
  curl-curl (conformal check, tests) goes through `operators3d`, never a private assembly.
- Feature applies shared with em_fdtd_3d (`_apply_pec`, `write_dispersive_regions_3d`) branch on
  `ctx.domain.grid_kind`: a shared apply handles 'tensor' and 'tetrahedra' (em_fdfd_3d on tetrahedra =
  `fem_solver3d.FEMResonancePhysics3D` around `fem3d.FEMPhysics3D`).
- Zero-thickness sheets (geometry kind 'sheet', `TetrahedronMesh.sheets`, fem sub file "Sheets"): PEC sheets come
  from the mesh, not from a feature: `FEMPhysics3D._pinned` (the one place eigen and driven assemblies gather fixed
  dofs) adds `fem.sheets3d.sheet_dofs(dofs)`. A new sheet kind (impedance / resistive, lumped port) reads its faces
  by kind from the mesh (`sheet_face_ids` / `TetrahedronMesh.sheets[label]`) and enters as a DrivenBoundaryTerm3D
  on those faces (interior faces: both sides' elements touch them; resistive and lumped-port sheets:
  fem_surface_terms3d), never by pinning in a feature apply. Sheets exist only on tetrahedra (gmsh, or builtin with
  node planes on them; validate refuses them elsewhere), so the tensor em_fdfd_3d / em_fdtd_3d never see them.
- Self-tests `selftests_fdfd3d` / `selftests_fem3d`: model runs on the gpu with cudss_mixed; keep heavy cases and
  examples off the cpu (host SuperLU takes minutes there).
- Optomechanics: em_fdfd_3d is the optical physics of an optomechanics study only when an optomechanical_coupling
  names it (`_optomechanics_issues`; not quantum_noise: no cavity_drive / quantum features), eigen-solving
  n_optical_resonances (`_arnoldi_sizes` reads it). mechanics/optomechanics_3d reads the solved resonance itself
  (mechanics sub file "Optomechanical g0"): `FDFDPhysics3D.cell_permittivities()` is its staircase eps / PEC view.
- Device memory of a solve is solve_resonances' (em sub file "FDFD", eigenfrequency): the estimators book it through
  `resonance_search_items` with the storage the solve picks (`definition_fdfd3d._polished_search`, the memory items
  and the time recipe alike: an LDL^T without Bloch phase that is mixed, or double with a cpml face, is polished:
  on the tensor grid the filter's D v block; tetrahedra: lower triangles of a symmetric search, no D v; the basis
  stays complex128 either way, `_single_basis`: squared Cayley, em sub file),
  so a change of what fdfd3d / fem3d pass to it (symmetrizer, symmetric, a sparse mass) changes both estimators.
  Nothing else of em_fdfd_3d lives on the device: the tensor resonance fields (`FDFDPhysics3D.fields`, complex64) are
  host numpy on either backend, and `renderer_fdfd3d` does its math on the host per read window / plane and uploads
  the float32 result (tetrahedra likewise, `renderer_fem3d`). A new reader of them works on the host or uploads per
  read, never a kept device copy. Its MaterialGrid arrays are parked on the host at create (tensor grids, gpu model
  path: `definition_fdfd3d._parked_material_arrays`, the shared rule minus arrays whose state field a material
  expression or field_transfer reads): the assembly reads them through `to_host`, the renderer's eps_r window and
  `StaticEM3DContract.state()` (`em.materials.material_state`) through `device_array`; a new reader does too.
- Cost: direct factor time ~ n^2; host SuperLU > 10 min at ~1e5 unknowns, gpu cudss_mixed ~1 s at 2.2e5. Study
  convergence by perturbing downward (thinner PML, coarser cells), never by larger grids.
- Band diagrams: a parameter sweep over bloch_k<axis> (fresh factor per k). The Bloch period is the meshed one and a
  uniform mesh has ceil(size / dx) cells: make the period whole cells. Bands above the light line are leaky.
- Mirror sectors of a sphere (centre on the window corner): m_z (E azimuthal about z) is antisymmetric about x = 0,
  y = 0, symmetric about z = 0; p_z symmetric about x / y, antisymmetric about z.
- Open: conformal PEC, periodic gmsh meshes (Nedelec pairs need equal node order), no self-test of a
  resonance_table region; uncalibrated: the size rule `vector_3d_size_issue` (also for MUMPS / PARDISO),
  `NEDELEC_SUPERLU_SLOW_BYTES` and the tetrahedral run time (eigen and driven).

## Driven solve on tetrahedra (fem_driven_terms3d, fem_driven3d, fem3d, fem_solver3d)
- Host SuperLU factors the equilibrated driven operator (`scale_superlu`, booked in `_driven_memory_estimate`): the
  port border rows carry other units, and unscaled its 0.1 pivot threshold silently returned garbage (SHG guide on a
  mirror-symmetric mesh: residual 3e12, scipy spsolve 1e-12). Every direct solve's column residual is checked
  (`DIRECT_RESIDUAL_RTOL`, RuntimeError), so an unstable pivot sequence fails loudly (model_check overrides a finite
  residual, never a non-finite one).
- Overrides (core.model_check): the driven terms read `fem.model_check` (set by `FEMResonancePhysics3D`); a check that
  validation already judged gets `boundaries3d.judged_check(domain)` from the feature's apply as `model_check`, so it
  raises like the domain's but does not report the overridden refusal twice.
- Run time of a direct Nedelec factor (driven and eigen): `definition_fdfd3d._nedelec_factor_work`, at the matrix's own
  rows (cuDSS) or the counted fill of the built mesh (host); the Yee-equivalent unknowns serve only without a built
  mesh and for nedelec_krylov. `nedelec_unknowns` counts before the PEC and conductor-wall dofs leave: an upper bound.
- Contract for ports / impedances: `fem_driven_terms3d.DrivenBoundaryTerm3D` (system, call order, power waves, S
  convention: its module header). A term works on the FULL Nedelec numbering of `fem.dofs`; the core alone restricts
  (pinned rows dropped, Bloch P^H B P / P^H f), so a term never pins dofs nor sees the free numbering. Its prepare reads
  materials only through `FEMPhysics3D.element_materials(omega)` (the model path's callable re-reads the MaterialGrid:
  thermo-optic changes reach the ports), never `domain.materials`. `matrix` B must be complex symmetric unless the
  term sets `symmetric = False` (the factor then is a general LU); any nonzero pattern is fine (summed with
  `pattern_sum`, every entry kept, so a value-free pattern keeps the cuDSS plan across frequencies).
- Hook: a feature apply of another module calls `solver.add_boundary_term(term)` (FEMResonancePhysics3D; scripts
  `FEMPhysics3D.add_boundary_term`); labels are unique among terms AND volume sources (both name result columns),
  checked at add and again at finalize (`driven_labels`). Term order = S row / column order. Such a feature lists
  `grids=(TETRAHEDRON_MESH,)` on em_fdfd_3d, warns outside frequency_domain like `_driven_feature_study_issues`, and
  books its own memory (port data, extra columns beyond the one `_driven_columns` counts per source feature).
- Iterative option: a 'linear' node of type nedelec_krylov (opt-in on DRIVEN_LINEAR_ROLE) replaces the factor by
  p-multigrid GMRES (solvers sub file "nedelec_krylov"); `_create` must not treat it as a SparseDirectSolver (no
  fallback hooks), the driven memory estimate books its coarse factor and Krylov work, the size rule its coarse
  factor (`_krylov_issues`), and the direct size rule's text points to it for quadratic models. Its coarse level
  keeps the PML shell at degree 2 (`FEMPhysics3D._krylov_preconditioner`: identity columns for the dofs no window
  element reaches), so the coarse factor grows with the shell (`pml_shell_fraction` in the estimates).
- Solve methods: the driven one (`_driven_method`: em's `driven_direct_method`, its factorise / solve swapped for
  `solve_steps.nedelec_krylov_steps` with nedelec_krylov) and the resonance search (`_resonance_method`, tensor and
  tetrahedra alike: both call solve_resonances on the squared Cayley map) are fed by the estimators with the labels
  they book. Factor lifetimes follow `FEMPhysics3D._kept_factors` (cuDSS / MUMPS / PARDISO kept across wavelengths,
  SuperLU per solve); the Krylov items are sorted by nedelec_krylov's label constants. Boundary-term features book
  their own memory, which no physics step can name (from_items checks the physics' own items).
- Optional hooks: a term's `bloch_k(fem, omega)` (the Bloch wave vector it needs at omega: `solve_driven` calls
  `FEMPhysics3D.set_bloch_k` with it before anything is prepared or assembled, re-phasing the kept dof pairs; terms
  disagreeing raise; terms read the current one as `fem.bloch_k`), a term's `claimed_dofs(fem)` (dofs PEC elements
  touch that must stay free: interior ports; removed from the PEC-element pinning only) and `DrivenMonitor3D` outputs attached by `add_driven_monitor` (record(fem,
  solve) after each driven solve: far fields).
- `wave_amplitudes(omega, e, excitation)`: `excitation` is this term's driven index in that column (subtract the unit
  incident wave there) or None (another term or the volume sources drive it). Loads and amplitudes must be stateless
  between columns: all columns of a frequency are built first, then solved on one factor.
- Columns: 'sources' (sum of every volume source, FDTD amplitude sign, `fem_driven3d` header) first, then each
  excitation; S from the excitation columns only. The shown field (renderer, snapshots) is column 0;
  `show_driven_column` picks another (scripts). Per-frequency records (`driven_records`: S, source powers, outgoing
  waves of the sources column, `term.result` extras) feed feature results sorted by wavelength;
  `scattering_results()` gives ScatteringResult3D ascending in frequency (Touchstone order).
- Factor: one per frequency through the 'linear' role (`DRIVEN_LINEAR_ROLE`, frequency_domain only, Automatic
  cudss_mixed on the gpu), `factorize_host(symmetric_known=)` on the canonical operator; a cuDSS / MUMPS / PARDISO
  factor is kept in `FEMPhysics3D._kept_factors` and refactorised in place at the next frequency (`release()` frees
  it); all columns go through one `solve_host_block` (solvers sub file "sparse_direct"). The driven system is
  assembled per omega without the eigen extras (`driven_system`); `omega` stays the eigen target. symmetric_known
  makes every cuDSS refresh the fused one: the estimate passes `kept_cudss_items(symmetric_known=)` with the same
  flag. Open: `nedelec_unknowns` counts the dofs before PEC / surface_impedance conductor elements leave (the mesh
  estimate counts elements per material, not per object): fem_lossy_waveguide_walls_3d books ~2.9x its unknowns.
- Reduced sweep (frequency_domain sweep_method 'reduced'; `FEMPhysics3D.start_reduced` / `finish_reduced`): S(omega)
  is assembled exactly at every wavelength (ports prepared and `matrix(omega)` called per frequency: their modes
  change), then all columns are tried on the residual-checked basis (solvers sub file "reduced_basis"); a miss
  factorises and adds every column. Strictly in sweep order: wave ports track mode order and phase from the previous
  frequency, so out-of-order snapshots (band-edge seeds) would change the S phases (tried, dropped). The basis lives on
  the free numbering: a change of the free dofs mid-sweep raises (fixed materials: the study refuses couplings that
  read the harmonic field).
- Low-rank terms (`low_rank` -> (U, D), or (U, D, V) for B = U D V^T on a term with `symmetric = False`:
  periodic ports, V = conj(U); fem_driven_terms3d header): the core borders the factored matrix with r
  unknowns (fem_driven3d header: chosen over Woodbury, which fails where the port-closed cavity A is singular); the
  border rows are dropped from the solution, `info['border_rank']` counts them, the reduced sweep applies U D U^T as a
  product, nedelec_krylov keeps the r border unknowns in its coarse space (identity columns appended to the degree-1
  prolongation: `FEMPhysics3D._krylov_preconditioner`). A term with low_rank never has matrix() called; the eigen path
  refuses a passive one (`_with_passive_terms`). Warnings: terms / monitors return new texts from
  `take_warnings()`; solve_harmonic appends them to runtime_warnings prefixed with the wavelength (the study logs each
  frequency's), the size-rule warning once per run.
- Mesh refinement 'adaptive' (gmsh tetrahedra; model sub file "Mesh refinement levels"): `error_indicator` =
  `fem_indicator3d` (explicit residual estimator, choice and formulas in its header) over every column of the last
  driven frequency (each column an equal share of the raw eta^2 sum, never a unit total: study_adaptation reports
  the sum as indicator_total; volume currents and point dipoles (their discrete
  representer: fem_indicator3d header) enter the sources column's residual) or the shown resonance; PML shell and
  PEC elements get 0. A new volume source kind adds its J to `error_indicator`'s currents. Its closed-form curl curl / div of the degree-2 basis follow the
  `fem.elements3d` local order: a change of that order changes `_local_triples` too. `order` (the Nedelec degree)
  sizes the next level; `scattering_results` feeds the delta_s stop (solver_hooks.ScatteringSolver).
- The Yee em_fdfd_3d stays eigen-only: validation refuses frequency_domain on a tensor mesh, so FDFDPhysics3D needs no
  HarmonicSolver hook. Not built: an affine / pencil split of S(omega) (window K and M are affine in eps(omega) but the
  PML shell and port blocks are not; the reduced sweep reassembles instead), field probes / flux of the driven field,
  conformal PEC.
- Absorbed power (fem_absorption3d header): every driven solve integrates the losses of all its columns
  (`FEMResonancePhysics3D._note_absorption`: electric -Im eps_r, magnetic Im(1 / mu_r), and the losses boundary terms
  book through `DrivenBoundaryTerm3D.element_losses`, today SurfaceImpedance3D) with the assembly's own
  `nedelec_blocks_3d` blocks at its rule degree, over window non-PEC elements only (PML shell loss = out-flow). Keep
  them the same blocks: the em_power_balance record checks the element sum against Im(x^H (K - k0^2 M) x) / (2
  omega mu0) (DrivenChannel3D.sources_balance), exact to round-off only while both integrate alike (a new volume
  coefficient or envelope term in `_assemble` must reach `element_losses` too). Density = power / affine volume (the
  tetrahedral heat FEM integrates per-element Q over affine elements). take_absorbed_power / the absorbed_power
  output read the shown driven column (a shown harmonic or mixing channel keeps the pump column's; a resonance:
  None); snapshots carry it (`solution_state['absorbed']`). Under a beam envelope the magnetic loss raises (it needs
  the envelope curl). A new passive term that dissipates inside the model overrides element_losses; ports must not
  (their power leaves: the balance counts them by Im(e^H B e)).
- Coupled wavelength scan (em_heat_joule / photogeneration readers in frequency_domain): the settable `omega`
  marks the solver and `step()` re-solves when omega or the materials changed; `state_revision` counts shown-field
  changes for coupling_term. Validation refuses absorbed-power readers on a tensor mesh or outside frequency_domain
  (`_absorbed_power_reader_issues`); drift_diffusion is 2D, so 3D photogeneration from em_fdfd_3d is refused by
  dimensions (not built).
- Self-tests `selftests_fem_driven3d` (reciprocity with a probe term, Bloch S(k) = S(-k)^T, reduced vs direct sweep; the
  gpu model current box vs the analytic field and power; the point dipole: em3d_fem_far_field_model), example em/fem_dipole_driven_3d.
  `selftests_fem_absorption3d`: projected constant field vs the closed-form loss, the balance in a closed impedance-
  walled box and a PML box, and the em_fdfd_3d -> heat chain on one tetrahedra mesh.

## Full permittivity tensors on tetrahedra (fem_tensor3d)
- One convention for every EM type: symmetric `eps_xy` / `eps_xz` / `eps_yz` plus the gyration vector, D = eps E + j E
  x g for exp(+j omega t) (eps_xy = +j g_z, eps_yz = +j g_x, eps_zx = +j g_y; fem_tensor3d header). em_fdtd_3d reads
  the same eps_* names (next section) and no gyration (validation refuses the names there); the shear Params are one
  object for both types (`definition_tensor3d.SHEAR_PARAMS`).
- The off-diagonal terms live BESIDE the diagonal `element_materials` (`FEMPhysics3D.element_tensors(omega)` ->
  `TensorMaterials3D` or None, only the elements that have any; the MaterialGrid arrays `TENSOR_ARRAYS` exist only when
  a material sets them) and are not in `MATERIAL_ARRAYS` / `permittivity_arrays`. So every reader of
  `element_materials` that uses eps must add them or refuse: added in the assembly (window, PML shell, curved,
  envelope), element_losses, the error indicator, the renderer's w_e, and for the entry between the in-plane axes of a
  wave port in its mode solve (`in_plane_shear` -> `FEMModeMaterials.eps_xy`, drawn and coupled); refused by
  `refuse_tensor_face` (periodic port and far-field faces; a wave port, `normal_axis=`, for the entries holding its
  normal and any gyration), DesignSystems3D (any gyration; off-diagonals on design elements),
  optomechanics_3d (`nedelec_overlap`), mirror planes that are no symmetry of the tensor (`mirror_refusal`: g is an
  axial vector) and the Yee grid (fdfd3d `_assemble`).
- A gyration makes `FEMSystem3D.symmetric` False like a Bloch phase: general LU, no polish, no adjoint; estimates
  through `_gyrotropic(context)`. Never test reciprocity of S there: S(g) = S(-g)^T. New code assuming A^T = A reads
  `system.symmetric`, not the boundary conditions.
- `TensorMaterials3D.added` returns a NEW mass array: the energy blocks W may be a view of the diagonal ones.
- Couplings write the diagonal arrays; only solid_em_strain_optic_3d adds off-diagonal changes, through the
  `SHEAR_SHIFT_SLOTS` of `inject_source`. They are kept apart from the materials' own (`TensorMaterials3D.coupled`;
  `drawn_names` / `drawn` leave them out): a mirror plane mirrors the strain too, so `mirror_refusal` looks at the drawn
  entries only, and `refuse_tensor_face` warns for small coupled ones, refuses above `COUPLED_FACE_LIMIT`. They belong
  to `solution_state`. The off-diagonal terms carry no dispersion. Complex off-diagonal values exist only at
  script level (`FEMMaterial3D.eps_off_diagonal` / `gyration`, `tensor_materials`): material arrays are real, their loss
  is sigma_e.
- Self-tests `selftests_fem_tensor3d`: blocks vs direct quadrature, plane waves vs the 2 x 2 closed form, losses and
  indicator, crystal entry and refusals.

## Off-diagonal permittivity on the Yee grid (tensor_update3d, definition_tensor3d)
- `FDTDEngine3D.tensor_update` (`TensorUpdate3D`, None without a cell with |eps_ij| > `ROUND_OFF_SHEAR`: no array, no
  launch) adds the off-diagonal part of E right after the unchanged diagonal E update, on the bounding box of its cells
  plus one lower cell per axis. Operator, proof, time-step bound and layer estimate: tensor_update3d header.
- Two kinds of entries: drawn ones (material arrays) and coupled ones (`EMPhysics3D.coupled_shear` ->
  `engine.coupled_shear`, written by solid_em_strain_optic_3d through `SHEAR_SHIFT_SLOTS`). Coupled entries never switch
  the diagonal averaging of a face (no `d_f` there), are mirrored at mirror planes and count as 0 in and beside cells
  that cannot hold them (`uncoupled_cells`: poles, sigma_e, nonlinear and gain media); the coupling judges what is left
  out. All of them below `COUPLED_ROUND_OFF`: no tensor update, the run is the diagonal one bit by bit. A new per-cell E
  term belongs in `uncoupled_cells`, a new global restriction in `coupled_shear_obstacle` and its spec twin
  `definition_tensor3d.coupled_shear_obstacles`.
- Everything that adds to D (a current, a curl correction) must go through the same operator: `F` of the update holds
  the curl and the CPML psi only. DipoleSource3D adds its `TensorUpdate3D.column`, ModeSource3D turns its incident E
  planes (`_turn_electric`, the in-plane part); pole and sigma terms, TFSF and beam corrections do not, so they are
  refused in or beside tensor cells. A new source or loss term does one of the two.
- The object is rebuilt with every `rebuild_materials` (new tables, the row and scratch arrays reused on an equal box):
  the E step graph and the host caches are keyed on it, never write its tables in place.
- The shear arrays are in neither `MATERIAL_ARRAYS` nor `permittivity_arrays` (couplings write the diagonal arrays, the
  strain-optic one also `coupled_shear`); they park like the others. A reader of the
  engine's eps tables sees the diagonal only.
- F reads psi AFTER update_e_3d stepped it and must stay the exact curl of that kernel (same wraps, same signs): change
  both together. The stability rule is the smallest principal value x mu_r; dt is never lowered silently.
- Waves of plane / beam sources and far fields know diagonal media: `refuse_tensor_faces` (overridable) judges their
  planes at every material refresh; `EMPhysics3D.far_field_surfaces` lists the far-field boxes for it.
- Mode ports (`solve_port_modes`, ModeSource3D, ModeMonitor3D, port sweep) take drawn entries between the two in-plane
  axes: `TensorUpdate3D.layer_coupling` hands the mode operator the very matrix of the time step in that layer
  (`CrossSectionMaterials.in_plane`), so a change of the 3D averages must change it too or the port reflects. Entries
  holding the port normal are refused: the mode problem is then linear in beta (first order in E_t and H_t) and the
  backward mode is no mirror image of the forward one, which source, monitor and S-parameter formulas all assume.
  Coupled entries stay out of the port modes (a warning, a refusal above `COUPLED_FACE_LIMIT`).
- Faces that touch a tensor cell average 1 / eps, all others eps (or the subpixel value): a vanishing off-diagonal entry
  in one of two different materials therefore changes their interface face at second order in the cell size.
- Self-tests `selftests_tensor3d`, ports `selftests_tensor_ports3d`, strain
  `coupling/selftests_strain_optic_fdtd3d` (CPU only: the kernels have no GPU case).

## Periodic ports on tetrahedra (fem_floquet_ports3d, definition_fem_floquet3d)
- Formulation (harmonics, admittances, B = U D conj(U)^T, loads, power-wave scale, energy identity): the
  `fem_floquet_ports3d` header. The unconjugated Galerkin product of two Bloch harmonics vanishes, so the port is the
  first low-rank term with V != U: the factor is a general LU even at normal incidence (a real-basis rewrite of the
  k_t = 0 case would restore LDL^T; not built), and the estimate (`_driven_memory_estimate`) books it nonsymmetric.
- Incidence angle per frequency: the incident port's `bloch_k` hook sets k_t = k0 n sin(theta) (cos phi, sin phi) of
  its own medium at every omega (COMSOL-like fixed angle over a sweep); role incident_fixed_k / a script port without
  angles keeps the physics' bloch_k instead (the angle then follows the wavelength). Several terms needing different k
  raise. set_bloch_k caches the periodic dof partners on the FEMPhysics3D (mesh work once).
- Every port has two excitations (s, p of its (0, 0) order), so `s_parameters` lists the 4 x 4 zero-order
  polarisation matrix of two ports; the receiving port's columns are solved too (cheap: one factor). Higher orders
  come from the port as a `DrivenMonitor3D` (`record` after each solve, `records[omega]`): wave_amplitudes cannot
  tell which column it reads. Scripts call `port.record(fem, solve)` themselves.
- The order set is recomputed per frequency (propagating range + `evanescent_orders` rows each side), so the border
  rank, and with it the bordered pattern, can change inside a sweep (a kept factor then meets a new pattern;
  untested). Orders
  outside the set see the natural (PMC-like) condition: keep the port where they have decayed. A grazing order
  (Rayleigh anomaly, |kz| < 1e-6 k) raises: shift the wavelength.
- Refused at build (and twinned in validate where the spec allows): x / y not both periodic, port face not pmc or not
  meshed to the window (PML shell), curved port faces, port area != Lx Ly, a PEC port medium. Refused unless
  model_check overrides: a non-uniform or anisotropic port medium (then `fem_driven_terms3d.surface_medium`: the one
  covering the most of the face, mean of an anisotropic eps) or one lossier than SMALL_LOSS (up to it the port warns);
  the port waves use the real parts.
  Two incident ports: validate error (scripts: only differing k raise); a second pmc z face without a port
  warns (it mirrors the transmitted orders). The beam envelope, harmonic generation (no `harmonic_twin`) and
  nedelec_krylov are refused through their existing Bloch / term refusals.
- Results ('xy' per port vs wavelength): efficiencies per order and outgoing polarisation, complex power waves,
  directions, total / loss; loss sums every periodic port's records, so a PML z face shows its transmission as loss.
  Phases refer to the port plane and x, y from the model origin. Touchstone impedances: 1 / Re Y of the (0, 0) order
  per polarisation (NaN when it decays).
- Memory: port border U, V and their restricted / bordered copies, the dense harmonic vectors, face geometry and the
  chunk temporaries (`definition_fem_floquet3d._memory_estimate`, orders at the shortest wavelength and the largest
  index of the model). Not booked in the time recipe: the per-frequency harmonic-vector build (dense, port dofs x 2 x
  orders).
- Open: no Bloch-periodic gmsh meshes (builtin Kuhn mesh only, as the eigen path), no port waves of anisotropic / lossy
  media, no oblique cells (rectangular lattices only), no order-resolved Touchstone export.
- Self-tests `selftests_fem_floquet3d` (interface at oblique incidence and slab at normal incidence vs the
  transmission-line / Fresnel S, power balance, refusals; binary grating energy balance for s / p / Jones, order sets
  and directions from the grating equation, loss through a lossy layer; model-level slab with efficiency and loss series).

## Wave ports on tetrahedra (fem_ports3d, definition_fem_ports3d; surface infrastructure fem.nedelec_faces3d)
- Formulation, normalisation, phase, reference shift and impedances: `fem_ports3d` header; face sets, traces and the
  exact 2D <-> 3D dof map: fem sub file "Nedelec surface terms". A port is an outer face (or a rectangle on it) whose
  bc is pmc: the port operator replaces that natural condition (a pec face would pin the port dofs, a cpml one absorb
  them). Interior ports sit on a mesh plane with a PEC block behind every port triangle: the port returns its plane
  dofs off the 2D walls from `claimed_dofs`, which fem3d `_pinned` removes from the PEC-element pinning only (walls,
  sheets and the PML outer side still pin), so the plane becomes a natural boundary of the active region; an open
  back or a plane the mesh does not follow (face area != port area) is refused. A port inside the field without a
  block would need a mode source, not a boundary condition (not built).
- Direction: fem_modes' modes travel +d; the formulas use the solver's e_t and d x h_t on both sides (a backward mode
  flips H_t and the inward normal together), so nothing branches on the side: a shorted guide gives |S11| = 1 from
  either side (em3d_fem_wave_port_short). Never flip h or beta per side.
- 2D walls: port_boundary_config maps the 3D faces the port reaches (pec, pmc, cpml = a 2D ring that must cover the
  whole shell: the stretches are then identical because fem_modes.pml_ring and fem3d.pml_shell_3d grade with the same
  width / npml rule); an outline inside the domain is a PEC wall (put it on conductors), so is one on a PML window
  plane (refused unless model_check overrides); partial rings are refused, mirror / periodic faces at the port are
  refused (open: mirror factors of the half port). The validate twins (`_wall_issues`, `_rectangle_issues`) mirror these and the mesh rule: rectangles only
  on builtin non-swept meshes with sides on node planes (gmsh and swept meshes: whole_face with conductor objects).
- B (dense on the port dofs, rank n_modes) goes to the core as `low_rank` (U = [u_m] CSC on the port dofs, pattern
  fixed per mesh: cuDSS plan reuse; D = j omega mu0 / N_m), which borders the system (fem_driven3d header): no dense
  block, no port size cap; `matrix` returns None. The memory estimate counts the border from face area / h_max^2.
- Normalisation: power waves for propagating modes (Re P = 1 W, real modes: N = 2, S = S^T and power balance are exact
  in the linear algebra: em3d_fem_wave_port_guide pins both to 1e-8), unconjugated |N| / 2 = 1 for evanescent ones
  (their S entries are field amplitudes, not power waves; an evanescent mode's N is imaginary, so S with evanescent
  modes is not symmetric). `_port_mode` cross-checks N from the 2D fields against -u^T t from the 3D trace
  (CONSISTENCY_RTOL): a failure means the dof map or the face quadrature changed.
- Mode identity across frequencies: the first frequency ranks by descending Re beta^2 (fem_modes) with the
  deterministic phase rule; later ones solve TRACK_EXTRA_MODES more candidates, match them to the previous modes by
  the normalised field overlap (Hungarian, `_track`) and keep sign / phase continuity (unless an impedance line fixes
  the phase), warning on low overlaps and degenerate pairs (overlap or beta^2 split; `WavePort3D.warnings`, the
  result's warnings extra). Tracking follows the study's solve order: unsorted wavelength lists track across jumps; a
  PEC layout change (material sweep) restarts it. Exact degeneracy (symmetric cross-sections) still mixes the pair:
  only an asymmetric cross-section or both modes in the port fixes that.
- Results: the feature reads `driven_record_items()` (S and each term's `result` per wavelength), renormalises with
  `renormalize_scattering` only when every excitation is a single-mode WavePort3D with an impedance and a
  reference_impedance (`column_impedances`: real port impedances); ScatteringResult3D.impedances (Touchstone) come
  from `fem_driven_terms3d.reference_impedances` (RF surface terms section). The port's
  mode solve uses fem.eigen_solver (the 'eigen' role when the study resolves it, else FEMPhysics3D's private SuperLU
  one).
- Self-tests `selftests_fem_ports3d` (CPU, script level: guide, short from both sides, dielectric cascade, two modes,
  asymmetric lossy block); example em/fem_waveguide_dielectric_ports_3d.

## RF surface terms on tetrahedra (fem_surface_terms3d, definition_fem_surface3d; core.touchstone)
- Derivations (impedance wall, two-sided sheet, lumped port, power waves, loss): `fem_surface_terms3d` header. One
  operator form serves walls and sheets (B = j omega mu0 / Z_s T on the faces); a lumped port is the same sheet
  restricted to its direction plus an impressed current. A new impedance-like term reuses `assemble_tangential_mass`
  (or `direction_terms` for a projected one) cached per dof map, and scales a copy per omega (pattern fixed: cuDSS
  plan reuse).
- Superconductors (`model` superconductor of surface_impedance / sheet_impedance): Z_s(omega) only through
  `core.superconducting_film.film_surface_impedance`; without normal conductivity B is real and frequency independent,
  so an eigenfrequency study is exact although it freezes B. A sheet has one tangential E: films thicker than lambda
  are conductor objects. Volume London materials here = a Drude pole omega_p = c0 / lambda without damping
  (`vacuum_plasma_frequency`), or `relative_permittivity` at one frequency.
- Conductor regions go through PEC + claimed dofs: the feature adds the objects with `add_pec` and the term claims its
  surface dofs (minus those other PEC elements touch). A term must never assemble volume elements of its region or
  pin dofs itself; the claimed set is computed at every assembly from `fem.pec_elements()`, so a conductor touching
  another conductor stays PEC along the contact.
- Outer-face terms (surface impedance, lumped port on a face) need a natural face (`IMPEDANCE_FACE_TYPE` 'pmc'):
  pec pins the face dofs before any claim (claims only lift PEC-element pinning), cpml makes a shell. Wave ports'
  2D mode solves read the 3D face types at their outline, so impedance walls that a wave port must see as metal are
  conductor objects (PEC triangles in the port solve), never pmc outer faces with an impedance.
- Losses come from E_t (1/2 Re(1 / Z_s) e^H T e) through the DrivenMonitor3D side of the term (`record`: the column
  solutions exist only then), so the power balance closes to round-off; H_t from curl E would not. Lumped ports
  record V / I the same way; results key monitor records by the solve's omega (`driven_records` keys), never by a
  wavelength recomputed from it.
- The eigen path freezes passive terms (n_excitations 0) at omega_t (`FEMPhysics3D._with_passive_terms`): a new
  passive term must work from prepare + matrix alone (no low_rank in the eigen path); ports never enter it, nor do
  their claimed dofs (`_pinned(eigen=True)` lifts only the passive terms' claims: an interior port's plane stays
  PEC-backed in an eigenfrequency study).
- ScatteringResult3D.impedances come from each excitation term's `result(omega)['impedance']`
  (`fem_driven_terms3d.reference_impedances`): a new port term reports its reference / characteristic impedance
  there, (n_excitations,), or Touchstone exports refuse it. Touchstone references are real and fixed per port: wave
  ports (impedance varies with frequency) need the touchstone feature's reference_impedance (renormalisation through
  Z, `core.touchstone.renormalize`). The file reaches the run directory as the result's `export_file` /
  `export_text` (io sub file); the result is built by `core.sparameters.sparameter_result` ('power_wave', the shared
  format: core sub file "S-parameters") plus its z / y arrays.
- Self-tests `selftests_fem_surface3d` (CPU, script level: lumped-port line vs the TL matrix, resistive sheet, lossy
  waveguide walls, cavity Q on the eigen path, Touchstone round trip); examples em/fem_lossy_waveguide_walls_3d,
  fem_superconducting_film_waveguide_3d and fem_superconducting_resonator_temperature_3d (superconductor model on a
  sheet and on outer faces).
- Open: a lumped port with a distributed (non-uniform) field across its width, multi-port lumped elements (R / L / C
  loads without excitation: use a lumped port, its column then is unused), impedance terms in Bloch / mirror models
  (untested), material-driven conversion of high-sigma materials into impedance walls.

## Curved elements (MeshSpec.geometry_order 2; fem sub file "Curved tetrahedra")
- gmsh and swept tetrahedra (validate / meshing refuse the builtin split): `tetrahedral_meshing` snaps edge midpoints
  onto the curved surfaces of the Solids after the region tags; em_fdfd_3d's assembly (K, M, PML callables
  at the curved points), driven sources' moments (per-point maps; a dipole's affine locator coordinates go through
  `curved3d.p2_reference` first), field samples, impedance surfaces / resistive sheets and the far field follow the
  P2 map; flat-only (refused on curved faces): wave-port faces (`port_face_mesh`) and lumped ports
  (`fem_surface_terms3d.direction_terms`). Estimates: `curved3d.curved_estimates` (edge midpoints, one chunk of P2
  maps, assembly x CURVED_ASSEMBLY_FACTOR; uncalibrated). The residual error indicator (fem_indicator3d) keeps affine
  element geometry (its header: a marking approximation). Self-tests `em3d_fem_curved_sphere_cavity` (PMC sphere,
  straight vs curved), fem `fem_curved3d_*`.

## Far field on tetrahedra (fem_far_field3d, definition_fem_far_field3d)
- Formulation and conventions: `fem_far_field3d` header (Balanis currents and signs as near_to_far3d; U = |r E|^2 /
  (2 eta) in W/sr, not the FDTD a.u. 'power'). It is a `DrivenMonitor3D`: `record(fem, solve)` runs in
  `FEMResonancePhysics3D.solve_harmonic` right after the solve, the only moment the column solutions exist (records
  keep only the patterns); a reduced sweep still hands it full solutions.
- Surface = the window faces of every cpml face (mesh faces whenever a shell exists, so no user box and no snapping),
  owner = the window element, fields from the owner (H from its curl). Mirror faces drop out and unfold by images (one
  per axis), other face types are refused; the default background is the owners' one material (the shell extrudes it): a
  conductor touching the window faces is refused at build, a substrate or a medium lossier than SMALL_LOSS unless
  model_check overrides (real part of the medium covering the most area); validate only reminds.
- Powers: radiated_power is the surface flux (unfolded x 2 per mirror) and is the directivity's denominator;
  radiated_power_far (pattern integral on the theta / phi grid) is a check of grid and mesh, not a second answer. Gain
  divides by the delivered source power (sources column) or 1 - |S_jj|^2 (port column), realized gain by the
  incident power (1 W for ports, NaN for an evanescent port mode); both unfold x 2 per mirror like radiated_power (a
  new power of the drawn part entering a ratio with it unfolds too). Phases of E_theta / E_phi refer to the model
  origin.
- Self-tests `selftests_fem_far_field3d` (CPU surface integrals of the analytic dipole currents, free and mirrored;
  gpu model dipole in a PML box, also its near field and power, and over a PEC mirror).

## Far field in a layer stack (layered_far_field3d, layered_near_to_far3d, layered_fem_far_field3d)
- Method, signs, recursion: `layered_far_field3d` header (reciprocity: r E . u = -j k eta / (4 pi) int (J . e
  - M . h) dS with the full stack field e, h of a wave from the observation direction). One core for both solvers:
  `StackWaves` (profiles V, h_t, I, e_t; 1 / eps_r, 1 / mu_r only on J_z, M_z) and `StackMoments`; FDTD adds
  separable sums (`LayeredNearToFar3D._add_pair`), tetrahedra plain point sums (`SurfaceSamples`): change both with
  the core.
- `FarFieldExterior` (params: `definition_layered_far_field3d.exterior_params`, shared by the two far_field features)
  decides the path: default (closed box, homogeneous, no cone) = the old transforms, same results and cost;
  `extended` = the layered path; `layered` = powers from the half-space patterns, because the surface flux also holds
  guided power: there radiated_power is up + down (directivity's denominator), surface_power the flux.
- Surface 'planes' = the z faces only (`FluxBox3D(normals=(2,))`, part of the shared-box key), each into its own half
  space with the medium at the plane on the device side (`LayerStack.side`): layers between the planes are not read.
  The choice for a device whose guide leaves the box, which a closed surface refuses (its guided power would radiate).
- The stack is read or checked at finalize (FDTD: `grid_stacks`, before the first step only, material index + pole
  bits; later material changes keep it) or per solve (tetrahedra: `fem_layer_stack`). Interfaces read from a grid sit
  on cell edges: with subpixel smoothing and an interface inside a cell give the layers. Mismatch outside the surface:
  refused (overridable); the default FDTD path assumes vacuum unchecked.
- Limits: layers normal to z only; no z mirror with layers; half spaces above SMALL_LOSS (and a pec z face, with
  background 'materials') get no far field; interfaces given outside the model do not act back on the solve.
- Parity sectors (`core.mirror.combine_sector_far_fields`): the cut pattern and the powers combine; entries of one
  sector's own pattern (directivity, gain, cone power) are left out. A new far_field entry joins one of the two lists
  there, else the first sector's value is shown as the combined one.
- Self-tests `selftests_layered_far_field3d` (closed forms on the cpu, one small em_fdtd_3d run); untested: the gpu
  scan of the material index, a tetrahedral model run.

## Beam envelope on tetrahedra (fem_envelope3d, fem.envelope3d, definition_fem_envelope3d)
- Formulation: `fem.envelope3d` header (weak form, blocks j (G - G^T) + C added to the window and PML curl blocks in
  the same element order) and `fem_envelope3d` header (term / source / monitor rules). One envelope per physics
  (`FEMPhysics3D.set_envelope`); k per frequency from a direction or a wave port's mode (the port is prepared before
  the assembly: `solve_driven_3d` now prepares every term first). `driven_system` is keyed by (omega, k).
- The operator is Hermitian-like, not complex symmetric: `FEMSystem3D.symmetric` False, general LU (memory estimate
  `symmetric` False too). L_k^T = L_-k, so discrete reciprocity is S(k)^T = S(-k) (as Bloch), never S(k) = S(k)^T:
  a column driving against k is an unresolved backward wave. Ports keep their (U, D) unchanged: the e^{-j k.x0} phase of their face is applied to loads
  and amplitudes only (`term_support_phase`), so any term whose support sees a varying k.x is refused at the solve
  (model_check overrides: the mean phase, amplitude error ~ spread^2 / 24): ports must lie across k.
- Coefficients of a driven solve are the envelope; anything reading `solve.solutions` directly gets A, not E: only
  monitors with `envelope_safe` (phase-free outputs: surface-impedance losses) run under it, lumped ports / far
  fields are refused (validate and `solve_harmonic`), the error indicator raises (adaptive refinement refused).
  `fields_located` / the renderer apply the phase (`_field_wave_vector` of the shown field, kept in `shown_state`).
- Unidirectional only: a reflected wave in A oscillates at 2k (needs the full wavelength mesh). The bidirectional
  two-envelope form is not built: separate forward / backward unknowns couple only through boundaries in a linear
  medium (the domain equations decouple), and a Galerkin sum space has a nearly linearly dependent basis on coarse
  elements; both need oscillatory element integrals the assembly does not have.
- Self-tests `selftests_fem_envelope3d` (long guide on one cell per guide wavelength, k -> 0 vs full field, port vs
  direction k, refusals); example `em/fem_shg_beam_envelope_3d`.

## Harmonic generation on tetrahedra (fem_nonlinear3d, definition_fem_nonlinear3d)
- Undepleted SHG / THG (the 2D nlfd conventions, `fem_nonlinear3d` header): `chi2_medium` / `chi3_medium` only feed
  `harmonic_generation`; after a pump frequency's monitors `FEMResonancePhysics3D._solve_generation` builds the
  polarisation source of the pump column and calls `FEMPhysics3D.solve_generated` (no excitation columns, the pump's
  `self.driven` and shown field untouched unless `show`). Records: `driven_records[omega]['harmonics'][label]` and the
  generation's own `records` (the feature result).
- Boundary terms at n omega are `harmonic_twin()`s made once per generation (wave ports: a new WavePort3D with its
  own mode tracking over the sweep; surface terms / lumped ports: self). A new boundary term type must implement
  `harmonic_twin` or harmonic generation refuses it.
- Each harmonic solve is one more assembly + factorisation per pump wavelength (time estimate counts them; the kept
  factor is reused across pump and harmonic since the pattern is the same). Under a beam envelope the harmonic uses n k
  (the polarisation of the envelope is the envelope load, exact): the mesh must resolve the harmonic envelope beat
  2 pi / |n beta_1 - beta_n|, and backward-generated waves are under-resolved (power identity still exact).
- Mirror faces and Bloch k are refused (`fem_nonlinear3d.nonlinear_boundary_issue`, validate and `add_*` alike): the
  harmonic of a mirror-even pump has its own parity (P ~ E^n), and a Bloch pump's harmonic has n k, neither of which
  the shared face types / phase can express. Lifting it needs per-channel face types and Bloch phases.
- Not built here: cascades (chi2 THG), Miller scaling (depletion, SFG / DFG, Kerr / TPA: `nonlinear_mixing` below).
- Self-tests `selftests_fem_nonlinear3d` (SHG / THG in a PEC guide vs coupled modes, power identity generated = sum
  of port powers, quadrature).
- A symmetry check (no TE20 from a TE10 pump) needs a mesh with that symmetry: the plain Kuhn split
  (`structured_box_mesh`) is not mirror-symmetric, and an x-varying full field leaks ~1e-5 of the power into TE20
  through its skewed tetrahedra (the x-constant envelope only ~5e-8). The selftests mirror half a Kuhn mesh about
  y = a / 2.

## Coupled nonlinear mixing on tetrahedra (fem_mixing3d, definition_fem_nonlinear3d `nonlinear_mixing`)
- Formulation, power conventions, envelope k rule, shared terms and continuation: `fem_mixing3d` header. The 2D nlfd
  loops (`solve_pump_depleted`, `solve_newton_krylov`) run unchanged on duck-typed channels (`MixingChannel3D`: sources,
  _solve, record_monitors, omega), store (`CoefficientStore3D`) and linearisation (`MixingLinearization3D`): a change
  of the nlfd iteration protocol must be mirrored here (nlfd sub file).
- Factor slots: `FEMPhysics3D._kept_factors[slot]`, 'driven' (the pump solve, harmonic_generation) and
  ('mixing', label, channel) per further channel (`prepare_mixing_channel`), all refactorised in place across the
  wavelengths and freed by `release()`. solve_driven(keep_channel=True) keeps the pump's DrivenChannel3D until
  `release_channel()` (solve_harmonic's finally). The mixing runs before harmonic_generation, which refactorises the
  'driven' slot. The estimate books (channels - 1) further factors (`_mixing_memory`) and `mixing_time_counts`.
- Inputs are port excitations only ('sources' volume sources refused as pump), the solver must be direct (nedelec_krylov
  refused: every sweep needs back-substitutions) and sweep_method direct (reduced refused). A power sweep runs at one
  wavelength (several: validate error); the curves are then against the pump power.
- Shared surface impedances / lumped ports return self from harmonic_twin: never read a shared term's amplitudes
  without re-preparing it at that channel's omega (`_ready`); a DrivenChannel3D snapshots its loads and border at
  prepare, so the operator itself is safe.
- Not built: pseudo-arclength (bistability needs an up-then-down power list, untested), lumped-port inputs under the
  envelope, free carriers, adjoints, pricing of the polarisation evaluations in the time estimate.
- Self-tests `selftests_fem_mixing3d` (depleted SHG vs tanh^2 / sech^2, SFG / DFG Manley-Rowe, Kerr phase vs
  gamma P L, TPA absorbed power vs the closed form, tangent vs finite differences, refusals). The Kerr / TPA closed
  forms are first order in the nonlinear dbeta / beta = phase / (beta L); the solve sits ~1.4 dbeta / beta below them
  (field per watt ~ Z = omega mu0 / beta, concave dispersion), so a phase check at a few % needs a guide long against
  1 / beta (1 m: 1.2 %; 0.25 m gave 4.5 %), not a finer mesh.

## Inverse design on tetrahedra (fem_design3d, fem_adjoint3d, definition_fem_design3d)
- design_region (per element, `core.design_density.ElementDesignRegion`: conic filter over the element centroids by a
  k-d tree, tanh projection) writes eps into every allocated permittivity array; the optimization study reaches
  em_fdfd_3d through `DesignAdjointSolver.solve_design` (one forward + one adjoint solve per design wavelength, J and
  dJ/d eps summed). Math, held-fixed quantities and refusals: `fem_adjoint3d` header; refresh: `fem_design3d` header.
- extrude_axis 'z' = one density per column (`DesignMap.extruded`; columns of about the element size, the filter
  evaluated at each element's own centroid): the solver and the gradient per element are unchanged. The drawn outline is
  the column design; the elements follow it only to about their size (staircase of the tetrahedra). Lengths and the
  mask export need it.
- While `fem.design_systems` is set, `fem.driven_system` is `DesignSystems3D.system`: a kept assembly per design
  wavelength whose mass data are refreshed on the design entries only (slot map on the fixed CSR pattern, base values =
  everything but sum eps_e M0_e); a change of any non-design material (eps outside the design, mu, PEC) is detected
  by value and re-assembles. A new driven-matrix term that depends on eps of the design elements (beyond k0^2 eps M)
  must refresh here too or be refused with a design, else the refreshed operator and the gradient are silently wrong.
- The adjoint solve reuses the forward factor because A (and the bordered port form) is complex symmetric: anything
  that breaks A^T = A (Bloch phase, beam envelope, a nonsymmetric boundary term: `channel.symmetric`) must stay refused,
  and nedelec_krylov (no factor) is refused by validate. `solve_harmonic_adjoint` takes the gradient before
  `_after_driven`: mixings / harmonic generations refactorise the 'driven' slot.
- Port modes are held fixed: design elements with a face on a wave port are refused (`check_design_ports`); the
  PortPowerObjective3D amplitude is re-derived from the port vectors and compared with `WavePort3D.wave_amplitudes`
  (AssertionError on a port-formula change: update the cotangent with it).
- Self-tests `selftests_fem_design3d` (refresh vs assembly, adjoint vs central differences for port power and field
  intensity, filter chain rule, ascent, two kept wavelengths, refusals). Not built: em_eme_3d design regions, a Bloch-
  phase design (needs the transposed solve), the beam-envelope adjoint, design of sigma_e / poles / mu.

## Nonlinear and gain media (nonlinear3d, gain3d, definition_nonlinear3d)
- Equations, factors, the conserved energy and the time-step rule: headers of `nonlinear3d` and `gain3d`. Parameters and
  factors come from the 2D modules (`nonlinear_cell_coefficients`, `gain_coupling`, `definition_nonlinear._params` /
  `_gain_params`): change them there. Unlike 2D, |E|^2, carriers and populations are cell values shared by the three
  components, and the polarisation P is stored (never rebuilt from E^n: that would make the iteration error drift).
- `NonlinearMedia3D.solve` stays the last E correction of a step: a new writer of E goes before it in
  `engine.advance` (else P no longer belongs to E), and the mirror rows are written before and after it.
- One box holds all nonlinear media (one cell below their union): two far-apart media pay for the cells between them.
  Its arrays are rewritten in place (step graphs hold them); cell arrays at a mirror ghost copy the inner row
  (`mirror_cell_rows`).
- A run that starts from a field instead of zero calls `polarize` after writing E. New state arrays join `reset`
  (`port_sweep3d.reset_engine`) and, when rendered, `EMPhysics3D._rendered_media_arrays`.
- Every medium starts with `check_medium` and calls `check_crystal` in its refresh (build twins of
  `definition_nonlinear3d._medium_issues`). The run-time checks (finite field, index drop, STRENGTH_LIMIT) run every
  CHECK_STEPS steps: a run shorter than that is not checked.
- Not built: second-order response, crystal anisotropy of chi3, Raman, media in cylindrical sectors, their adjoint,
  numba twins (the cpu runs the numpy ones).

## Inverse design in the time domain (fdtd_adjoint3d, design_index3d, definition_design3d)
- Equations, signs, volumes and what the gradient leaves out: `fdtd_adjoint3d` header. One evaluation = one forward
  pulse + one adjoint pulse per (port plane, mode, direction), for every wavelength together. `EMPhysics3D.design`
  (DesignAdjoint3D) exists only with a design region or an objective; `solve_design` is its entry.
- The gradient is that of the update equations: a change of the leap-frog coefficients, the face means (`shares`), the
  mirror rows or `ModeMonitor3D.amplitudes` needs its transpose there (`cell_permittivity_gradient`, `monitor_weights`,
  `dual_lengths`); `em3d_fdtd_design_gradient` shows a mismatch. A term that breaks the symmetry of the operator (Bloch
  phase, a non-reciprocal medium) must be refused in `_check_model` and in `definition_design3d.optimization_issues`.
- `cell_permittivity_gradient` takes any grid box and gives dJ/d eps per component and cell: other parametrisations
  (moving boundaries) chain onto it.
- Design cells have their own ids after the other materials (`design_index3d`; one per distinct value, a fixed ladder
  when there are too many). `engine.refresh_design` rewrites only those table entries, so sources, port modes and the
  CPML are set up once; design cells therefore keep off port and source layers and may not be lossy, magnetic or
  dispersive. Non-design materials must not change during an optimization (`_prepare` raises). Tables: new arrays on
  the cpu (`_HOST_CACHE` keys), in place on the gpu (step graphs).
- After an evaluation the Yee fields are 0 (an adjoint field would mislead) while the monitors keep the forward spectra
  and `engine.n_step` the forward step count, which their normalisation reads. A stop inside a pulse leaves unfinished
  spectra and says so.
- The adjoint pulse carries envelope derivatives, one order per wavelength up to MAX_ORDERS, to give each wavelength its
  own port profile; its bandwidth is limited because a wide pulse charges the port statically and never decays.
- shape_region (`core.shape_map.ShapeRegion3D`): one outline in the xy plane for every column, on the same ids, gradient
  and refusals as design_region (`_cell_issues`, `_check_design_model`, `_add_region`). `definition_design3d.has_design`
  counts both features; the one of definition_fem_design3d knows design_region only (no shapes on tetrahedra).
- Not built: flux and field objectives, worst case over wavelengths, outlines in other planes or with slanted walls,
  Bloch phase, sectors, designs beside perfect conductors, several em_fdtd_3d physics sharing one design.

## em_fdtd_3d on tetrahedra / cuDSS: decision and plan (not built)
- em_fdtd_3d stays tensor-only (Yee); no tetrahedral time-domain solver, no cuDSS in the stepper.
- DGTD would be a second solver (not a mesh-kind branch), L-XL (~6-10 kLOC; ~1 KB per tet at p = 3 vs Yee 26 B per
  cell). Gate: a reference case that Yee + subpixel + conformal PEC on a graded mesh cannot fit in device memory; then
  p = 2-3 without local time stepping. FETD rejected (a solve per step: minutes vs ~1 s Yee). Tet-conforming
  frequency-domain answers belong in the em_fdfd_3d FEM path.
- Cheaper Yee options by value / cost: 3D cut-cell pole weights (as 2D `physics/em/conformal_poles`), S-M; full-tensor
  Kottke averaging (tensor_update3d takes a tensor per cell; its interface faces are cell-wise), M; subgridding, L
  (late-time instability risk).
- Mode ports have no 'eigen' role (`solve_port_modes`: a private ArpackShiftInvertSolver; planes <= ~2e5 unknowns, 2D
  SuperLU takes seconds). Revisit when cuDSS plans are reused across monitor wavelengths and n_wavelengths x factor
  seconds dominate a run: then an `eigen_role(('time_dependent', 'frequency_domain'))` gated so it does not show on
  every em_fdtd_3d model, passed into ModeSource3D / ModeMonitor3D, device items as em_eme_3d definition3d.

## Sources, monitors, definition
- Source protocol: an object in `EMPhysics3D.sources` with `inject(fields, t)`, `calibrate(engine)` (after every
  material rebuild), optional `inject_magnetic(fields, t)` (step order: engine3d header) and `warnings` (finalize
  copies them to `finalize_warnings`, later recalibrations to `runtime_warnings`); a `temporal` joins the shared
  S(omega). Sources / ports read materials through the engine tables (re-quantised values), never the MaterialGrid.
  Monitors' `calibrate` runs after the sources' (mode monitors solve there).
- Transverse range of a mode port (`range_x` / `_y` / `_z` -> `EMPhysics3D.port_ranges` -> `mode_ports3d.port_span`):
  mode arrays then cover the span's cells only: index them through `ModeMonitor3D._mode_samples` / `_span_cells`,
  never by grid cells. A plane without a range that cuts two guides gives supermodes.
- Port sweep (`port_sweep3d.PortSweep3D`, feature `definition_sparameters3d`, study model `study_port_sweep`; waves,
  S = B A^-1, checks and the pulse loop: `em.port_sweep`, shared with the 2D types): the feature makes one
  ModeSource3D per port from its monitor in `EMPhysics3D.finalize`; all are in `sources` only while modes are solved,
  then one at a time. `reset_engine` / `reset_monitor` list every array that carries state from step to step and zero it
  in place (the step graphs hold the arrays): new engine state (a psi, a pole array, an accumulator) or a new kind of
  monitor joins them, else the second column holds a rest of the first (S12 != S21 in the `em3d_port_sweep_strip`
  self-test is the symptom).
- Feature validate mirrors every build-time placement refusal of physics3d on the MeshEstimate
  (`definition_sources3d.window_axes` / `nearest_window_edge` / `plane_edge_message` / `box_edge_issues`): a new
  refusal in physics3d gets its validate twin.
- A new per-step kernel, feature kernel or numpy-twin pass updates the run-time counts in `definition`
  (`_step_launches`, `_FEATURE_LAUNCHES`, `_NUMPY_FIELD_PASSES` / `_NUMPY_CPML_PASSES`).
- Monitor spectra (flux planes / boxes, far fields, mode monitors: every PlaneFlux3D) live in a
  `monitors3d.SpectrumStore` of the stepper's spectrum_precision (explicit_kernels opt-in setting, offered by
  `definition.EM3D_STEPPER_ROLE` only; EMPhysics3D passes it to every PlaneFlux3D / FluxBox3D / ModeMonitor3D). With
  mixed the device arrays hold only the current complex64 block, the totals are on the host: a reader goes through
  `host_pairs` / `store.host()`, never `to_host(pair['e_dft'])`; a writer launches into `store.arrays` with
  `store.kernels` and calls `store.sampled()` once per sample; a new spectral monitor exposes `spectrum_stores` (work
  counter `spectrum_folds`), books its arrays through `definition_sources3d.spectra_memory`
  (`memory_estimate_context`) and joins `definition._SPECTRUM_STORES` (fold time item).
- Flux boxes and far fields share one stepped FluxBox3D per (face cell edges, frequencies, face normals)
  (`EMPhysics3D._shared_flux_box`). Its estimate twin is `definition_sources3d.flux_box_features` (same box object,
  monitor wavelengths and surface; the memory estimate, `_step_launches` and the fold item count a sharing feature as
  nothing): change the two together, and a new feature on that path joins `FLUX_BOX_FEATURES`. A feature
  estimator is not told which feature it books (`box_face_spectra_memory` matches by resolved params).
- The mixed fold (async copy into pinned staging + zero fill on the current stream, event waited at the next fold or
  read) runs eagerly from `update`: spectral monitors stay outside the step graphs (it is a host-side decision per
  sample). The block length SPECTRUM_BLOCK_SAMPLES (64) follows from the error target at its constant; changing it
  changes the spectrum_precision help numbers (`solvers/definition.py`) and the em3d_spectra_mixed_* tolerances.
- The complex64 box pair kernel `em.monitors._dft_accum_pair` (DFTPlane3D per-sample path, B = 1) averages in the
  field dtype F: float16 arithmetic under half_storage (core sub file "Half storage" ptxas hazard); the batched path
  (`_dft_snapshot_pair_block`) and the mixed block kernels convert to float first. DFTPlane3D / HarmonicAccumulator3D
  readers take `spectra` / `spectrum()` (they flush the sample ring: em sub file "Box DFTs"). Open: no self-test of mixed on half_storage, on a Bloch k != 0 set, on the cpu backend or with a mode monitor
  (they share the PlaneFlux3D path the dipole / column cases test).
- Solve method: the 2D FDTD one (`em.fdtd_solve_methods`, em sub file "FDTD and shared EM"), fed by `_memory_estimate`
  with the labels it books; a new study item of the estimator joins its call.
- em_fdtd_3d self-tests reuse the helpers of `selftests.py` (courant, time step, dipole spec, flux errors). Durations
  sit just above the validation bound 2 t0 + diagonal x n_max / C0 (warning only); templates keep longer ones.
- Beam sources (`gaussian_beam3d.BeamSource3D`, features gaussian_beam_source / focused_beam_source in
  `definition_beam3d`): conventions in the module header. They reuse the mode source's one-sided TFSF plane
  (`mode_ports3d.plane_coefficients` / `plane_pair_launch`, kernel `_mode_port_pair_3d`; a change there changes both)
  but only over the physical window (`origin` / `extents`): the beam should fit (the rim level
  warns: a cut beam still carries `power`), nothing is
  injected into the CPML. On a lo mirror side they start at the ghost cell: the samples ON the plane (normal E, the
  beam maximum) are its edge row; in power sums every ghost has zero width (`_power_widths`), as `PlaneFlux3D` counts. The profile is evaluated once before the first step at f0 in the medium on the axis crossing
  (PEC raises, anisotropy unless model_check overrides: eps along the polarisation), scaled to `power` by the discrete
  flux of the injected planes (mean of the two E layers x cos(omega dt / 2), x 2 per transverse mirror face), so a Yee beam holds 1 / (cos(k dz / 2)
  cos(omega dt / 2)) of the continuum |E|^2 per W. Refused unless model_check overrides: periodic axes (an array of
  beams, wrapping around along the axis), rays beyond MAX_RAY_ANGLE_DEG and a mirror without the axis in
  its plane and E along its normal (antisymmetric) or in it (symmetric), `mirror_issue` (validate twin in
  `definition_beam3d`, whose truncation estimate runs in vacuum: warning only, the build decides). The paraxial
  Gaussian errs by ~1 / (k w0)^2 (backward leakage is its square): tight foci take the focused (Debye) profile.
  Off f0 a pulse carries the f0 profile. Self-tests `selftests_beam3d` (their reference propagates the injected
  fields exactly, so the paraxial error does not enter). Not built: oblique TFSF plane waves in non-periodic boxes,
  radial / circular polarisation, beams in dispersive or layered source planes (a multilayer Green's function).
- Metal-guide mode ports: keep the pulse spectrum off the mode cutoff (zero group velocity rings ~t^-1/2, truncating
  the monitors' DFT: ripple in forward power; pec_waveguide_te10_ports_3d at bandwidth 0.4: T / R off by 0.08).
- Open: ports touching pec / pmc faces are approximate (mode_ports3d header); port PML uses one grading cell for both
  axes; no mode re-solve after material drift; no phase_* in the 3D mode monitor.
