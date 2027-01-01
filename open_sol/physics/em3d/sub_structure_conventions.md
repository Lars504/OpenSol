# open_sol/physics/em3d — conventions & gotchas

Read "Read always", then the sections of the files you touch (`grep '^#'`). The formulation, signs and references of a
module are in its header: read that first, here is only what spans files. Root rules: structure_conventions.md, "3D
models"; 2D EM rules: `open_sol/physics/em/sub_structure_conventions.md`.

## Read always
- Two types: em_fdtd_3d (time domain, tensor Yee grid only) and em_fdfd_3d. The latter solves resonances on the Yee
  grid and on Nedelec tetrahedra, and the driven frequency_domain study on tetrahedra only.
- em_fdfd_3d on the Yee grid takes grid, faces, mirrors, PEC face rule and material vocabulary from em_fdtd_3d: a
  changed FDTD rule changes the eigensolver too.
- Reuse the shared members, never a local copy: `physics3d` (`EM3DSlots`, `StaticEM3DContract`,
  `complex_cell_materials`), `em.materials.check_pole`, `renderer3d.YeeRenderer3D`,
  `mode_ports3d.axis_permittivity` (E component -> MaterialGrid array), `boundaries3d.along`. CPML grading comes only
  from `axis_cpml_profile`, and every host 3D curl-curl on the Yee grid from `operators3d`.
- A feature apply shared by both types (`_apply_pec`, `write_dispersive_regions_3d`) handles tensor and tetrahedra:
  branch on `ctx.domain.grid_kind`.
- Placement refusals at build have a twin in the validate of the feature (`definition_sources3d.window_axes`,
  `box_edge_issues`, ..): a new refusal gets both. A check that validation has already judged takes
  `boundaries3d.judged_check(domain)`, so that an overridden refusal is not reported twice.
- eps_xx, eps_yy and sigma_m exist only when a material or a coupling needs them: read `engine.material_arrays`,
  `physics.permittivity_arrays` or `axis_permittivity`, never assume them.
- Off-diagonal permittivity (eps_xy, eps_xz, eps_yz, gyration) is in neither `MATERIAL_ARRAYS` nor
  `permittivity_arrays`. Code that reads eps sees the diagonal only and must add the rest or refuse it.

# Time domain: em_fdtd_3d

## Engine (engine3d, kernels3d, boundaries3d, material_index3d)
Step graphs (gpu; capture rules: root "Performance"):
- `advance` runs the H block and the E block through `_fixed_block`. Fields, psi, material_id, face_id and the 1D
  arrays are rewritten in place only; a new kernel argument that can be replaced joins the key of its block.
- FieldProbes are recorded at the end of the E block. A new eager writer of E after it joins `_probes_need_resample`.
- Spectral monitors stay outside the graphs: whether a block of spectra folds is decided on the host per sample.

Materials:
- The uint16 index is rebuilt only at finalize and after a material change (dirty flag in `step`), at about 10 passes
  over the grid per continuous array. More than 65534 values are re-quantised; the error is in
  `engine.quantisation_errors`.
- E coefficients are computed per step in the kernels. A new consumer (source weight, correction) takes
  `face_coefficients` or `engine.face_cb_into` (host: `kernels3d.pec_face_values`): never stored per-cell arrays,
  never its own face mean, which would miss subpixel faces and the PEC rule.
- A consumer on the H side reads table_mu and table_sigma_m alike (`edge_coefficients`).
- The numpy twins cache coefficients by the identity of their input arrays (`_host_cached`). Whoever writes
  material_id, a table or face_id must therefore also replace the tables by new arrays, as `rebuild_materials` does.
- Parked material arrays (gpu, `definition._parked_material_arrays`): arrays that nothing rewrites live on the host
  after the first index build, and only then are the fields allocated, so that the build peak never holds both. A
  reader of a MaterialGrid array takes `MaterialGrid.device_array(name, index)` for its part, or the parking rule must
  exclude its case. `material_index3d` reads its inputs only as `array[chunk]`, with at most two chunks alive: keep it
  so.

Poles and losses:
- The box rule of `_pole_region` (one cell to the low side; a periodic axis from cell 0 spans the axis) is also in
  `deposit_pole_work` and in `definition._pole_box_cells`, the estimate: change them together.
- An `AxisPole` has its own state and one-component kernels (`_AxisPoleState`, `pole_*_axis_3d`): a third of the
  memory; a change of the pole update goes into both kernel pairs.
- q_accum and the last window live on the loss box `engine.q_box`. Read them through `q_selection`, `q_grid` and
  `host_last_q_accum` (it waits for the copy), never by grid slices.
- A new loss term writes inside q_box and joins `_loss_boxes`; every rebuild or new pole must refit the box
  (`_fit_q_box`). sigma_m loss is not counted.

Bloch k != 0:
- Only monitors read the imaginary field set (`em.monitors._field_sets`). Probes, renderer, state() and couplings see
  the real set, and q_accum raises.
- A cell-centre mean of cell 0 on a phased axis takes its wrapped low face times e^{+j k L} (as DFTPlane3D and
  harmonic3d do). Without it the row is about 10 % off.
- A ModeMonitor3D under a transverse k solves twice the modes (the -k_t partners). Its memory estimate does not know.
- Not built: oblique TFSF. Untested: a model run with a mode source under Bloch k.

Mirrors:
- Results unfold: flux through `monitors3d.mirror_factor`, far fields by images, mode ports by the mirrors of the
  cross-section solve. A new monitor does one of these.
- A half and a full run agree to float32 round-off only: compare snapshots in the middle of the pulse, not the small
  fields after it has left.

half_storage (core sub file "Half storage"; `physics3d.HALF_STORAGE_PEAK`):
- A new reader of fields converts with `engine.field_scale(component)`; a new writer in physical units refuses
  (`_require_single`). psi, poles, q_accum and spectra stay float32 or complex.

Backends and estimates:
- Every array comes from `engine.xp`. numba twins exist only for update_h, update_e and ohmic_loss (core sub file
  "Kernel twins").
- A new per-step kernel, feature kernel or numpy pass updates the counts in `definition`: `_step_launches` (also when
  the step graphs hold something else), `_FEATURE_LAUNCHES`, `_NUMPY_FIELD_PASSES` / `_NUMPY_CPML_PASSES`. A new item
  of the memory estimate joins the call of `em.fdtd_solve_methods`.
- New self-tests take the helpers of `selftests.py` (courant, time step, dipole, flux errors) and a duration just
  above the bound 2 t0 + diagonal x n_max / C0 of the validation.

## Cylindrical sectors (engine3d, kernels3d, selftests_cylindrical3d)
- Polar `Domain3D`, scripts only. A new curl kernel takes the radial factors `engine._radial_h` / `_radial_e` (ones on
  Cartesian grids), never a Cartesian shortcut.
- A feature placed or weighted by Cartesian widths calls `_require_cartesian`.

## Subpixel smoothing (subpixel_smoothing3d, geometry in model/subpixel_geometry)
- Every `rebuild_materials` refreshes the averages from the current tables. E consumers get them through `_face_args`,
  mode ports through `mode_ports3d._smoothing_deltas`.
- Only the uint16 face index stays on the device. The geometry is a host copy that is uploaded one kind of face at a
  time (estimate: `model.subpixel_geometry._memory_estimate_3d`).
- Not smoothed: TFSF background, stability check, sigma_e, mu_r and pole membership.
- em_fdfd_3d averages eps plus the chi of undamped poles, em_fdtd_3d only the background: they differ on dispersive
  interfaces.

## Conformal PEC (conformal_pec3d, kernels3d conformal_h_3d)
- The staircase cells are written at once by `add_conformal_pec_region`, the cut faces once at finalize. The stability
  floor is not rebuilt after later material changes.
- The eigenvalue check ignores contacts between staircase and conformal conductors.
- At the default courant 0.99 the floor limits about 70 % of the cut faces (TM101 error 9.5e-3, staircase 5.2e-2):
  full accuracy needs a smaller courant (warning `_conformal_pec_note`).
- numpy twin, no numba. Memory: `boundary_locator.conformal_memory_estimate`.

## Off-diagonal permittivity on the Yee grid (tensor_update3d, definition_tensor3d)
- `FDTDEngine3D.tensor_update` is rebuilt with every `rebuild_materials`; the E step graph and host caches are keyed
  on the object, so never write its tables in place.
- Everything that adds to D must pass through the same operator. The update knows only the curl and the CPML psi, so a
  new source or loss term either applies it itself (DipoleSource3D by `column`, ModeSource3D by `_turn_electric`) or
  is refused in and beside tensor cells (poles, sigma_e, TFSF, beams).
- F reads psi AFTER update_e_3d stepped it and must stay the exact curl of that kernel, wraps and signs: change both.
- Mode ports solve with `TensorUpdate3D.layer_coupling`, the matrix of the time step itself. A change of the 3D
  averages must change it too, or the port reflects.
- Coupled entries (`engine.coupled_shear`, from solid_em_strain_optic_3d) follow other rules than drawn ones (header).
  A new per-cell E term joins `uncoupled_cells`; a new global restriction joins `coupled_shear_obstacle` and its twin
  `definition_tensor3d.coupled_shear_obstacles`.
- `refuse_tensor_faces` judges the planes of sources and monitors at every material refresh; a new far-field box joins
  `EMPhysics3D.far_field_surfaces` for it.
- Entries that hold the port normal are refused at ports: the mode problem is then linear in beta, and the backward
  mode is no mirror image of the forward one, which source, monitor and S-parameter formulas assume.
- Faces that touch a tensor cell average 1 / eps, all others eps. A vanishing off-diagonal entry in one of two
  materials thus still changes their interface at second order in the cell size.
- The kernels have no GPU self-test.

## Averaged tensor of interface cells on the Yee grid (interface_tensor3d)
- `FDTDEngine3D.set_interface_cells` comes before the first `rebuild_materials`; the active cells are chosen anew at
  every rebuild.
- Setting `interface_tensor` (`PhysicsType.interface_cells_setting`, `schema.interface_cells_physics`): the builder adds
  `cells` to the one geometry of the mesh and hands it to `set_subpixel_smoothing`. It holds device arrays: keep host
  copies only.
- An inactive interface cell of scalar dielectrics gives its active neighbours its averaged delta, not its staircase
  value.
- The correction knows only the curl. A new E term, or a source or monitor calibrated on the diagonal permittivity,
  leaves its cells out: media in `InterfaceAveraging3D._exclusions`, planes and points in `calibrated_boxes` (an unknown
  source raises there).
- It subtracts the coefficient that the diagonal update applies (`face_cb_into`), so a new rule for face permittivities
  needs no change here as long as it goes through `face_coefficients`.

## Nonlinear and gain media (nonlinear3d, gain3d, definition_nonlinear3d)
- Parameters and factors come from the 2D modules (`nonlinear_cell_coefficients`, `gain_coupling`, `_params`,
  `_gain_params`): change them there.
- `NonlinearMedia3D.solve` stays the last E correction of a step, and the mirror rows are written before and after it.
  A new writer of E goes before it, else the stored P no longer belongs to E.
- P is stored, never formed again from E^n: that would let the iteration error drift.
- One box holds all nonlinear media, so two media far apart pay for the cells between them. Its arrays are rewritten
  in place (step graphs); cell arrays at a mirror ghost copy the inner row (`mirror_cell_rows`).
- A run that starts from a field instead of zero calls `polarize` after writing E.
- New state arrays join `reset` and, when shown, `EMPhysics3D._rendered_media_arrays`.
- A new medium starts with `check_medium` and calls `check_crystal` in its refresh.
- The run-time checks (finite field, index drop, STRENGTH_LIMIT) run every CHECK_STEPS steps: a shorter run is not
  checked.
- Not built: second-order response, crystal anisotropy of chi3, Raman, cylindrical sectors, adjoint, numba twins.

## Sources, monitors, definition (sources3d, tfsf3d, mode_ports3d, monitors3d, definition_sources3d)
Source protocol (`EMPhysics3D.sources`):
- A source has `inject(fields, t)` and `calibrate(engine)`, which runs after every material rebuild; optional are
  `inject_magnetic(fields, t)`, `warnings`, and `temporal`, which joins the shared S(omega).
- Sources and ports read materials from the engine tables (the re-quantised values), never from the MaterialGrid.
- Monitors calibrate after the sources (mode monitors solve there).

Mode ports:
- With a transverse range (`EMPhysics3D.port_ranges`, `mode_ports3d.port_span`) the mode arrays cover only the cells
  of the span: index them by `_mode_samples` / `_span_cells`, never by grid cells.
- A plane without a range that cuts two guides gives supermodes.
- Metal guides: keep the pulse spectrum off the cutoff. Waves there have no group velocity and ring as t^-1/2, so the
  cut spectra ripple (pec_waveguide_te10_ports_3d at bandwidth 0.4: T and R off by 0.08).
- No 'eigen' role: `solve_port_modes` makes a private solver, since a plane of up to 2e5 unknowns takes seconds on
  SuperLU. Revisit when the factor time of many monitor wavelengths dominates a run; the role must then not show on
  every em_fdtd_3d model.
- Open: ports that touch pec or pmc faces are approximate; one grading cell for both axes of the port PML; no new mode
  solve after a material drift; no phase_* in the 3D mode monitor.

Port sweep (port_sweep3d, definition_sparameters3d; shared part: `em.port_sweep`):
- All port sources are in `sources` only while the modes are solved, then one at a time.
- `reset_engine` / `reset_monitor` zero every array that carries state between steps, in place. New engine state (a
  psi, a pole array, an accumulator) or a new kind of monitor joins them, else the second column keeps a rest of the
  first (symptom: S12 != S21 in em3d_port_sweep_strip).

Spectra (`monitors3d.SpectrumStore`, stepper setting spectrum_precision):
- 'mixed' keeps only the current complex64 block on the device and the totals on the host.
- Readers go through `host_pairs` / `store.host()`, never `to_host(pair['e_dft'])`. Writers launch into `store.arrays`
  with `store.kernels` and call `store.sampled()` once per sample.
- A new spectral monitor exposes `spectrum_stores`, books its arrays by `definition_sources3d.spectra_memory`
  (`memory_estimate_context`) and joins `definition._SPECTRUM_STORES`.
- Another SPECTRUM_BLOCK_SAMPLES changes the numbers in the help of spectrum_precision (`solvers/definition.py`) and
  the tolerances of the em3d_spectra_mixed_* cases.
- Flux boxes and far fields on the same faces share one FluxBox3D (`_shared_flux_box`). Its estimate twin is
  `definition_sources3d.flux_box_features`: change both; a new feature on that path joins `FLUX_BOX_FEATURES`.
- Read DFTPlane3D and HarmonicAccumulator3D only by `spectra` / `spectrum()`, which flush the sample ring (em sub file
  "Faces, monitors, results", bullet "Box DFTs").
- `em.monitors._dft_accum_pair`, used by DFTPlane3D when it runs per sample, averages in the dtype of the field: under
  half_storage that is float16 arithmetic (core sub file "Half storage"). The batched and block kernels convert first.
- Untested: mixed spectra with half_storage, Bloch k, the cpu backend or a mode monitor.

Beam sources (gaussian_beam3d, definition_beam3d):
- They launch through `mode_ports3d.plane_coefficients` / `plane_pair_launch` like the mode source: a change there
  changes both.
- On a low mirror side they start at the ghost cell, since its edge row holds the samples ON the plane, the beam
  maximum. In power sums every ghost cell has zero width (`_power_widths`), as in PlaneFlux3D.
- The self-tests propagate the injected fields exactly, so they do not see the paraxial error, about 1 / (k w0)^2.
- Not built: oblique TFSF plane waves in non-periodic boxes, radial or circular polarisation, dispersive or layered
  source planes.

## Inverse design in the time domain (fdtd_adjoint3d, design_index3d, definition_design3d)
- The gradient is that of the update equations. A change of the leap-frog coefficients, the face means (`shares`), the
  mirror rows or `ModeMonitor3D.amplitudes` needs its transpose there (`cell_permittivity_gradient`,
  `monitor_weights`, `dual_lengths`); em3d_fdtd_design_gradient shows a mismatch.
- A term that breaks the symmetry of the operator (Bloch phase, non-reciprocal medium) is refused in `_check_model`
  and in `definition_design3d.optimization_issues`.
- Other parametrisations of eps chain onto `cell_permittivity_gradient`, which takes any grid box.
- Design cells have their own ids after the other materials, and `engine.refresh_design` rewrites only those table
  entries. Design cells therefore keep off port and source layers and are never lossy, magnetic or dispersive; other
  materials must not change during an optimization (`_prepare` raises).
- `refresh_design` makes new tables on the cpu (`_HOST_CACHE` keys) and writes in place on the gpu (step graphs).
- After an evaluation the Yee fields are 0, while the monitors keep the forward spectra and `engine.n_step` the
  forward step count, which their normalisation reads.
- A wide adjoint pulse charges the port statically and never decays: that limits its bandwidth, and each wavelength
  gets its own port profile from envelope derivatives instead.
- `has_design` here counts design_region and shape_region; the one of definition_fem_design3d knows design_region
  only.
- Not built: flux and field objectives, worst case over wavelengths, outlines in other planes or with slanted walls,
  Bloch phase, sectors, designs beside perfect conductors, several em_fdtd_3d physics on one design.

## em_fdtd_3d on tetrahedra / cuDSS: decision and plan (not built)
- em_fdtd_3d stays on the Yee grid, without cuDSS in the stepper. Frequency-domain answers on tetrahedra belong to
  em_fdfd_3d.
- DGTD would be a second solver of 6-10 kLOC, at about 1 KB per tetrahedron (p = 3) against 26 B per Yee cell. Gate: a
  reference case that Yee, subpixel smoothing and conformal PEC on a graded mesh cannot fit in device memory. Then p =
  2-3 without local time stepping.
- FETD rejected: a solve per step, minutes against about 1 s for Yee.
- Cheaper steps on the Yee grid, by value for the cost: cut-cell pole weights (as 2D `physics/em/conformal_poles`),
  full tensor Kottke averaging at crystals and lossy or dispersive media (interface_tensor3d: scalar lossless only),
  subgridding (risk of late-time instability).

# Frequency domain: em_fdfd_3d

## Frequency-domain eigensolver em_fdfd_3d (operators3d, fdfd3d, fem3d, definition_fdfd3d)
- Ring-down and FDFD eigenvalues agree through asin(dt omega / 2) / (pi dt), not directly.
- Zero-thickness sheets come from the mesh (`TetrahedronMesh.sheets`), not from a feature. PEC sheets are pinned in
  `FEMPhysics3D._pinned`, the one place where both assemblies collect fixed dofs. A new kind of sheet enters as a
  DrivenBoundaryTerm3D on its faces, never by pinning in a feature apply.
- em_fdfd_3d is the optics of an optomechanics study only when an optomechanical_coupling names it. That study reads
  the materials by `FDFDPhysics3D.cell_permittivities()` (mechanics sub file "Optomechanical g0").
- Estimators book a solve by `resonance_search_items` with the storage that the solve picks
  (`definition_fdfd3d._polished_search`, for memory and time). What fdfd3d or fem3d pass to solve_resonances
  (symmetrizer, symmetric, a sparse mass) therefore changes both estimators.
- Nothing but the solve is on the device: resonance fields and MaterialGrid arrays are on the host. A new reader works
  there, or uploads per read (`to_host`, `device_array`), never a kept device copy.
- Direct factor time grows as n^2: host SuperLU takes over 10 min at 1e5 unknowns, cudss_mixed about 1 s at 2.2e5. So
  self-tests and examples run on the gpu, and convergence is studied downward (thinner PML, coarser cells), never by
  larger grids.
- Band diagram: a sweep over bloch_k<axis>, or the feature `bloch_bands` (`em.bloch_bands`: few full solves; em sub
  file). Bands above the light line are leaky.
- Mirror sectors of a sphere (centre on the window corner): m_z is antisymmetric about x = 0 and y = 0 and symmetric
  about z = 0; p_z is symmetric about x and y, antisymmetric about z.
- Open: conformal PEC; periodic gmsh meshes (Nedelec pairs need the same node order on both faces); a self-test of
  resonance_table with a region. Uncalibrated: `vector_3d_size_issue`, `NEDELEC_SUPERLU_SLOW_BYTES`, the run time on
  tetrahedra.

## Saved light (saved_light, definition_saved_light)
- A `.light.npz` lives longer than the program: a changed meaning of an array or a header entry raises VERSION, and the
  Nedelec dofs are part of the format (their numbering follows from points and tets in `fem.mesh3d` / `fem.dofs3d`; the
  recomputed energy tells when that no longer holds). No pickles, no wavelength where omega is meant.
- What the file has not (fields in the absorbing layers, the matrices) is asked while writing and kept as a number.
- Solved and saved light go through one reader, `TetrahedraLight`: a new refusal of an optical state belongs into
  `solved_light`, then no file of it can be written.
- Tetrahedra only. em_fdfd_bor, 2D light and the Yee grid need a record of their own; until then they are refused.

## Driven solve on tetrahedra (fem_driven_terms3d, fem_driven3d, fem3d, fem_solver3d)
Boundary terms and monitors (contract, call order, S convention: fem_driven_terms3d header):
- A term works on the full numbering of `fem.dofs`; the core alone restricts, so a term never pins dofs.
- Its prepare reads materials only by `fem.element_materials(omega)`, never from `domain.materials`: this is how
  thermo-optic changes reach the ports.
- Every reader of `element_materials` that uses eps also adds or refuses `element_tensors`.
- A `matrix` that is not complex symmetric sets `symmetric = False`, else LDL^T factors another matrix (only the
  residual check catches it). Sum it with `pattern_sum`, every entry kept, so that the pattern and the cuDSS plan hold
  across frequencies.
- `load` and `wave_amplitudes` keep no state between columns: all loads of a frequency are built before the one solve.
- Order of terms = order of the S rows and columns. Labels are unique among terms and volume sources.
- A feature that attaches a term lists `grids=(TETRAHEDRON_MESH,)`, warns outside its studies as
  `_driven_feature_study_issues` does, and books its own memory: port data and columns beyond the one that
  `_driven_columns` counts per feature.
- A term with `low_rank` never gets `matrix()` called, and the eigen path refuses a passive one. The bordered system
  is chosen over Woodbury, which fails where the cavity closed at the ports is singular.
- Column solutions exist only while the monitors' `record(fem, solve)` runs: whatever needs them is a DrivenMonitor3D.
- Results key monitor records by the omega of the solve, never by a wavelength computed back from it.
- `take_warnings()` is how a term or monitor warns; the study logs each with its wavelength.

Factor and columns:
- SuperLU needs `scale_superlu` here (port border rows have other units): unscaled it silently returned garbage. The
  residual of every direct solve is checked against DIRECT_RESIDUAL_RTOL.
- One factor per frequency, kept in `FEMPhysics3D._kept_factors` and refactorised in place (SuperLU: per solve).
  The estimate must pass the same `symmetric_known` as the solve.
- Column 0 is the shown one (all volume sources together, if any); S comes from the excitation columns only.
- `omega` stays the target of the eigen path; the driven system is assembled at its own omega.
- The sign of a wave-port mode must not depend on the mesh (`fem_ports3d` header "Phase"): max |delta S| compares S over
  the levels of a mesh refinement, and an edge coefficient has the sign of its edge.
- `nedelec_unknowns` counts the dofs before those of PEC and conductor elements leave, so models with large conductors
  are booked too high (fem_lossy_waveguide_walls_3d 2.9x).
- Iterative option nedelec_krylov (solvers sub file "nedelec_krylov"): the runtime is not a SparseDirectSolver, so it
  gets no fallback hooks and leaves no factor; whatever needs one (adjoint, mixing) refuses it.

Reduced sweep (`start_reduced`; solvers sub file "reduced_basis"):
- S(omega) is assembled exactly at every wavelength, only the solve is reduced.
- Tried and dropped: snapshots out of order (band edges first). Wave ports track order and phase of their modes from
  the previous frequency, so the S phases would change.
- The basis lives on the free numbering: a change of the free dofs inside a sweep raises.

Losses and power balance (fem_absorption3d):
- The losses use the blocks and rule degree of the assembly. A new volume coefficient or envelope term in `_assemble`
  must reach `element_losses` too, else the em_power_balance record is no longer exact and warns; the stored energy of
  resonances (`element_electric_energy`) too.
- A passive term that dissipates inside the model overrides element_losses. Ports must not: their power leaves.
- `absorbed_light.element_heat` (heat of a resonance per element) covers em_fdfd_bor on triangles too: it needs both
  types, and mechanics and superfluid import it from here.
- Coupled wavelength scan: setting `omega` marks the solver, `step()` solves again; `state_revision` tells the
  couplings that the shown field changed.

Error indicator (fem_indicator3d):
- A new kind of volume source adds its J to the currents in `error_indicator`, else the mesh refines wrongly around
  it.
- `_local_triples` repeats the local dof order of `fem.elements3d`: change both.

Not built: a driven solve on the Yee grid; an affine split of S(omega) (PML shell and port blocks are not affine);
probes and flux of the driven field; conformal PEC; 3D photogeneration (drift_diffusion is 2D).

## Full permittivity tensors on tetrahedra (fem_tensor3d)
- One convention for every EM type, D = eps E + j E x g for exp(+j omega t) (header). em_fdtd_3d reads the same eps_*
  names but no gyration; both types share `definition_tensor3d.SHEAR_PARAMS`.
- A gyration makes `FEMSystem3D.symmetric` False: general LU, no polish, no adjoint. Never test reciprocity of S
  there: S(g) = S(-g)^T. New code that assumes A^T = A reads `system.symmetric`, not the boundary conditions.
- `TensorMaterials3D.added` returns a new mass array on purpose: the energy blocks may be a view of the diagonal ones.
- Changes by solid_em_strain_optic_3d (`SHEAR_SHIFT_SLOTS`) are kept apart from the materials' own entries (`coupled`
  / `drawn`): mirror planes judge the drawn part only, faces only warn of a small coupled part. They belong to
  `solution_state`.
- Off-diagonal terms carry no dispersion. Complex ones exist at script level only: material arrays are real.

## Periodic ports on tetrahedra (fem_floquet_ports3d, definition_fem_floquet3d)
- The port operator is not symmetric (V = conj(U)), so the factor is a general LU even at normal incidence, and the
  estimate books it so. A real basis for k_t = 0 would bring LDL^T back; not built.
- The orders of a column come from the port as a DrivenMonitor3D (`records[omega]`): `wave_amplitudes` cannot tell
  which column it reads. Scripts call `port.record(fem, solve)` themselves.
- The order set is recomputed per frequency, so the bordered pattern can change inside a sweep; a kept factor that
  meets a new pattern is untested.
- Orders outside the set see a PMC-like condition: keep the port where they have decayed.
- loss sums the records of every periodic port: transmission into a PML face shows as loss.
- The build of the harmonic vectors (dense, port dofs x 2 x orders per frequency) is not in the time recipe.
- Open: Bloch-periodic gmsh meshes, waves of anisotropic or lossy port media, oblique cells, order-resolved
  Touchstone.

## Wave ports on tetrahedra (fem_ports3d, definition_fem_ports3d; fem sub file "Nedelec surface terms")
- Never flip h or beta by the side of the port: a backward mode flips H_t and the inward normal together, and the
  formulas hold on both sides (em3d_fem_wave_port_short).
- A port needs a natural (pmc) face: pec would pin its dofs, cpml absorb them. An interior port needs a PEC block
  behind every triangle; one inside the field without a block would be a mode source (not built).
- `pml_ring` of fem_modes and `fem3d.pml_shell_3d` must grade alike, else a port that reaches the PML reflects. The
  stretch of a solve is `shell_at(omega)`, not `fem.pml` (the settings), and a port takes its kappa.
- S entries of evanescent modes are field amplitudes, not power waves: S with them is not symmetric.
- `_port_mode` compares N of the 2D fields with N of the 3D trace: a failure means that the dof map or the face
  quadrature has changed.
- Modes are tracked in the solve order, so an unsorted wavelength list tracks across jumps. An exactly degenerate pair
  still mixes: only both modes in the port or an asymmetric cross-section helps.
- Rectangles only on builtin, non-swept meshes with sides on node planes; elsewhere whole_face with conductors.
- Open: half ports at mirror faces.

## RF surface terms on tetrahedra (fem_surface_terms3d, definition_fem_surface3d; core.touchstone)
- A new impedance-like term scales a kept `assemble_tangential_mass` (or `direction_terms`) per omega, so that the
  pattern stays fixed.
- Conductor regions: the feature adds the objects by `add_pec`, and the term claims the dofs of their surface at every
  assembly. A term never assembles volume elements of its region and never pins.
- Terms on outer faces need a pmc face: claims lift only the pinning by PEC elements, not that of a pec face.
- Wave ports read the 3D face types at their outline. An impedance wall that a port must see as metal is therefore a
  conductor object, never a pmc face with an impedance.
- Losses come from E_t, which closes the power balance to round-off; H_t from curl E would not.
- Eigenfrequency studies freeze passive terms at the target omega and leave ports and their claims out. A new passive
  term must work from `prepare` and `matrix` alone. (A superconductor without normal conductivity is exact there.)
- Superconductors take Z_s only from `core.superconducting_film.film_surface_impedance`. A sheet has one tangential E:
  films thicker than lambda are conductor objects, or a volume with a Drude pole omega_p = c0 / lambda without
  damping.
- A new port term reports its reference impedance as `result(omega)['impedance']`, else Touchstone export refuses it.
  Touchstone references are real and fixed per port, so wave ports need the reference_impedance of the touchstone
  feature.
- Open: a lumped port with a field that varies across its width; R / L / C loads without excitation (use a lumped port
  and ignore its column); impedance terms under Bloch or mirrors (untested); walls made from high-sigma materials.

## Curved elements (MeshSpec.geometry_order 2; fem sub file "Curved tetrahedra")
- gmsh and swept meshes only. Wave ports and lumped ports need flat faces (refused on curved ones).
- A new consumer inside an element takes the per-point P2 map (`curved3d`). The affine coordinates of a locator go
  through `curved3d.p2_reference` first.
- The error indicator keeps the affine geometry: an approximation of the marking only.

## Far field on tetrahedra (fem_far_field3d, definition_fem_far_field3d)
- U is |r E|^2 / (2 eta) in W/sr, not the arbitrary units 'power' of the FDTD far field.
- Surface = the window faces of every cpml face; mirror faces unfold by images, other face types are refused.
- radiated_power is the surface flux and the denominator of the directivity; radiated_power_far, the integral of the
  pattern, only checks grid and mesh.
- Every power of the drawn part that enters a ratio unfolds x 2 per mirror, as radiated_power does.

## Far field in a layer stack (layered_far_field3d, layered_near_to_far3d, layered_fem_far_field3d)
- `StackWaves` / `StackMoments` are one core for both solvers. FDTD sums separably (`LayeredNearToFar3D._add_pair`),
  tetrahedra over points (`SurfaceSamples`): change both with the core.
- `FarFieldExterior` picks the path. The default (closed box, homogeneous, no cone) stays the old transform with the
  same results and cost. With layers or open planes the surface flux also holds guided power, so there radiated_power
  comes from the half-space patterns and the flux is surface_power.
- FDTD reads the stack once before the first step: later material changes keep it. The default FDTD path assumes
  vacuum outside the box and does not check it.
- With subpixel smoothing and an interface inside a cell, give the layers: those read from the grid sit on cell edges.
- Interfaces given outside the model do not act back on the solve.
- Parity sectors (`core.mirror.combine_sector_far_fields`): a new far_field entry joins SECTOR_FAR_FIELD_TOTALS or
  _DROPPED, else the value of the first sector is shown as the combined one.
- Untested: the gpu scan of the material index, a model run on tetrahedra.

## Beam envelope on tetrahedra (fem_envelope3d, fem.envelope3d, definition_fem_envelope3d)
- The operator is not complex symmetric: `FEMSystem3D.symmetric` is False, also in the memory estimate. Reciprocity is
  S(k)^T = S(-k), never S(k) = S(k)^T: a column that drives against k is an unresolved backward wave.
- `solve.solutions` holds the envelope A, not E. A monitor runs under it only when it declares `envelope_safe`, which
  is right for outputs without a phase only; `fields_located` and the renderer apply the phase.
- The phase of a term goes into loads and amplitudes only, so its support must lie across k (`term_support_phase`).
- Not built: the bidirectional form. In a linear medium two envelopes couple only through boundaries, and their sum
  space is nearly linearly dependent on coarse elements; both need oscillatory element integrals.

## Harmonic generation on tetrahedra (fem_nonlinear3d, definition_fem_nonlinear3d)
- Conventions are those of the 2D nlfd package. The solve runs beside the pump: `self.driven` and the shown field stay
  the pump's unless `show`.
- A new type of boundary term implements `harmonic_twin`, else harmonic generation and mixing refuse it.
- Under a beam envelope the mesh must resolve the beat 2 pi / |n beta_1 - beta_n|. Waves generated backward are
  under-resolved although the power identity still holds exactly.
- Mirror faces and Bloch k are refused (`nonlinear_boundary_issue`); lifting that needs face types and phases per
  channel.
- Not built: cascades (chi2 THG), Miller scaling.
- A symmetry check (no TE20 from a TE10 pump) needs a mesh with that symmetry. The plain Kuhn split has none and leaks
  1e-5 of the power: mirror half a mesh, as the self-tests do.

## Coupled nonlinear mixing on tetrahedra (fem_mixing3d, definition_fem_nonlinear3d `nonlinear_mixing`)
- The nlfd loops (`solve_pump_depleted`, `solve_newton_krylov`) run on duck-typed channels, store and linearisation: a
  change of the iteration protocol of nlfd is mirrored here.
- Mixing runs before harmonic_generation, which refactorises the 'driven' slot of the pump.
- Every further channel keeps a factor in its own slot ('mixing', label, channel); the estimate books them in
  `_mixing_memory` and `mixing_time_counts`.
- A term whose `harmonic_twin` is itself (surface impedance, lumped port) is shared: prepare it again at the omega of
  the channel (`_ready`) before reading its amplitudes.
- Direct solver and direct sweep only: every iteration needs back-substitutions.
- Kerr and TPA checks: the closed forms are first order in dbeta / beta = phase / (beta L), and the solve lies 1.4
  times that below them. Agreement within a few % needs a long guide (1 m: 1.2 %, 0.25 m: 4.5 %), not a finer mesh.
- Not built: pseudo-arclength, lumped-port inputs under the envelope, free carriers, adjoints, the price of the
  polarisation in the time estimate. Untested: bistability by a power list up and then down.

## Inverse design on tetrahedra (fem_design3d, fem_adjoint3d, definition_fem_design3d)
- While `fem.design_systems` is set, `driven_system` refreshes only the mass data of the design elements. A new term
  of the matrix that depends on their eps beyond k0^2 eps M must be refreshed there too, or be refused with a design:
  else operator and gradient are silently wrong.
- The adjoint solve uses the forward factor because A^T = A. Whatever breaks that (Bloch phase, envelope, gyration, a
  nonsymmetric term) stays refused.
- `solve_harmonic_adjoint` takes the gradient before `_after_driven`: mixings and harmonics refactorise the 'driven'
  slot.
- Port modes are held fixed (`check_design_ports`). A change of the wave-port formulas needs the cotangent of
  PortPowerObjective3D changed with it (its AssertionError says so).
- With extrude_axis 'z' the drawn outline is the design; the elements follow it only to about their size.
- Not built: design regions of em_eme_3d, a design under a Bloch phase (needs the transposed solve) or an envelope,
  design of sigma_e, poles or mu_r.
