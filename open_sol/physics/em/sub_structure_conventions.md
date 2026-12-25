# open_sol/physics/em - conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). EM gotchas; the EM loss protocol and thermo-optic
slots are in `open_sol/coupling/sub_structure_conventions.md`. Current state, no changelog.

## Registered EM types (catalogue; details in the sections below)
Registration order: `definition.register` (FDTD before FDFD: the FDTD material Params stay first per name); each
type's vocabulary and refusals are in its help texts and validation.
- `em_fdtd_ez` / `_hz`, `em_fdfd_ez` / `_hz` (in-plane; only em_fdfd_hz has eps_xy with its 'sum' slot eps_xy_update,
  and gyration_z: section FDFD).
- `em_modes` (xy = waveguide cross-section; no other EM type in its model, except em_fdfd_ez / _hz in a thermal_noise
  study), `em_fdfd_bor` / `em_fdtd_bor` ((r, z) half plane; no other EM type), `em_fdfd_conical` (z-invariant
  structure at out-of-plane k_z): the 'modes' material vocabulary.
- `em_fdfd_sphere` (spherical domains over theta 0..pi only: the (r, theta) half disc or the 1D radial line; registered
  last; 'ez' vocabulary without eps_zz): multipole terms on the radial line, section "Spherical multipoles".
- Gyration (`schema.GYRATION_PROPERTY_NAMES`): a type reads a component only by declaring its material Param;
  validation refuses a non-zero one in a model holding an EM type that does not (`definition_common._material_issues`).
- Root rule "allocate where needed": poles comply in E_z, H_z and FDFD (masks cropped to their box), FDTD PEC keeps
  (bool on the PEC box), H_z `eps_x` / `eps_y` (only for a nonlinear medium), da / db / ca (one value while uniform),
  ez `jz_total` (on the Drude union box; state() expands a full-grid copy per read, so a reader never keeps it live);
  not yet: 2D q_accum (full grid, unlike em3d), hz pole / nonlinear power totals and their cell masks (full grid),
  TFSF outline masks, FDFD CSR matrices.

## Imports (inside physics/em; the cross-package rules are in the root file)
- `physics/em/__init__` imports solvers.fdfd_2d / modes_2d last (they import most siblings; `solvers/__init__` leaves
  them out). Host-only modules say so in their header.
- Definitions share `definition_common` (validation blocks, run-time estimates of the host-solved types, apply
  callbacks; (r, z) helpers in definition_bor) and `memory_estimates` (`host_factorization`,
  `_fem_resonance_memory_estimate`, `_fdtd_bor_members`): reuse, never a local copy. em_modes, em_fdfd_bor and
  em_fdfd_conical solve on the host on either backend: their recipes pass `backend='cpu'` to solver_work (line_block
  'shifted' factors stay on the run backend).
- Self-test helpers live mostly in `selftests` (also selftests_fdfd `cpu_specs`, selftests_mode_ports
  `slab_waveguide_spec`, selftests_bor, selftests_eigenfrequency, selftests_focused_beam `focused_beam_feature`, which
  the mechanics Brillouin self-tests import): grep the sibling imports before writing one.

## FDTD and shared EM
- A formula for a lossless outer (incidence, exterior, surrounding) medium takes eps / mu through
  `materials.outer_medium_value`: the real part, with a `model_check` warning for a loss tangent up to
  SMALL_LOSS_TANGENT, an overridable refusal above, a plain ValueError for gain or a real part <= 0 (thin_film and
  rcwa: their own rule, which also overrides gain). A formula whose caller has reported the medium already passes
  `reported_elsewhere()`.
- A refusal judged at validation is reported there: the feature's apply passes `reported_elsewhere()` to the solver
  call, whose default is the domain's ModelCheck (scripts). One that validation only previews (focused-beam media) is an
  error there at level 'error' and is reported by the solve at 'warning'.
- Permittivity array / slot names per polarisation only from `placement.PERMITTIVITY_ARRAYS` / `PERMITTIVITY_SLOTS`
  (hz reads eps_xx / eps_yy, never eps_r), never literals. A direct MaterialGrid write is followed by
  `em.materials_changed({...})`, else coefficients, source calibrations and the sigma_e loss boxes stay stale (a
  sigma_e write then loses heat outside the old box).
- MaterialGrid allocates no array by itself: EM arrays come from `materials.register_em_arrays` (FDTD engines,
  FDFDPhysics) and the EM material_schema, so an eps_r write before any E_z solver exists raises; code outside EM
  checks `property_names()` first.
- Both FDTD engines subclass `fdtd_2d_base._YeeEngine2DBase` (the hooks a new engine fills: its class docstring); the
  cell-mask helpers there (`record_dispersive_region`, `add_pec_cells`; array checks: `core.backend.check_backend_array`)
  also serve FDFD, em_modes, BOR and EME. EM solvers take cell geometry and per-polarisation vocabulary from `placement` and
  `boundaries.solver_boundary_config`: reuse, never copy (messages and checking order stay those of EMPhysics).
- Backends: every FDTD-path kernel is a `core.kernels` twin (core sub file "Kernel twins"): a new kernel gets its numpy
  twin in the same edit, host reads via `to_host`; sources and monitors take `xp=` (None = the default backend: EM
  solvers pass `domain.xp`). Selftests `em_fdtd_cpu_gpu` / `em_fdtd_cpu_gpu_media` (heavy).
- Stepper precision ('single' | 'double', STEPPER_ROLE): `EMPhysics(precision=)` builds fields /
  BoundaryManager / CPMLSided / TFSF with `dtype=`; every field-side array (coefficients, spacings, CPML, pole buffers,
  jz_total, TFSF aux) is in the fields' dtype and kernel scalars are numpy scalars of it (`engine._real(...)`,
  `_dt_real`, `_inv_dt_real`), never DTYPE(...). float32 also under double: MaterialGrid arrays, coupling slots,
  q_accum, source profiles / calibrations, FieldProbe traces, box DFT spectra (complex64; line spectra complex128),
  subpixel coefficients (scattered into float64 ca / cb), the Courant check; PEC keeps are bool; renderers return
  float32, state() float64. Selftest em_fdtd_double_cavity_phase (heavy). The double stepper keeps float64 cb / da /
  db although its materials are float32 (a float32 cb would only perturb eps by its own float32 rounding): not changed
  because every cb reader (CPML, poles, ports, calibrations, subpixel) would need a mixed-type argument.
- Coefficient storage (`fdtd_2d_base` class docstring): da / db are one value while mu_r and sigma_m are uniform, ca
  (hz ca_x / ca_y) the value 1 while sigma_e is 0 everywhere, else per cell for good (no switching back). The checks
  run at each H rebuild / after each sigma_e change (`materials_changed` calls `_sigma_e_written` BEFORE the E rebuild,
  finalize too): a sigma_e write without materials_changed leaves ca = 1 (the ohmic box is stale the same way).
  `engine.da / db / ca / ca_x / ca_y` are full-grid READ views (a zero-stride broadcast when uniform): ufuncs,
  ElementwiseKernels and numpy read them; a RawKernel takes the storage tuple (`_h_coefficients`, `_ca_coefficients`)
  and its int flag; never write or `ravel()` a view (a cupy ravel of a broadcast copies: writes are lost; subpixel
  scatters cb alone while `uniform_ca`). A reader that keeps a view across steps reads it again per use (mode-port line
  corrections): the view is replaced when the layout turns per cell. cb / cb_x / cb_y are per cell and never
  reallocated (pole, media and port box views). Selftest em_operators_consistency part F: both layouts bit for bit.
- Parked material arrays (model path, gpu; core sub file "GPU memory"): `definition_common.
  fdtd_parked_material_arrays` (the shared `parkable_material_arrays` rule over `EMPhysics.PARKABLE_ARRAYS`: every
  material array; the permittivity arrays and sigma_e stay with a nonlinear / gain / phase-change medium, an
  array whose state field a material expression or field_transfer reads: `state_arrays_read`)
  lists what `EMPhysics(park_arrays=)` moves to the host at create, before the engine allocates (the build peak never
  holds both). Readers of such an array go through `MaterialGrid.device_array(name, index)` (renderer windows, mode
  port rows, TFSF outline region, harmonic energy window, subpixel gathers: whole array), `materials.material_state`
  (state(): a device copy per read), `xp.asarray` of a line (sheet calibrations), a host reduction (`_single_value`,
  `_all_zero`, `_bounding_box`, `material_values`: the Courant check) or uploaded x-row blocks
  (`material_row_blocks`: H and ez E rebuilds; the hz E rebuild reads neighbours: whole uploads); per-step readers
  keep their own device copy (ez sigma_e on the ohmic box, hz sigma_e on the q_accum_hz loss box, which the kernel then
  indexes by box: its sigma_on_box flag). A new reader of a PARKABLE
  array does the same, else it breaks on the gpu model path only (the cpu backend never parks). Estimate:
  `_parked_fdtd_items`; the `em_fdtd_cpu_gpu*` parity cases compare parked (gpu) with unparked (cpu) runs.
- Yee edge: on a non-periodic axis the last face row is never updated and cell 0 reads its missing lo face as 0, so
  the grid edge is PMC (ez) / PEC (hz) half a cell beyond the outermost centres (only cpml sides see it).
- Solve method (model sub file "Solve methods"): `fdtd_solve_methods.fdtd_solve_method` serves em_fdtd_ez / _hz and
  em_fdtd_3d (time loop; frequency_domain pulse) over the labels their estimators book (study run / transient / host
  items; kept ones show as held from the build), and its fields step prices the recipe's step item: the recipe
  labels are its `YEE_*_RECIPE` constants. A new study item, step-loop stage or stop rule of the pulse changes it.
- Times: a source injects at the centre time of the update it follows (E: t+dt/2; H: t), never the new field time
  (dt/2 late makes DFT / S(omega) lead the FDFD phasor by e^{+j omega dt/2}); when monitors run, H-type fields are dt/2
  behind E (`monitors.py` re-times them). Step order: each engine's `advance` docstring.
- PEC: cb = 0 (and a per-cell ca = 0) is folded in at the end of every E-coefficient rebuild (`_fold_pec_keep`: a new
  coefficient path ends with it); the per-step keep re-zeroes only `_pec_box` after injection and wall re-pin. With the
  uniform ca = 1 a PEC cell keeps its previous E (0): a new writer of PEC-cell E between the E step and the keep must
  stay before the keep. Keeps are bool arrays on `_pec_box`; `_apply_pec_keep(keep, box, arrays)` applies them to
  arrays on another box (poles), never a full-grid keep.
- Conformal PEC (solver_defaults.conformal_boundaries; method: `conformal_pec.py` header): `pec_cells` stays the
  staircase mask (ports, poles, calibrations, FDFD read it); the engine gets the conformal data once in `finalize`.
  The stability floors bite at courant 0.99 (disk-cavity errors ~ 1 / R), courant_factor 0.7 relaxes them (selftest
  conformal_pec_operator). The floors scale the vacuum leap-frog limit by the cell's mu_r (eps - pole term), the
  Courant check's terms (`EMPhysics._conformal_stability_scale`), so high-index cells floor less and pole media stay
  stable. Not conformal: BOR, the Courant check, calibrations.
- Conformal poles (same option, FDTD only; `conformal_poles.py`): `definition_common.write_dispersive_materials` reads
  `BuildContext.conformal_locator_of` and passes ConformalPoleWeights to every pole's `add_dispersive(weights=)`;
  `dispersive_regions` keeps the cell mask, the Courant check reads `_pole_stability_regions`. Not conformal: FDFD /
  em_modes poles. Selftests em_conformal_pole_weights, em_conformal_drude_film (heavy).
- FDTD step graphs (gpu; capture rules: root file; what each graph holds: `fdtd_2d_base` header, fused rows:
  `boundaries`): fields, psi, ca / cb / da / db, the 1D spacings, the conformal arrays and the H_z pole face totals are
  rewritten in place only, never reassigned (graphs and the H_z pole face views hold them); a new replaceable input of
  a block joins its key (a new `set_conformal_*` tuple changes the H key, the coefficient storage tuples' ids are in
  the H / E keys; poles are only appended, their counts, the accumulate flag and the nonlinear component list's id are
  in the E key: `_media_key`). Poles and nonlinear media join the E graph unless a gain medium or the eager row copies
  (`fused_walls` False: < 3 cells along a pinned axis) sit between them; an accumulating pole adds its dissipation
  inside its update launch (q_accum / the hz face totals are allocated once and reset in place, the hz zero fills
  inside the graph too), so a new pole / medium loss term must stay inside that launch or make the media eager. A
  change of what is captured updates `definition_fdtd.fdtd_time_step_estimate` (its per-feature launch tables).
- FDTD quiet steps (`fdtd_2d_base._StepSchedule`, `_quiet_step`): every source has `step_launches(engine, table)`
  (zero-argument launches reading a `core.step_tables.StepTable` row at its device step index), no source array, gain
  medium or row copies: injections, re-pins, PEC keep (`pec_keep`), line DFTs and the table count join the H / E
  graphs. A launch keeps its arrays for the schedule's life: a source that replaces an array it reads (a re-solve,
  `set_bloch_phase`) bumps its `step_launch_version` (in the schedule key); a coefficient it reads must be in the graph
  key (ModeSource db: the H storage id). A source without `step_launches` makes every step eager (still correct). Table
  values follow the eager values (`DTYPE(amplitude temporal(t))`, NEP 50 float32 product) up to numpy's vectorised sin
  / exp (1 ulp float64); a 0 entry adds 0 where the eager path skips. The hand-off to a multi-step graph calls
  `table.prepare(n_step, t, steps_ahead=N)` first.
- FDTD step blocks (`advance_steps`, fed by `EMPhysics.advance_ticks` through the runner hand-off): a run of quiet
  steps (`_block_steps`: also no q_accum, every FieldProbe taken by the probe rows, no box DFT sample due inside) replays
  as one graph of the raw H / E blocks repeated (`_advance_block`, powers of two up to `STEP_BLOCK_STEPS`), then
  `_finish_step` per step on the host. It must stay bit-equal to per-step `advance` (selftest em_fdtd_step_blocks): a
  new per-step host action of the quiet path goes into that per-step loop or makes `_block_steps` return 1.
- FDTD probes (gpu): FieldProbes are recorded at the end of the E graph (real set read) (`core.monitors.FieldProbeRows`); a
  quiet step writes nothing E-side after it, otherwise they are re-sampled after the eager tail per
  `_probes_need_resample`: a new eager E-side writer after the E graph joins it.
- Line DFT monitors (flux, mode, NF2FF: `_LineSpectra`): on the gpu one `line_dft` RawKernel updates every spectrum and
  field set (gpu only, as `FieldProbeRows`: the cpu keeps the line twins); its spectra are column views of one buffer
  (the layout reads basic-index views: a fancy-indexed sample raises).
- Box DFTs (DFTMonitor, em3d DFTPlane3D / HarmonicAccumulator3D) batch their samples (`monitors._BoxDFTBatch`;
  method, B and memory caps at `DFT_BATCH_SAMPLES`): a sample waits in a float32 ring until the ring is full or the
  spectra are read, so every reader and in-place writer (harmonic normalisation) goes through the flushing accessors
  (`ez_dft` / `hz_dft` / `ex_dft` / `ey_dft`, `spectra`, `spectrum()`, `flush()`), never `_spectra` / `_wrapped`. A
  new box DFT builds `_batch_terms` beside its per-sample launches (B = 1 keeps those) and books the ring
  (`box_dft_batch_bytes`). The slot counter is host state: box DFTs stay eager (outside step graphs). The run-time
  estimate still streams the spectra and the ring per step (an upper figure). Self-tests em_dft_batch_consistency /
  em3d_dft_batch_consistency.
- Wall re-pin: both engines re-pin the outer-face rows after injection (a new engine must too), so a source on a
  pinned row / face does nothing (line / point / mode sources warn). `_walls_need_repin` skips it only for the exact
  point-source types of `_point_source_cells` clear of the walls and no post-wall writer: a new source type or post-wall
  writer re-pins until listed there. An E_z symmetric face next to the copied row is frozen, not re-zeroed, so an
  injection there accumulates.
- H_z face values and faces <-> centres only through `yee_grid` (its face-material comment is the definition): port
  modes are exact only while FDTD, FDFD, slab modes and sheet calibrations agree; the fused `e_face_coefficients`
  kernel inlines the mean, so a weighting change updates it too (em_operators_consistency part E).
- Sources are current-calibrated (`sources.py` calibrations; what users are told: the `definition_common` help texts):
  FDTD sheets use |eta / cos(kappa/2)| at the centre frequency, FDFD the exact complex value. Calibration is lazy
  (dirty flag, applied in `EMPhysics.step` / `finalize`): before `finalize` calibrated sources inject 0 and
  `engine.advance` alone never recalibrates. Injection weights carry cb: recompute them when it changes, never freeze.
- Courant: `EMPhysics.finalize` checks Yee + leap-frog pole stability per cell incl. PML (poles are NOT stable whenever
  Yee is: eps_inf = 1 aluminium needs dx <= ~5 nm; selftest em_drude_courant_bound), then the subpixel-averaged eps at
  every interface location with the face-mean pole weight (a Kottke mean can fall below a pole cell's eps_inf:
  `_check_smoothed_courant`); scripts skipping `finalize` and runtime slot rewrites are unchecked. A run past an
  overridden check (also the BOR stepper's, and a phase-change medium with a phase of Re eps < 1) sets
  `watch_divergence`: `stop_if_diverged` looks at the fields every DIVERGENCE_CHECK_STEPS steps and raises. Other
  time_dependent runs have no such look (the pulse and coupling loops have their own).
- J.E accounting runs only while `engine.enable_q_accum` (the model enables it for track_absorption or any reference:
  `definition_common._q_accum_referenced`); `absorbed_power` = the current window, else `last_q_accum`, else zeros;
  without em_heat_joule the window is the whole run. `last_q_accum` is a HOST array (gpu: pinned, filled by an async
  copy at each `reset_q_accum`, no sync): read it only through `host_last_q_accum()` (waits for the copy).
- Poles (em3d too): the velocity-form ADE and the cb factor of the E correction are derived in the
  `fdtd_ez_2d_kernels` / `fdtd_hz_2d_kernels` comments; a new pole path follows them (never J from the predictor
  E^{n+1}, never a1 P^n + a2 P^{n-1} in float32). 2D pole loss is the dissipation form (-d / D) xbar^2 of the discrete
  ADE (fdtd_ez_2d_kernels "Pole loss in dissipation form": exact for the rounded coefficients, no stored polarisation
  energy as heat, cw cycle mean = the J.E work's); em3d still counts the two time-centred J.E work halves. A new pole
  kind derives its own identity (its dissipation term), never the J.E work.
- Boundaries (`boundaries.py`; config checks, CPML row layout, psi coefficient rule and wall / mirror rows are stated
  there): CPML rows only from `cpml_side_rows` / `cpml_axis_profiles` (em3d `cpml_slabs` too), never re-derived. ez
  and hz walls are half a cell apart. A mirror face's `npml_sides` padding is one ghost cell, not CPML: code sizing
  CPML reads the bc type, never npml_sides alone (`_cpml_psi_bytes`). The 2D CPML runs inside the Yee kernels
  (`CPMLSided.kernel_arguments`: per axis a row map, b / a / inverse-spacing rows and psi of every field set; a new
  2D Yee kernel takes them through `CPML_AXIS_PARAMS` / `cpml_psi_step`, its host twins through `host_cpml_step`).
- Bloch k != 0 (FDTD mechanism: `fdtd_2d_base` engine init and `_FieldSet`): EME refuses it
  (`operators.check_zero_bloch`), `cross_section_modes` handles it for em_modes, conical and em_fdtd_3d ports; any
  other caller checks k itself. Probes, renderers, state() and couplings read the real set only; enable_q_accum and
  C5 media raise. The Yee kernels step both sets in one launch (gridDim.z = n_sets, set 1 reads set 0 at the wraps
  with the negated sine); other new wrap kernels take the partner fields + wrap sines of `_FieldSet`. A face-to-centre mean of
  cell 0 across a phased wrap takes e^{+j k L} (DFTMonitor `wrap_angles` from `bloch_phase_angles`: a new
  constructor passes them). Known gaps: the real-set renderer's hz collocation of cell 0; mode ports solve k = 0
  (validation warns).
- Unfolded results (`core.mirror`): flux multiplies by `placement.line_mirror_factor` (extra
  'mirror_factor'; monitor objects stay raw; flux adjoint objectives carry it), Session 'integral' likewise; far
  fields add the image contour (`NearToFarGeometry.images`). Not unfolded: 2D mode-port powers, source 'power',
  probes, DFT monitors.
- TFSF (FDTD and FDFD, uniform or graded; `placement.tfsf_box_cells`): +x only; FDTD injects the vacuum incident
  field, FDFD the background's (`materials.tfsf_outline_warnings`); amplitude = incident E_z (hz: E_y).
  `monitors.near_to_far_pattern` is the one far-field formula (FDTD re-times H spectra by e^{+j omega dt/2} first);
  far_field 'power' is FDTD |pattern|^2 / eta0 'a.u.' (no 1/2) but FDFD / (2 eta0) 'W/(m rad)': compare the two
  only with that factor.
- Every scripting line feature takes `(axis, position, span)`, axis 'x' = line along x at y = position; the flux
  monitor objects (FDTD, FDFD, BOR, conical) store the flux direction as `.normal`, never `.axis`. `flux()` = Yee discrete Re(E x H*) (no 1/2)
  through the line cell's hi face, > 0 toward +x/+y. DFT phases use the actual sample time (hz H_z: t - dt/2). hz
  DFT / renderer E collocate to centres (the harmonic accumulator keeps the raw faces: DFTMonitor `face_samples`,
  collocated on read), hz `state()` omits staggered ex / ey; probes stay raw (H dt/2 older); ez renderer hx / hy stay
  raw face samples. A loss from hz E is face-wise (cell share x |E_f|^2), never |centre mean|^2: E_normal jumps at
  metal interfaces.
- Every physics/em renderer exposes e_abs, e_intensity and h_abs at centres (`renderer._MODULUS_FIELD_INFOS`).
  Renderers of centre-field dicts subclass `renderer.CentreFieldRenderer`; the FDTD pair dispatches in
  `_FDTDRendererBase._fdtd_field`.
- Snapshot solutions (root rule; contents per solver: its `solution_state` docstring): harmonic FDTD phasors, modes
  and resonances are selected, never copied; restores never call materials_changed or reassemble; FDFD keeps the
  adjoint gradient only when computed for that solve, else `eps_sensitivity` raises on the restored snapshot.
- Monitor results: dft_fields / far_field carry 'quantity' (plots, GUI read it); flux_spectrum 'unit' FDTD 'a.u.'
  (dt-weighted), FDFD 'W/m'; hz dft_fields with freq_index adds 'hz_intensity' (absent from loaded Results). One
  shared source waveform (coupling drives not counted) adds cw-equivalents (`results.shared_waveform_spectrum`).
- DFT spectra are dt-weighted (flux ~1e-40): form products in float64 on the host (float32 flushes to 0) and use
  relative thresholds only. Result maps take `viz.visualization.dft_map_edges`, never `viz.common.edges_from_centers`
  (downsampled maps).
- DFT decimation (`monitors.dft_sample_interval`): `EMPhysics.finalize` sets m only at n_step 0; coupling drives are
  not in the bound; monitors added after finalize keep m = 1. Any S(omega) compared with a monitor must use its grid
  (`waveform_spectrum(..., m)`).
- Convention (E7): exp(+j omega t); DFT accumulates exp(-i omega t) dt; lossy Im < 0; PML s = kappa + sigma/(alpha +
  j omega eps0). `susceptibility(omega)` is the continuous chi (FDTD differs at O((omega dt)^2)).
  `dispersion.complex_permittivity` takes one component; H_z callers face_average first.
- nk_fit (`material_fit`, host only): `fit_drude_lorentz.jacobian` is closed-form, so a change of a pole formula
  (dispersion) or of the residual scaling updates it. `DISPERSION_POLE_PARAMS['nk_fit']` has no pole class: every
  solver path sees the expanded drude / lorentz dicts.
- A1 operators (`operators.py`; layout, stretch, edges and Bloch wraps in its header; selftest
  em_operators_consistency): `KeptYeeOperators` / its Helmholtz plan share their index arrays with every op they
  issue (all omegas): never modify ops in place, eliminate_zeros or sort them (the plan keeps zero weights explicit so
  a wavelength scan refreshes cuDSS on one pattern). eps_xy couplings are added after the Helmholtz sum. On the device
  never multiply by a sparse diagonal (`diags(...) @ A`: a cuSPARSE SpGEMM whose workspace grows with the rows, 5e6
  rows asked 6.5 GB); scale stored entries (`_column_scaled`, `_kept_entries`, `_entry_rows`).
- Slab modes (`slab_modes`, A3; branch, normalisation, overlap and degenerate pairs: its header and docstrings): nearly
  real roots keep Re k_t > 0 (a tiny Im of either sign from a PML must not reverse a guided mode), the rest decay
  (Im k_t < 0; `_GROWING_BRANCH_RELATIVE`, header); compare asymmetric lines only after `align_phase`; complex lines above
  `DENSE_COMPLEX_MAX_CELLS` shift-invert near max Re q and can miss modes far above it (an ARPACK failure there is a
  RuntimeWarning and a dense O(n^3) solve: slab_modes has no solver, so no runtime_warnings list).
- Mode ports (`mode_ports`; span ends: `PortLine`): PortLine serves FDTD and FDFD ports and never reads
  `physics.engine`. ModeSource is a one-sided TFSF line exact at f0 only: fraction_* report off-f0 leakage as
  reflection / transmission loss (help texts say so); it warns above bandwidth 0.6 (env cos is no Hilbert partner of
  env sin). After the first step ports re-solve on material drift (`ModePortSetup`, warnings into the append-only
  `runtime_warnings`). ModeMonitor fraction_* / phase_* need exactly one ModeSource (its sampled S(omega) on the
  monitor's grid).
- S-parameters of mode ports (`definition_sparameters`, feature 'sparameters' of em_fdfd_ez / _hz, em_fdtd_ez / _hz,
  em_fdfd_bor, em_fdtd_bor): two ways. With a `source_port` (the only one of the BOR types) one run = the column of the
  one mode_source, built only from the mode monitors' own results (fraction_* / phase_*, through
  `session.feature_result`), phases against the source; validation twins the result's refusals. Without one
  (`sparameters_feature(sweep=)`) every port is excited in turn. em_fdtd_3d's own feature, EME and the 2D sweeps share
  the helpers of this module (parse_ports, port issues, result, pulse estimate): a rule for every sweep goes there.
- Port sweeps (`port_sweep`: ports, waves, S = B A^-1, checks, the pulse per port, shared with em3d.port_sweep3d;
  `port_sweep2d`: slab lines): the feature makes the sources from its monitors, `finalize` binds them. FDTD
  (PulsedPortSweep2D): the port_sweep study, one pulse per port. FDFD (HarmonicPortSweep): no study of its own, `_solve`
  hands every factorised omega to `solve_ports`, one right-hand side per port through `_solve_excitation`, so anything
  added to a driven solve belongs in `_solve` when it is per system and in `_solve_excitation` when it is per source.
  The solution, `sources`, state arrays and other monitors hold the last port; what feeds the solution back into the
  model is refused (`_solution_readers`).
  - `reset_state` of the 2D engines (`_pole_state_arrays`) and `port_sweep2d.reset_monitor` zero in place every array
    that carries state from step to step (the step graphs hold them): new engine state or a new monitor kind joins them,
    else the second column holds a rest of the first (S12 != S21 in `em_port_sweep_slab` is the symptom).
  - S refers to the transverse E of each mode (header of port_sweep2d): the hz modes are phased by H_z, so the negative
    wave and the axis sign enter there and nowhere else (`em_port_sweep_fresnel` checks the reflection signs).
  - `category == 'source'` misses the pulse of a sweep: rules about launched light ask `port_sweep.drives_pulse`.

## em_fdtd_ez / _hz on triangles / cuDSS: decision (nothing implemented)
- Decision: tensor Yee only, as em_fdtd_3d (em3d sub file "em_fdtd_3d on tetrahedra / cuDSS"); `grids =
  (TENSOR_MESH,)` refuses a 'triangles' mesh. The 2D steppers hide no linear solve worth cuDSS (ports / TFSF are 1D
  tridiagonal lines). 2D DGTD only if a reference case misses its target with the cheaper local fixes (conformal
  PEC / pole weights, subpixel smoothing, graded meshes); 2D FETD rejected (a solve per step): conforming
  frequency-domain answers belong in em_fdfd on triangles.

## Nonlinear and gain media (C5; solvers/fdtd_nonlinear, solvers/fdtd_gain, definition_nonlinear)
- Domain features `nonlinear_medium` / `gain_medium` of em_fdtd_ez / _hz (em_fdtd_3d has its own kernels on the same
  parameters and coefficient functions: em3d sub file), not material properties (allocated on
  their selection's bounding box); Bloch k != 0 and the double stepper are refused, frequency_domain studies too
  (model_check overrides: a spectrum valid only for this pulse amplitude). Kernel
  physics: the module headers and `_correction_kernel`; step order: `update_e` / `_e_media_after` (nonlinear `correct` stays the
  last correction: it subtracts the linear update). Cached box views of `_nonlinear_components()` assume those
  arrays are rewritten in place only: without a gain medium `store_previous` / `correct` replay inside the E step
  graph (their scalars fixed for the engine's life; `_rebuild` reassigns `components`, whose id is in the key).
- chi2 = 2 d_eff x per-cell poling sign, NOT scaled by n0; one scalar per component, no tensor / cross terms (crystal
  tensors: physics/nlfd). `kerr_data` 'material' (2D and 3D) fills n2 / tpa_beta from the library entry through
  `library_nonlinear.with_library_kerr`: a new reader of the feature values does so first. hz acts per in-plane
  component on its own faces (E_i^2, not |E|^2): exact for a field along one axis only. n0^2 (Kerr, TPA, FCA / FCD scale) = the live permittivity array + Re chi of the poles at the pump
  (`set_dispersive_regions`, called by `EMPhysics.finalize`; stepping with poles before it raises).
- The TPA conductivity must be time-centred (`_correction_kernel`): a lagged (E^n)^2 gives a Kerr phase error that
  loss-only checks miss. A dispersion-free slab phase-matches the third harmonic, which with TPA cascades back as
  extra phase loss (analytic_nonlinear_tpa_kerr_slab).
- Loss: TPA + FCA work goes into q_accum (ez) / the hz face nonlinear power totals, split by the medium's own cell
  mask (`_nonlinear_cell`, beside the poles' `_pole_cell`: a metal | Kerr face gives each power to its own cell). Gain
  work is not counted; both media are outside the build Courant check,
  sheet calibrations and port mode solves.
- A tight gain-threshold reference must use the leap-frog line (W = (2 / dt) sin(omega dt / 2), gamma sin(omega dt) /
  dt, sigma cos(omega dt / 2)): the continuous line is 7 % off at omega dt 0.22 (analytic_gain_threshold_cavity).
  Not done: lasing above threshold (the resonance fit drops growing poles), hz cross-component Kerr / TPA terms.

## Phase-change medium (C5; phase_change, definition_phase_change, coupling/definitions_phase_change)
- Feature `phase_change_medium` of all four in-plane types (`PhaseChangeMedium` in `solver.phase_change_media`)
  OWNS eps / sigma_e of its cells: each update rewrites every permittivity array and sigma_e, then one
  `materials_changed`.
- Driven only by coupling `heat_em_phase_change` (its transform calls `update_phase_change(em, T, heat.time)` and
  returns None: a slot array cannot carry the heat time). It declares '' writes of every permittivity slot, so the
  writer rule refuses thermo-optic / Pockels / field_transfer / state-dependent eps on that physics. A repeated time
  (end-of-run flush) is a no-op.
- GST-225 numbers live once in `phase_change.GST_225` (library materials read it too). Kinetics: `Kinetics`
  docstring (the rate cap above T_fast keeps a melt-quench amorphous).

## Harmonic FDTD (em_fdtd_* in a frequency_domain study; harmonic_fdtd.py)
- Flow: `model.study._run_frequency_domain` docstring. `attach_harmonic` before the first step (after it: ValueError) appends a
  `HarmonicAccumulator` (DFTMonitor, complex64, own `dft_sample_interval`) to `monitors`; all sources share one
  gaussian / ricker waveform (`shared_pulse`, validation `definition_harmonic_fdtd`). The 2D, em3d and BOR accumulators
  subclass `HarmonicAccumulatorBase` (normalize once, select, omega; 1 / S with its zero guard and the
  outside-spectrum warning: `inverse_spectrum`), never a copy.
- `normalize` divides once by `results.shared_waveform_spectrum` (S over steps 1..n_step; BOR: `shared_spectrum` of
  solvers/fdtd_bor), so phasors follow the FDFD convention (phase 0 = DFT / S); changing the accumulator's sample grid
  breaks that. Feature monitors keep unnormalised spectra. Renderer fields carry `requires_study` (`schema.FREQUENCY_DOMAIN_STUDY`, also the BOR FDTD's);
  `harmonic_primary` is the default stored field; `absorbed_power_harmonic` takes the continuous chi at the centres
  (hz per component: -Im eps_cell x the face mean of |E_f|^2 of the raw face phasors, the q_accum_hz split and the
  FDFD q_abs form; the non-periodic grid-edge lo face counts 0). A calibrated sheet source is exact at f0 only (elsewhere its
  |eta / cos| mismatch).
- Self-tests em_harmonic_fdtd_vs_fdfd (pins both source signs), em_hz_harmonic_fdtd_slab (only the last wavelength
  stays live: read stored snapshots); template cylinder_harmonic_fdtd. Result `harmonic_pulse` -> summary.json (api).

## FDFD (em_fdfd_ez / em_fdfd_hz)
- `FDFDPhysics` (HarmonicEMShell) shares EMPhysics' attributes (domain, sources, monitors, dispersive_regions,
  pec_cells, permittivity_arrays, ...), so PortLine, couplings and the Visualizer treat both alike.
- Backends: every array on `self.xp` (cupy + cupyx CSR or numpy + scipy CSR), masks included (but the host system
  arrays and parked plan: "Where the system lives" below); eigenfrequency gets host
  copies; sources keep host arrays until the first solve (`fdfd_sources._on_backend`). Shared with FDTD, so they must
  stay backend-neutral: `materials.register_em_arrays`, PortLine `_host_rows`, PhaseChangeMedium, `_phasor_part(xp)`,
  adjoint.py, DesignRegion. Self-tests em_fdfd_cpu_gpu, em_fdfd_adjoint_cpu_gpu.
- Conventions: harmonic.py header (exp(+j omega t); every FDTD source ADDS +c J s(t), so J_F = -J_std and the FDFD
  keeps the FDTD amplitude meanings: phase 0 = FDTD DFT / S(omega)); u at cell centres on the A1 flat index, assembly /
  solve / `solution` complex128; FDTD sin carrier = phase -90, `phase` [deg] 0 = cos. A line current gives E_z =
  +(omega mu0 I / 4) H0^(2)(k r), H_z = +(omega eps0 K_m / 4) H0^(2)(k r) (em_fdfd_line_current_hankel).
- Power balance (`fdfd_power_balance`, summary.json conservation em_power_balance): `_solve` takes P_src from the rhs
  (overwriting it: its last use) and, with record_monitors, the rest after the monitors; the worst solve is kept
  (`conservation_records`). Each term also returns its gross (sum |per-cell / per-face piece|), the residual scale:
  TFSF without a scatterer nets every term to roundoff. It is the discrete Yee Poynting identity of the window cells (module header): a new
  operator term (a loss, a face weight, a source written outside the rhs) must keep it exact or join the skip
  reasons, else every run of it warns / fails. A source that also writes the physical E on faces (hz face currents)
  needs `face_currents`, so the balance takes the equivalent-M E.
- Reduced wavelength sweeps (`start_reduced_wavelengths`, solvers sub file "reduced_basis"): `_solve` routes the driven
  solution through `_driven_solution`, so every driven-solve path that should honour the sweep calls `_solve`; the NLFD
  iterates and `solve_moved_beam` do not (no sweep runs there). `plan_harmonic_frequencies` plans no line-block batch
  while a reduced sweep runs. Self-test em_fdfd_reduced_sweep.
- hz face eps (`yee_grid.face_average`, arithmetic with subpixel off): a change of it breaks the EME identity
  self-test eme_vs_fdfd_step_hz (eme sub file).
- Conformal PEC: `ConformalFDFD` built once on the host, reset by any new PEC region; pec_cells = the staircase
  (ports, sources, TFSF / eps_xy checks read it). ez: face weights into the metal x 1 / max(t, CONDITIONING_FLOOR).
  hz (Dey-Mittra): `face_fractions` / `cell_area_fractions`, area-scaled operator (complex symmetric, so reciprocal),
  while `weight_hi_*_faces` stay physical for face_fields; face_current_rhs, q_abs, adjoint dA and eigen mass take
  f / a. hz `system.pec_cells` = fixed cells only (cut cells with a metal centre stay unknowns): rhs zeroing, wall-fill
  re-zero, eigen pinning and adjoint fold read `system.pec_cells`, never `physics.pec_cells`. Not conformal: eps_xy
  couplings, slab-mode ports, sheet calibrations. Self-tests em_fdfd_conformal_disk_eigen,
  em_fdfd_conformal_reciprocity.
- hz off-diagonal eps_xy (harmonic.py header; the only EM type with it): material `eps_xy` + private float32
  `_coupled_eps_xy` of slot `eps_xy_update` (OFF_DIAGONAL_SLOT), real, zeroed in PEC cells and the outer two cell rows
  of every wall / mirror face (`pin_image_cells` folds a pinned cell into ONE neighbour: a 9-point stencil there would
  be wrong). Faces hold the effective 1/eta_ii = eps_ii - eps_xy^2 / eps_jj; cell_eps_xx / _yy stay raw for q_abs.
  `off_diagonal_face_couplings` drops zero-weight / never-updated faces (`active_coupling_faces`), keeping the operator
  complex symmetric. Not seen by: slab-mode ports, sheet calibrations, TFSF background (`_off_diagonal_line_warnings`
  at finalize only), em_fdtd_hz / em_modes / BOR (couplings drop the xy row with a crystal warning), the NLFD cascade
  adjoint (`_check_differentiable` refuses). Renderer `eps_xy` parity 'even'. Self-tests em_fdfd_hz_rotated_slab,
  em_fdfd_hz_anisotropic_reciprocity.
- hz gyrotropic gyration_z (harmonic.py header; material only, no slot, no renderer field): `assembly_gyration` (same
  zeroing as eps_xy), `HarmonicSystem.cell_gyration`; the two face couplings take their own eta_xy / eta_yx
  (`off_diagonal_face_couplings(eta_yx=)`), so A(-g) = D^-1 A(g)^T D: non-reciprocal. Code assuming D A symmetric must
  check `cell_gyration` (`_symmetrizer` returns None with it: cuDSS / MUMPS / PARDISO factor a general LU, eigen
  pencils too; the adjoint is the true transposed solve). Lossless g keeps the discrete Poynting balance exact, q_abs
  unchanged (diagonal loss). The X maps take plain cell means across an interface (no Kottke-like weighting), so a
  guide's non-reciprocal phase shift converges at first order (~6 % at 10 nm cells, Si / Ce:YIG; omega itself second
  order): checks Richardson-extrapolate. Not seen by what ignores eps_xy (above); refusals: `_gyration_issues`.
  Self-tests em_fdfd_hz_gyrotropic_reciprocity (H(B; A, g) = H(A; B, -g), flux ring balance; flux lines measure on
  their cells' hi faces, so a closed ring needs lines at cell centres spanning the cells between the other pair's
  faces), em_fdfd_hz_gyrotropic_nrps (Bloch eigen vs `selftests_gyrotropy.exact_slab_beta`),
  em_fdfd_hz_gyrotropic_adjoint_gradient; em_modes gyration_x: the example em/analytic_modes_nrps_ce_yig_slab.
- Dirty flags: `_system_dirty` (materials_changed of a read array, slots, PEC, poles, new omega) reassembles and
  refactorises; `_solution_dirty` (that or a new source) re-solves. A recyclable factor at an unchanged omega (Picard
  step) preconditions host GMRES instead (`_solve_linear`); A1 operators cached per omega (`_yee_ops`). `_solve`
  factorises (`_prepare_driven_factor`) before it builds the rhs, so the rhs and the sources' temporaries never share
  the device with the factorisation peak: a source's add_to_rhs must not need the factor, and new work between the
  two keeps its full-grid arrays after the factorisation too (estimate: the rhs is a solve-phase item). Except with a
  reduced sweep (`_reduced_sweep`): it factorises lazily in `_solve_linear`, beside the rhs, only where the basis
  misses (estimate: a refactor-phase rhs item on cuDSS). Solve-method texts of recycling: `rebuild_occasion` /
  `recycles` / `factorised_when(recycled=)` + `solve_steps.recycled_gmres_step` (fdfd_2d, BOR single order, conical,
  nlfd); a stationary coupled fixed point is not an occasion there yet.
- Where the system lives (gpu): `HarmonicSystem.cell_mu`, the cell eps (`cell_eps`, hz `cell_eps_xx / _yy`) and the
  hz `eps_hi_*_faces` are host numpy on both backends (read as lines, cells or whole on the host only): device code
  takes its xp from `weight_hi_*_faces`, never from them, and a new device consumer of them uploads what it reads
  (the eps_xy adjoint per gradient; optomechanics' staircase eps subtracts its float32 deltas on the host). q_abs
  reads `loss_eps_imag` (float32 Im eps on the device; `absorbed_power_*` take Im eps and refuse a complex array):
  the assembly refuses a non-zero |Im eps| outside float32's normal range. The KeptYeeOperators entry maps and the
  Helmholtz
  plan's terms wait in pinned host memory between assemblies (`operators._ParkedInt32`, uploaded per `at` /
  `operator` call array by array: one buffer-sized upload is larger than every freed block and grows the pool); an
  array read only per assembly joins that park, never the run-resident set. The plan build ends with
  `release_cached_blocks()` (once per grid): its sort's freed chunks would otherwise sit beside the first operator's
  larger term buffer. A system's `ops`
  (and the `_yee_ops` cache) hold dx_e / dy_e as matrix-free `operators.EDifference` (`@` one flat vector, `.T`;
  O(nx + ny), entries those of the CSR: em_operators_consistency): the e CSR exists only inside `_assemble` (plan,
  eps_xy couplings; a reassembly at that omega gathers it again, its kept indices in the park), so a new reader
  needing it as a matrix (sparse product, `.data`: TypeError) assembles it itself. Kept complex128 on
  purpose: the face weights, `solution` and the face fields (the discrete Poynting balance and the TFSF leak are
  checked to 1e-9 / 1e-12, and a 32-bit copy of what the operator was assembled from breaks both). Estimators:
  `memory_estimates.FDFD_HOST_SYSTEM_ARRAYS`, `FDFD_LOSS_ARRAYS`, `_FDFD_PLAN_TERM_BYTES`, `_YEE_ENTRY_MAP_BYTES`,
  `_YEE_E_PATTERN_BYTES`, `_YEE_E_CSR_BYTES`; the time recipe's transfer `definition_fdfd.fdfd_assembly_ops` (nlfd
  reuses it).
- Linear solver: 'linear' role (`SparseDirectSolver`, `FDFDPhysics(linear_solver=)`), 'auto' resolved at finalize;
  eigenfrequency uses the 'eigen' role (also optomechanics). Size guards: a cusolver_qr workspace overrun bypasses the
  pool budget and can freeze Windows / crash the driver instead of failing, so sizes are refused before solving:
  `size_issue` is the one rule for validation and solver, `check_solver_size` (finalize, every factorisation) also
  refuses a QR workspace over half the free device memory. A solve cannot be cancelled (Progress before each solve,
  cancel acts between). The study logs `solve_summary()` (not on the ABC) after the first solve. The HarmonicSystem
  keeps A on the device on both back ends (TFSF / mode rhs need it).
- Solve methods (model sub file "Solve methods"): em_fdfd_ez / _hz (tensor `_fdfd_method`, triangles
  `_fdfd_fem_method`), the em_fdfd_bor driven solve (`_bor_driven_method`) and em_fdfd_sphere declare theirs from
  the labels their estimators keep in named items (never positions in a list); driven steps come from
  `solve_methods_fdfd.driven_direct_method`, eigen searches from `resonance_search_method` (tensor FDFD passes its
  own `polished`: solve_eigenfrequencies' Rayleigh symmetrizer polishes any factor of a complex, eps_xy-free D A).
  Run-time labels the steps name are `solve_methods_fdfd` constants the recipes import. Only the em_fdfd_ez / _hz
  types get one (nlfd reuses `fdfd_memory_estimate` per channel); the BOR eigen search (`_bor_resonance_method`, one
  search per order, Yee cells and triangles) and the FEM conical search pass theirs through
  `_fem_resonance_memory_estimate(method=)` / `resonance_search_method`; a line_block solver declares none yet. An
  LDL^T of D A names its D (`symmetrizer=`: `CELL_AREAS`, `DUAL_AREAS`, `DUAL_VOLUMES`); the own eigen factor's
  shift is eigenfrequency.SHIFT_RELATIVE_OFFSET (a power of ten, checked at import).
- Solve-flow teaching fields (equation / symbols / diagram) state what the code discretises: `solve_methods_fdfd.
  Formulation` per operator (`helmholtz_formulation`, `curl_curl_formulation`; mode_methods / eme / nlfd constants)
  from the solver headers, `fdtd_solve_methods` constants from the Yee / CPML / pole updates. A change of an operator,
  sign convention, PML profile or update rule changes its text there. Shared `solvers.solve_steps` steps get them
  from their own arguments (`shift_invert_steps(notation=mode_methods.MODE_PENCILS[triangles])`: the tensor pencil
  A - sigma B, fem_modes' A + sigma B) or an explicit `dataclasses.replace`, never by patching empty fields; diagram
  specs name `app_state.flow_diagrams_waves` pictures. Texts that say "corrected once" for a polished mixed eigen
  factor assume eigenfrequency.MIXED_EIGS_REFINEMENTS = 1 (checked at import in memory_estimates).
- cuDSS 'linear' (cudss / cudss_mixed, GPU only): tensor meshes factorise D A (`_symmetrizer` = `stretched_cell_areas`;
  a failed symmetry check, e.g. eps_xy, gives a general LU). Not recyclable: a system change keeps the factor as
  `_cudss_previous` (for its plan; its device memory stays during the next assembly) and refactorises it in place
  (`previous=`). Kept factors (fdfd_2d, host_fdfd, fdfd_2d_fem) live in a `solvers/kept_factor.KeptFactor` (keep
  releases an older one first, take_previous hands it on), never a bare attribute; the cuDSS test is
  `solvers.cudss_factor.is_cudss_factor`. An adjoint solve on a general LU factorises the transpose
  (`_transposed_solve`): when A^T has A's pattern (5-point Bloch) the driven LU itself is refactorised into it and
  back (one LU on the device, its four slots `_factorization` / `_transposed_factorization` / `_cudss_previous` /
  `_transposed_previous` hold one object: a new driven or transposed factorisation takes the kept one as previous and
  passes the same options), else a second LU is kept (eps_xy). Triangles: `factorize_host(symmetric=True,
  row_scale=system.equilibration, previous=)`. Automatic = cuDSS on the gpu with nvmath (B1a, solvers sub file); an
  'auto' runtime that cuDSS refuses falls back to SuperLU and fdfd_2d / fdfd_2d_fem / fdfd_bor / fdfd_conical free
  `_cudss_previous`. Deferred checks: fdfd_2d driven + transposed factorize and host_fdfd `_factorize_operator` refresh
  with `defer_check=True`, so CudssAccuracyError comes from the solve: fdfd_2d `_solve_linear` and host_fdfd
  `_checked_solve_host` (BOR / conical driven solves, BOR order sums) catch it, ask `host_fdfd.fell_back_to_superlu` and
  refactorise on SuperLU. A new refresh path passes defer_check only with that catch; fdfd_2d_fem and every other
  `factorize_host(previous=)` caller has none, so its refreshes stay probed. BOR's C^T W C - k0^2 M also passes
  `symmetric_by_construction` (canonicalised in place + `symmetric_known`, no asymmetry check), conical (D A) not.
  Self-tests comparing with "SuperLU" (em_fdfd_cudss, selftests_fdfd line_block, em_bor_cudss_driven,
  em_fdfd_conical_cudss) must give the reference an explicit scipy_splu node, never Automatic.
- MUMPS / PARDISO (solvers sub file "host_direct"; 'linear' back_end and 'eigen' factorization mumps / pardiso
  (+ _mixed), opt-in, either backend, every EM type): code tests the tuples / predicates, never the names
  (`HOST_DIRECT_BACK_ENDS`, `sparse_direct.SYMMETRIC_OPTION_BACK_ENDS` / `MIXED_BACK_ENDS`,
  `arpack_shift_invert.LDLT_FACTORIZATIONS` / `MIXED_FACTORIZATIONS`, `is_host_direct_factor`, `factor_label`; help
  texts `definition_common.HOST_DIRECT_NAMES`). They get the cuDSS factor options (fdfd_2d: symmetric + `_symmetrizer`
  D; host_fdfd `_linear_symmetric_options`; fdfd_2d_fem: symmetric + equilibration) but are recyclable and transpose
  natively like SuperLU: no `_transposed_solve`, GMRES recycling at an unchanged omega, no `_cudss_previous` on tensor
  meshes (fdfd_2d_fem keeps one as previous: analysis reused on the same pattern). Size rules: SuperLU's everywhere
  (`size_issue` / `fem_*_size_issue` / `size_issue_for_unknowns` take the host names), plus the library's own memory
  check after the analysis. Texts: solve_summary / direct_text / `HOST_DIRECT_KINDS` (em_modes factor_kind prefixes)
  name the description and the library's factor bytes; an own eigen host factor logs `_host_direct_factor_text`.
  Estimates: `memory_estimates.host_factor_items` at every place a SuperLU factor item was booked (2D FDFD, triangles,
  BOR, conical, em_modes, em3d, eme); the hz eps_xy extra fill stays at SuperLU size. Self-test em_fdfd_host_direct.
  Time: a recyclable factor at an unchanged omega (optimization steps, material states) is one factorisation plus
  `RECYCLED_ITERATIONS_ITEM` (solve_methods_fdfd), not one factorisation per solve.
- line_block 'linear' node (opt-in; solvers sub file line_block): one host operator copy (`set_operator(owner=)`, block
  axis = the periodic one) and one kept factor, no GMRES recycling. An adjoint solve runs on the kept factor as
  x = D solve(g / D) when D A is complex symmetric (`_adjoint_symmetrizer`, measured once per system); a rejected solve
  marks the system `_REJECTED` (line_block_fallbacks) and, like a non-symmetric adjoint solve, goes to the private
  `_reference_solver` (role-less 'auto' = host SuperLU). Wavelength batches (`plan_harmonic_frequencies`,
  `model.solver_hooks.HarmonicFrequencyPlanner`; the plan, its stale / upcoming rules and the batch count are
  `fdfd_line_block.WavelengthBatchPlan`, shared with em_fdfd_bor and em_modes: a batch another consumer of the shared
  solver invalidated ends the plan): each wavelength's own `_assemble` must give the identical operator, guarded by
  `_material_serial` (bumped by every `_mark_system_dirty` but `omega_only`), so any change of the assembled system
  must go through `_mark_system_dirty`.
  Self-tests em_fdfd_line_block, _line_block_wavelengths, em_fdfd_eigenfrequency_line_block.
- Bloch k != 0: only the wrap entries change. `lower_wrap_factors` = e^{+j k L} per axis: every
  face-to-centre mean across the wrap takes it (`face_mean_at_centres(wrap_factor=)`; q_abs needs none; NF2FF boxes
  never wrap), as do a dipole on the last face and a mode source's upstream cell. Sheets carry e^{-j k.r}
  (`bloch_line_phase`); TFSF with Bloch ky = the oblique discrete wave. Port lines spanning a whole Bloch period are
  refused (`_check_bloch_line`, `bloch_period_line_issues`). nlfd takes each channel's factor in its C / C*.
- Polar (r, phi) grids (scripts only, `coordinate_grids` lists 'polar'; PhysicsTypes stay
  Cartesian until the model path exists): the metric lives only in the A1 ops (`polar_radius_min=`, complex r~ in
  the x_hi CPML); `FDFDPhysics.metric` gives point-source areas, arc flux weights and eigen PML shares. Faces:
  `_check_polar_boundaries`; bloch_ky = azimuthal order m [1/rad]. Every Cartesian-only feature calls
  `_require_cartesian` (grep it; eps_xy / gyration_z raise in `_assemble`): a new one that assumes Cartesian cells
  must call it too. Closed forms are semi-discrete: order nu = (2 / dphi) sin(m dphi / 2). Self-tests selftests_polar.
- Faces: cpml, periodic, pec / pmc walls and mirrors with the FDTD rows (`boundaries.WALL_SIGNS`): outer cells pinned
  via `pin_image_cells` (rhs zeroed, filled after the solve, PEC re-zeroed); a +1 row also zeroes the inner face
  weight (`PINNED_FACE_TYPES`), so an hz face current there drops (as the FDTD re-pin). Placement checks of the model
  path and of PortLine derive their pinned rows from the same tables.
- `face_fields()` (cached per solve): hi faces; hz = discrete curl PLUS source `face_currents` (dipole, sheet), so E is
  exact on a source face. TFSF and mode phasors only add to the rhs, so the field jumps across their interface: no
  measuring face (monitor line cell hi face, probe hx / hy, NF2FF samples) may sit on a mode source's interface face
  (hi face of line cell - 1 for 'positive', of the line cell for 'negative') or on / across a TFSF outline; a far-field
  box around a TFSF box needs >= 2 cells on the lo sides and its x1 / y1 edges past it (FDTD: 1 cell). Validation
  warns (`_total_field_regions`, `_mixed_region_texts`); hz q_abs beside such a face is wrong in lossy cells, unchecked.
- TFSF and mode-source rhs: summed from the stored operator entries of the rows the outline / line pair reaches
  (`operators.operator_reach_rows` + `csr_row_entries`), no full-grid u_inc or SpMV: the reach is one cell
  (Chebyshev), the widest FDFD stencil (eps_xy 9 points; pin_image_cells only adds diagonals), checked by
  em_operators_consistency; an operator reaching further must widen operator_reach_rows. The line pair (mode source,
  focused beam) is `fdfd_sources.one_sided_tfsf_rhs(rhs, system, ...)`: it takes the HarmonicSystem (operator and
  periodicity) and hands back its reach rows, which the caller keeps and passes again (`reach=`; a moved focused beam
  inherits them).
- TFSF (`PlaneWavePhasor`): b += (1 - Q) A (Q u_inc) - Q A ((1 - Q) u_inc) through `system.operator`; exact whenever
  u_inc solves the background rows (medium of outline cell (x0 - 1, y0), read per solve), so only with that one
  medium around the box. Bloch ky needs uniform y cells; uniform columns use the discrete-dispersion wave, graded ones
  a march on the operator's x line (kept off uniform lines: round-off growth in lossy media). Phase referred to the
  centre of column x0 (FDTD TFSF phases differ); hz amplitude = incident E_y. `full_period_y`: no y edges. Selftest
  em_fdfd_tfsf_graded_leakage.
- Mode ports (`fdfd_ports`): unlike the drift-gated FDTD ports, modes are re-solved at finalize and after every
  reassembly (`PortLine.solve_modes` returns the last SlabModes when omega, counts, spacing, host rows and pole objects
  are unchanged). Source = the TFSF formula on the line cells and their upstream neighbours, written by
  `fdfd_sources.one_sided_tfsf_rhs` (the one 2D one-sided TFSF writer: mode source, focused beam; a new one-sided line
  source goes through it); `add_to_rhs` refuses a mode solved at another omega. The source re-selects `mode_number`
  per solve; the monitor tracks by overlap + `align_phase`. power_* = |a|^2 W/m (FDTD 2 |a|^2). Only finalize's port
  warnings are reported.
- `create` (FDFD and em_modes) builds at `first_solved_wavelength`, so ports select modes there; auto mesh at
  `shortest_solved_wavelength` with the static index; the resolution warning checks `all_solved_wavelengths` with |n|
  of the complex eps(omega) plus >= 2 cells per skin depth, so metals the static index (Drude eps_inf) misses are
  flagged.
- Monitors record one value per omega (repeat overwrites) on the device; results ascending wavelengths; a monitor
  added after a solve records it at once. HarmonicProbe: ez hx / hy raw on the +y / +x face, hz ex / ey collocated.
  Flux = 1/2 Re(E x H*) [W/m], discretely conserved; modes normalised to that discrete flux.
- q_abs: ez 1/2 omega eps0 (-Im eps) |E_z|^2; hz per component the face-mean |E|^2 x -Im eps_ii; magnetic loss not
  counted. Renderer primary `<field>_re` (the stationary fixed point compares it).
- Eigenfrequency (A6, `eigenfrequency.py`, host only): `solve_resonances` is dimension-free and shared (2D FDFD, BOR,
  conical, em_fdfd_3d, FEM); spectral maps, the own-factor shift, PML / region filters, widenings, device / host
  Krylov-Schur and the mixed / E2 Rayleigh polish are in its module header. 2D factor: host SuperLU
  (`_eigen_size_warnings`), a line_block node's kept factor (RejectedLineBlockSolve -> SuperLU), or the eigen role's
  cuDSS / host direct LDL^T of D A (`_eigen_symmetrizer`); `rayleigh_symmetrizer` = `_adjoint_symmetrizer()`. Cost ~
  eigenpairs^2, so ask only for resonances that exist near the target; estimators book
  `memory_estimates.resonance_search_items` and `eigenfrequency.resonance_filter_time_item` (first pass only). Per-
  column measures go through `_ResonanceFilter` (one sparse product per operator and block), never per-column host
  csr_matvec loops (tetrahedral Mie: 2.4 s of 8 s). Two device phases beside an own factor, never overlapping: the
  Krylov iteration (basis, solves) and the filter between passes (basis parked on the host, cached pool blocks
  returned, one sparse operator uploaded at a time, narrow column blocks); estimators book them as `EIGEN_PHASE` and
  `FILTER_PHASE` through `resonance_search_items` (`filter_entries` = the largest single operator, not the sum) and
  `own_cudss_search_items` (the factor's copies in both). A sparse B (FEM) goes up once (`_PencilMass.device_matrix`),
  shared by the own-cuDSS solves and the filter (`sparse_mass_entries`). Every device copy (B, the filter's A and W)
  goes through `solvers.device_matrices.device_matrix`: a `symmetric` search stores A, B and a sparse W as lower
  triangles (probed: `symmetric=True` promises all three symmetric, so a caller passing it with an unsymmetric W
  fails loudly) measured by `bilinear`, real values float64 (a real B stays float64 on the host too: `_PencilMass`,
  host products through `_host_product`, never `real_csr @ complex`). A sparse W is real except on Bloch FEM lattices
  (em3d fem P^H W P: complex Hermitian, never complex symmetric): kept complex128, full storage, one complex product,
  never refused or reduced to its real part (the Im part is a real share). Estimators: `symmetric_search` (filter storage),
  `ldlt` / `polished_double` (polish), `real_values` (materials test), sized by `device_matrix_bytes`.
  A polished shift-invert search (mixed, a floored complex A on a double LDL^T, E2: the 2D FDFD and fem_fdfd
  searches) runs a complex64 Krylov basis (`single_basis_search(polish, spectral_map)`; argument at
  MIXED_ARPACK_TOLERANCE). Squared-Cayley searches (em3d, BOR, conical, FIT and FEM) keep complex128: theta = mu (1 +
  mu) squares the |theta| spread of the wanted pairs, and complex64 lost two of the five nearest resonances of
  em_conical_fem_cudss (bad vectors, Rayleigh move 3e3). A new polish path, map or tolerance below
  SINGLE_BASIS_MIN_TOLERANCE changes `memory_estimates.search_single_basis` (its required `spectral_map`; fdfd3d
  `_single_basis`) too: memory items and the eigen time recipe's `SolverWork.single_basis`. The 2D tensor search's
  flags (own cuDSS, LDL^T, E2 / host mixed polish) are one rule, `memory_estimates.fdfd_eigen_search_flags`, read by
  the memory items, the solve method and the time recipe: a change of fdfd_2d's polish conditions goes there only. An eigen solve releases the physics' driven cuDSS factors first
  (`_release_device_factors`): two factors never share the device. 2D tensor FDFD on the gpu (no line_block) parks
  its device system during the search (`_park_device_system`: freed, reassembled after it, estimated as
  ASSEMBLY_PHASE items): a new consumer of `self.system` inside solve_eigenfrequencies reads it before the park, a new
  device array kept on the system or the kept Yee operators is freed with them. Fields are 1
  at the first argmax |u|: mirror-equal peaks leave the sign to round-off. `select_resonance(k)` sets `selected_resonance` (hz `face_fields` skips source currents);
  `_solution_dirty` stays True so a later step() re-solves the driven problem. Region (P2): on tensor grids
  `ctx.domain_mask`, so an object touching the window edge counts the PML cells beyond it (clamped centres; example
  dbr_cavity_q stops its gaps one cell short). Self-tests em_fdfd_eigenfrequency_pec_cavity,
  em_resonance_region_fraction, em_fdfd_resonance_region, em_eigen_sparse_mass, em_resonance_filter_device_storage (gpu); template disk_resonator_eigenmodes.
- Adjoint (C7, `adjoint.py`, derivation in its header): objectives subclass the flux / mode monitors; J = sum weight
  * value (flux unfolded by `mirror_factor`, mode power raw). `eps_sensitivity()` is lazy, cached per (n_solves,
  objectives) until the next `_solve` starts (dropped before its factorisation), its cell gradients float64 (they
  feed L-BFGS-B's gradient differences; off the device peak anyway: argument at `EpsSensitivity`; only the rendered
  densities are float32), zeros while a resonance is shown;
  `solve_adjoint` refuses a system reassembled since the last driven
  solve or a shown resonance. The adjoint source is folded through the transpose of the wall fill; hz differentiates V
  incl. the `pin_image_cells` fold, plus (as nlfd) the objectives' face fields (`face_cotangents` = the objective face
  parts) and the rhs D_e V J of the sources' summed `face_currents`. Held fixed: source calibrations (the J values),
  TFSF / port incident fields, port modes; sigma_e, poles, mu_r not differentiated. `mode_amplitude_weights` is the
  one map behind mode_amplitudes and the mode objective. eps_xy: `EpsSensitivity.off_diagonal_density`
  ('eps_xy_sensitivity', hz only, parity 'even' although its true image is odd); gyration_z: one cotangent per map
  (h_xy onto the hi-y faces, h_yx onto the hi-x faces), chain rule on q = eps_xy^2 + g^2 with g held fixed (no dJ /
  dg). physics/nlfd/adjoint.py chains `objective_cotangents` -> `adjoint_source` -> `solve_adjoint` ->
  `permittivity_gradients` -> `sensitivity_density`, so a signature change must reach it. Self-tests
  em_fdfd_adjoint_gradient, em_fdfd_hz_eps_xy_adjoint_gradient.
- Design regions (`core/design_density.py`, shared with the diffusion physics: core sub file): `DesignMap` (host only) = conic filter -> tanh projection -> eps;
  `density_gradient` is its exact transpose (em_fdfd_design_chain_rule). `DesignRegion` writes eps into every
  permittivity array of its physics (hz: xx and yy, so dJ/d eps = the sum) via `MaterialGrid.assign_window`; the caller
  then calls `materials_changed`. Regions of one physics may not share cells; the study refuses regions of different
  physics writing one array on a common cell, and chains the gradient of every physics whose `cell_gradients` names a
  region's array (same-polarisation physics share eps_r). Study: model/study_optimization.py (model sub file);
  `set_projection_beta` / `set_projection_eta` take effect at the next `set_density`. Robust runs shift eta per
  scenario and restore the nominal eta (try / finally) before the next evaluation: code reading `map.projection_eta`
  mid-evaluation sees a scenario value. `eta_gradient` / `eta_sensitivity` = dJ/d eta of the whole region (NaN at
  beta 0; self-tests optimization_eta_gradient, em_fdfd_robust_gap). Template waveguide_bend_optimization.
- Conducting sheets (`sheet_conductivity.py`): enter the OPERATOR only (ez diagonal on the line cells, hz hi-face
  weights, after face averaging, before PEC / even-wall zeroing); `cell_eps` / `eps_hi_*_faces` stay bulk (source /
  TFSF calibrations, eigen mass). Port modes and MaterialGrid maps never see a sheet (`_mark_system_dirty(ports=
  False)`); sigma(omega) cached (graphene Kubo: scipy quad). Self-tests em_graphene_kubo_limits,
  em_fdfd_conducting_sheet.
- `set_extra_permittivity(values, box)` (docstring): `_solve(record_monitors=False)` defers q_abs and the float32 state
  arrays (`_refresh_pending_state`); new readers of `_q_abs` / `_field_re` / `_field_im` refresh first.
- Phasor sources with `set_amplitude(*values of amplitude_params)` re-set in place (a reused sweep build: nlfd
  `_FOLLOWING_SOURCE_PARAMS`): point / magnetic / dipole currents, sheet currents, TFSF plane wave, mode source
  (rescales its solved incident phasors; power <= 0 raises at the run, not at validation), focused beam.
- Focused beams (`focused_beam.py`, `fdfd_sources.FocusedBeamPhasor`; feature focused_beam, tensor meshes only): the
  incident field is a sum of discrete plane waves of the line medium, read per right-hand side from the assembled
  operator (face weights, cell term) on the rows line_cell +- `NORMAL_RANGE` (a non-uniform block is refused;
  overridden: the medium at the middle of the line, mean spacings), so the launch
  is exact and `power` is the discrete interface flux (unfolded over a mirror plane the line ends on, the focus on it).
  Exact only on the operator's spacings: `FocusedBeamLine` takes `grid_cell_widths` (float32 grid.dx, ~1e-8 off
  `Domain.cell_widths()`, which gave a 1.2e-8 launch residual) and steps its wave coordinates by them; incident values
  off the TFSF rows go through `line.normal_coordinates`, never `cell_centers()`. (BOR assembles on
  `Domain.cell_widths()`, as its beam.) Its interface face is a mode source's (`_total_field_regions` warns for both). The 2D and BOR beams share
  `fdfd_sources.FocusedBeamSource` (power, wavelength, offset check; `MEDIUM_RTOL` / `uniform_value` of the line
  medium), the 2D and BOR physics `focused_beam.FocusedBeamDrive` (names, drive_sources, the solve_moved_beam frame,
  extra_solves; solver-specific: `_require_driven_solution`, `_moved_beam_solution`). Drive contract of
  brillouin_scattering: `drive_sources()`, `solve_moved_beam(source, offset)` (one more solve on the kept factor,
  every other source as it is; never touches solution, monitors, q_abs, n_solves or the face-field cache; refused
  while `_system_dirty` / `_solution_dirty` or a resonance is shown) and `drive_fields(solution)`
  (`focused_beam.DriveFields`, host window values on each component's own Yee points with their `grids`: hz E_x / E_y
  on their faces, edge faces included, never a face mean along the beam, which the Brillouin drive would read as a
  cos(k h / 2) amplitude loss; staircase cell eps: window copies of the system's host arrays, ez minus the float32
  subpixel deltas subtracted on the host, never a complex128 device copy). A new driven path through `_solve` keeps
  `_zero_fixed_rows` / `_fill_wall_rows(solution=)` shared with it and factorises before it builds its rhs
  (`_prepare_driven_factor`, as `_moved_beam_solution`). Validation (`make_validate_focused_beam`) reports every
  runtime refusal first; estimators book the scan solves through `definition_common.brillouin_scan_solves` /
  `memory_estimates.brillouin_drive_items`. brillouin_scattering validation takes the beam lines and their
  total-field bound (the downstream edge of the line cell) from `definition_feature_validation.focused_beam_lines`
  and the line-end / off-the-line warnings of each scan position from `focused_beam_scan_messages` (the beams' own
  messages are its offset (0, 0); 2D and BOR), both on the optics' own mesh estimate. nlfd does not offer it (absent
  from its `_CHANNEL_FEATURE_NAMES`). Self-tests selftests_focused_beam, em_fdfd_cpu_gpu.
- NLFD-chi (physics/nlfd): one FDFDPhysics per harmonic channel; nonlinear terms are sources whose `add_to_rhs` /
  `face_currents` read other channels' solutions (nothing assumes the rhs constant beyond `_solution_dirty`). Its
  channel features wrap the FDFD FeatureTypes: renaming an FDFD feature param, or a validate resolving FDFD params
  from the raw feature params, reaches it too; keep the ez / hz help texts parallel (nlfd `_merged_help`).
- `yee_grid.cell_row` is the shared outer-row view, so adjoint.py needs no fdfd_2d import. `solve_summary` keys its
  factor text on `linear.back_end`, never on host_factor_bytes being None.

## em_fdfd_ez / _hz on triangles (fem_fdfd, solvers/fdfd_2d_fem)
- The four triangle EM physics (FEMFDFDPhysics, FEMModePhysics, FEMBORPhysics, FEMConicalPhysics) subclass
  `solvers/fem_em_base.TriangleEMPhysics` (contract in its class comment); FDFDPhysics and FEMFDFDPhysics share
  `solvers/harmonic_shell.HarmonicEMShell`. A new triangle EM physics, or a member both 2D FDFD physics need, goes
  there, never into a copy. `_element_materials` builds eps / mu on the host from float32 host copies of the arrays
  and pole masks (only host assemblies read them): no device complex128 per element beside a kept factor.
- One type, two solvers: create builds FEMFDFDPhysics on a 'triangles' mesh (walls from
  `fdfd_domain_requirements(settings)`: a TriangleDomain carries no BoundaryConfig). A feature running there lists
  'triangles' in its `grids` and validates per mesh kind (`definition_fdfd._per_mesh_kind`); what triangles refuse is
  `_triangle_issues`.
- Formulation, walls, PML, signs: `fem_fdfd` module header. The operator is -(Yee operator) of the same continuum
  problem, so loads keep the Yee source amplitudes. Driven solves refactorise on every system change (no GMRES
  recycling as on the Yee grid; cuDSS / MUMPS / PARDISO keep their analysis in `_cudss_previous`).
- Self-tests: selftests_fdfd_fem.

## Cross-section modes (cross_section_modes)
- Host only. Formulation, Yee point layout, walls / mirrors, Bloch phases, bends and conformal PEC: module header. The
  wall plane is half a cell off the FDTD / FDFD ez pec and hz pmc walls (a cavity between them differs by one cell).
- One writer of the E-point eps: `_point_materials` (ghost fill, face means, subpixel deltas, bend factors), used by
  the assembly and by `mode_point_materials` / `ModePhysics.point_materials()`; the em_eme_3d adjoint transposes it
  (physics/eme sub file). Bend factors are per component: a consumer weighting E_z uses the z factors.
- `CrossSectionMaterials.in_plane` (None: the diagonal operator bit by bit) adds a turned crystal's in-plane coupling
  matrix to A, B and the E recovery; only the em_fdtd_3d ports set it. Without bend, conformal cuts or line blocks.
- Solve rules (shift, eigenpair counts, PML drop and ranking, tolerance floors, Arnoldi basis, the real float64 path):
  the constant comments and `solve_prepared_modes`. The estimators cannot see the materials and follow them through
  `mode_eigen_count` (wide), `mode_default_basis(..., cpml_cross_section(settings))` and
  `memory_estimates.real_cross_section_operator`: a change to the solve's count, basis or real test changes those too.
- Degenerate pairs (fibre HE11) come back as arbitrary non-orthogonal combinations; separate them with mirrors.
  Frequency stencils: `tracked_betas` (generic, FEMMode too) follows modes by overlap to omega (1 + step) per step,
  `mode_step_betas` adds the Yee targeted / full searches, and `mode_group_indices` (steps +-1e-3) and em_modes'
  dispersion (`mode_dispersion.DISPERSION_STEP_MULTIPLES` x h) both call it. `mode_group_indices` tracks by overlap with the modes as v0: targeted steps (`reshifted_problem` at each cluster's
  own beta, k = its modes, PML modes kept, one pass) where `group_targeted` says they cost fewer applications than the
  main solve, else, or for a mode a targeted shift lost, the full search (pass the solve's n_eff_guess). The time recipe
  (`definition_modes._time_estimate`) and the memory estimate's reshifted operator follow `group_targeted`; a
  line-block batch always takes the full search (its operators are the batched ones). The full search is sized by the
  main solve's n_modes and returns `n_extra` more modes: a larger basis cannot reuse the freed block of the main search,
  so the cupy pool would hold both.
- Entries per row of the operator: `memory_estimates.cross_section_row_entries`, 5 where h_x and h_y decouple
  (isotropic, no bend: the coupling rounds to zero and is dropped), else 9; em_modes and em_eme_3d read it for factor
  time, factor bytes and CSR bytes. Assembly forms all 9, so its price stays at 9.
- A CPML solve that widens (narrow -> 2 n + 10) resumes the narrow Krylov decomposition (`eigs_resumable`, device
  Krylov-Schur; host ARPACK restarts). Off the device route `eigs_resumable` calls `self.eigs`, so an eigen solver
  overriding `eigs` only (eme selftests_adjoint DenseEigenSolver) keeps working.
- Self-tests: `CROSS_SECTION_CPU_SELFTESTS` (selftests_cross_section: a TE slab matches slab_modes 'ez' to round-off,
  TM matches 'hz' only to discretisation order, dual point set), selftests_bend, model/selftests_conformal_cuts.

## em_modes waveguide outputs (mode_dispersion, roughness_loss, fibre_coupling; selftests_waveguide_outputs)
- Dispersion: the em_modes setting `dispersion` (+ `dispersion_step` h) makes every `_solve_once` (both meshes) return
  a 4-tuple (modes, info, warnings, `ModeDispersion` per mode or None); `_ModeStudyMixin._solve` keeps them as
  `mode_dispersions`, parallel to `modes` (not a CrossSectionMode field). It supersedes group_index (n_group from the
  fourth-order stencil). Yee: `mode_step_betas` over the four stencil omegas (`ModePhysics._problem_omegas` lists them
  for line-block batches; the time recipe, the memory estimate's line-block count and `cross_section_mode_method
  (dispersion_step=)` follow `definition_modes._stencil_steps`); triangles: full `solve_fem_modes` per stencil omega
  (not Hellmann-Feynman). A new solve path returns the 4-tuple.
- MODE_TABLE_COLUMNS: beta2, dispersion_parameter, beta3 sit before 'selected', which stays last (mode_dispersion's
  series are columns [1:-1]); readers look columns up by name or by the indices before delta_beta.
- Material dispersion enters only through poles / sigma_e (materials re-evaluated per stencil omega): a Sellmeier
  material is given as lossless Lorentz poles (B, omega_0 = 2 pi C0 / lambda_i).
- roughness_loss and fibre_coupling read the Yee fields (tensor meshes only), the whole unmirrored cross-section; their
  monitors raise at record time where validation errors (mirrors; roughness: Bloch k, a wall next to pec, a bend unless
  overridden; fibre: periodic faces). Roughness radiates into one homogeneous cladding (outer cells must agree, else
  cladding_index); a wall spanning a periodic axis uses the infinite-wall formula and needs period < lambda /
  n_cladding. The finite-wall (3D angular) branch has no analytic self-test, only the slab (periodic) branch.
- Fibre coupling normalisation = mode_overlap's (|S_E S_H| / (|C_ww| I), I analytic): changing CrossSectionMode's Yee
  areas or the power convention changes it. A step-index fibre is a callable wavelength -> FibreMode, rebuilt per
  solve (V changes with the wavelength).

## Conical / out-of-plane k_z (em_fdfd_conical; conical, solvers/fdfd_conical, renderer_conical, definition_conical)
- Host only. Formulation, symmetrizer D, source and flux conventions (J_F is minus the textbook current): `conical`
  module header and docstrings; factor reuse (GMRES recycling, cuDSS refactorisation): the ConicalPhysics class comment.
- Built on the cross_section_modes layout and `assemble_cross_section` parts (walls, mirrors, Bloch phases, CPML, point
  eps, lower-cell mu): a change there changes both types. At k_z = 0 the E_z block is the em_fdfd_ez operator but with
  the cross-section wall planes.
- A cuDSS factor skips the host SuperLU size rule (`_refresh_system` / `_solve` of ConicalPhysics, definition
  `_solver_issues`, `solve_conical_resonances`): a change of that rule touches every caller of `conical.size_issue_for`.
- The eigen search runs in the real gauge (E_x, E_y, w = -j E_z; `conical.real_gauge_operator`, module header), so
  solve_resonances' complex-operator test (polish of a floored double LDL^T, float64 filter storage)
  sees only PML, loss and Bloch phases, never k_z: a new caller of solve_resonances on the conical operator goes
  through it. The estimate and the eigen time recipe share `memory_estimates.conical_search_flags` (that rule).
- Device memory: ConicalPhysics owns only `CONICAL_DEVICE_FIELDS` (e_intensity, q_abs) on the run backend, the 14
  rendered-only fields host numpy (`HostFDFDBase.device_field_names`, as BOR); `_conical_materials` reads float32 host
  copies of the material arrays and pole masks. Everything else on the device is a solver's (cuDSS factor, the search).
- Verdict: 3 unknowns per cell and host SuperLU fill limit it near ~1e6 unknowns, so cuDSS pays for large
  cross-sections and long k_z sweeps; cudss_mixed only while its single_residual stays below 1e-3 (above it use cudss).
- Self-tests: selftests_conical (CPU numerics, model runs), selftests_conical_fem (also the Yee symmetrizer and cuDSS
  checks); walled guide = example em/analytic_conical_walled_guide.

## em_fdfd_conical on triangles (fem_conical, solvers/fdfd_conical_fem)
- Formulation and the reused fem_modes spaces, walls, PML ring and Faraday recovery: `fem_conical` module header. It is
  exactly the em_modes Lee-Sun-Cendes pencil at fixed k_z (pinned by em_conical_fem_modes_equivalence): a change of
  fem_modes' `_coefficients`, walls or layout changes both types.
- Eigenfrequency only (`definition_conical._triangle_issues`). Driven triangle solves (conical grating incidence also
  needs periodic meshes) should share fem_fdfd's point loads and probes (`point_load`, `_basis_at`), not copy them.
- Self-tests: selftests_conical_fem.

## em_modes model layer (solvers/modes_2d, definition_modes)
- ModePhysics has the FDFDPhysics attribute set (class comment; polarization 'modes', no sources). Every solve re-reads
  the MaterialGrid; `_material_serial` only stales a kept line-block batch, so a new way to change the solved system
  bumps it (`__init__` comment). `select_mode` writes `mode_fields` in place: ModeRenderer and `state()` hold those
  arrays; only `DEVICE_MODE_FIELDS` (the state() keys e_intensity, sz) are run-backend arrays, the seven rendered-only
  ones are host numpy (`CentreFieldRenderer` uploads the read window): a new device reader of them takes
  `xp.asarray(window)`, a new state() key joins DEVICE_MODE_FIELDS (and the estimate's device item).
  `_cross_section_materials` builds eps / mu on the host from float32 copies of `MODE_SYSTEM_MATERIALS` (a new material
  array of the operator joins it): no device temporaries beside a kept line-block batch, which is sized to the free
  memory. Line-block 'shifted' batches and the detached solves (shg_overlap, bend_overlap): the class comment.
- A cudss eigen node skips the host SuperLU size rule in `_solve_at` / `solve_detached` (check_size), `finalize` and
  `_solver_issues`: change them together. 'auto' -> cuDSS on gpu tensor meshes (`auto_factorizations`, comment at
  `solver_roles`): the mode loop is solve-bound, and a cuDSS factor gives the device matvec (E4). Verdict vs PARDISO /
  SuperLU on the cpu: solvers sub file "sparse_direct". Not done: a symmetric Yee form (the mixed [E_t; E_z] pencil), which would
  allow LDL^T and the _mixed factorizations on tensor meshes (`_solver_issues` says why they are refused).
- Bloch k != 0: every reader of `centre_fields` passes `ModePhysics.wrap_factors` or refuses k != 0 (shg_overlap,
  heat thermal_noise `mode_pair_weighting`, optomechanics `_cross_section_mode`); a new consumer does the same.
- Solve methods (model sub file "Solve methods"; `mode_methods`, imported by memory_estimates, so it imports only core
  and solvers at module level): em_modes (both meshes) and em_fdfd_conical build theirs in their estimators from named
  item tuples, never an index or a retyped label. Mode search: `solvers.solve_steps.shift_invert_steps` (a line_block
  'shifted' node replaces its factorise step); conical search: `resonance_search_method` via
  `conical_resonance_method`; conical triangles through `_fem_resonance_memory_estimate(method=)` (em_fdfd_bor's
  triangles may pass one alike); conical driven: `direct_solve_steps` on the back end the 'linear' recipe resolves.
  `resonance_search_sizes` mirrors `_resonance_search`'s counts and the recipes' labels are `mode_methods` constants:
  a change of either side changes both. An eigen conical study books no driven 'solution and rhs'.

## em_modes on triangles (fem_modes, solvers/modes_fem)
- `definition_modes._create` builds FEMModePhysics on a 'triangles' mesh (walls from `fdfd_domain_requirements`); what
  triangles refuse: `_triangle_issues`, `_gyration_issues` and the tensor-only features' `grids`. Formulation, walls,
  PML ring, factor and Rayleigh polish: `fem_modes` module header. FEMMode stores physical [E_t; E_z]; `_eigenvector`
  gives the raw ARPACK vector.
- ModePhysics and FEMModePhysics share `modes_2d._ModeStudyMixin`, and FEMMode duck-types the `mode_overlap`
  attributes, so mode_overlap and the table / dispersion monitors serve both: a change there keeps both solvers
  working. n_group: `fem_group_indices` (Hellmann-Feynman, no tracking) here, the tracked `mode_group_indices` on Yee;
  the dispersion setting tracks full solves on both (`tracked_betas`).
- The pencil is complex symmetric (unconjugated tests, diagonal stretch), as are fem_conical's and fem_bor's:
  conjugated tests or full anisotropic tensors with a non-diagonal stretch lose the LDL^T and the _mixed polish.
  cuDSS in 2D buys device memory / host relief at the largest P2 meshes, not flops. The device B is stored as its
  lower triangle (`device_factor_matvec(symmetric=True)`: an unsymmetric B raises) and a polished solve keeps a
  complex64 Krylov basis (`eigs(single_basis=polish)`): either change of the pencil or the polish rule changes
  `memory_estimates.fem_modes_polished` (memory items and the triangle time recipe) too.
- The pencil has a spurious beta^2 = 0 eigenspace ([0; psi], one per free Lagrange dof) nearer a real shift than any
  evanescent mode: in the full space it takes every Arnoldi slot before the first evanescent mode (wave ports with
  more modes than propagate). `solve_fem_modes` therefore runs the Arnoldi on the free e_t unknowns alone (the map
  e -> [OP [e; 0]]_t has exactly the true modes' spectrum) and lifts each Ritz pair with one more solve (module header
  "Null space"): any new eigen path on this pencil (group index, tracking, a device variant) keeps that reduction, and
  the Arnoldi basis is booked on `estimated_transverse_unknowns` rows.
- The size and time figures (`estimated_unknowns`, FEM_LU_FILL_FACTOR, FEM_MODE_ASSEMBLY_*) are uncalibrated; the
  triangle em_fdfd_bor / em_fdfd_conical estimates reuse them.
- bend_radius on triangles (refused) would need nu_t / nu_zz from the mu tensors, s continued into an x PML ring and
  the overlaps' metric.
- Self-tests: selftests_modes_fem.
- `FEMModeMaterials.eps_xy` (None: the diagonal pencil unchanged) is set by the em3d wave ports alone (a crystal turned
  in the port plane); em_modes has no eps_xy material property.
- em3d wave ports (`physics/em3d/fem_ports3d`) solve their port modes with `fem_mode_layout` / `solve_fem_modes` on a
  `fem.nedelec_faces3d.PortFace` mesh and rebuild H with `_faraday` and the ring stretch: they rely on the physical
  [E_t; E_z] storage, the fem.dofs Nedelec ids (`global_ids`) of the layout, `layout.ring.stretch`, the walls rule
  (subset boundary minus pmc / symmetric tagged edges) and the ranking by Re beta^2; a change of any of these changes
  the port S (em3d_fem_wave_port_* self-tests).

## Body of revolution (em_fdfd_bor; body_of_revolution, bor_ports, solvers/fdfd_bor, renderer_bor, definition_bor)
- Formulation (unknowns, axis rules, walls, PML, orders, materials, sources, flux, far field, driven order sum):
  `body_of_revolution` module header; solve levels, factor reuse, wavelength batches, line block and cuDSS: the
  BORPhysics class comment; ports: `bor_ports` header. BORPhysics and ConicalPhysics share
  `solvers/host_fdfd.HostFDFDBase` (a member both need goes there); `bor_boundary_config`, `bor_flux_line` and
  `bor_far_field_box` serve BOR FDFD and FDTD alike.
- em_fdtd_bor steps the same operator: `BORAssembly(..., omega=None)` is its real metric, and `curl_parts`,
  `e_point_means` / `a_point_means` and `yee_centres` serve both types, so a change to the point or axis rules changes
  both (example analytic_bor_transverse_dipole_m1 pins the axis rule).
- `_material_serial` keys the line-block wavelength batch: every `_mark_assembly_dirty` but `omega_only` bumps it, so a
  change of the assembled system goes through it.
- Device memory: BORPhysics owns only the `BOR_DEVICE_FIELDS` (state() / loss-protocol keys e_intensity, q_abs) on the
  run backend; the 13 rendered-only fields are host numpy (`HostFDFDBase.device_field_names`; a new device reader takes
  `xp.asarray(window)`, a new state() key joins BOR_DEVICE_FIELDS and the estimate's device item), and `_bor_materials`
  reads float32 host copies of the material arrays and pole masks (nothing but the host assembly reads the result).
  Everything else on the device is a solver's (cuDSS / line-block factors, the resonance search).
- The host SuperLU size rule binds only an own SuperLU / MUMPS / PARDISO factor: a cuDSS factor or a line_block node
  skips it in `_solve`, `HostFDFDBase.finalize`, `_solver_issues` and `solve_bor_resonances` (passed factor); a rejected
  line-block solve checks it in `_factorize_host` before the SuperLU fallback. Change them together.
- Driven order sum: a new source type builds its own b(-m) (`term_rhs(system, order=)`, never a mirrored b(m)), a new
  monitor type needs `record_order` and `record`; mode ports and focused beams are refused. The list is the order sum
  wherever `definition_common.eigen_solved` is False (create's test: also a background physics of frequency_response /
  optomechanics), so a validation refusal of the sum tests the same, never the study type.
- One TFSF writer for every BOR slice source: `bor_ports.slice_tfsf_rhs` (mode_source, focused beam) and its
  interface power `slice_interface_power`; a new one-sided BOR source goes through them.
- Focused beams (`bor_focused_beam`, feature focused_beam; derivation, signs and quadrature: its header): the
  x-polarised beam on the axis IS the m = 1 standing wave, so the solve's unknowns are its amplitudes (E_r, u = -j E_phi, E_z);
  azimuthal_order 1 only, no order sum, no pec / pmc z face. Ring weight of `power` / incident_power: module header
  "Power" (pinned by em_bor_cpu_gpu); code normalising by it weights solid rings by
  `core.metric.ring_angle(m)`. Launch: Yee-exact in z (semi-discrete kappa),
  continuum Bessel in r, so the leakage is the radial O((k NA h)^2) (open: a bor_ports discrete-mode expansion of the
  incident field would make it exact). Drive contract as the 2D FDFD's (`drive_sources`, `solve_moved_beam(source,
  (0, dz))` on the kept factor, host active vector; `drive_fields` with components {'r', 'phi' = -j E_phi, 'z'} on
  their Yee points (E_r on the r edges from the axis, E_z on the z edges: `yee_e_fields`), what
  brillouin.azimuthal_parts reads). Self-tests em_bor_focused_beam_* (selftests_focused_beam), em_bor_cpu_gpu.
- Optical force (feature optical_force, `BORForceMonitor`, `body_of_revolution.box_force_z`): Maxwell stress F_z on
  a closed (r, z) box whose face cells hold one lossless isotropic medium (`box_face_medium`, an overridable run refusal
  otherwise; loss: `materials.outer_medium_value`);
  ring weight 2 pi for a travelling order, `ring_angle(1)` when a focused beam drives (the beam's physical force, its
  power convention); an order sum adds its orders (cross terms vanish over phi). It sees the whole structure (the
  coverslip interface and the bead's reflections included): the cross-check of the em_fdfd_sphere optical_trap,
  self-test em_trap_bor_force (selftests_optical_trap). Keep the beam line's end below 1 % of the beam's peak (the
  validation warning): near the trap equilibrium F_z is a small difference of large terms, and a cut edge at 5 % of
  the peak moved q_z by -0.013 (23 %), at 1.5 % by -0.004; 20 vs 10 nm cells moved it by 0.0006.
- Driven SuperLU factors keep the diagonal pivots (`host_fdfd.diagonal_pivot_factorization`, header: sparse_direct's
  threshold 0.1 swaps rows of a curl-curl operator from ~20 cells per wavelength on, 70x the time and 9x the memory
  in em_trap_bor_force). The eigen search still factorises through sparse_direct (microdisk template: 2x the entries).
- 2D fill is mild (SuperLU copes to ~1e6 unknowns): cuDSS (unmeasured) buys host relief at the largest many-order
  grids. Not yet: the 2.16 metric layer, a measured line-block vs SuperLU crossover, line-block port mode solves.
- Self-tests: selftests_bor, selftests_bor_orders, selftests_bor_backend; examples em/analytic_bor_*. SuperLU-only
  analytic model runs use the cpu backend, line_block runs the default (the cupy line block is its own
  implementation). Backend comparisons scale a component by a common peak (er / ez by the |E| peak): a symmetry-zero
  component is round-off and differs between numpy and cupy.

## em_fdfd_bor on triangles (fem_bor, solvers/fdfd_bor_fem)
- Eigenfrequency only: `definition_bor._create` builds FEMBORPhysics on a 'triangles' mesh (walls from
  `_domain_requirements(settings)`: the axis x_lo as pmc, no ring there); `_triangle_issues` refuses every study that
  does not eigen-solve it, the feature `grids` every source / monitor / port. Formulation, axis, walls, PML: `fem_bor`
  module header.
- Compare with the Yee path far from the PML only (its cpml ends in a pmc edge, the ring in a pec side). Linear
  elements lock w / rot e in the axis layer (m = 0, |m| = 1 converge slowly): keep quadratic. Axis display values are
  approximate (`AXIS_NODE_SHRINK`).
- Wanted next: driven solves (FEM flux / far-field / port equivalents) on a 'linear' cuDSS back end for wavelength
  sweeps.
- Self-tests: selftests_bor_fem.

## Body-of-revolution FDTD (em_fdtd_bor; fdtd_bor, fdtd_bor_ports, solvers/fdtd_bor, definition_fdtd_bor)
- Yee only (`grids = (TENSOR_MESH,)`): the leap-frog has no linear solve; conforming answers belong in em_fdfd_bor on
  triangles.
- Scheme (layouts, phasor convention, time step, CPML, poles, driven order sum, lockstep batch): `fdtd_bor` module
  header; ports: `fdtd_bor_ports` header. It steps the em_fdfd_bor curl (`stretched_assembly(...).curl_parts(m)`), so
  DFT phasors solve em_fdfd_bor at omega_tilde exactly: a change of a sample or injection time, or of the point / axis
  rules of body_of_revolution, changes both types (selftests em_fdtd_bor_*, example analytic_bor_transverse_dipole_m1).
- r_hi CPML kappa enters the assembly widths, shared by every stepper of an order sum: flux / source helpers see
  rho = r inside the window only.
- Its kernels are `core.kernels` twins named 'em.bor_fdtd_*' (defined in fdtd_bor with their numpy twins). Device
  point indices are int32 (`_device_index`, refused at >= 2^31 stacked entries); the z CPML psi / a / b / driver rows
  exist on the stretched rows only (`_BatchSide`); a side's decay vector exists only while some float32 decay != 1
  (sigma_e / sigma_m: `_BatchSide.set_decay`, else `_UPDATE_LOSSLESS`); field_energy weights are float32 over their
  maximum (raw values sit near the float32 underflow), summed in float64, uploaded at the first field_energy call.
- Parked material arrays (model path, gpu): every MaterialGrid array (`solvers/fdtd_bor.PARKABLE_ARRAYS`) under the
  shared rule (`definition_fdtd_bor._parked_material_arrays`), parked at create: the engine reads host copies only
  (`_host_materials`). A new reader of them takes `device_array` / `material_state` / `assign`, never
  `getattr(materials, name)` as a device array (breaks on the gpu model path only).
- A new per-step term goes into `_LockstepBatch` (flat index = member position x layout size + own index), never into
  a per-member loop; host coefficient changes reach the device through `upload` / `injections_changed`.
- Physics, monitors, BORHarmonic and the renderer use only the engine interface of the `BOROrderSum` docstring
  (BORTimeStepper has the same), never x / h of one stepper.
- Order-sum references: the phi = 0 pattern adds the order amplitudes coherently, so an order cut errs by amplitude
  terms, not power shares, and a phi current needs one order more (`selftests_fdtd_bor_orders._MODEL_ORDERS`).

## Spherical multipoles (em_fdfd_sphere; spherical_multipoles, solvers/fdfd_sphere, renderer_sphere, definition_sphere)
- Formulation (unit-mean-square vector spherical harmonics, the er / hr radial equations, nodes on the radial cell
  edges, the Riccati-Hankel outgoing term, sources, resonance refinement): `spherical_multipoles` header. Families are
  named by the radial field that exists (er = electric multipoles, Mie a_l; hr = magnetic, b_l), never TE / TM. Mie
  coefficients are the complex conjugates of Bohren & Huffman's (exp(+j omega t)); cross sections and |a| agree.
- Only the radial line is solved: on the half disc the materials of each radial row must be constant along theta
  (`_radial_profile`, a run error otherwise) and the shown fields are the radial profiles broadcast over theta, so
  theta cells only draw the picture; estimates count mesh.nx radial cells for the solve, every window cell for the
  display fields. `coordinate_grids` holds 'cartesian' only because the schema requires one; the geometry setting is
  fixed to 'axisymmetric' so `_check_coordinate_grid` refuses slabs, cylinders and polar (r, phi).
- No BoundaryConfig, no PML: the outer 'radiation' end is the exact outgoing term per multipole term with the last
  cell's medium continued to infinity (it must not be PEC; plane waves need it lossless: `_lossless_exterior`; a
  loss tangent up to 1e-3 runs with a warning, a larger one by override, and sigma_ext / sigma_abs then include about
  alpha 4 pi R^3 / 3 of the medium itself: `report_exterior_loss`).
- Shown fields are sphere-RMS sums over every solved term and source class (`SpherePhysics._show`): non-negative
  magnitudes, so no parity and no Re / phase; a probe phase exists only for one term and class (`single_phasors`).
  e_intensity / q_abs are sphere means, so Session integrals over the whole-shell metric volumes are 3D integrals
  (em_heat_joule hands a 1D spherical heat physics the exact angle-averaged power).
- Device memory: only `DEVICE_SPHERE_FIELDS` (the state() / loss-protocol keys e_intensity, q_abs) are run-backend
  arrays; the five rendered-only fields are host numpy (`CentreFieldRenderer` uploads the read window), and
  `host_materials` builds eps / mu on the host from float32 copies (no complex128 device temporaries): a new device
  reader of a field takes `xp.asarray`, a new state() key joins DEVICE_SPHERE_FIELDS and the estimate's device item.
  `solution_state` keeps (nx, 1) profiles, which assumes `_show` stays the only writer (theta-uniform fields). The
  radial solves stay complex128 on the host (resonance refinement to 1e-12, Mie coefficients).
- Source classes (`_source_classes`): plane wave (m = +-1), radial dipoles (m = 0, er only), tangential dipoles (m =
  +-1) are solved apart on one factor per term; a plane wave beside dipoles is refused (their interference is not
  modelled). A new source class keeps its m set orthogonal to the others or is refused beside them.
- Resonances: `solve_term_resonances` per term on the pencil with the radiation term frozen at the target, then
  `refine_resonance` at each resonance's own complex omega (factorisations counted on the eigen role; materials
  frozen at the target); closed (pec / pmc) ends skip the refinement. The resonance_table's pml_fraction is 0.
- The 'linear' role is DIRECT_LINEAR_ROLE (cusolver_qr refused), the tridiagonal operator factorised per term and
  wavelength, nothing kept. Not yet: anisotropic eps, a banded complex solver, coherent plane wave + dipole, off-axis
  sources, the true angular pattern on the half disc, a template.
- Optical trap (feature optical_trap, `SphereOpticalTrap`, `optical_trap` module; formulation, conventions and what
  is not modelled: its header): a monitor recorded after every driven solve, reading the plane wave's Mie
  coefficients (conjugated to Bohren & Huffman; both families of every order 1..L, padded by a zero order L + 1 so the
  stress force is exact for the truncated series) and the last cell's medium; bead radius = outer edge of the last
  shell unlike it, stress radius = the outer end. The module works in exp(-i omega t) internally; only forces leave it.
  Its cost is host numpy per force evaluation (counter trap_force_evaluations, time item SPHERE_TRAP_ITEM); the
  estimates do not know the sample index before the run (`trap_work_estimate` bounds it). The interface reflection of
  the scattered light is not modelled: em_fdfd_bor optical_force on the same layout includes it.
- Levitated bead (feature levitated_bead, `LevitatedBead`, `optical_trap.levitated_bead`; physics and what is not
  modelled: the module header "Levitated bead"): records after every optical trap of the solve (`_solve` sorts the
  monitors; it finds its trap by the feature name stored on `SphereOpticalTrap.name`). Vacuum only (immersion index 1,
  last cell index 1 within 1e-3): the beam far field and forward_interference exist without an interface only. The
  beam gradient is exact (each quadrature wave times i k_i), no finite step. Detectors and the beam stay fixed: the
  far field is referred to the lab origin (the -i k k^ F term of d beta). Classical columns never touch
  open_sol.quantum; the quantum ones come from `model.quantum_seam.levitated`, imported inside the result function.
  definition_quantum.LEVITATED_COLUMNS lead the table, `LEVITATED_EXTRA_COLUMNS` follow (never reorder: GUI and
  sweeps read names). A result function never warns (it runs on every read): a row note (an optimal feedback
  damping above the trap frequency: overdamped closed-loop optimum) stays in the table's notes. Cost: counter
  bead_information_patterns, time item SPHERE_INFORMATION_ITEM (constants uncalibrated). The trap's force evaluation
  is bound by the small-array numpy calls of its m loops (`optical_trap.force_evaluation_numpy_calls`, priced
  through `definition_helpers.numpy_calls`), not by its flops.
- Self-tests: selftests_sphere, selftests_optical_trap, selftests_levitated (registered with em_fdfd_sphere's, the
  BOR force cross-check included); examples em/analytic_sphere_* (Mie vs the 3D tfsf / FDFD / FEM sphere examples, PEC cavity,
  whispering-gallery FSR, dipole normalisation), em/optical_tweezers_* (the trap through a coverslip).

## Loss budget and stored photons (resonance_budget, definition_quantum_em, selftests_quantum)
- Identity, sign and unit conventions (kappa = 2 Im omega, energy rate; table columns in Hz = kappa / (2 pi)): the
  `resonance_budget` header. The pencil part must run on the host operator before the solver drops it (fdfd_2d:
  before `del host_operator` / parking), so `request_loss_budget` comes before the eigen solve (the feature's apply);
  `loss_budget(number)` raises without it. A budget_residual above LOSS_BUDGET_WARNING is a run warning (budget notes),
  never a refusal.
- Window-edge faces are stretched (PML / wrap): the budget sums only interior window rows (`interior_window_rows`)
  and folds their couplings to outside rows into the S' diagonal; a new boundary kind keeps that row set exact.
- A requested budget skips the E2 Rayleigh polish (`rayleigh_symmetrizer` None): the residual is ~ vector error x
  2 Q, so ARPACK runs to machine precision; mixed (cuDSS) factors still stop near 1e-6 (validation info). The
  estimates test the skip by `skips_rayleigh_polish` (a `BUDGET_REQUEST_FEATURES` feature or kept mode fields: no
  complex64 basis); the extra ARPACK restarts are not derivable a priori, so the recipe lists them as not estimated.
- Ports (em_fdfd_ez / _hz only) are mode_monitors matched by their order in the solver's monitor list (no names on
  HarmonicModeMonitor): `_add_port_budgets` raises on a count mismatch. `HarmonicModeMonitor.amplitudes` solves the
  port modes at the given omega and records nothing; the eigen field is scaled by system.omega / omega_res.
- em_fdfd_bor: pencil mass is -V eps (energy_sign -1), energies times ring_angle(m); no ports or regions (refused in
  request_loss_budget). On triangles (FEMBORPhysics) `loss_budget` is computed on demand by `element_budget`: absorption
  from `fem_bor.window_electric_energy`, out-flow = the rest, so its residual cannot show a wrong eigenvector; lossy mu is
  refused. em_modes: ring form, needs group_index; radiation = kappa_0 - power-theorem absorption.
- stored_photons photons_per_watt exists only when every solve had exactly one mode_source (one input power).

## Nonlinear mode coupling and squeezing transfer (nonlinear_coupling, definition_quantum_em)
- Formulas, every factor 2, the g convention (H = hbar g (a_p a_s^dag^2 + h.c.), no 1/2: DPO gain 2 |g| |alpha_p|),
  P_th and the SHG identity eta_SHG P_th = (omega_p kappa_se / (omega_s kappa_s))^2: the `nonlinear_coupling` header.
  Per-photon scale c = sqrt(hbar omega / (4 U' L)) with U' the loss budget's energy on the same rows W: change one,
  change both.
- Kept fields live on W only ((3, n_W) complex128, peak-1 scale of Resonance.field); never index them with full-grid
  indices: map through `np.cumsum(window.rows) - 1`. Two physics on one mesh share the grid but not W (pinned rows
  differ by polarisation): sums run on W_own & W_partner & selection.
- hz E at cell centres = the mean of the two faces of each cell of `_weighted_face_fields` of the curl at
  system.omega, times omega_t / omega_res (complex): needs the current system, so `_keep_mode_fields` runs after
  the parked system is refreshed; W and n0^2 (`_mode_window`) are taken before parking, from the host operator.
- Requests: the owner's apply asks for its own numbers; the partner's number is asked by the partner's create
  (`request_partner_mode_fields`, a spec scan), because the partner may be built after the owner. Kept fields make
  the eigen solve skip the E2 polish, as a budget does, but only `loss_budget_request` computes the pencil budget
  (it is None with kept fields alone: never read its keys on the polish-skip flag).
- Refused at run time (validation where the spec shows it): polar grid, Bloch phase, mirror faces, conformal PEC
  (fields / areas of cut cells), triangles (feature grids), Kerr with a partner; overridable (the mean n0^2, isotropic):
  Kerr on anisotropic hz cells.
- Evaluation: eigenfrequency after `_solve_resonance_snapshots` (all physics solved), quantum_noise after the
  optical stage; `record.result` holds the table, `result['rates']` the rad/s numbers the parametric source reads.
- squeezing_transfer finds its source / monitor objects through `session.features` at result time (they may be built
  after it); T = |a / incident_amplitude|^2 (the mode monitor's fraction rule), the physics must have that source
  alone; T in (1, 1 + 1e-6] is used as 1 with a note, larger stops. Physics reaches `model.quantum_seam` only inside
  the result function.

## Cavity drive, quantum readout, parametric source (definition_quantum_em; run side model/study_quantum_noise)
- One factory per kind (`cavity_drive_feature(kind)`, `quantum_readout_feature(kind)`, kinds `DRIVE_KINDS`),
  category 'monitor'. The drive's apply requests the loss budget of its port (fdfd: the mode_monitor of that index,
  'external' = no solved port; bor / modes: no ports, external_linewidth required); the study, not the feature,
  computes the numbers. Beside a loss_budget feature the budget memory is counted twice (estimate only).
- kappa (study `_drive_optical_mode`) = the solved total with the drive port's solved rate (0 for an unsolved
  'external' port: then added on top) replaced by kappa_ex (external_linewidth, else the solved port rate); the
  linewidth Param overrides the total. Never add a rate the budget already carries (em_modes rings list 'external').
- parametric_source (`parametric_source_feature()`, fdfd only: em_fdfd_bor / em_modes not registered) requests the
  budget as the fdfd drive; the study computes it. The source owns the signal / idler rates (its linewidth Params);
  the coupling gives |g|, the pump omega and its partner_kappa / partner_kappa_external (`rates`, rad/s; missing ->
  run error naming what to set) or the self-Kerr. Its validate checks the matching coupling on the same spec
  (`_source_couplings`: process via `definition_quantum.PARAMETRIC_COUPLING_PROCESS`, same optical_mode / idler_mode);
  the cross-feature rules (drives, readouts) live in the study. kerr_pair is a listed choice refused in validation (no
  pump-idler cross-Kerr in the table); kerr is the drive of its own mode (pump_power, pump_detuning from the shifted
  resonance), never together with a cavity_drive on it.

## Subpixel smoothing (subpixel_smoothing.py, geometry in model/subpixel_geometry.py)
- Switch, honouring types and the no-MaterialGrid rule: root "Physics definitions"; formula, locations and kinds:
  `subpixel_smoothing` / `core.interface_geometry` / `model.subpixel_geometry` headers. The solvers own their
  SubpixelSmoothing (no ctx reference: Session.close frees it).
- Consumers change together, or port modes / FDTD / FDFD disagree: FDTD `correct_fdtd` in `_rebuild_e_coefficients`
  (before the PEC fold; hz also eps_x / eps_y, which the nonlinear / gain media read), FDFD `_assemble` (`add_deltas`
  after the complex face means), `PortLine._host_rows` (`line_delta` rows), em_modes `point_deltas` (section
  "Cross-section modes"), and its transpose in the FDFD adjoint (`delta_transpose`: design densities write the eps
  arrays the deltas read; em_fdfd_subpixel_adjoint_gradient). A new kernel or consumer of face / cell eps on these types applies the same averaging (or
  reads eps_x / eps_y, the FDFD system, em_modes `point_materials`) and gets a check in `subpixel_smoothing_cpu_gpu`
  (model/selftests_subpixel). Not averaged beyond what the help text names: the FDTD sheet / point calibrations, the
  E_z nonlinear n0^2, the q_accum split; the Courant check reads the cells, then the averaged locations
  (`SubpixelSmoothing.courant_ratios`).
- Undamped poles (`undamped_poles.py`: gamma exactly 0, so chi is real): the frequency-domain solvers pass their live
  `dispersive_regions` list (appended to, never rebound) and omega, and the deltas average eps + chi(omega) where both
  materials stay positive: a transparent dispersive entry equals a plain material of eps(omega), port lines and the
  adjoint included. Damped poles (metals, nk_fit) keep their means, and the time-domain solvers pass no list
  (background only). A new caller of the deltas passes the omega of its assembly (ValueError without one).
  `selftests_dispersive_index` compares the entries with plain materials.

## Definitions and self-tests
- Analytic FDFD / BOR model cases run on the cpu (`selftests_fdfd.cpu_specs` docstring); the `*_cpu_gpu` parity
  cases (`selftests_fdfd_backend._groups`, physics named 'em') are the FDFD types' gpu runs, so a new feature needs no
  gpu model of its own. Not covered on the gpu: conformal PEC in a driven run.
- `selftests_backend.backend_parity_case` (em, em3d, acoustics, fluid) grades each wrapped case by its own check on both
  backends, so a wrapped case is not also registered under its own name, unless it has variants: the wrapper runs none.
- Memory estimators (`memory_estimates.py`; em3d and eme reuse its helpers and phase constants): per-entry items
  (copies, index maps, refresh, fill) scale with entries per row counted from the operator's stencil
  (`_bor_entries_per_row`), never measured. Phases: a kept driven cuDSS factor's pool copies are run items
  (`kept_cudss_items`), its solve vectors CUDSS_SOLVE_PHASE; REFACTOR_PHASE only where the engine refactorises a kept
  factor (`previous=`) AND `later_factorisations` says the study factorises again (mode / eigen searches plan a fresh
  factor per solve); a single solve's ASSEMBLY_PHASE is booked net of the solution and factor it precedes
  (`phase_before_items`); ADJOINT_PHASE per adjoint_objective (labelled per feature: the largest counts once); every
  cuDSS factor is an external item from `cudss_factor_items` (an FDFD LU with an adjoint objective adds the
  transpose's).
- Material Params of the 2D EM types come from `definition_common.em_material_params` (a type supplies only help
  texts); GUI tips every EM type shares live in definition_common (`_MATERIAL_TIPS` and the `*_TIP` constants),
  type-specific tips and summaries in definition_fdtd / definition_fdfd; texts and Params that differ only by solver
  ('fdtd' | 'fdfd') are built once there (e.g. `sheet_amplitude_param`).
- FDFD features reuse the FDTD validate / result callbacks with `time_domain=False`. FDTD and FDFD register the same
  `apply_*` callbacks, which tell them apart by Param names (`source_time_kwargs`, `_monitor_wavelength_kwargs`): never
  give an FDFD source a 'waveform' Param or an FDFD monitor spectral params; em_heat_joule likewise finds pulsed
  sources by a 'waveform' other than 'cw'.
- A horizontal line gives line_source / beam / mode_source / mode_monitor axis 'x' (along it) and flux_monitor axis
  'y' (its normal). Placement checks look cells up on the MeshEstimate as the runtime does
  (`definition_feature_validation`); every PortLine refusal must be a validation error first.
- em_operators_consistency (gpu) steps both engines against the A1 operators: never a Python copy of the kernels.

## Effective index 2.5D (effective_index, definition_effective_index)
- Feature `effective_index` writes n_eff^2 in its apply, before finalize, so ports, the Courant check and the heat n0
  see it; a state-dependent permittivity overwrites it (dynamic updates run after features). Method, polarisation
  pairing and the 'tm' face weight: `effective_index` header and `_stack_line`. The cached `_effective_index` returns
  the tail depth beside n_eff, so the overridable refusal of a barely guided mode never sits in the cache.
