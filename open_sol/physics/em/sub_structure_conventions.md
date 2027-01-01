# open_sol/physics/em: conventions and gotchas

Also for `em/solvers/`. Read the root `structure_conventions.md` first, here the first two sections always, then those
of the files you touch (`grep '^#'`). The EM loss protocol and the thermo-optic slots: `open_sol/coupling/` sub file.

## Registered EM types
- A new EM type (also in em3d, eme, nlfd) sets `family='em'`: `coupling/definitions` builds heat_em_thermo_optic and
  em_heat_joule from the registered types of that family.
  - It keeps `state()['q_accum']` (None allowed) and, when it absorbs, follows the EM loss protocol
    (`coupling/definitions.py` header).
  - It takes index changes through `index_reference.INDEX_SLOTS` and builds `source_slots` with
    `definition_common.source_slot_docs`.
- FDTD types register before FDFD (`definition.register`): the first type's material Param of a name is the one shown.
- Gyration (`schema.GYRATION_PROPERTY_NAMES`): a type reads a component only by declaring its material Param. Validation
  refuses a non-zero component in a model with an EM type that does not declare it.
- em_modes shares its model with no other EM type, except em_fdfd_ez / _hz in a thermal_noise study. The (r, z) types
  em_fdfd_bor and em_fdtd_bor allow no other EM type.
- Still on the full grid, against the root rule "Allocate where needed": 2D q_accum, the hz pole and nonlinear power
  totals with their cell masks, TFSF outline masks, the FDFD CSR matrices.

## Imports
- `physics/em/__init__` imports solvers.fdfd_2d and modes_2d last, because they import most siblings.
  `solvers/__init__` leaves them out.
- Shared parts, never copied: `definition_common` (validation blocks, run-time estimates of the host-solved types),
  `memory_estimates` (`host_factorization`, `_fem_resonance_memory_estimate`, `_fdtd_bor_members`), `definition_bor`
  ((r, z) helpers).
- em_modes, em_fdfd_bor and em_fdfd_conical solve on the host on either backend: their run-time recipes pass
  `backend='cpu'` to solver_work. Only line_block 'shifted' factors stay on the run backend.
- Self-test helpers are spread over `selftests`, selftests_fdfd (`cpu_specs`), selftests_mode_ports
  (`slab_waveguide_spec`), selftests_bor, selftests_eigenfrequency and selftests_focused_beam
  (`focused_beam_feature`, also imported by mechanics): grep the sibling imports before writing one.

## FDTD and shared EM

### Materials and permittivity names
- A formula for a lossless outer medium (incidence, exterior, surrounding) takes eps and mu through
  `materials.outer_medium_value`, never the raw complex value. thin_film and rcwa have a rule of their own. A loss
  tangent up to `LOSSLESS_TANGENT` (transparent library materials) passes silently; a test "lossless?" compares with
  it, never with 0.
- Loss tangents up to it do not make an eigenproblem complex: cross-section modes (`faint_loss`, `with_faint_loss`) and
  the band sweep (`BlochPencil.faint_loss`) solve the lossless problem and add the loss by
  `faint_loss.first_order_shifts`. A new term of either operator with its own imaginary part (PML, Bloch phase,
  gyration) joins the test that decides this. Resonance searches do not need it (measured: no slower with the loss).
- Report a refusal once. What validation judged, the apply passes on as `reported_elsewhere()`; the solver's default is
  the ModelCheck of the domain (scripts). A check that validation can only preview (focused-beam media) is an error
  there, and the solve reports it again as a warning.
- Permittivity array and slot names come only from `placement.PERMITTIVITY_ARRAYS` / `PERMITTIVITY_SLOTS`, never as
  literals: hz reads eps_xx / eps_yy, never eps_r.
- After a direct MaterialGrid write call `em.materials_changed({...})`. Else coefficients, source calibrations and the
  sigma_e loss box stay stale, and heat outside the old box is lost without a message.
- MaterialGrid allocates no EM array by itself: `materials.register_em_arrays` or the EM material_schema does. An eps_r
  write before an E_z solver exists raises; code outside EM tests `property_names()` first.
- EM solvers take cell geometry from `placement` and the walls from `boundaries.solver_boundary_config`; the cell-mask
  helpers of `fdtd_2d_base` (`record_dispersive_region`, `add_pec_cells`) also serve FDFD, em_modes, BOR and EME.
- `dispersion.complex_permittivity` takes one component; hz callers face-average first.
- `material_fit`: `fit_drude_lorentz.jacobian` is closed-form, so a changed pole formula or residual scaling changes it
  too. Solvers never see 'nk_fit', only the drude / lorentz dicts it is expanded into.
- Signs: exp(+j omega t), lossy is Im < 0; a DFT accumulates exp(-j omega t) dt.
  `susceptibility(omega)` is the continuous chi: FDTD differs from it by O((omega dt)^2).

### Stepper precision (`EMPhysics` in `__init__`, `solvers/fdtd_2d_base`)
- With `EMPhysics(precision='double')` every field-side array (coefficients, spacings, CPML, pole buffers, jz_total,
  TFSF lines) has the dtype of the fields, and kernel scalars come from `engine._real(...)`, never from DTYPE(...).
- float32 also under double: MaterialGrid, coupling slots, q_accum, source profiles and calibrations, probe traces,
  subpixel coefficients, the Courant check. Box DFT spectra stay complex64. Renderers return float32, state() float64.
- The double stepper keeps float64 cb / da / db although its materials are float32. A float32 cb would do for eps, but
  every cb reader (CPML, poles, ports, calibrations, subpixel) would need a mixed-type argument: not changed.

### Coefficient storage (`fdtd_2d_base._YeeEngine2DBase`)
- da / db / ca are one value while uniform, else per cell for good. `engine.da / db / ca / ca_x / ca_y` are then
  zero-stride READ views: never write or `ravel()` one (cupy copies, the write is lost).
- A RawKernel takes the storage tuple and its flag (`_h_coefficients`, `_ca_coefficients`), not the view.
- Read the view again per use instead of keeping it across steps: it is replaced when the layout turns per cell.
- `materials_changed` calls `_sigma_e_written` BEFORE the E rebuild, and so does finalize. A sigma_e write without it
  leaves ca = 1: the conductor is lossless, without a message.
- cb / cb_x / cb_y are always per cell and never reallocated: poles, media and ports hold box views of them.

### Parked material arrays (`definition_common.fdtd_parked_material_arrays`)
- On the gpu model path `EMPhysics(park_arrays=)` holds the material arrays on the host. A new reader of an array in
  `EMPhysics.PARKABLE_ARRAYS` goes through `MaterialGrid.device_array(name, index)`, `materials.material_state`,
  `material_row_blocks` or a host reduction, else it breaks there only: the cpu backend and scripts never park.
- A per-step reader keeps its own device copy on its box (ez sigma_e on the ohmic box, hz sigma_e on the loss box).
- Who reads what live is decided in `state_arrays_read`; the estimate is `_parked_fdtd_items`.

### PEC, conformal walls (`conformal_pec`, `conformal_poles`)
- A new path that writes E coefficients ends with `_fold_pec_keep` (cb = 0 on PEC).
- With the uniform ca = 1 a PEC cell keeps its previous E. A new writer of E on PEC cells between the E step and the
  per-step keep stays before the keep.
- Keeps are bool arrays on `_pec_box`; `_apply_pec_keep(keep, box, arrays)` maps them to another box. Never a full-grid
  keep.
- Conformal PEC: `pec_cells` stays the staircase mask, which ports, poles, calibrations and FDFD read. The engine gets
  the conformal data once, in `finalize`. Not conformal: BOR, the Courant check, calibrations.
- The stability floors of conformal cells bite at courant 0.99 (a curved wall then converges only as 1 / R);
  courant_factor 0.7 relaxes them. They use the terms of the Courant check (`EMPhysics._conformal_stability_scale`):
  change both together.
- Conformal poles (FDTD only, FDFD and em_modes poles are staircased): `write_dispersive_materials` passes the weights
  to every `add_dispersive(weights=)`. `dispersive_regions` keeps the cell mask, the Courant check reads
  `_pole_stability_regions`.

### FDTD step graphs, quiet steps, step blocks (`fdtd_2d_base`)
Capture rules: root file, core sub file "Step graphs". What each graph holds: header of `fdtd_2d_base`.
- Fields, psi, coefficients, 1D spacings, conformal arrays and the hz pole face totals are rewritten in place only,
  never reassigned. A replaceable input of a block joins its key (`_media_key` for poles and media).
- A new pole or medium loss term stays inside the update launch of that medium, or it makes the media eager.
- Every source gives `step_launches(engine, table)`; one without it makes every step eager (correct, slower). A source
  that replaces an array it reads (a re-solve, `set_bloch_phase`) bumps `step_launch_version`; a coefficient it reads
  must be in the graph key.
- Table values equal the eager ones up to 1 ulp of numpy's vectorised sin / exp. The hand-off to a multi-step graph
  calls `table.prepare(n_step, t, steps_ahead=N)` first.
- Step blocks must stay bit-equal to single steps: a new host action per step goes into the `_finish_step` loop of
  `_advance_block`, or makes `_block_steps` return 1.
- Probes are sampled at the end of the E graph: a new eager writer of E after it joins `_probes_need_resample`.
- A change of what is captured updates `definition_fdtd.fdtd_time_step_estimate` (its launch tables).

### Walls, boundaries, Bloch (`boundaries`)
- A source on a pinned outer row or face does nothing (line, point and mode sources warn). Both engines re-pin those
  rows after injection, and a new engine must too.
- `_walls_need_repin` skips that only for the point-source types in `_point_source_cells`: a new source type or a new
  writer after the walls re-pins until it is listed there.
- The ez symmetric face next to the copied row is frozen, not zeroed: an injection there accumulates.
- Behind a CPML the grid ends in a PMC (ez) or PEC (hz) edge half a cell beyond the outermost centres. ez and hz walls
  lie half a cell apart.
- CPML rows come only from `cpml_side_rows` / `cpml_axis_profiles` (em3d `cpml_slabs` too), never derived again. A new
  2D Yee kernel takes them through `CPML_AXIS_PARAMS` / `cpml_psi_step`, its host twin through `host_cpml_step`.
- Bloch k != 0: EME refuses it (`operators.check_zero_bloch`), any other caller of the shared operators checks k itself.
  Probes, renderers, state() and couplings read the real set only; q_accum and nonlinear media raise.
- A new FDTD kernel that reads across a wrap takes the partner fields and the wrap sines of `_FieldSet`; the Yee
  kernels step both sets in one launch.
- A mean onto cell 0 across a phased wrap takes e^{+j k L}: a new DFTMonitor constructor passes `wrap_angles`. Known
  gaps: the hz collocation of cell 0 in the renderer, and mode ports solve k = 0 (validation warns).

### Sources, times, Courant (`sources`, `EMPhysics` in `__init__`)
- A source injects at the centre time of the update it follows (E: t + dt/2, H: t), never at the new field time: dt/2
  too late turns every phase by omega dt / 2 against FDFD, silently.
- With monitors, H-type fields are dt/2 behind E; `monitors.py` re-times them. DFT phases use the actual sample time.
- Calibration is lazy (`EMPhysics.step` / `finalize`): before `finalize` calibrated sources inject 0, and
  `engine.advance` alone never recalibrates. Injection weights carry cb: recompute them when it changes.
- Poles are NOT stable whenever Yee is: eps_inf = 1 aluminium needs dx <= about 5 nm. `EMPhysics.finalize` checks cells
  and subpixel means; a script that skips it and slot writes at run time are unchecked.
- Only a run past an overridden check, or with a phase-change phase of Re eps < 1, sets `watch_divergence`. Other
  time_dependent runs have no such look.

### Losses and poles
- A float32 step drops an absorption with sigma_e dt / (eps0 eps_r) below about 1e-7 (the weak losses of low-loss films
  and glasses): `definition_common._faint_loss_issues` warns below 6e-7 where the run is long enough to lose 1e-3 of its
  energy. q_accum takes sigma_e itself and stays right. FDTD code that knows lossless cells only asks
  `materials.loss_is_stepped` (3D: `engine.table_conducts`), not sigma_e > 0, or it refuses library glasses.
- A pole dict with `axis` becomes `materials.AxisPole`, which has no susceptibility on purpose: a reader that forgets
  it fails. Read a pole list through `poles_along(entries, axis)` (the same list object without axis poles, so the
  isotropic path costs nothing) or `pole_of_arrays`, pole dicts through `definition_common.array_poles`; estimates
  through `MaterialRegionInfo.pole_components`. The axis of an array is `PERMITTIVITY_ARRAY_AXES`. A solver of an
  isotropic permittivity sets `isotropic_permittivity` or calls `check_pole(pole, axes=False)` and so refuses them.
- A missing absorption is a warning in every study (`em_unset_values`), so is a library value used off its wavelength.
  A typed 0 is quiet. Self-tests of lossless closed forms set `sigma_e: 0` on their library materials.
- J.E accounting runs only while `engine.enable_q_accum` (`definition_common._q_accum_referenced`). Without
  em_heat_joule its window is the whole run.
- `last_q_accum` is a host array that an asynchronous copy fills: read it only through `host_last_q_accum()`.
- Pole updates (em3d too) follow the velocity form in the `fdtd_ez_2d_kernels` / `fdtd_hz_2d_kernels` comments: never J
  from the predictor E^{n+1}, never a1 P^n + a2 P^{n-1} in float32.
- 2D pole loss is the dissipation term of the discrete ADE, not the J.E work, which counts stored polarisation energy as
  heat. A new pole kind derives its own term. em3d still sums the two time-centred J.E halves.
- A loss from hz E is taken per face (cell share x |E_f|^2), never as |centre mean|^2: E_normal jumps at a metal.

### Faces, monitors, results (`yee_grid`, `monitors`, `results`)
- hz face values and faces <-> centres only through `yee_grid`: port modes are exact only while FDTD, FDFD, slab modes
  and sheet calibrations agree. The fused `e_face_coefficients` kernel inlines the mean: change it too.
- A line feature takes `(axis, position, span)`, axis 'x' = a line along x at y = position. Flux monitor objects store
  the flux direction as `.normal`, never `.axis`. Flux is taken through the hi face of the line cell, > 0 toward +x /
  +y.
- hz `state()` omits the staggered ex / ey. FDTD probes and the ez renderer's hx / hy stay raw face samples, not
  centred; the H of a probe is dt/2 older than its E.
- Units differ: FDTD flux is Re(E x H*) without 1/2, dt-weighted ('a.u.'), FDFD flux 1/2 Re(E x H*) in 'W/m'.
  far_field 'power' is |pattern|^2 / eta0 in FDTD but / (2 eta0) in FDFD: compare the two only with that factor.
  `monitors.near_to_far_pattern` is the one formula.
- DFT spectra are dt-weighted (flux about 1e-40): form products in float64 on the host, float32 flushes them to 0. Only
  relative thresholds.
- Line DFT monitors read basic-index views: a fancy-indexed sample raises.
- Box DFTs wait in a ring until it is full or read: read and scale them only through the flushing accessors (`ez_dft`
  ..., `spectra`, `spectrum()`, `flush()`), never `_spectra` or `_wrapped`. A new box DFT builds `_batch_terms`, books
  `box_dft_batch_bytes` and stays outside the step graphs.
- DFT decimation m is set by `finalize` at n_step 0 only. An S(omega) compared with a monitor uses the grid of that
  monitor (`waveform_spectrum(..., m)`); coupling drives are not in the bound.
- Result maps take their edges from `viz.visualization.dft_map_edges`, never `viz.common.edges_from_centers`: maps are
  downsampled.
- Unfolded by `placement.line_mirror_factor`: flux results and flux adjoint objectives (monitor objects stay raw). Not
  unfolded: 2D mode-port powers, source 'power', probes, DFT monitors.
- TFSF runs along +x only. FDTD injects the vacuum incident field, FDFD that of the background.
- Snapshot solutions: harmonic phasors, modes and resonances are selected, never copied, and a restore never calls
  materials_changed. FDFD keeps the adjoint gradient only for the solve that computed it.
- Every renderer here exposes e_abs, e_intensity and h_abs at centres; one on a dict of centre fields subclasses
  `renderer.CentreFieldRenderer`.

### Operators, slab modes, mode ports (`operators`, `slab_modes`, `mode_ports`)
- `KeptYeeOperators` and its Helmholtz plan share index arrays with every operator they issue, at every omega: never
  change one in place, eliminate zeros or sort it. eps_xy couplings are added after the Helmholtz sum.
- On the device never multiply by a sparse diagonal (`diags(...) @ A`): the workspace grows with the rows, 5e6 rows
  asked for 6.5 GB. Scale the stored entries (`_column_scaled`, `_kept_entries`, `_entry_rows`).
- Slab modes: compare asymmetric lines only after `align_phase`. Complex lines above `DENSE_COMPLEX_MAX_CELLS` use a
  shift-invert near max Re q and can miss modes far above it. slab_modes has no solver, so it warns by RuntimeWarning.
- `PortLine` serves FDTD and FDFD ports: it never reads `physics.engine`.
- An FDTD ModeSource is one-sided exactly at f0 only: off f0 its leakage shows as reflection or transmission loss.
  fraction_* and phase_* need exactly one ModeSource.

### Port sweeps, S-parameters (`definition_sparameters`, `port_sweep`, `port_sweep2d`)
- With `source_port` one run gives one column, from the results of the mode monitors; the BOR types have only this.
  Without it every port is driven in turn. em_fdtd_3d, EME and the 2D sweeps share the helpers of
  `definition_sparameters`: a rule for every sweep goes there. Validation repeats the refusals of the result.
- FDFD has no study of its own for it. What is added to a driven solve goes into `_solve` when it is per system and into
  `_solve_excitation` when it is per source.
- After a sweep the solution, sources, state arrays and other monitors hold the last port. What feeds the solution back
  into the model is refused (`_solution_readers`).
- New state that lives from step to step joins `_pole_state_arrays` (`reset_state`), a new monitor kind
  `port_sweep2d.reset_monitor`, both zeroed in place. Else the second column holds a rest of the first: S12 != S21.
- S refers to the transverse E of a mode. hz modes are phased by H_z, so the signs of the negative wave and of the axis
  enter in `port_sweep2d` and nowhere else.
- `category == 'source'` misses the pulse of a sweep: rules about launched light ask `port_sweep.drives_pulse`.

### Solve method (`fdtd_solve_methods`)
- `fdtd_solve_method` serves em_fdtd_ez / _hz and em_fdtd_3d. A new study item, stage of the step loop or stop rule of
  the pulse changes it; the recipe labels are its `YEE_*_RECIPE` constants.

### Triangles or cuDSS for em_fdtd_ez / _hz: decided against
- Tensor Yee only, as em_fdtd_3d. The steppers hide no linear solve worth cuDSS (ports and TFSF are 1D tridiagonal).
  2D DGTD only if a reference case misses its target with conformal walls, subpixel smoothing and graded meshes. 2D FETD
  is rejected (one solve per step): frequency-domain answers on triangles belong in em_fdfd.

## Nonlinear and gain media (`solvers/fdtd_nonlinear`, `solvers/fdtd_gain`, `definition_nonlinear`)
- `nonlinear_medium` and `gain_medium` are domain features, not material properties: their arrays lie on the box of the
  selection. em_fdtd_3d has its own kernels on the same parameters and coefficient functions.
- `correct` of the nonlinear medium stays the last correction of the E step: it subtracts the linear update.
- The arrays of `_nonlinear_components()` are rewritten in place only (cached box views, step graph); `_rebuild`
  reassigns `components`, whose id is in the graph key.
- chi2 is 2 d_eff times the poling sign, NOT scaled by n0, one scalar per component; crystal tensors: `physics/nlfd`.
  hz acts per component on its own faces (E_i^2, not |E|^2): exact only for a field along one axis.
- A new reader of the feature values goes through `library_nonlinear.with_library_kerr` first: `kerr_data` 'material'
  fills n2 and tpa_beta from the library.
- n0^2 is the live permittivity plus Re chi of the poles at the pump (`set_dispersive_regions`, called by `finalize`).
- The TPA conductivity is time-centred: a lagged (E^n)^2 gives a Kerr phase error that loss-only checks miss.
- A dispersion-free slab phase-matches the third harmonic, which cascades back as extra phase loss with TPA: choose
  references accordingly (analytic_nonlinear_tpa_kerr_slab).
- TPA and FCA work counts as heat of the medium's own cells (`_nonlinear_cell`, beside the poles' `_pole_cell`). Gain
  work is not counted. Both media are outside the Courant check, sheet calibrations and port mode solves.
- A tight gain-threshold reference uses the leap-frog line: the continuous one is 7 % off at omega dt 0.22
  (analytic_gain_threshold_cavity). Lasing above threshold is not covered: the resonance fit drops growing poles.

## Phase-change medium (`phase_change`, `coupling/definitions_phase_change`)
- `phase_change_medium` OWNS eps and sigma_e of its cells on all four in-plane types: each update rewrites every
  permittivity array and sigma_e, then calls `materials_changed` once.
- Only the coupling `heat_em_phase_change` drives it: its transform calls `update_phase_change` and returns None, since
  a slot array cannot carry the heat time. It declares '' writes of every permittivity slot, so the writer rule refuses
  any other writer of eps on that physics.
- The GST-225 numbers live once, in `phase_change.GST_225`; the library material reads them too.

## Harmonic FDTD (`harmonic_fdtd`, em_fdtd_* in a frequency_domain study)
- The 2D, em3d and BOR accumulators subclass `HarmonicAccumulatorBase` (`inverse_spectrum` holds the zero guard and the
  outside-spectrum warning), never a copy. `attach_harmonic` comes before the first step.
- `normalize` divides once by the S over steps 1..n_step, on the sample grid of the accumulator: another sample grid
  breaks the phase convention (phase 0 = DFT / S, as FDFD). Feature monitors keep unnormalised spectra.
- `absorbed_power_harmonic` uses the continuous chi at the centres. A calibrated sheet source is exact at f0 only.
- Only the last wavelength stays live: checks read stored snapshots.

## FDFD

### Shared with FDTD (`harmonic`, `solvers/fdfd_2d`)
- `FDFDPhysics` keeps the attribute names of EMPhysics (domain, sources, monitors, dispersive_regions, pec_cells,
  permittivity_arrays), so that PortLine, couplings and the Visualizer treat both alike.
- Used by both and therefore free of any backend: `register_em_arrays`, PortLine, PhaseChangeMedium, adjoint,
  DesignRegion. Sources keep host arrays until the first solve (`fdfd_sources._on_backend`).
- Sign trap: every FDTD source ADDS +c J s(t), so J_F = -J_std, and FDFD keeps the FDTD amplitudes: phase 0 is the FDTD
  DFT / S(omega), a cos carrier; the sin carrier of FDTD is phase -90. A line current gives
  E_z = +(omega mu0 I / 4) H0^(2)(k r).
- hz face eps is `yee_grid.face_average`: a change of it breaks the EME identity (self-test eme_vs_fdfd_step_hz).
- `create` (FDFD and em_modes) builds at `first_solved_wavelength`, where ports select their modes. The auto mesh takes
  `shortest_solved_wavelength` with the static index, which misses Drude metals: the resolution warning therefore
  checks |n| at `all_solved_wavelengths` and the skin depth.

### Order inside a driven solve
- `_solve` factorises before it builds the rhs, so that the rhs never shares the device with the factorisation peak: the
  add_to_rhs of a source must not need the factor, and new full-grid work belongs after the factorisation. Exception:
  a reduced sweep factorises lazily, beside the rhs.
- `_system_dirty` reassembles, `_solution_dirty` only solves again. Any change of the assembled system goes through
  `_mark_system_dirty`: it bumps `_material_serial`, which guards the wavelength batches of line_block.
- Every driven path that should follow a reduced sweep calls `_solve` (it routes through `_driven_solution`). NLFD
  iterates and `solve_moved_beam` do not. A new driven path beside `_solve` shares `_zero_fixed_rows` and
  `_fill_wall_rows(solution=)` and calls `_prepare_driven_factor` before its rhs.
- With `record_monitors=False` q_abs and the state arrays are stale until read: a new reader of `_q_abs`, `_field_re` or
  `_field_im` calls `_refresh_pending_state` first (`set_extra_permittivity`).

### Where the system lives (gpu)
- The cell eps, `cell_mu` and the hz `eps_hi_*_faces` of `HarmonicSystem` are host arrays on both backends. Device code
  takes its xp from `weight_hi_*_faces`, never from them, and uploads what it reads of them.
- Entry maps and plan terms wait in pinned host memory (`operators._ParkedInt32`): an array read only per assembly joins
  them. Upload array by array: one large upload fits no freed block and grows the pool.
- `ops.dx_e` / `dy_e` are matrix-free (`operators.EDifference`, only `@` and `.T`): a reader that needs the matrix
  assembles it itself.
- Stay complex128: face weights, `solution`, face fields. The power balance (1e-9) and the TFSF leakage (1e-12) break
  with a 32-bit copy.
- Estimators that follow: `memory_estimates.FDFD_HOST_SYSTEM_ARRAYS`, `FDFD_LOSS_ARRAYS`, `_FDFD_PLAN_TERM_BYTES` and
  the `_YEE_*_BYTES` constants; for time `definition_fdfd.fdfd_assembly_ops` (nlfd uses it too).

### Power balance (`fdfd_power_balance`)
- It is the discrete Yee Poynting identity of the window cells. A new operator term (a loss, a face weight, a source
  outside the rhs) keeps it exact or joins `power_balance_skip_reason`, else every run with it warns or fails.
- A source that also writes the physical E on faces needs `face_currents`: the balance takes the equivalent E from it.
- The residual is scaled by gross terms: a TFSF without a scatterer nets every term to round-off.

### Sources, TFSF, ports, monitors (`fdfd_sources`, `fdfd_ports`, `fdfd_monitors`)
- `face_fields()` adds the `face_currents` of the sources to the curl. TFSF and mode sources only add to the rhs, so the
  field jumps across their interface.
- So no measuring face may lie on the interface face of a mode source (hi face of line cell - 1 for 'positive', of the
  line cell for 'negative') or on or across a TFSF outline. Validation warns (`_total_field_regions`). hz q_abs beside
  such a face is wrong in lossy cells and is NOT checked.
- A far-field box around a TFSF box needs 2 cells of distance on the lo sides (FDTD: 1) and its hi edges past it.
- TFSF and mode rhs are summed from the operator rows within one cell of the line
  (`operators.operator_reach_rows`): an operator that reaches further must widen it, else the source is wrong.
- A new one-sided line source goes through `fdfd_sources.one_sided_tfsf_rhs` (mode source, focused beam).
- TFSF is exact only with the one medium of outline cell (x0 - 1, y0) all around the box. Its phase refers to the centre
  of column x0 (FDTD's differs). Bloch k_y needs uniform y cells.
- Graded columns use a march on the operator's x line. Keep it off uniform lines: round-off grows in lossy media.
- FDFD ports solve their modes again after every reassembly (FDTD ports only on drift), and `add_to_rhs` refuses a mode
  of another omega. The source selects `mode_number` again per solve, the monitor tracks by overlap.
- power_* is |a|^2 in W/m, in FDTD 2 |a|^2. Flux is 1/2 Re(E x H*).
- Monitors record one value per omega; a repeat overwrites. One added after a solve records it at once.
- Wavelength of a reused sweep build (`wavelength_rerun`): a frequency-domain solver is a `WavelengthRerun`, whose
  `reset_records` must leave it as a new build. A new monitor, port or source that keeps anything per solve inherits
  `PerSolveRecords` (`record_names`) or has `clear()`; anything else kept of a solve goes in `_forget_solves`. Left out,
  results of the last wavelength appear in the next one without an error.
- Align a complex mode with `align_phase` (conjugated overlap). The unconjugated `mode_overlap` is for recognising modes:
  its phase turns a lossy mode even against itself.
- Phasor sources re-set in place by `set_amplitude(*values of amplitude_params)` (reused sweep builds; nlfd
  `_FOLLOWING_SOURCE_PARAMS`): a new source keeps that contract.
- q_abs counts no magnetic loss.

### Conformal PEC in FDFD (`conformal_pec`)
- hz: `system.pec_cells` holds the fixed cells only, since cut cells with a metal centre stay unknowns. Code that zeroes
  the rhs, fills walls, pins eigen rows or folds the adjoint reads `system.pec_cells`, never `physics.pec_cells`.
  Ports, sources and TFSF checks read the staircase of the physics.
- hz: `weight_hi_*_faces` stay physical (face_fields); rhs, q_abs, adjoint dA and the eigen mass take f / a.
- Not conformal: eps_xy couplings, slab-mode ports, sheet calibrations.

### Off-diagonal eps_xy and gyration_z (em_fdfd_hz only; `harmonic` header)
- Both are zeroed in PEC cells and in the outer two cell rows of a wall or mirror face: `pin_image_cells` folds a pinned
  cell into ONE neighbour, a 9-point stencil there would be wrong. Zero-weight faces are dropped
  (`active_coupling_faces`), which keeps the operator complex symmetric.
- Faces hold the effective 1 / eta_ii; `cell_eps_xx` / `_yy` stay raw for q_abs.
- Not seen by: slab-mode ports, sheet calibrations, the TFSF background (finalize only warns), em_fdtd_hz, em_modes and
  BOR; the NLFD cascade adjoint refuses them.
- gyration_z makes the operator non-reciprocal: code that assumes D A symmetric checks `cell_gyration` (`_symmetrizer`
  is None then: general LU, true transposed adjoint solve).
- Across an interface gyration takes plain cell means, so a non-reciprocal phase shift converges at first order only
  (about 6 % at 10 nm cells): checks extrapolate.
- A closed ring of flux lines measures on the hi faces of its cells: put the lines at cell centres and let them span the
  cells between the faces of the other pair.

### Linear solver, cuDSS (`solvers/fdfd_2d`, `solvers/host_fdfd`)
- `size_issue` is the one size rule of validation and solver. A cusolver_qr workspace overrun bypasses the pool budget
  and can freeze Windows, so sizes are refused before the solve; a solve cannot be cancelled.
- `solve_summary` keys its texts on `linear.back_end`, never on host bytes being None.
- On tensor meshes cuDSS, MUMPS and PARDISO factorise D A (`_symmetrizer`; a failed symmetry check, e.g. eps_xy, gives a
  general LU), SuperLU factorises A itself.
- A cuDSS factor is not recyclable, but its plan is: kept factors live in `solvers.kept_factor.KeptFactor`, never in a
  bare attribute, and are tested by `cudss_factor.is_cudss_factor`.
- The driven LU and its transpose share one device factor where the patterns agree. The four slots `_factorization`,
  `_transposed_factorization`, `_cudss_previous`, `_transposed_previous` then hold one object: a new factorisation
  takes the kept one as previous, with the same options.
- `defer_check=True` moves the accuracy check into the first solve. Only a path that catches CudssAccuracyError there
  and asks `host_fdfd.fell_back_to_superlu` may pass it (fdfd_2d `_solve_linear`, host_fdfd `_checked_solve_host`).
  fdfd_2d_fem and other `factorize_host(previous=)` callers have no catch: their refreshes stay probed.
- `symmetric_by_construction` only for BOR's C^T W C - k0^2 M, not for conical.
- An adjoint solve on a general cuDSS LU factorises the transpose (`_transposed_solve`).
- A self-test that compares with SuperLU gives its reference an explicit scipy_splu node, never Automatic.

### MUMPS / PARDISO (solvers sub file "host_direct")
- Code tests the tuples and predicates, never the names: `HOST_DIRECT_BACK_ENDS`, `SYMMETRIC_OPTION_BACK_ENDS`,
  `MIXED_BACK_ENDS`, `LDLT_FACTORIZATIONS`, `is_host_direct_factor`, `factor_label`; in help texts
  `definition_common.HOST_DIRECT_NAMES`.
- They take the factor options of cuDSS but behave like SuperLU otherwise: recyclable, they transpose natively, no
  `_cudss_previous` on tensor meshes (fdfd_2d_fem keeps one as previous for its analysis).
- Wherever a SuperLU factor item is booked, `memory_estimates.host_factor_items` books theirs. The extra fill of eps_xy
  stays at SuperLU size.
- A recyclable factor at an unchanged omega (optimisation steps, material states) is priced as one factorisation plus
  `RECYCLED_ITERATIONS_ITEM`, not one factorisation per solve.

### line_block (`fdfd_line_block`; solvers sub file "line_block")
- Batches: the `_assemble` of each wavelength must give the identical operator (`_material_serial`). The plan and its
  stale rules are `WavelengthBatchPlan`, shared with em_fdfd_bor and em_modes. No batch runs during a reduced sweep.
- A rejected solve marks the system and goes to the private `_reference_solver` (host SuperLU), as does the adjoint of
  an operator without symmetric D A.

### Solve methods (`solve_methods_fdfd`, `mode_methods`)
- Methods are built from the labels that the estimators keep in named items, never from positions in a list. Labels the
  steps name are constants of `solve_methods_fdfd` that the recipes import.
- A change of an operator, sign convention, PML profile or update rule changes its text:
  `solve_methods_fdfd.Formulation`, the `fdtd_solve_methods` constants. An LDL^T of D A names its D (`CELL_AREAS`,
  `DUAL_AREAS`, `DUAL_VOLUMES`).
- Shared steps get their symbols from arguments (`shift_invert_steps(notation=)`: the tensor pencil is A - sigma B,
  that of fem_modes A + sigma B) or `dataclasses.replace`, never by patching empty fields.
- Without a method so far: line_block solvers.

### Bloch, walls, polar
- Bloch k != 0: every face-to-centre mean across the wrap takes `lower_wrap_factors` (`face_mean_at_centres`), as do a
  dipole on the last face, the upstream cell of a mode source and nlfd's C / C*. q_abs needs none. Sheets carry
  e^{-j k.r} (`bloch_line_phase`). Port lines over a whole Bloch period are refused.
- Outer cells of walls and mirrors are pinned (`boundaries.WALL_SIGNS`, `pin_image_cells`): an hz face current on a
  pinned inner face drops, as in FDTD.
- Polar (r, phi) grids: `definition_polar` holds the model rules, by allow-lists (`POLAR_FEATURES`, `POLAR_STUDIES`,
  `POLAR_COUPLINGS`): a new feature is refused there until it is proven on metric cells. A new solver method that
  assumes Cartesian cells calls `_require_cartesian`. bloch_ky is the azimuthal order m. Closed forms are
  semi-discrete: order nu = (2 / dphi) sin(m dphi / 2). Totals and mode_area are those of the drawn sector (told).
- One sector of a ring is a polar grid with subpixel smoothing, not triangles: the mesher, the absorbing ring and
  many readers take the window of an element mesh for an axis-parallel rectangle.

### Eigenfrequency (`eigenfrequency`, shared by 2D FDFD, BOR, conical, em_fdfd_3d, FEM)
Maps, filters, widenings and polish: its header.
- The cost grows as the square of the eigenpairs asked for: ask only for resonances that exist near the target.
- The map ranks modes by |ln omega| (squared Cayley) or |k^2 - k_t^2|, the returned list by |omega - omega_t|: a pass
  can lack a nearer mode. `solve_resonances` checks this: the squared Cayley map searches once more at a lower
  frequency, shift-invert only warns (header "Completeness"). Whoever relies on a complete list reads
  `info['complete_distance']`, and a time estimate of such a search goes through `definition_common.with_low_search`.
- Search 'targets' / 'band' (`resonance_shifts`, `eigenfrequency._solve_shifts`): one pencil assembled at the wavelength
  setting, one factor per shift, one alive at a time; what a shift covered follows from its smallest |theta|. A new
  solver of `solve_resonances` passes `shift_request` on, takes the mixin `MultiShiftResonances` and lists
  `eigen_searches`; a kept factor of the target serves 'nearest' only.
- `mode_shape` (`resonance_mode_shape`): the field by which `follow_resonance` recognises a resonance; a new
  EigenfrequencySolver without it is refused there.
- `q_factor` can be a lower bound (`q_is_bound`, header "Accuracy of Q"): a consumer that needs the decay reads
  `resolved_q` (inf there), a table marks the rows in `lower_bounds`, a loss budget dict has `q_limit`
  (`resonance_budget.mark_bound`: its kappa is then noise). New resonance tables return through
  `resonance_extras.resonance_table_callback`, which also appends the optional columns.
- Measures per column go through `_ResonanceFilter` (one sparse product per block), never through host matvec loops.
- The Krylov iteration and the filter are two device phases that never overlap; estimators book them as `EIGEN_PHASE`
  and `FILTER_PHASE` (`resonance_search_items`, `own_cudss_search_items`).
- `symmetric=True` promises that A, B and a sparse W are all symmetric. W is complex Hermitian on Bloch FEM lattices,
  and its imaginary part is a real share: never reduce it to the real part.
- Polished shift-invert searches run a complex64 Krylov basis. Squared Cayley searches (em3d, BOR, conical, FIT, FEM)
  must keep complex128: complex64 lost two of the five nearest resonances of em_conical_fem_cudss.
- A new polish path, map or tolerance changes `memory_estimates.search_single_basis` too (memory and time), fdfd_2d's
  polish conditions only `memory_estimates.fdfd_eigen_search_flags`.
- The search releases the driven cuDSS factors first and parks the device system (`_park_device_system`): a reader of
  `self.system` inside `solve_eigenfrequencies` comes before the park, and a new device array kept on the system or the
  Yee operators is freed with them.
- A field is 1 at its first largest cell: with mirror-equal peaks the sign is round-off.
- `select_resonance` leaves `_solution_dirty` True, so the next step solves the driven problem again.
- A resonance region is `ctx.domain_mask`: an object that touches the window edge also counts the PML cells beyond it.

### Band sweep (`bloch_bands`, em_fdfd_ez / _hz / em_fdfd_3d on tensor meshes)
- A solver joins by `bloch_pencil()`. The Bloch vector is an argument of the pencil: never change the boundary settings
  of a solver per k. The pencil rewrites the phases of the entries that cross a periodic end, so an operator term that
  reaches further than one cell, or that depends on k elsewhere, breaks it (the reach raises, the rest does not).
- The pencil's matrix is one buffer: `at(k)` is valid until the next Bloch vector.
- omega = 0 at the zone centre is a band in 2D and left out in 3D (the static gradients hide it).
- Reduced Bloch vectors keep bands that the PML / region filter of a full solve would drop; the sweep warns.
- Listed are the bands nearest the target, so a band number is no fixed band along a path (no gap from numbers alone).
- Its memory (`memory_estimates.band_sweep_items`) and time (`definition_bloch_bands.with_band_sweeps`) are booked by
  the physics' estimators, not by the feature: they need the figures of the resonance solve. A new item also joins a
  step of `definition_bloch_bands.band_sweep_steps` (selftest `solve_flow_teaching`).

### Adjoint, design regions (`adjoint`, `core/design_density`)
- A design_region with sigma_e_min / sigma_e_max or void_material / solid_material mixes two whole materials
  (`design_mixture.MaterialMixture`, listed in `materials.design_mixtures`). Each solver puts its poles into
  `dispersive_regions` as (pole, box, float share) (`adopt_design_poles`): whatever reads that list takes a share as
  well as a bool mask, and nobody copies it, since each new density rewrites it in place. `mixture_gradient` chains
  eps, sigma_e and poles at the omega of the solve into `cell_gradients[MIXTURE_GRADIENT]`; only
  `DesignRegion.gather_gradient` chains `cell_gradients`, never sum them by hand. Other solvers keep the painted loss
  in every design cell: their design features warn or refuse (`painted_loss_issues`).
- An objective returns `adjoint_terms` = (J, (index, dJ/du) or None, ((face set, index, dJ/dt), ...)) with
  dJ = 2 Re(c du). A new one is named in `is_objective`, has a `unit` and keeps its records in `_records`.
- `loss_tangent` (study setting q_limit) multiplies eps in `_assemble` and the cotangents in adjoint.py. Ports read the
  eps without it; a new reader of `system.cell_eps` decides which one it needs.
- `resonance_tuning` solves at trial omega: a monitor class keeps its values per omega under a name that
  `fdfd_monitors.forget_record` knows, else the trials stay in its results. A factor may belong to another omega while
  `_recycle_any_omega` is set.
- The peak of a tuned solve is a maximum of the solved J, never of the model that led there, and is met far tighter than
  the linewidth suggests (`PEAK_TOLERANCE`): the gradient error grows with the shift of the peak per design change.
- The survey's model of J is a quadratic form in the fields: a new objective works in it through its `adjoint_terms`.
- `eps_sensitivity()` is cached until the next `_solve` starts and is zero while a resonance is shown. `solve_adjoint`
  refuses a system reassembled since the last driven solve.
- Cell gradients stay float64: L-BFGS-B takes differences of them.
- Held fixed, so missing in the gradient: source calibrations, TFSF and port incident fields, port modes, gyration.
  Not differentiated: mu_r, and sigma_e and poles outside a mixture.
- The hz gradient has three parts besides V: the `pin_image_cells` fold, the face fields of the objectives
  (`face_cotangents`) and the summed `face_currents` of the sources. A new term in any of them joins it.
- nlfd/adjoint chains `objective_cotangents`, `adjoint_source`, `solve_adjoint`, `permittivity_gradients` and
  `sensitivity_density`: a changed signature reaches it.
- `DesignRegion` writes eps into every permittivity array of its physics, so the hz gradient is the sum of xx and yy;
  the caller then calls `materials_changed`. Regions of one physics may not share cells.
- Robust runs shift eta per scenario: `map.projection_eta` read in the middle of an evaluation is a scenario value.
  `set_projection_beta` / `_eta` take effect at the next `set_density`.

### Conducting sheets (`sheet_conductivity`)
- A sheet enters the operator only, after the face averages and before the PEC zeroing. `cell_eps` and `eps_hi_*_faces`
  stay bulk (calibrations, eigen mass), and port modes and material maps never see it.

### Focused beams (`focused_beam`, `fdfd_sources.FocusedBeamPhasor`)
Tensor meshes only. The 2D and BOR beams share `FocusedBeamSource`, their physics `FocusedBeamDrive`.
- A beam is exact only on the spacings of the operator: `FocusedBeamLine` takes `grid_cell_widths` (float32), since
  `Domain.cell_widths()` leaves a residual of 1.2e-8. Incident values off the TFSF rows go through
  `line.normal_coordinates`, never `cell_centers()`. BOR assembles and launches on `Domain.cell_widths()`.
- Its interface face is that of a mode source (see above).
- `solve_moved_beam` never touches solution, monitors, q_abs, n_solves or the face-field cache.
- `drive_fields` gives each component on its own Yee points, never a mean over faces along the beam, which the Brillouin
  drive would read as an amplitude loss cos(k h / 2).
- Validation reports every runtime refusal first (`make_validate_focused_beam`). brillouin_scattering takes the beam
  lines from `definition_feature_validation.focused_beam_lines` and the messages per scan position from
  `focused_beam_scan_messages`.
- nlfd does not offer it (`_CHANNEL_FEATURE_NAMES`).

### Reached from nlfd (`physics/nlfd`)
- nlfd runs one FDFDPhysics per harmonic. Its nonlinear terms are sources that read other channels' solutions: assume no
  constant rhs beyond `_solution_dirty`.
- Its channel features wrap the FDFD FeatureTypes: a renamed param or a validate on raw feature params reaches it. Keep
  the ez and hz help texts parallel (`_merged_help`).

## FDFD on triangles (`fem_fdfd`, `solvers/fdfd_2d_fem`, `solvers/fem_em_base`)
- A new triangle EM physics subclasses `fem_em_base.TriangleEMPhysics`; a member that both 2D FDFD physics need goes
  into `harmonic_shell.HarmonicEMShell`, never into a copy.
- It sets `normal_e`, `normal_h` and `tangential_h` (its components by what they jump with), and its
  `_outline_materials()` names every material they jump with, else every derived value mixes the two sides there.
  `_shown_nodal_fields` must accept a map of some elements with own nodes (`fem.dofs.with_own_nodes`).
- Walls come from `fdfd_domain_requirements(settings)`: a TriangleDomain carries no BoundaryConfig. A feature that runs
  here lists 'triangles' in its `grids` and validates per mesh kind (`definition_fdfd._per_mesh_kind`).
- With periodic faces `layout.free` lists one dof per tied class: matrices, loads and region rows go through
  `layout.reduced` / `reduced_load` / `region_rows`, fields through `layout.coefficients`, never through `free` alone. A
  Bloch phase makes the pencil general (`layout.symmetric` False: LU, no polish); the estimates follow
  `bloch_active_axes`.
- `periodic_shift` (slanted cell; em_fdfd_ez / _hz on triangles, em_fdfd_3d on builtin tetrahedra): eigenfrequency and
  the features of `_SHIFTED_CELL_FEATURES` only. Sources, ports, far fields and driven studies read rectangular periods.
- Mode ports (`fem_fdfd_ports`) act over a strip, not on a line: a monitor reads the very vector its source loads, which
  makes S symmetric to round-off. `TrianglePortLine` is a `PortLine` to mode_ports: a member added there is needed here.
- `fem_fdfd_budget.element_forms` repeats the assembly's coefficients and quadrature: a new term of the operator goes
  into both, or `em_power_balance` and `budget_residual` fail.
- The operator is -(Yee operator) of the same problem, so loads keep the Yee source amplitudes.
- Every system change refactorises (no GMRES recycling); cuDSS, MUMPS and PARDISO keep their analysis.
- `_element_materials` builds eps and mu on the host, so that no complex128 array per element sits beside a kept factor.

## Cross-section modes (`cross_section_modes`)
- The wall plane is half a cell off the ez pec and hz pmc walls of FDTD / FDFD: a cavity between such walls differs by
  one cell.
- `_point_materials` is the one writer of the eps at the E points (assembly, `mode_point_materials`,
  `ModePhysics.point_materials()`); the em_eme_3d adjoint transposes it. Bend factors are per component: a consumer that
  weights E_z uses the z factors.
- `CrossSectionMaterials.in_plane` (turned crystals) is set by the em_fdtd_3d ports only, and works without bend,
  conformal cuts or line blocks.
- Estimators cannot see the materials: a changed count, basis or real-operator test of the solve also changes
  `mode_eigen_count`, `mode_default_basis`, `memory_estimates.real_cross_section_solve` and, for the operator's
  entries, `cross_section_row_entries` (em_modes and em_eme_3d).
- `judged_mode_search` is the one rule for which solves (Yee, triangles, estimators) stop once the kept modes are
  accurate: PML modes dropped, no cuDSS factor. There `eigenvalues_converged` below `eigenvalues_requested` is normal; a
  search that did not settle warns.
- Degenerate pairs (fibre HE11) come back as arbitrary, non-orthogonal combinations: separate them with mirrors.
- Group-index and dispersion steps: the time recipe and the memory estimate follow `group_targeted`, and a line-block
  batch always takes the full search. Size that search as the main solve (`n_extra`): a larger basis cannot reuse the
  freed block, so the pool would hold both.
- Off the device route `eigs_resumable` calls `self.eigs`, so that an eigen solver which overrides `eigs` only (eme
  selftests_adjoint) keeps working.
- A TE slab matches slab_modes 'ez' to round-off, TM matches 'hz' only to discretisation order (dual point set).

## Waveguide outputs (`mode_dispersion`, `roughness_loss`, `fibre_coupling`, `index_sensitivity`, `mode_follow`)
- `_solve_once` returns (modes, info, warnings, mode dispersions or None) on both meshes: a new solve path does too. The
  stencil steps of estimates and batches come from `definition_modes._stencil_steps`.
- MODE_TABLE_COLUMNS: 'selected' stays last, and new columns come after delta_beta: readers use names or the indices
  before it, and mode_dispersion takes the columns [1:-1] as its series.
- Material dispersion enters only through poles and sigma_e: give a Sellmeier material as lossless Lorentz poles.
- Fibre coupling is normalised as `mode_overlap`: the Yee areas or the power convention of CrossSectionMode change it.
- `follow_mode` (`mode_follow`): the followed mode takes the place `number` in `modes`, so a feature that reads mode k
  reads the followed one; 'rank' is its place by effective index. A new solve path reorders before any monitor records.
  Its fields live in the study's `followed_modes`. The modes at 2 omega of shg_overlap are not followed.
- `index_sensitivity` uses the integrals without conjugates (N = 2 int (E x H)_z): right with loss. A field with a kink
  at the wall (E_z) is extrapolated from both sides there (`wall_fields(extrapolated=True)`): the mean of the two
  neighbouring cells is first order. roughness_loss still takes the mean.
- roughness_loss radiates into one homogeneous cladding. A wall across a periodic axis uses the infinite-wall formula,
  valid for a period < lambda / n_cladding. The finite-wall branch has no analytic self-test.

## Conical (`conical`, `solvers/fdfd_conical`, em_fdfd_conical at out-of-plane k_z)
- Built on the layout and `assemble_cross_section` parts of the cross-section modes (walls, Bloch, CPML, point eps): a
  change there changes both types. At k_z = 0 its E_z block is em_fdfd_ez with the cross-section wall planes.
- J_F is minus the textbook current.
- The SuperLU size rule is asked in `finalize`, `_solve`, `_solver_issues` and `solve_conical_resonances`: change every
  caller of `conical.size_issue_for` together.
- Resonance searches run in the real gauge (`conical.real_gauge_operator`), else k_z makes a lossless operator look
  complex: a new caller of solve_resonances on it does the same. Its flags for estimates:
  `memory_estimates.conical_search_flags`.
- Only `CONICAL_DEVICE_FIELDS` are run-backend arrays, see "Host fields" under Body of revolution.
- 3 unknowns per cell: host SuperLU ends near 1e6 unknowns. cudss_mixed only while its single_residual stays below 1e-3.
- On triangles (`fem_conical`): the em_modes pencil at fixed k_z, so a change of fem_modes' `_coefficients`, walls or
  layout changes both. Eigenfrequency only; driven solves would share fem_fdfd's `point_load` and `_basis_at`, and
  grating incidence also the periodic classes of fem_fdfd (`_periodic_classes`).

## em_modes model layer (`solvers/modes_2d`, `definition_modes`)
- Every solve re-reads the MaterialGrid. A new way to change the solved system bumps `_material_serial`, else a kept
  line-block batch is stale. A new material array of the operator joins `MODE_SYSTEM_MATERIALS`.
- `select_mode` writes `mode_fields` in place: the renderer and `state()` hold those arrays. Only `DEVICE_MODE_FIELDS`
  are on the run backend.
- eps and mu are built on the host, so that no device temporaries sit beside a line-block batch, which is sized to the
  free memory.
- The SuperLU size rule is asked in `_solve_at`, `solve_detached`, `finalize` and `_solver_issues`: change them
  together.
- Modes come back through `_completed` (`guided_modes.complete_search`): the main solve, `solve_detached` and the
  triangles. A new solve path calls it too, or modes of the absorbing layer silently take the places of guided ones.
  `guided_modes.is_guided` is the one rule for `guided`; the ranking is guided modes first, then Re beta^2.
- Overlap integrals of modes read `mode_points()` (`mode_fields`: complex E and H at points with weights, the same
  points for every frequency, on grids and triangles; `Results.mode_fields` to the user), not `centre_fields`, whose
  normal E is first order at interfaces. Weights count the mirror images: an integrand that is odd about a mirror plane
  must be left out (`nonlinear_overlap.parity_tensors`).
- `mode_points().group_index` is the stored energy over the window; with a mirror the plane's face points lie on the
  ghost cell before the window. NaN for modes that reach into the layer.
- shg_overlap solves 2 omega once per harmonic parity (`solve_detached(mirrors=...)`); `_shg_solve_counts` counts those
  solves for both estimates. Its d from the library goes through `library_nonlinear.library_d_tensor`.
- A feature result that picks one of several solutions sets 'picked' (a text): a sweep warns where it changes.
- Re ez and Re hz of a lossless guide are rounding noise: `Results.field` warns (`mode_fields.real_part_note`). New
  component names of ModeRenderer stay `on_request`, or every sweep stores them.
- Bloch k != 0: every reader of `centre_fields` passes `ModePhysics.wrap_factors` or refuses k != 0 (shg_overlap, heat
  thermal_noise, optomechanics do).
- Not done: a symmetric Yee form (the mixed [E_t; E_z] pencil). It would allow LDL^T and the _mixed factorizations on
  tensor meshes, which are refused now.
- `mode_methods` imports only core and solvers at module level, since memory_estimates imports it.
  `resonance_search_sizes` mirrors the counts of `_resonance_search`: change both.
- The memory estimate books the first pass of a resonance search; `eigenfrequency.widest_search` counts what the last
  widening adds (`check` states it) and mirrors what `eigen_passes` keeps alive: change both.

- In `SOLVED_ONCE_STUDIES` (stationary, time_dependent) the modes are solved at the first step and kept: couplings read
  them as light (`mode_perturbation.mode_intensity`), and index couplings show only in `index_shift`. A new writer of a
  permittivity must pass `inject_source` or `materials_changed`, which count `permittivity_writes`.
- `mode_intensity` reads the materials of the solve: take it before an index coupling has written.

## em_modes on triangles (`fem_modes`, `solvers/modes_fem`)
- ModePhysics and FEMModePhysics share `modes_2d._ModeStudyMixin`, and FEMMode has the attributes that `mode_overlap`
  reads: a change there keeps both working. n_group is Hellmann-Feynman here and tracked on Yee.
- An element layer of the PML ring stretched over more than half a wavelength (quadratic; a quarter for linear) reflects
  the wave it should absorb, and carries modes of its own that crowd the default shift. Every solve on elements takes
  its kappa_max from `layer_resolution` (`TriangleEMPhysics._layer_resolved`, `FEMPhysics3D.shell_at`), per face, at its
  own omega and materials; whatever reads the solution (ports, fields, budgets) uses that solve's layout, not the
  kept one.
- The pencil is complex symmetric, as those of fem_conical and fem_bor. Conjugated tests, or full tensors with a
  non-diagonal stretch, lose the LDL^T and the _mixed polish.
- A change of the pencil or the polish rule changes `memory_estimates.fem_modes_polished` (memory and time).
- The pencil has a spurious beta^2 = 0 eigenspace that would take every Arnoldi slot before the first evanescent mode.
  Any new eigen path on it (group index, tracking, device) keeps the reduction to the free e_t unknowns (`fem_modes`
  header "Null space"); its basis is booked on `estimated_transverse_unknowns`.
- The size and time figures (`estimated_unknowns`, FEM_LU_FILL_FACTOR) are uncalibrated; the triangle estimates of BOR
  and conical reuse them.
- bend_radius is refused: it would need nu_t / nu_zz from the mu tensors, s continued into an x PML ring and the metric
  in the overlaps.
- The em3d wave ports (`em3d/fem_ports3d`) use `fem_mode_layout` and `solve_fem_modes` and rebuild H themselves. They
  rely on the physical [E_t; E_z] storage, the Nedelec `global_ids`, `layout.ring.stretch`, the walls rule and the
  ranking by Re beta^2: a change of any changes the port S (em3d_fem_wave_port_* self-tests).
  `FEMModeMaterials.eps_xy` is set by them alone.

## Body of revolution (`body_of_revolution`, `bor_ports`, `solvers/fdfd_bor`, em_fdfd_bor)
- A member that BORPhysics and ConicalPhysics both need goes into `solvers/host_fdfd.HostFDFDBase`.
  `bor_boundary_config`, `bor_flux_line` and `bor_far_field_box` serve BOR FDFD and FDTD.
- em_fdtd_bor steps the same operator (`BORAssembly(omega=None)`, `curl_parts`, `e_point_means`, `yee_centres`): a
  change of the point or axis rules changes both types (analytic_bor_transverse_dipole_m1 pins the axis rule).
- A change of the assembled system goes through `_mark_assembly_dirty`: its `_material_serial` keys the wavelength
  batch.
- Host fields: only `BOR_DEVICE_FIELDS` (the state() and loss-protocol keys) are run-backend arrays, the rendered-only
  fields are host numpy. A new device reader of those takes `xp.asarray(window)`; a new state() key joins the tuple and
  the device item of the estimate. The same holds for the conical, em_modes and sphere tuples.
- line_block skips the SuperLU size rule in `_solve`, `HostFDFDBase.finalize`, `_solver_issues` and
  `solve_bor_resonances`, and a rejected line-block solve checks it in `_factorize_host`: change them together.
- Order sum: a new source builds its own b(-m) (`term_rhs(system, order=)`), never a mirrored b(m). A new monitor needs
  `record_order` and `record`. The orders are summed wherever `definition_common.eigen_solved` is False, which includes
  a background physics of an eigen study: a refusal tests that, never the study type.
- A new one-sided source goes through `bor_ports.slice_tfsf_rhs` and `slice_interface_power`.
- `PortModes.modes` holds only accurate modes: whoever picks one by number or by overlap passes the pick through
  `bor_ports.unsettled_warning`, which refuses it when a wave left out as inaccurate may be the wanted one.
- Focused beam (`bor_focused_beam`): the x-polarised beam on the axis IS the m = 1 standing wave. Code that normalises
  by its power weights solid rings by `core.metric.ring_angle(m)`, not 2 pi. Its leakage is the radial O((k NA h)^2); a
  discrete-mode expansion of the incident field would make it exact (open).
- Optical force: ring weight 2 pi for a travelling order, `ring_angle(1)` when a focused beam drives. Keep the end of
  the beam line below 1 % of the peak: near the trap equilibrium F_z is a small difference of large terms, and an end
  at 5 % moved q_z by 23 %.
- Backend comparisons scale each component by a common peak: a component that is zero by symmetry is round-off and
  differs between numpy and cupy. SuperLU-only analytic runs use the cpu backend, line_block the default.
- Driven SuperLU factors keep the pivots on the diagonal (`host_fdfd.diagonal_pivot_factorization`): with the threshold
  0.1 of sparse_direct a curl-curl operator swaps rows from about 20 cells per wavelength on, 70x the time and 9x the
  memory. Row swaps come back only when a probe solve misses the accuracy. The eigen search still factorises through
  sparse_direct (microdisk template: 2x the entries).
- Not yet: a measured crossover of line_block and SuperLU, line-block port mode solves.
- On triangles (`fem_bor`, `solvers/fdfd_bor_fem`): eigenfrequency only. Compare with Yee far from the PML only, whose
  outer edges differ (pmc and pec). Keep quadratic elements: linear ones lock in the axis layer at m = 0 and |m| = 1.
  Display values on the axis are approximate (`AXIS_NODE_SHRINK`). Wanted next: driven solves.
- Which mode a resonance is (`resonance_shape`): energy and maxima are counted in the solids, never in the window: a
  mode of metal walls is as smooth as the fundamental one. Its warnings reach every optomechanical coupling.

## Body-of-revolution FDTD (`fdtd_bor`, `fdtd_bor_ports`, `solvers/fdtd_bor`, em_fdtd_bor)
- Yee only: the leap-frog has no linear solve; conforming answers belong in em_fdfd_bor on triangles.
- DFT phasors solve em_fdfd_bor exactly at the discrete frequency: a changed sample or injection time breaks this
  (em_fdtd_bor_* self-tests).
- CPML kappa on r_hi enters the assembly widths, so flux and source helpers see rho = r only inside the window.
- A new per-step term goes into `_LockstepBatch` (flat index = member x layout size + own index), never into a loop over
  members. Changed host coefficients reach the device only through `upload` / `injections_changed`.
- Physics, monitors and the renderer use only the interface in the `BOROrderSum` docstring, never x / h of one stepper.
- Every MaterialGrid array is parked on the gpu model path (`PARKABLE_ARRAYS`): take `device_array`, `material_state` or
  `assign`, never `getattr(materials, name)`, which breaks there only.
- field_energy weights are stored over their maximum: raw values lie near the float32 underflow.
- An order sum adds amplitudes in the phi = 0 pattern: cutting orders errs by amplitude terms, not power shares, and a
  phi current needs one order more.

## Spherical multipoles (`spherical_multipoles`, `solvers/fdfd_sphere`, em_fdfd_sphere)
- Families are named by the radial field that exists (er: electric, Mie a_l; hr: magnetic, b_l), never TE / TM. Mie
  coefficients are the complex conjugates of Bohren & Huffman's.
- Only the radial line is solved. On the half disc the materials must be constant along theta (run error), and theta
  cells only draw the picture.
- No BoundaryConfig and no PML: the outer end is the exact outgoing term with the medium of the last cell continued to
  infinity. With a slightly lossy medium the cross sections include its own absorption (`report_exterior_loss`).
- Shown fields are RMS values over the sphere, summed over terms and source classes: no sign, no phase, no parity.
  `solution_state` keeps (nx, 1) profiles, so `_show` must stay the only writer of the fields.
- A new source class has an m set orthogonal to the others or is refused beside them: interference is not modelled.
- The radial solves stay complex128 on the host (resonance refinement to 1e-12, Mie coefficients).
- Not yet: anisotropic eps, a banded complex solver, coherent plane wave plus dipole, off-axis sources, the angular
  pattern on the half disc.
- `optical_trap` works in exp(-i omega t) inside; only forces leave it. The interface reflection of the scattered light
  is not modelled: em_fdfd_bor optical_force on the same layout includes it (em_trap_bor_force).
- levitated_bead records after every optical trap of the solve (`_solve` sorts the monitors), in vacuum without an
  interface only. Its detectors and beam stay fixed: the far field refers to the lab origin.
- Its table starts with LEVITATED_COLUMNS, then `LEVITATED_EXTRA_COLUMNS`: never reorder. A result function never warns,
  because it runs on every read: row notes stay in the table. Classical columns never import open_sol.quantum.
- The force evaluation is bound by many small numpy calls, not by flops: it is priced by
  `optical_trap.force_evaluation_numpy_calls`.

## Loss budget and stored photons (`resonance_budget`, `definition_quantum_em`)
- kappa = 2 Im omega is an energy rate; table columns are kappa / (2 pi) in Hz.
- `request_loss_budget` comes before the eigen solve, in the apply: the budget needs the host operator before the solver
  drops it.
- The budget sums only interior window rows (`interior_window_rows`) and folds the couplings to outside rows into the
  diagonal: a new boundary kind keeps that row set exact.
- A requested budget or kept mode fields skip the Rayleigh polish, so that ARPACK runs to machine precision (the
  residual is about vector error x 2 Q). Estimates ask `skips_rayleigh_polish`; a new requester joins
  `BUDGET_REQUEST_FEATURES`.
- Ports are matched by their order in the monitor list: HarmonicModeMonitor has no name.
- em_fdfd_bor: the pencil mass is -V eps (energy_sign -1), energies times ring_angle(m).
- On triangles the out-flow is the rest of the solved kappa: the residual cannot show a wrong eigenvector there.

## Nonlinear mode coupling and squeezing (`nonlinear_coupling`, `definition_quantum_em`)
- g is that of H = hbar g (a_p a_s^dag^2 + h.c.) without 1/2, so the DPO gain is 2 |g| |alpha_p|. The scale per photon
  uses the energy U' of the loss budget on the same rows W: change one, change both.
- Kept fields live on the rows W only: never index them with full-grid indices, map by `np.cumsum(window.rows) - 1`. Two
  physics on one mesh have different W: sums run on both and the selection.
- `_keep_mode_fields` runs after the parked system is refreshed (hz E needs it), `_mode_window` before the parking (it
  needs the host operator).
- The owner's apply requests its own modes, the partner's create requests the partner's (`request_partner_mode_fields`):
  the partner may be built after the owner.
- Only `loss_budget_request` computes the pencil budget: with kept fields alone it is None, so never read its keys
  because the polish was skipped.
- squeezing_transfer finds its source and monitor at result time through `session.features`: they may be built later.
  `model.quantum_seam` is imported only inside result functions.

## Cavity drive, quantum readout, parametric source (`definition_quantum_em`, run side `model/study_quantum_noise`)
- The apply of a drive requests the loss budget of its port; the study, not the feature, computes the numbers.
- kappa is the solved total with the solved rate of the drive port replaced by kappa_ex. Never add a rate that the
  budget already carries (em_modes rings list 'external').
- parametric_source owns the signal and idler rates, the coupling gives |g| and the pump rates (`rates`, rad/s). Its
  validate checks the coupling, the study the rules across features (drives, readouts).
- kerr_pair is a listed choice that validation refuses: the table has no pump-idler cross-Kerr. kerr drives its own
  mode, so never together with a cavity_drive on it.

## Subpixel smoothing (`subpixel_smoothing`, `undamped_poles`; geometry `model/subpixel_geometry`)
- Consumers change together, else port modes, FDTD and FDFD disagree without a message:
  - FDTD `correct_fdtd` in `_rebuild_e_coefficients`, before the PEC fold; hz also eps_x / eps_y for nonlinear media
  - FDFD `_assemble` (`add_deltas` after the complex face means) and its adjoint (`delta_transpose`)
  - `PortLine._host_rows` (`line_delta`), em_modes `point_deltas`
- A new consumer of a face or cell eps applies the same average, or reads eps_x / eps_y, the FDFD system or em_modes
  `point_materials`, and gets a check in `subpixel_smoothing_cpu_gpu`.
- Not averaged: FDTD sheet and point calibrations, the E_z nonlinear n0^2, the q_accum split.
- Undamped poles (gamma exactly 0): frequency-domain solvers pass their live `dispersive_regions` list, which is
  appended to and never rebound, and the omega of the assembly. Damped poles keep their means; time-domain solvers
  average the background only.
- A solver owns its SubpixelSmoothing without a reference to ctx, so that Session.close frees it.

## Definitions, estimators, self-tests
- Material Params come from `definition_common.em_material_params`, shared tips from `_MATERIAL_TIPS` and the `*_TIP`
  constants there: a type supplies only what differs.
- FDTD and FDFD register the same `apply_*` callbacks, which tell them apart by Param names. Never give an FDFD source a
  'waveform' Param or an FDFD monitor spectral params; em_heat_joule finds pulsed sources by 'waveform' too. FDFD reuses
  the FDTD validate and result callbacks with `time_domain=False`.
- A horizontal line is axis 'x' (along it) for line_source, beam, mode_source and mode_monitor, but 'y' (its normal) for
  flux_monitor.
- Every refusal of PortLine is a validation error first, with cells looked up on the MeshEstimate as the runtime does.
- Memory phases (`memory_estimates`, also used by em3d and eme):
  - A kept driven cuDSS factor's pool copies are run items (`kept_cudss_items`), its solve vectors CUDSS_SOLVE_PHASE.
  - REFACTOR_PHASE only where the engine refactorises a kept factor and `later_factorisations` says the study does so.
  - The ASSEMBLY_PHASE of a single solve is booked net of the solution and factor it precedes (`phase_before_items`).
  - ADJOINT_PHASE per adjoint_objective; an FDFD LU with one adds the factor of the transpose.
- Analytic FDFD and BOR cases run on the cpu; the `*_cpu_gpu` parity cases (`selftests_fdfd_backend._groups`, physics
  named 'em') are the gpu runs of the FDFD types. Not covered on the gpu: conformal PEC in a driven run.
- em_operators_consistency steps both engines against the operators: never a Python copy of the kernels.

## Effective index 2.5D (`effective_index`, `definition_effective_index`)
- The feature writes n_eff^2 in its apply, before finalize, so that ports, the Courant check and heat's n0 see it. A
  state-dependent permittivity overwrites it.
- The cached `_effective_index` returns the depth of the tail beside n_eff, so that the overridable refusal never sits
  in the cache.
