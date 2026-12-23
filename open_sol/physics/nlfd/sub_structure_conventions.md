# open_sol/physics/nlfd — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first; FDFD gotchas: `open_sol/physics/em/sub_structure_conventions.md`).
Type `em_fdfd_nonlinear` (family 'em', default instance 'nl', studies nonlinear_frequency_domain and optimization).
The physics (channels, mixing table, C / C* collocation, sheets, iteration, adjoint, absorption) is in the module
headers and help texts; this file keeps the cross-file rules.

## Coupling to em_fdfd
- Channel features wrap the em_fdfd_ez / _hz FeatureTypes (definition.py header), so a change there reaches every
  channel. `_merged_help` prints the clauses both forms share once and each differing run as 'E_z channels: ...
  H_z channels: ...': keep the em_fdfd_ez / _hz texts identical sentence for sentence where they can be.
- One 'linear' runtime serves every channel FDFDPhysics (each keeps its own factor), so its record sums the channels'
  factorisations. Adjoint solves are `FDFDPhysics.solve_adjoint` (cuDSS LU and MUMPS / PARDISO transposes: em sub
  file "FDFD").

## Channels: Bloch k and mirror parity
- Each channel solves on `solver.channel_boundary_config` (its Bloch k; an even channel turns antisymmetric faces
  symmetric); the shared `boundary_config` has k = 0 and the inputs' parity, and the settings omit the FDFD bloch_kx /
  _ky. A term landing by frequency only must match k and parity: `mixing.inexact_term_issues`, raised by the solver
  (`_build_mixing`) and reported by validation (`_channel_phase_issues`) alike. The renderer's FieldInfo carries the
  selected channel's `plane_signs` where they differ from the shared faces, so even channels unfold with their own
  parity.
- Bloch wrap: C of a channel's field takes its own wrap factor, C* of a target density the target's (sources.py
  header). Sheet sites alike (sheets.py header): every sheets.py evaluation takes `wrap_factors` (the store's, per
  source channel) or `wrap` (the target's), default None = k 0, so a new caller that drops it is quietly wrong at k != 0
  (selftests_sheets_bloch). A new site sampling a cell across a periodic wrap fills `tap_periods`.
- Smoothed surface normals beyond a periodic edge are tested on the periodic image of the drawing (`_folded_test`), as
  the cell mask repeats, never on what is drawn past the edge.

## Media params and library data
- The params and tensor forms that chi2_medium / chi3_medium share with em_fdfd_3d on tetrahedra (class choices, the
  component table of a general chi3, the texts on library data) are in `media_params.py`; the other params are own
  copies in each definition: change both. A new crystal class goes into `tensors.CRYSTAL_CLASSES` / `voigt_matrix` with
  its axis setting stated there, `media_params.CLASS_LABELS`, both class help texts, and its group generators in
  selftests_library.
- crystal_class / strength 'material' are resolved by `physics/em/library_nonlinear` (`with_library_chi2` / `_chi3`)
  before `chi2_tensor` / `chi3_tensor`, which know neither: every new reader of resolved medium values (d_il, n2,
  tpa_beta, reference_wavelength) does that first, or sees the hidden typed values.

- `with_library_raman` likewise before `chi3_raman`; `chi3_tensor` is the instantaneous part only (a glass gives f_R of
  Re chi3 to its Raman part), so a reader that wants the total SPM value takes `chi3_xxxx`.

## Raman part of a chi3 medium (raman.py, definition_raman.py)
- It is a complex, frequency-dependent share of `MixingTerm.components` (`parts` = instantaneous, Raman), never of
  `medium.tensor`: every evaluation of a term (density, tangent, Kerr operator, adjoint) reads `components`. Code that
  contracts `medium.tensor` itself drops the Raman part without a word: em3d `fem_mixing3d` does, so em_fdfd_3d has no
  raman params.
- Im of a term no longer means two-photon absorption: a reader that means photon pairs or carriers takes
  `mixing.instantaneous_terms` (`photon_pair_terms`, `FreeCarriers`). The Raman heat stays in `nonlinear_absorption` and
  em_heat_joule.
- Photon balance needs R_ijkl symmetric in ij, in kl and under ij <-> kl (`RamanResponse` checks) and the one rule for
  every 2:2 term (no part from the sum frequency); a new response form keeps both.

## Adding a nonlinear term
A new term (bulk, sheet or carrier-like) must:
- collocate / distribute through C / C* (sources.py) or its own exact adjoint pair, never `yee_grid.face_average` (it
  differs at non-periodic ends): only then sum_k W_k = 0 for real Kleinman tensors (nlfd_collocation_transpose,
  scalar power_exchange_imbalance);
- read `ChannelFieldStore`, never a channel's FDFDPhysics (sources.py header);
- add its exact tangent to `NewtonLinearization` (else Newton converges linearly, or not);
- add its transpose to adjoint.py (`_channel_backward`; pump_depleted `depleted_cotangents`);
- when lossy, reach absorption.py through the phasor's `density()` / `sheet_sites()` (pump_depleted heat = -sum_k
  W_k of every applied term, so FWM / THG Im chi3 counts; method independent); a term outside them needs its own
  density there and in `nonlinear_absorption`;
- take its strength per cell from `medium.cell_factor` alone, linearly, and join `adjoint.add_factor_gradients` (it
  covers bulk terms, Raman part included, and carriers): a term scaled elsewhere does not follow a design;
- keep one process label per interaction (`mixing._process_name`: forward and back-action alike), so a process scale
  or a sheet's THG-only / Kerr-only split never drops half of an interaction;
- add its buffers to `_memory_estimate` (run items vs phases: its comments) and their labels to the solve-method step
  that makes them (`labels` there, `solve_method.nonlinear_method`);
- weigh by the cell areas through `solver.cell_area` (`sources.CellAreas`: separable widths, `integral` / `divided`),
  never a full-grid area array (8 B per cell).

The time recipe's channel assemblies are `definition_fdfd.fdfd_assembly_ops` (the mean channel's gpu transfer): a
change of the FDFD assembly's ops reaches nlfd through it.

Carriers from outside (`coupled_carriers.py`): zero-tensor media in `solver.media` whose `CoupledCarrierModel` holds a
map (index decrease or absorption, not a density) instead of a lifetime. Code that loops over carrier media and means a
density or a generation skips them (`FreeCarriers._own_media`). What changes besides the fields between two solves
calls `ChannelFieldStore.touch()`: every cached density is keyed on the store versions only.

## Design variables of the media (design.py)
- `link_designs` (start of `_build_mixing`) replaces a medium that follows a density or lies under a poling_design by
  its linked twin in `nl.media`: look media up by name after the build, never keep the object `add_bulk_medium`
  returned. Its `cell_factor` is float32, rewritten in place and 0 on some cells: "selected cells" is
  `medium_designs[name].inside`, not `cell_factor != 0`.
- n0^2, the carriers' n0 and Miller's chi1 of a following medium come from `medium_permittivity` (the material that
  carries chi), fixed at the link: a new factor computed from the permittivity goes through it, or the gradient misses
  its dependence on the density.
- The study knows dJ/d eps only; a region fetches dJ/d cell_factor itself (`nl.factor_gradient`), which is current as
  long as `eps_sensitivity` is keyed on the last solve.
- Sheets never follow a density (warning on design_region); `design_density` shows the permittivity regions, the field
  `poling` the product of sign, d scale and density factor.
- `design_response` starts as 'undecided' (= full strength + a validation warning on design cells), so older models
  keep their result and the choice is asked for; the param defaults to nothing quieter on purpose.

## Solve method
- `solve_method.nonlinear_method` (core.solve_method) is fed by `_memory_estimate`; the channels' FDFD items are
  sorted into its steps by what they hold (`_channel_step_labels`: the 'linear' tag, the run phase, and the solution
  item found by `_CHANNEL_SOLUTION_ITEM`, which raises when em's fdfd estimator renames it). The em_fdfd estimator
  gives a channel part no method of its own (it checks the physics type). A new branch of the iteration (iteration.py)
  or a new run-time item of `_time_estimate` (label constants in solve_method.py) changes its step. Its channel
  equation has one line per polarisation present (`polarizations=`, from the resolved channels).
- `iteration.solve_pump_depleted` / `solve_newton_krylov` have a second, duck-typed caller: em3d `fem_mixing3d`
  (Nedelec channels on their own factors; it uses channel .sources / ._solve / .record_monitors / .omega, store blocks /
  vector / write / capture / read / xp / versions / key and the linearisation's tangent_context / source). A new
  attribute the loops read must be added there too (em3d sub file "Coupled nonlinear mixing").

Sheets: a `SheetMedium` lives in `solver.sheets`, never `solver.media` (poling_map, Miller, carriers and Kerr boxes
iterate media). Its table entry is the host representative tensor (validation and build compute it alike); the values
come from `site_tensor` (`MixingTerm.components` of a sheet term only filter / describe). Kerr operator terms and
carriers read a phasor's `bulk_terms` only; absorption and the adjoint read the sheet terms too.

## Power sweep (continuation.py)
- `solver.power_sweep` (feature power_sweep, newton only) makes one `solve_nonlinear` run every point; method, bordered
  system and what behind_fold proves are in the header of continuation.py. The residual, Jacobian and store reads are
  `iteration.ChannelMap`, shared with `solve_newton_krylov`: a term with a wrong tangent breaks the sweep too.
- The swept sources are rescaled in place (`SourceScale`, set_amplitude) and stay at the last point's power, so every
  reader of a source agrees with the shown solution; the drawn amplitudes are kept there. A linear source of a channel
  needs `amplitude_params` + `set_amplitude`, its field linear in the amplitude (a 'power' quadratic); a setter of a
  reused sweep build goes through `solver.source_amplitude_setter`, else the drawn value is guessed.
- Monitors keep one value per omega, so a point's values are read right after it (`monitor_values`: flux, mode and
  probe); a new monitor type has to be added there to appear in the sweep result.
- Never label a point stable: an even number of folds only means 'no fold instability'.

## Krylov precision
- The Newton steps run `iteration.real_gmres(single_basis=True)` (complex64 basis, forcing raised to
  GMRES_SINGLE_MIN_TOLERANCE); the pump-depleted adjoint keeps complex128 (it solves to the iteration tolerance; a
  residual above ADJOINT_WARNING_RESIDUAL is a run warning). A new
  real_gmres caller below that floor passes single_basis=False (ValueError otherwise). Float32 rows meet only float32
  operands (a float64 operand makes matmul copy the basis to float64); the estimator (`definition._memory_estimate`
  Newton items, the adjoint's excess over them) and the time recipe (`krylov`) count the complex64 rows; the adjoint
  sweeps are priced by `krylov_double` (complex128 rows): a basis dtype change moves the matching recipe. Checked by
  (d) of nlfd_newton_tangent and the newton model cases.
- Why no refusal on the nonlinear tolerance: the float64 F decides convergence and the fp32 basis bounds only the
  per-step contraction (~max(GMRES_SINGLE_MIN_TOLERANCE, 1e-7 cond J)), not ||F|| itself; a Jacobian with cond J
  >~ 1e6 (at a fold) shows as backtracks and converged False (warning), not as a quiet wrong root.
- Picard's Anderson history (dX, dF) is complex64 (`iteration.ANDERSON_HISTORY_DTYPE`, error argument there); x, f,
  the store and the residual stay complex128, so no tolerance floor follows. The history meets only float32 operands
  (gamma cast first) and its Gram is summed in float64 from chunk copies (`ANDERSON_GRAM_CHUNK`, own rcond): a change
  of the mixer's buffers changes the 'Anderson mixing' item and recipe of `definition` (checked by (e) of
  nlfd_newton_tangent).

## Self-tests
- selftests_sheets / selftests_backend import private spec builders and checks of selftests / selftests_sheets /
  selftests_adjoint: changing one changes those cases too. What each reference relies on (strip layout, tolerances,
  fictitious coefficients) is in the comment above the case.
- selftests_continuation: the reference S-curve is the lattice equation run backwards from the outgoing wave (exact for
  the interior scheme, no closed form needed); only the CPML reflection separates it from the solve.
- nlfd_cpu_gpu also holds the closed forms of the Kerr SPM phase, the 2D-material sheets and the optimization run (no
  cases of their own): keep its `_CLOSED_FORMS` when trimming it.

## cuDSS / host direct (verdict)
- DIRECT_LINEAR_ROLE has no `auto_back_ends` by design: 'auto' is scipy_splu on the gpu. Right for the strip examples
  (~1e4 unknowns per channel: gstrf ~2 ms, a SuperLU solve ~0.2 ms, below cuDSS's per-solve host overhead and its
  ~15 ms plan per channel build); a device factor pays from ~1e5-1e6 cells, where SuperLU solves cost 10-100 ms and a
  Newton run takes 50-200 of them. cuDSS (cudss / cudss_mixed: only below the 1e-3 single_residual gate) is an opt-in
  candidate, strongest for pump_depleted newton and the depleted adjoint; picard Kerr / carrier sweeps refactorise it
  (no GMRES recycling; validation info, time recipe). MUMPS / PARDISO behave as SuperLU (em sub file "MUMPS /
  PARDISO").
- Unmeasured: factor_seconds vs SuperLU, device_bytes, single_residual, solves per nonlinear solve, wall time vs
  scipy_splu on a >= 1e5-cell grid; no nlfd cuDSS self-test.

## Triangles (decision; nothing implemented)
- Gate: channels would inherit the em_fdfd_ez / _hz triangle path, which first needs a driven dof-vector solve,
  `_solve(record_monitors=False)`, load-vector sources, per-element extra permittivity, `solve_adjoint` and
  per-element permittivity gradients; ~2-3k lines in nlfd after that.
- Yee-bound pieces to replace: ChannelFieldStore layout, C / C*, media boxes, KerrOperatorTerm, sheets, FreeCarriers,
  absorption, adjoint face weights / wall rows, renderer, undepleted guard, estimates.
- Mixing on triangles: P at quadrature points from E = Phi u, b = Phi^T W P (exact transposes: the work identity holds
  by construction); rule degree (n + 1) p. hz: prefer an E_t Nedelec formulation. Kerr / carriers newton-only first.
  Sheets on interface edges (exact normals). No periodic triangle meshes, so the strip references do not carry over.
