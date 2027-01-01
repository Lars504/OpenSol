# open_sol/physics/nlfd — conventions & gotchas

Read the first three sections always, then the section of your topic (`grep '^#'`). Root rules:
`structure_conventions.md`; FDFD rules: em sub file "FDFD". Physics type `em_fdfd_nonlinear` (family 'em'). Signs, the
mixing table, C / C*, sheets, iteration, adjoint, absorption and Raman theory are in the comments at the top of the
modules.

## Coupling to em_fdfd (definition.py)
- Channel features wrap the em_fdfd_ez / _hz FeatureTypes, so a change there reaches every channel. Keep the two help
  texts equal sentence for sentence where possible: `_merged_help` prints the shared clauses once.
- One 'linear' runtime serves every channel FDFDPhysics, so its record sums the factorisations of the channels.
- The time recipe takes the channel assemblies from `definition_fdfd.fdfd_assembly_ops`: a change of the FDFD assembly
  reaches nlfd through it.
- A new entry of the channel source params that follow a reused sweep build needs an in-place `set_amplitude`, never a
  rebuilt source.

## Fields and Bloch k (sources.py, sheets.py, solver.py)
- Nonlinear sources read the `ChannelFieldStore`, never the FDFDPhysics of a channel.
- Every cached density is keyed on the versions of the store. What else changes between two solves calls
  `ChannelFieldStore.touch()`, else the old density stays.
- Each channel solves on `solver.channel_boundary_config` (its own Bloch k and mirror parity). The shared
  `boundary_config` has k = 0 and the parity of the inputs: never read it for a channel.
- A term that lands on a channel by frequency only must match its k and parity: `mixing.inexact_term_issues`, used by
  the solver and by validation alike.
- Every evaluation in sheets.py takes `wrap_factors` (of the source channels) or `wrap` (of the target). The default
  None means k = 0, so a caller that drops it is silently wrong at k != 0. A new site that samples a cell across a
  periodic wrap fills `tap_periods`.
  Test: selftests_sheets_bloch.
- The bulk pair C / C* alike: `face_mean_at_centres`, `centres_to_faces` and their transposes in adjoint.py take
  `wrap_factor` (C the source channel's, C* the target's), default 1 = k 0.
- Weigh by cell areas through `solver.cell_area` (separable widths), never a full-grid area array: its sums
  leave out the ghost cells behind a mirror plane.

## Adding a nonlinear term (bulk, sheet or carrier-like)
- Collocate and distribute through C / C* or another exact adjoint pair, never `yee_grid.face_average`, which differs at
  non-periodic ends: only then sum_k W_k = 0 for real Kleinman tensors (nlfd_collocation_transpose, output
  power_exchange_imbalance).
- Add its exact tangent to `NewtonLinearization`: a wrong one makes Newton slow or stall, and breaks the power sweep.
- Add its transpose to adjoint.py (`_channel_backward`, `depleted_cotangents`).
- A lossy term reaches absorption.py through `density()` or `sheet_sites()` of its phasor; one outside them needs its
  own density there and in `nonlinear_absorption`.
- Its strength per cell is `medium.cell_factor` alone, linearly, and it joins `adjoint.add_factor_gradients`: a term
  scaled elsewhere does not follow a design.
- One process label per interaction, forward and back-action alike (`mixing._process_name`): else a process scale drops
  half of an interaction.
- Its buffers go into `_memory_estimate`, and their labels into the solve-method step that makes them (`labels` there).

## Depletion that the undepleted solve leaves out (depletion.py)
- `depletion_text` is the one wording for every undepleted solve (also em3d harmonic_generation). A new undepleted path
  calls it with the power it generates and the power its sources send in.
- A new channel source needs its incident power in `incident_power`, else the work of its current counts. That work is
  not the incident power of a wave: what the structure reflects changes it.

## Media and library data (media.py, media_params.py, tensors.py)
- chi2_medium / chi3_medium share only `media_params.py` with em_fdfd_3d on tetrahedra. Their other params are copies in
  both definitions: change both.
- A new crystal class goes into `tensors.CRYSTAL_CLASSES` and `voigt_matrix` (state its axis setting there),
  `media_params.CLASS_LABELS`, both class help texts and the group generators of selftests_library.
- 'material' as crystal class or strength is resolved by `physics/em/library_nonlinear`: a new reader of medium values
  (d_il, n2, tpa_beta, reference_wavelength) first calls `with_library_chi2`, `_chi3` or `_raman`, or it sees the hidden
  typed values.
- `chi3_tensor` is the instantaneous part only: take `chi3_xxxx` for the total SPM value.

## Raman part (raman.py, definition_raman.py)
- It lives in `MixingTerm.components` (`parts` = instantaneous, Raman), never in `medium.tensor`. Code that contracts
  `medium.tensor` drops it silently: em3d `fem_mixing3d` does, so em_fdfd_3d has no raman params.
- Im of a term no longer means two-photon absorption: a reader that means photon pairs or carriers takes
  `mixing.instantaneous_terms`. The Raman heat stays in `nonlinear_absorption` and em_heat_joule.
- A new form of the response keeps one rule for every term with two photons in and two out, and no part from the sum
  frequency: the photon balance needs it (`RamanResponse` checks only the symmetry of the tensor).

## Carriers from outside (coupled_carriers.py)
- They are media with a zero tensor in `solver.media`, whose `CoupledCarrierModel` holds a map (index decrease or
  absorption), not a density. A loop over carrier media that means a density or a generation skips them
  (`FreeCarriers._own_media`).

## Sheets (sheets.py, definition_sheets.py)
- A `SheetMedium` lives in `solver.sheets`, never `solver.media`: poling map, Miller, carriers and Kerr boxes loop over
  media.
- Its entry in the mixing table only filters and describes; the values come from `site_tensor`.
- The Kerr operator and the carriers read only `bulk_terms` of a phasor; absorption and adjoint read the sheet terms
  too.
- Normals beyond a periodic edge are tested on the periodic image of the drawing (`_folded_test`), as the cell mask
  repeats, never on what is drawn past the edge.

## Design variables of the media (design.py, definition_design.py)
- `link_designs` replaces a medium that follows a design by its linked twin in `nl.media`: look media up by name after
  the build, never keep the object that `add_bulk_medium` returned.
- Its `cell_factor` is rewritten in place and is 0 on some cells: the selected cells are `medium_designs[name].inside`,
  not `cell_factor != 0`.
- A new factor computed from the permittivity takes it from `medium_permittivity` (the material that carries chi), or
  the gradient misses its dependence on the density.
- The study knows dJ/d eps only; a region fetches dJ/d cell_factor itself (`nl.factor_gradient`), current as long as
  `eps_sensitivity` is keyed on the last solve.
- `design_response` starts as 'undecided' (full strength and a warning) on purpose: older models keep their result, and
  the choice is asked for.
- Sheets never follow a density (warning on design_region).
- Mixed materials: chi lives on one end of the mixture (`carrying_end`), and the index in Miller's rule or n2 is that
  end's, poles included.
- `set_input_omega` moves every channel: whatever caches a frequency (mixing table, channel omega, store) is renewed
  there. `reference_omega` and the Bloch vectors keep the model's value.

## Iteration (iteration.py, solve_method.py)
- A run that stalls ends before max_iterations (`_StallTest`; Newton also after several line searches in a row without
  a smaller residual) and sets `CascadeRecord.stop_reason`. Report an unconverged solve with `unconverged_text()` and
  `remedy()` only. Before you tighten the test, run strong depletion: its residual falls slowly but does converge.
- `solve_pump_depleted` and `solve_newton_krylov` have a second caller, em3d `fem_mixing3d`, with its own channels,
  store and linearisation: an attribute the loops newly read is added there too (em3d sub file "Coupled nonlinear
  mixing").
- A new branch of the iteration or a new run-time item changes its step in `solve_method.nonlinear_method`. The FDFD
  items of the channels are sorted into the steps by their labels, and `_channel_step_labels` raises when em renames the
  solution item.
- The Krylov basis of the Newton steps is complex64 (`real_gmres(single_basis=True)`), that of the pump-depleted adjoint
  complex128, because it solves to the iteration tolerance. The memory items and the recipes `krylov` / `krylov_double`
  of `definition` follow the dtype: change them together. The same holds for the Anderson history ('Anderson mixing').
- Float32 rows meet only float32 operands: one float64 operand makes matmul copy the basis to float64.
- No tolerance is refused because of the float32 basis: F in float64 decides convergence. A Jacobian near a fold (cond >
  1e6) shows as backtracks and converged False, not as a wrong root.

## Power sweep (continuation.py)
- One `solve_nonlinear` runs every point. The swept sources stay at the power of the last point, so that every reader
  agrees with the shown solution; `SourceScale` keeps the drawn amplitudes.
- A linear source needs `amplitude_params` and `set_amplitude`, its field linear in the amplitude. A setter of a reused
  sweep build goes through `solver.source_amplitude_setter`, which tells the sweep that the value counts as drawn.
  Without it, a value equal to the one the last sweep left is taken for that sweep's own.
- `monitor_values` skips monitor types it does not know: add a new one there, or it is missing in the sweep result.
- Never label a point stable: an even number of folds only means 'no fold instability'.

## Direct solver: 'auto' stays SuperLU
- DIRECT_LINEAR_ROLE has no `auto_back_ends` on purpose. For strips of about 1e4 unknowns a SuperLU solve takes 0.2 ms,
  less than the host overhead of cuDSS per solve; a factor on the device pays from 1e5 to 1e6 cells.
- cuDSS is an opt-in candidate, strongest for pump_depleted newton and its adjoint. Picard Kerr and carrier sweeps
  refactorise it, because it has no GMRES recycling.
- Not measured: cuDSS against scipy_splu on a grid of 1e5 cells or more. No self-test covers nlfd on cuDSS.

## Triangles: decision, nothing built
- First needed on the em_fdfd_ez / _hz triangle path: a driven solve on dof vectors, `_solve(record_monitors=False)`,
  load-vector sources, extra permittivity and its gradients per element, `solve_adjoint`. Then 2000 to 3000 lines here.
- Tied to the Yee grid: the store layout, C / C*, media boxes, KerrOperatorTerm, sheets, FreeCarriers, absorption,
  adjoint, renderer, estimates.
- Plan: P at quadrature points from E = Phi u, b = Phi^T W P (exact transposes keep the work identity), rule degree (n +
  1) p, an E_t Nedelec form for hz, Kerr and carriers with newton first, sheets on interface edges.
- There are no periodic triangle meshes, so the strip references do not carry over.

## Self-tests
- selftests_sheets and selftests_backend import private spec builders and checks of selftests, selftests_sheets and
  selftests_adjoint: changing one changes those cases.
- nlfd_cpu_gpu is the only test of the closed forms of the Kerr SPM phase, the 2D-material sheets and the optimization
  run: keep `_CLOSED_FORMS` when trimming it.
