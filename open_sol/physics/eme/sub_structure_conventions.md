# open_sol/physics/eme — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Root rules:
structure_conventions.md. `em_eme` (2D) and `em_eme_3d`: vocabulary, studies and refusals are in their help texts, the
method in the module headers. Slab modes, PortLine, FDFD and cross-section modes: physics/em sub file.

## Layout
- `sections.py`, `mode_sets.py`, `interfaces.py`, `cascade.py`, `adjoint.py` and `truncated_adjoint.py` are host numpy
  only. What a CPU self-test needs lives there, never in `solver.py` / `solver3d.py` (run backend `domain.xp`).

## Modes and normalisation (`mode_sets.py`, `solver*.py`)
- Overlaps are the unconjugated bilinear <e, h>, never the conjugated power overlap. Powers come from `ModeSet.power`.
- Port mode ranks are per wavelength: a crossing may swap the numbers.
- The start shell of an ARPACK solve at a new omega holds only the summed H_x, H_y: never use it as a mode.
- Entries carried over in the mode cache count toward `MODE_CACHE_BYTES` like new ones, else it grows by up to the cap
  per solve.
- A change of the mode normalisation or of `port_powers` also changes the S-parameters (`ports_sparameters`), and the
  adjoint formulas (section "Cascade adjoint").

## Sections and cascade (`sections.py`, `interfaces.py`, `cascade.py`)
- A slice is compared with the FIRST slice of its section, not with its neighbour: a smooth taper must not merge by
  small steps.
- In 3D the tolerance is at least `solver3d.INJECTED_INDEX_ROUND_OFF` once a coupling wrote an index, else a z-uniform
  index change costs one mode solve per layer.
- Cascade by Redheffer star products only, never by transfer matrices: evanescent modes blow them up.
- star, append_phase, total_smatrix, smatrix_power and unit_cell must keep broadcasting leading batch axes:
  `EMEBase.assemble_total` stacks the stretch factors of a length sweep there.
- A change of what `CascadeBuilder` keeps changes `definition._memory_estimate`, `definition3d._memory_estimate` and
  `shared_time_estimate`: they count 8 N^2 complex per section and half a star per interface and pass.
- An optimization solves the slices of the design region as sections of their own: a section count takes
  `definition.design_slices`.
- A change of the FDFD hz face averaging (arithmetic face_average, subpixel off) breaks eme_vs_fdfd_step_hz: discrete
  propagation (`discrete_spacing=`, self-tests only) reproduces that lattice.

## State, results, device arrays (`solver.py`, `solver3d.py`, renderers)
- A new renderer input that changes per solve joins `solution_state` / `restore_solution`.
- eps_sensitivity of a restored earlier solve comes only from the density cached at that solve, never from the live
  cascade.
- On the host on either backend: the reconstructed E of 3D (`EMEPhysics3D.field_arrays`) and the EpsSensitivity of
  both types, whose cache outlives the next solve. A new device reader uploads per read, never a kept device copy.
- On the run backend: q_abs, and the 2D field arrays, which are state() keys.
- hz keeps no h_abs: the renderer takes |hz| from re / im.
- Absorbed power leaves out sigma_m and the PML stretch, as FDFD does.
- adjoint_objective has no estimate of its own: the physics estimators book one EpsSensitivity per physics.

## Solve methods (`eme_solve_methods.py`)
- One builder serves both types, in the order of `EMEBase._solve`. A new phase of `_solve`, or a new item of
  `shared_time_estimate` / `adjoint_time_estimate`, joins a step there; the labels are its constants.
- The modes text of 2D follows the branches of em.slab_modes (ARPACK on long complex lines): change both.

## Cascade adjoint (`adjoint.py`, `truncated_adjoint.py`)
Two gradients:
- Reciprocity integrals (`adjoint.py`): 2D always, 3D without a design region. Approximate for a truncated basis.
- The exact derivative of the truncated 3D scheme (`truncated_adjoint.py`): 3D with design regions, for the z layers of
  the regions only.
- A physics whose regions sit on another physics (one em_eme_3d per wavelength) learns of them by `follow_design`, else
  it quietly takes the reciprocity map.
- The exact gradient takes its amplitudes from `transposed_amplitudes`, never from the reciprocal cascade: truncated
  interfaces are not reciprocal. So it needs the kept interfaces (`_adjoint_reads_interfaces`).
- Its mode sets must be those of the solve.
- Keep every slice factor of modulus <= 1.

Mirrors of other code; a change there is repeated here, then rerun the named case:
- Kept-mode choice, normalisation, interface matching, cross-section operator (P, Q blocks) -> `truncated_adjoint.py`
  (`_h_from_e`, `_e_from_h`): eme_3d_design_gradient.
- Interface matching, mode normalisation -> `adjoint.py`: eme_cascade_adjoint_gradient,
  eme_3d_cascade_adjoint_gradient.
- The point-eps rule of em cross_section_modes (`_point_materials`: ghost fill, face_average, bend factors,
  eps_point_deltas) and the dual areas -> 3D `cross_section_gradient`.
- The hz face rule of PortLine and the end factors of `longitudinal_flux` -> `solver._HZ_LINE_ARRAYS`,
  `face_gradient_to_cells`.
- The order of repeated_link / unit_cell -> `PeriodicAdjointFields`, `cascade.period_plane_amplitudes`,
  `cascade.cell_cascade`, `interfaces.periodic_cascade_mode_sets`.

3D designs:
- The z mesh is fixed, so section lengths are no design variables: eme_length_sweep scans them without a mode solve. A
  shape_region moves a section end by the area share of the cut z layer.

## Meshes and cuDSS: decision (nothing implemented)
- em_eme stays on tensor meshes: a 2D section is a line solve, so triangles offer no line to solve on. No cuDSS: the
  lines need no sparse factor, the rest is dense N x N. A dense GPU path might pay only for complete bases with many
  sections (unmeasured).
- em_eme_3d stays on the tensor Domain3D: tetrahedra have no planar cross-section per z layer. The conforming route is
  one xy triangle mesh with prisms, plus FEM versions of reconstruction, absorption, adjoint, bends and PEC; not done.
- Its cudss eigen node factorises one general LU per distinct section. Sections of one pattern reuse the plan within a
  run_study.

## Self-tests
- `selftests._step_line` replicates the PortLine ends and the CPML profile layout: change both.
- Covered only by examples, run them after a change: the ez periodic block (analytic_eme_bragg_periodic_block.json) and
  the ez bend (analytic_eme_bend_whispering_gallery.json).
- Never mutate the ModeSets that `selftests3d._pec_reference_sets` returns: two cases share them.
