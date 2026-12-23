# open_sol/quantum_well — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the quantum-well package only; equations
and sources live in the module headers.

## Layout and imports
- `materials` (Semiconductor, InGaAsP and AlGaAs interpolation) <- `bands` (Layer, Stack, solve_bands -> Bands) <- `gain`
  (GainModel -> GainMap, LinewidthEnhancement). Plain-number package like thin_film / rcwa: no PhysicsType or study;
  the root `__init__` does not import it. Model files reach it through one module, imported inside functions:
  `physics.semiconductor.quantum_well_layer` (drift_diffusion feature quantum_well; import contract
  `quantum_well_importers`). Module level: core.constants, core.model_check and itself;
  `open_sol.materials` and scipy inside functions.
- No Poisson equation, excitons, Coulomb enhancement, split-off band or loss: a laser model built on it adds its own
  Auger, defect recombination and carrier transport. What it takes from here: `gain_*`, `differential_*`, `log_fit`,
  `spontaneous_rate` / `radiative_coefficient`, `LinewidthEnhancement.alpha`, `confinement_factors`.
- `device_table` (`gain_table`, `well_material`) feeds the drift_diffusion feature light_emission: plain rows and bulk
  parameters; `quantum_well_layer` calls both, so a changed signature is a change there too. The bulk layer matches the
  quasi-Fermi levels of the well at one density only, and the edges it stands for are the lowest subbands, not the band
  edges of the well material.
- `open_sol.laser.diode_from_gain_map` is that model: it reads GainMap's fields, `peak` and `log_fit` without importing
  this package, so renaming one is a change there too.

## Units and scales
- SI, but band edges, photon energies and quasi-Fermi levels in eV and masses in m_0; `field` is V/m.
- Hole energies are counted downwards everywhere (`Bands.hole`, `hole_fermi`): transition = electron + hole, F_e + F_h =
  quasi-Fermi separation.
- Densities are per volume of the wells, gain per thickness of the wells: modal gain = sum of the wells' confinement
  factors x gain. Mixing in the whole stack's thickness is the usual factor-of-ten mistake.
- `Semiconductor.a_v` is the shift of the valence edge itself (> 0); the source paper tabulates the opposite sign.

## Parameters against the material library
- The package has its own band data (the library's InGaAsP entries have density-of-states masses and no k.p data). At
  300 K the gaps agree within 10 meV (InP 1.353 here, 1.344 there; In(0.53)Ga(0.47)As 0.737 / 0.74). `matched_ingaasp`
  takes composition and gap from `materials.index_formulas`; `ingaasp` interpolates.
- Default offsets: the library's 39 % conduction band share (one constant, `materials.ingaasp`), applied to unstrained
  gaps, then strain. offsets='vurgaftman' is the paper's scale. All materials of a stack must use one rule;
  `algaas` is on the 'vurgaftman' scale. Overriding
  `band_gap` with dataclasses.replace moves the conduction edge only; `ingaasp(band_gap=...)` keeps the offset rule.
- The gaps of the quaternary use the bilinear form with ternary bowing: the other common average over the four ternaries
  is 60 meV too high at the 1.3 um composition.

## Bands
- The hole blocks depend on the ordering of every off-diagonal term (header of `bands`): a change to one of S, D' or the
  X, Y, Z signs must keep the sub-checks `hole_blocks_*`, which build the 4x4 matrix independently.
- Kept subbands = those bound at k = 0 without field. Their count is the model's state space: carriers in the barriers
  are only estimated (`barrier_fraction`, a warning above 10 %), which matters for shallow electron wells (InGaAs in a
  1.3 um quaternary: about 80 meV).
- Subbands are ordered by energy at each k. Only linear interpolation of the strengths keeps the sum over degenerate
  subbands (uncoupled equal wells, whose mixing is arbitrary): no monotone or limited interpolant there.
- `nonparabolicity` changes energies and envelopes, not the momentum matrix element or its normalisation.

## Gain
- The line shape carries exp(-+d / 2 k T), so transparency lies exactly at the quasi-Fermi separation: do not replace
  the sech by a Lorentzian (diverging tail) or the occupation factor by f_c + f_h - 1.
- Just below band-edge transparency a small positive gain peak remains in the tail: `log_fit` drops peaks below 10 % of
  the largest one.
- The index change is band filling of the kept subbands only. Never apply `index_change` to a gain spectrum itself or to
  a change that does not vanish at the ends of the grid (a gap shift with density: its tail lies outside the bands).

## Self-tests
- `quantum_well.selftests` holds `check_quantum_well_*(add)`; the SelfTestCases (quantum_well_bands / gain) live in
  `model.selftests_analytic`; `check_quantum_well_device` runs from semiconductor_light_quantum_well, beside the
  drift-diffusion layer that uses it. Tolerances and their reasons: constants at the top of `selftests.py`.
