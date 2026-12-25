# open_sol/quantum_well — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. Equations and sources are in the module headers.

## Who depends on this package
- `materials` <- `bands` <- `gain`; `device_table` turns their results into the rows and bulk parameters of a device.
- Model files reach it through one module, inside functions: `physics.semiconductor.quantum_well_layer` (contract
  `quantum_well_importers`). It calls `gain_table` and `well_material` too, so a changed signature is a change there.
- `open_sol.laser.diode_from_gain_map` reads the fields of GainMap, `peak` and `log_fit` without importing this package:
  a renamed one is a change there (self-test laser_from_gain_map).
- Not in it: Poisson equation, excitons, Coulomb enhancement, split-off band, loss. A laser model adds its own Auger and
  defect recombination and carrier transport.
- The bulk layer of `well_material` has the quasi-Fermi levels of the well at one density only. Its edges are the lowest
  subbands, not the band edges of the well material.

## Units and scales
- SI, but band edges, photon energies and quasi-Fermi levels in eV and masses in m_0; `field` is V/m.
- Hole energies are counted downwards everywhere (`Bands.hole`, `hole_fermi`): transition = electron + hole, F_e + F_h =
  quasi-Fermi separation.
- Densities are per volume and gain per thickness of the wells: modal gain = sum of the wells' confinement factors x
  gain. Mixing in the thickness of the whole stack is the usual factor-of-ten mistake.
- `Semiconductor.a_v` is the shift of the valence edge itself (> 0); the source paper tabulates the opposite sign.

## Band data and offsets
- The package has its own band data: the library's InGaAsP entries hold no k.p data. At 300 K the gaps agree within 10
  meV.
- All materials of a stack use one offset rule: `ingaasp` defaults to the library's 39 % share of the conduction band
  (constant in `materials.ingaasp`), while `algaas` is on the scale offsets='vurgaftman'. Nothing checks the mix.
- Overriding `band_gap` with dataclasses.replace moves the conduction edge only; `ingaasp(band_gap=...)` keeps the
  offset rule.
- The quaternary gap uses the bilinear form with ternary bowing: the other common average over the four ternaries is 60
  meV too high at the 1.3 um composition.

## Bands
- The hole blocks depend on the ordering of every off-diagonal term (header of `bands`). A change of S, D' or of the
  signs of X, Y, Z must keep the sub-checks `hole_blocks_*`, which build the 4x4 matrix independently.
- Kept subbands, those bound at k = 0 without field, are all the states the model has: carriers in the barriers are only
  estimated (`barrier_fraction`, a warning above 10 %). It matters for shallow electron wells (InGaAs in a 1.3 um
  quaternary: about 80 meV).
- Strengths are interpolated linearly in k: only that keeps the sum over degenerate subbands. No monotone or limited
  interpolant there.
- `nonparabolicity` changes energies and envelopes, not the momentum matrix element or its normalisation.

## Gain
- Do not replace the sech line by a Lorentzian (diverging tail) or the occupation factor by f_c + f_h - 1: transparency
  would no longer lie exactly at the quasi-Fermi separation.
- `log_fit` drops peaks below 10 % of the largest: just below transparency a small positive peak remains in the tail.
- Never apply `index_change` to a gain spectrum itself, or to a change that does not vanish at both ends of the grid (a
  gap that shifts with the density: its tail lies outside the bands). Nothing checks it.
