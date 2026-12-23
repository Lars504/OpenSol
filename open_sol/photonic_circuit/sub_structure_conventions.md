# open_sol/photonic_circuit — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Saved photonic circuits and their two analyses; the
method of the link and what it leaves out are in the header of `link`, the models of the parts in `parts`.

## Layout and imports
- `document` (dataclasses, JSON) <- `parts` (numerical models, built on circuit and photonic_link) <- `components`
  (catalogue: every type as data) <- `validation` (`check_circuit` -> `CheckedCircuit`) <- `spectrum`, `link`. Only
  `api` imports the package; front ends use `api.load_circuit`, `save_circuit`, `check_circuit`, `run_circuit`,
  `photonic_component_catalogue`, an editor also the dataclasses and `issue_dict` from `api.photonic_circuits`
  (contracts photonic_circuit_pure / _importers).
- web's circuit view shows labels, tips, summaries, port sides and issue messages as they are here, and turns an issue
  `path` into a place (`web.circuit_forms.issue_place`): a new kind of path needs a branch there.
- A new component is one ComponentType in `components` and one builder in `parts`; nothing else lists types. Its texts
  are the GUI's texts: plain words, no jargon the label does not explain. `model.schema.Param` is the descriptor; a
  param that names an instance or a file is listed in `instance_params` / `file_params`.
- open_sol.laser is not imported: a laser's own waveform enters through `run_circuit(light={instance: envelope})`.

## File
- Unknown keys, wrong types, another format and a newer version raise in `CircuitSpec.from_dict`, naming the place.
  Everything else (unknown component type, bad value, loose port) loads and is an Issue, so an editor can show it.
- An incompatible change raises `document.VERSION` and reads the older form; a new key needs a default only.
- Dicts of values hold what differs from the default. Numbers may be expressions (`model.expressions`); nothing in a
  file is ever evaluated another way. File names are relative to `source_folder`, which is not saved: a circuit made
  from a dict resolves them against the working folder unless it is set.
- examples/ holds models only (examples_validate reads every JSON file there): no circuit files in it.

## Problems
- `validation` collects every problem as an Issue with a path (its header lists them); `CircuitError.issues` has them
  all. A solver stage that finds one adds it to `checked.issues` and raises CircuitError, never a bare ValueError.
- Approximations a part refuses go through the instance's own ModelCheck (`checked.model_check(path)`), so that
  'Doubtful settings' = warning turns them into warnings at that part.

## Physics
- One mode and one polarisation per port. A port of a multimode S-parameter file is one mode of it.
- A laser is a steady source behind a reflecting face. Returning light is reported (`LaserReport.feedback`) and warned
  about, never fed into the laser: do not add a formula for it without a laser model that takes injected light.
- Modulators act on light from both sides at the voltage of that moment (no length; delays are waveguides). The two
  directions in a ring share the rate, not the light: no backscatter.
- A driven ring has one resonance (photonic_link.RingModulator); one at rest and the ring filters have all of them.
- Ring sign: `circuit.ring_add_drop` drops with -kappa1 kappa2 exp(-j phi / 2), the mode equation with +; both agree for
  an odd number of wavelengths round the ring, which `parts.ring_component` takes.
- In the spectrum lasers and receivers are ports under their instance names (`parts.OUTSIDE`), so names of external
  ports and instances must differ.
- S-parameter files are read as power-normalised (`read_sparameters(path, 'power')`); '.' in a port name becomes '_'.
  The spectrum interpolates them linearly in amplitude and phase, the link by splines without the delay. Light outside
  the data stops the link when it is more than 1e-4 of what arrives at the part.

## Link solver
- Spectra are in FFT order, `Circuit.solve_waves` works in ascending order: shift only at that border.
- Waves are keyed by (instance, port); `arriving` of a port is `leaving` of its partner. x are the waves into the ports
  of driven modulators; an undriven one is a passive part (all resonances of a ring, not one).
- GMRES judges the true residual (1e-10) and fails loudly. A slow case is a high-finesse loop through a strongly driven
  modulator; do not loosen the tolerance, light 100 dB down counts at a laser.
- Memory: `_check_memory` estimates before the solve; a new array over ports x samples belongs into it.

## Self-tests
- `selftests` holds `check_circuit_*(checks)`; the cases photonic_circuit_* live in `model.selftests_analytic`.
  Tolerances and their reasons: constants at the top of the module.
