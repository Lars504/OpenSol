# open_sol/photonic_circuit — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Saved photonic circuits, their two analyses and the
random chips of either; the method of the link and what it leaves out are in the header of `link`, the models of the
parts in `parts`, the laser that returning light acts on in `laser_dynamics` (equations) and `feedback` (how it is
followed in time), the statistics of the random chips in `variation`, the heat between parts in `temperature`, the
choice of heater powers in `tuning`.

## Layout and imports
- `document` (dataclasses, JSON), `laser_dynamics` <- `parts` (numerical models, built on circuit and photonic_link) <-
  `components` (catalogue: every type as data), `feedback` <- `temperature` <- `validation` (`check_circuit` ->
  `CheckedCircuit`) <- `spectrum`, `tuning` <- `link` <- `measures`, `batch` <- `variation`. `feedback` imports
  core.kernels inside `react` only (it imports the backend). Only `api` imports the package; front ends use
  `api.load_circuit`, `save_circuit`, `check_circuit`, `run_circuit`, `run_circuit_variation`, `tune_circuit_heaters`,
  `photonic_component_catalogue`, an editor
  also the dataclasses and `issue_dict` from `api.photonic_circuits` (contracts photonic_circuit_pure / _importers).
- web's circuit view shows labels, tips, summaries, port sides and issue messages as they are here, and turns an issue
  `path` into a place (`web.circuit_forms.issue_place`): a new kind of path needs a branch there.
- A new component is one ComponentType in `components` and one builder in `parts`; nothing else must list types. A
  variation builds it run by run, unless `batch._BATCHED` has its S matrix for columns of values, which must equal the
  one of `parts` (a change of a model in circuit or `parts` changes its twin there; case photonic_circuit_variation_runs
  compares them). Its texts
  are the GUI's texts: plain words, no jargon the label does not explain. `model.schema.Param` is the descriptor; a
  param that names an instance or a file is listed in `instance_params` / `file_params`.
- open_sol.laser is not imported (but by a self-test): a laser's own waveform enters through
  `run_circuit(light={instance: envelope})`, for a laser with returning_light 'reported' only.

## File
- Unknown keys, wrong types, another format and a newer version raise in `CircuitSpec.from_dict`, naming the place.
  Everything else (unknown component type, bad value, loose port) loads and is an Issue, so an editor can show it.
- An incompatible change raises `document.VERSION` and reads the older form; a new key needs a default only.
- Dicts of values hold what differs from the default. Numbers may be expressions (`model.expressions`); nothing in a
  file is ever evaluated another way. File names are relative to `source_folder`, which is not saved: a circuit made
  from a dict resolves them against the working folder unless it is set.
- None is not written (`_plain`): an optional key needs the default None, and files without it read as before.
- `InstanceSpec.x, y` are places on the drawing, `chip_position` [m] is the place on the chip; nothing converts them.
- web keeps `chip_position`, `thermal_resistances`, `thermal_network` and `variation` of a file but does not show or
  edit them: problems there are reported at paths it knows (an instance), and renaming a parameter there does not reach
  their expressions.
- examples/ holds models only (examples_validate reads every JSON file there): no circuit files in it.

## Problems
- `validation` collects every problem as an Issue with a path (its header lists them); `CircuitError.issues` has them
  all. A solver stage that finds one adds it to `checked.issues` and raises CircuitError, never a bare ValueError.
- Approximations a part refuses go through the instance's own ModelCheck (`checked.model_check(path)`), so that
  'Doubtful settings' = warning turns them into warnings at that part.

- `check_circuit` never looks at 'variation' (the circuit still runs alone, and web has no place for these issues);
  `variation.check_variation` does.

## Random chips and corners
- The nominal value of a varied name is its value in the circuit. A varied parameter of the circuit has a value per
  component, so component values are evaluated in a scope of their own (`_Planner._component`), never from
  `checked.parameters`. Settings (but the chip temperature, by a parameter with a spread only), thermal resistances
  between parts and tables cannot follow a varied parameter: refused.
- Samples, limits, corners and distributions are those of `model.parameter_study.resolve_parameter_study`, called with
  the whole spread of a value; `_samples` scales its scores to the shared part and draws field and local parts from a
  second stream (seed, 1). The report keeps the form surrogate_from_report reads.
- A run that fails keeps its row, with the place named, and counts as outside the limits. Nothing is clipped.
- The spectra kept for envelopes are float32 and may be thinned; measures are read from all points in float64.

## Physics
- One mode and one polarisation per port. A port of a multimode S-parameter file is one mode of it.
- A laser is a steady source behind a reflecting face; returning light is reported (`LaserReport.feedback`) and warned
  about. With `returning_light` 'acts' it has rate equations (`parts.LightSource.dynamics`,
  `CheckedCircuit.reacting_lasers`) and the wave that returns enters them.
- The face of a laser that reacts reflects with -sqrt(reflectance) (`parts.face_sign`), any other face with +: only
  this sign goes with injection as +kappa r (energy balance in `laser_dynamics`). `batch._face` follows it.
- Every echo counts once: S from laser to laser holds all reflections of the circuit and of the face, the rate
  equations hold those inside the laser only.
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

## Temperature
- `checked.values` are the values as given, at the reference temperature; `checked.operating` those at the temperature
  of each component. Builders, link and batch use `operating` for what the temperature may change; a variation varies
  `values` and makes its own `operating` run by run (`variation._operating`, by `ThermalNetwork.state`, the code of a
  single run).
- A component type follows the temperature by its `ComponentType.temperature` (a `parts.TemperatureResponse`) and gets
  the params of its slopes; defaults 0, so that files without them give the same bits. A type with `heat_power` needs
  `thermal_resistance` too.
- `thermal_network` (the .sub export of the heat monitors): `check_network` writes R_ii into `checked.values`, so
  variation, tuning and reports see it as a given value; R_ij join the listed ones. A resistance given in two places is
  an error, never an override. The heat pin (heater) and the temperature pin (guide core) differ, so R_ij and R_ji are
  two entries of the file, averaged as a listed pair is.
- An index change leaves the group index alone, as the voltage laws of the modulators do: the thermal phase is the same
  at all wavelengths, and `tuning` may add whole turns without a change of the spectrum.
- No temperature response: couplers, splitters, reflectors, fibre, S-parameter files, and the Mach-Zehnder modulator,
  whose arms share one place: a heater in one arm needs a circuit of splitters and phase modulators.
- Heats are steady numbers: no feedback of a temperature on a heat (absorbed light, laser efficiency, heater
  resistance). One would make T a fixed point, and the matrix form, `tuning` and the arrays of runs would no longer
  hold.

## Link solver
- A laser that reacts is followed in time by `feedback.react` before the periodic solve, which then takes its last
  period as given light. Do not put it into the GMRES iteration: an unstable laser has no periodic state, and of several
  states the one reached from the free-running laser counts.
- `feedback` has its own time-step form of every driven modulator (`_modulators`): a new operator class in `parts` needs
  one there (else TypeError). Case photonic_circuit_feedback_modulated compares both forms.
- Spectra are in FFT order, `Circuit.solve_waves` works in ascending order: shift only at that border.
- Waves are keyed by (instance, port); `arriving` of a port is `leaving` of its partner. x are the waves into the ports
  of driven modulators; an undriven one is a passive part (all resonances of a ring, not one).
- GMRES judges the true residual (1e-10) and fails loudly. A slow case is a high-finesse loop through a strongly driven
  modulator; do not loosen the tolerance, light 100 dB down counts at a laser.
- Memory: `_check_memory` estimates before the solve; a new array over ports x samples belongs into it.

## Self-tests
- `selftests`, `selftests_variation`, `selftests_temperature` and `selftests_feedback` hold
  `check_circuit_*(checks)`; the cases photonic_circuit_* live in `model.selftests_analytic`. Tolerances and their
  reasons: constants at the top of the module.
