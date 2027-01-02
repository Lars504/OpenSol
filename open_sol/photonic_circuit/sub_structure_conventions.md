# open_sol/photonic_circuit — conventions & gotchas

Read the first three sections always, then the section of your file (`grep '^#'`). Root rules:
`structure_conventions.md`. Methods and what they leave out are in the headers: `link`, `parts` (models),
`laser_dynamics` (laser with returning light), `feedback` (its time steps), `variation`, `temperature`,
`self_heating` (rings warmed by their light), `tuning`.

## Layout and imports
- `document`, `laser_dynamics` <- `parts` <- `components`, `feedback` <- `temperature` <- `validation` <-
  `tuning`, `self_heating` <- `spectrum` <- `link` <- `measures`, `batch` <- `variation`.
- `feedback` imports core.kernels inside `react` only, because it imports the backend.
- Only `api` imports the package; front ends use its functions, an editor also `api.photonic_circuits` (contracts
  photonic_circuit_*). The texts here (labels, tips, summaries, issue messages) are the texts of the GUI: plain words.
- web turns the `path` of an issue into a place (`web.circuit_forms.issue_place`): a new kind of path needs a branch
  there, else it raises.
- open_sol.laser is not imported: its waveform enters through `run_circuit(light={instance: envelope})`, for a laser
  with returning_light 'reported' only.

## A new or changed component
- One ComponentType in `components` and one builder in `parts`: nothing else lists types. A param that names an instance
  or a file is listed in `instance_params` / `file_params`.
- `batch._BATCHED` holds S matrices for columns of values, twins of those in circuit and `parts`: a changed model
  changes its twin there (case photonic_circuit_variation_runs compares them). A type without one is built run by run.
- A new operator class in `parts` needs a time-step form in `feedback._modulators` (else TypeError; case
  photonic_circuit_feedback_modulated compares both forms).
- A type follows the temperature by its `ComponentType.temperature` with slopes that default to 0, so that old files
  give the same bits. A type with `heat_power` needs `thermal_resistance` too.
- A type with `absorbed_share` is found by that param alone (`temperature.self_heated`). It needs the values of a ring:
  the step of the search relies on a loss that is a sum of Lorentz curves no narrower than `parts.own_half_width`.
- A modulator whose drive reaches its table in another way changes `parts.junction_span`, by which the check judges it.

## File and problems (document, validation)
- Wrong structure raises in `CircuitSpec.from_dict`. Everything else (unknown type, bad value, loose port) loads and
  becomes an Issue, so that an editor can show it.
- An incompatible change raises `document.VERSION` and reads the older form. A new optional key needs the default None:
  None is not written, and old files read as before.
- File names are relative to `source_folder`, which is not saved: a circuit made from a dict resolves them against the
  working folder unless it is set.
- `InstanceSpec.x, y` are places on the drawing, `chip_position` [m] on the chip; nothing converts them.
- web keeps `chip_position`, `thermal_resistances`, `thermal_network` and `variation` but does not show or edit them:
  report their problems at paths it knows (an instance). Renaming a parameter there does not reach their expressions.
- Circuit files stand in examples/photonic_circuit/. A file is one by its key `format` (`model.spec.CIRCUIT_FORMAT`):
  `model_io.is_circuit_file`, `app_state.examples.circuit_files`; `model_files` leaves them out.
- A new component type needs its line in `model.describe_circuits.EQUATIONS`, or describe fails.
- A solver stage that finds a problem adds it to `checked.issues` and raises CircuitError, never a bare ValueError.
- Approximations a part refuses go through `checked.model_check(path)`, so that 'Doubtful settings' reaches them.
- `check_circuit` does not look at 'variation', `variation.check_variation` does: the circuit still runs alone.

## Physics (parts, spectrum)
- One mode and one polarisation per port.
- Every echo counts once: S from laser to laser holds all reflections of the circuit and of the face, the rate equations
  only those inside the laser.
- The face of a laser that reacts reflects with -sqrt(reflectance) (`parts.face_sign`), any other face with +: only this
  sign goes with injection as +kappa r. `batch._face` follows it.
- Modulators act on light from both sides at the voltage of that moment; the two directions in a ring share the rate,
  not the light (no backscatter).
- A driven ring has one resonance (photonic_link.RingModulator). One at rest and the ring filters have all of them.
- `circuit.ring_add_drop` drops with -kappa1 kappa2 exp(-j phi / 2), the mode equation with +: they agree for an odd
  number of wavelengths round the ring, which `parts.ring_component` takes.
- In the spectrum lasers and receivers are ports under their instance names, so names of external ports and instances
  must differ.
- S-parameter files are read as power-normalised. The spectrum interpolates them in amplitude and phase, the link by
  splines without the delay.

## Temperature (temperature, tuning)
- `checked.values` are the values as given, `checked.operating` those at the temperature of each component. Builders,
  link and batch use `operating`; a variation varies `values` and makes its own `operating` run by run.
- `check_network` writes R_ii into `checked.values`, so that variation, tuning and reports see it as a given value.
- The heat pin and the temperature pin of a part differ: R_ij and R_ji are two entries of the file and are averaged.
- An index change leaves the group index alone, so the thermal phase is the same at all wavelengths: `tuning` relies on
  it when it adds whole turns.
- The arms of the Mach-Zehnder modulator share one place, so it has no temperature response: a heater in one arm needs a
  circuit of splitters and phase modulators.
- Heats are steady numbers, and no temperature acts back on a heat (laser efficiency, heater resistance), with one
  exception: light absorbed in a ring, whose T is a fixed point that `self_heating.settle` finds per run. `tuning` and
  the arrays of runs need the matrix form, so they refuse it (`refuse_self_heating`); `variation` solves the runs of a
  grid, list or corners one by one then (`plan.one_by_one`), each through `check_circuit`.
- `checked.operating`, `parts` and `temperature` of a CheckedCircuit are those without absorbed light until a run has
  settled it in place (`TemperatureReport.not_lit`): a new analysis settles before it reads them.
- `settle` tries temperatures on copies of the CheckedCircuit with issues of their own. What a run does to `checked`
  must go through that object, never through a kept reference to its issues or parts.
- The heat must be a continuous function of the temperatures. A quantity that the link rounds (the line of a laser) may
  not follow them: no state fits then.

## Link solver (link, feedback)
- `feedback.react` follows a reacting laser in time before the periodic solve, which takes its last period as given
  light. Do not put it into the GMRES iteration: an unstable laser has no periodic state, and of several states the one
  reached from the free-running laser counts.
- Spectra are in FFT order, `Circuit.solve_waves` works in ascending order: shift only at that border.
- Waves are keyed by (instance, port); `arriving` of a port is `leaving` of its partner. The unknowns are the waves into
  the ports of driven modulators, an undriven one is a passive part.
- A slow GMRES is a high-finesse loop through a strongly driven modulator. Do not loosen the tolerance (1e-10): light
  100 dB down counts at a laser.
- A new array over ports x samples belongs into the estimate of `_check_memory`.

## Sweeps, corners and random chips (variation, batch)
- Row 0 is the nominal circuit for random chips and corners only: grid and list have none (`plan.first`), so nothing
  may read "the nominal run" without asking. A spread is asked for only where the method uses it.
- A varied parameter has one value per component: component values are evaluated in a scope of their own
  (`_Planner._component`), never from `checked.parameters`.
- Settings, thermal resistances and tables cannot follow a varied parameter (refused), but the chip temperature can, by
  a spread.
- Samples come from `model.parameter_study.resolve_parameter_study`, called with the whole spread of a value; `_samples`
  scales its scores to the shared part and draws the other parts from a second stream (seed, 1).
- The report keeps the form that surrogate_from_report reads.
- A failed run keeps its row and counts as outside the limits. Nothing is clipped.
- Measures are read from all points in float64; the spectra kept for envelopes are float32 and may be thinned.
