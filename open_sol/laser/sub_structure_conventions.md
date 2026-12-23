# open_sol/laser — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the laser package only; the equations,
the scheme and what the models leave out live in the module headers.

## Layout and imports
- `diode` (LaserDiode, gain laws, Recombination, RateTable, `diode_from_gain_map`) and `waveform` (OpticalWaveform,
  LightCurrent) <- `lumped` (rate equations) and `travelling_wave`; neither model imports the other. Plain-number
  package like quantum_well: no PhysicsType, study or GUI node; the root `__init__` does not import it.
- `open_sol.quantum_well` is not imported: `diode_from_gain_map` reads the attributes of the GainMap it is handed (a
  renamed GainMap field breaks it; self-test laser_from_gain_map runs the real one).
- The time loops are `core.kernels.host_twin` kernels, imported inside functions. `lumped._integrate` is one source for
  both forms (keep it free of what numba cannot type); `travelling_wave` has two forms that must stay equal (self-test
  laser_waves_lasing compares them when numba is installed). Without numba they run as Python / numpy: 10 to 1000 times
  slower.

## Interface to other time-domain models
- `OpticalWaveform` (LumpedTransient / WaveTransient `.left`, `.right`): `envelope` [sqrt(W)] at uniform `time_step`
  [s] around `reference_frequency` [Hz], exp(+j omega t) as in open_sol.circuit and core.sparameters. The travelling
  wave's step is L / (cells v_g), about 0.1 ps, and samples are `every` steps: another grid means resampling there.
- Injected light (`TravellingWaveLaser.run(injection=)`) is the same kind of envelope on the laser's own steps; one from
  another laser is first turned to this diode's reference frequency.
- `open_sol.photonic_link` is the model of modulators, fibre and receiver behind it: one current per sample of its time
  step gives an envelope it takes as it is, a travelling-wave run goes through its `resample`. A photonic circuit takes
  the same envelope (`api.run_circuit(light={instance: envelope})`); light it sends back does not reach the laser model.
  A laser that reacts to the light a circuit returns is `photonic_circuit.laser_dynamics` (the same rate equations with
  a linear gain, in the numbers `small_signal` gives; a self-test compares them).
- The reference frequency is where the cold cavity lies at `reference_gain` (lumped: at threshold), not a prediction of
  the emission wavelength: only shifts from it mean something.

## Quantities
- Densities, gain and `active_thickness` count the wells only, Gamma is the sum over all wells (quantum_well's
  definitions). S is the photon density in the active layers, Gamma x photons / V: a literature compression factor
  defined on photons per mode volume is this one.
- `spontaneous_factor` is per longitudinal mode, of the spacing v_g / 2 L, for the grating laser and amplifier too. It
  scales with 1 / V: replacing length or width of a diode needs a new one.
- `dataclasses.replace` keeps `resonator_loss`: recompute it with the length or coupling.
- An unpumped LogGain absorbs its `slope`, a TabulatedGain its tangent at the lowest density: both rough far below
  transparency, which matters for long unpumped parts only.

## What raises
- ValueError: no cavity where one is needed, a threshold gain or density beyond the tables, a gain that falls with the
  density, phase shifts off the cell edges, a run without any light. RuntimeError: a density that leaves the tables
  during a run (turn-on overshoots the threshold density: tables reach well beyond it).
- Overridable (`model_check`): coupling x cell > 0.2, a small-signal analysis below threshold. Warnings: a Fabry-Perot
  run with noise and flat gain, light-current points that still drift.

## Self-tests
- `laser.selftests` holds `check_laser_*(checks)`, which take the SubChecks object itself; the SelfTestCases (laser_*)
  live in `model.selftests_analytic`. Tolerances and their reasons: constants at the top of `selftests.py`.
