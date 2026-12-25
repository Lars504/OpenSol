# open_sol/laser — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. Equations, schemes and what the models leave out are in the
module headers, allowed imports in `model/import_contracts.py` (laser_*).

## Code layout
- `diode` and `waveform` <- `lumped` and `travelling_wave`; neither model imports the other.
- `open_sol.quantum_well` is not imported: `diode_from_gain_map` reads the attributes of the GainMap it is handed, so a
  renamed GainMap field breaks it.
- Time loops are `core.kernels.host_twin` kernels, 10 to 1000 times slower without numba. `lumped._integrate` is one
  source for both forms: keep out what numba cannot type. `travelling_wave` has two forms that must stay equal: change
  both (self-test laser_waves_lasing compares them, only when numba is installed).

## Light handed to other models
- The hand-over is an envelope [sqrt(W)] at uniform `time_step` around `reference_frequency`, exp(+j omega t). The
  travelling wave has its own step L / (cells v_g), about 0.1 ps times `every`: another grid needs a resampling there
  (`photonic_link.resample`). Injected light is an envelope on the laser's own steps, first turned to the reference
  frequency of this diode.
- `api.run_circuit(light={instance: envelope})` takes such light too, but light the circuit sends back does not reach
  the laser model. The laser that reacts is `photonic_circuit.laser_dynamics`: the same rate equations with a linear
  gain, fed with the numbers of `small_signal` (a self-test compares them, so change both).
- The reference frequency is no prediction of the emission wavelength: only shifts from it mean something.

## Quantities
- Densities, gain and `active_thickness` count the wells only, Gamma is the sum over all wells (as in quantum_well). S
  is the density seen by the active layers, Gamma x photons / V: a literature compression factor for photons per mode
  volume is this one.
- `spontaneous_factor` is per longitudinal mode of spacing v_g / 2 L, for grating lasers and amplifiers too. It goes as
  1 / V: another length or width of a diode needs a new one.
- `dataclasses.replace` keeps `resonator_loss`: recompute it with the length or the coupling.
- An unpumped LogGain absorbs its `slope`, a TabulatedGain its tangent at the lowest density: rough far below
  transparency, which matters for long unpumped parts.
- Gain and recombination tables must reach well beyond the threshold density: the turn-on overshoots it, and a density
  that leaves the tables during a run raises.

## Self-tests
- `check_laser_*(checks)` take the SubChecks object itself, not its `add` as in rcwa, thin_film and quantum.
