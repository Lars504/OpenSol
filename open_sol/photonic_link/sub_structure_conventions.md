# open_sol/photonic_link — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the optical-link package only; the
equations, methods and what they leave out live in the module headers.

## Layout and imports
- `signals` (patterns, edges, low-pass responses) <- `modulators` (source, phase section, Mach-Zehnder, ring) <-
  `propagation` (S-parameter blocks, fibre, time grid) and `receiver` (signal, noise); `eye` (delay, levels, bit error
  rate) needs `signals` only; `rational` (few poles) <- `travelling_wave` (microwave line, electrode) <-
  `line_extraction` (field results to a line); `verilog_a` (text for circuit simulators) <- `modulators`, `rational`
  (it takes an Electrode by its methods, without importing it). Plain-number
  script package like laser: no PhysicsType, study, GUI node or figure helper; the root `__init__` does not import it.
- `open_sol.laser` and `open_sol.circuit` are not imported: a laser's OpticalWaveform enters as its `envelope`,
  `time_step` and `reference_frequency`, an S-parameter result as `frequency` and one column of `s`, a circuit
  Component as a function of the frequency. `open_sol.photonic_circuit` builds on this package: light in both directions
  with `RingModulator.mode_response` (one linear map per direction), `tabulated_transmission`, `fibre_transmission`.
- The ring's recursion is a `core.kernels.host_twin` kernel with one source for both forms (keep it free of what numba
  cannot type).

## Signals
- exp(+j omega t): extra optical path multiplies by exp(-j phi) (circuit.phase_shifter), a causal pole is 1 / (1 + j f /
  B), a positive frequency shift turns the envelope forwards.
- Every waveform is one period of a repeating pattern, n = symbols x samples_per_symbol; filters, fibre, delays and the
  ring wrap around. That is exact for a repeated pattern and wrong near symbol 0 for a record that does not close
  (laser phase noise, a turn-on): `skip` symbols at both ends of the pattern, counted after the delay, so it follows
  the light through long guides. New blocks keep this rule: no zero padding, no transient from rest.
- A response known up to a highest frequency is a `BandLimitedResponse`; `filtered` refuses a waveform with power
  beyond, and only when it gets that object itself: a product written as a lambda loses the check.
- Interference is averaged over the pattern as sent: a link with more memory needs a longer sequence, not more repeats.
- Laser light on the link's own grid: `LumpedLaser.transient(currents, step)` with one current per sample;
  a TravellingWaveLaser has its own step: `resample`.

## Noise
- One-sided densities. Each noise exists once: relative intensity noise is either drawn in the envelope
  (`continuous_wave`, a Langevin run of the laser) or a number given to `detect` / `draw_noise`. The number is
  white over the receiver band and is not converted by a ring or dispersion on the way; the drawn one is.
- `estimate_ber` knows only the noise of DetectedSignal; drawn laser noise acts on it as interference of that one
  record. Repeats of `draw_noise` share the envelope.
- Thresholds for `count_errors` come from `estimate_ber` (`.levels`), not from the record that is counted.

## Inputs from simulations
- Phase section: em_modes over a bias sweep, with carriers of drift_diffusion (semiconductor_em_plasma_dispersion) or
  the templates pn_phase_shifter_*: n_eff_1 and loss_1 [dB/cm, so x 100] -> `phase_section_from_modes`. A ring takes
  the same index change dn as `shift` -f dn / n_g through `voltage_table`, with the loss in dB/m.
- Voltage signs are the user's: the table and the drive must share one (reverse bias positive in those templates).
- RC limits: the capacitance and series resistance of a small-signal run -> `first_order(1 / (2 pi R C))`.

## Travelling-wave electrode (`travelling_wave`, `line_extraction`, `rational`)
- Light enters with the source end; the response is referred to light at z = 0, so an electrode faster than the light
  leads: its causality check gets the optical transit time as `advance`, its rational fit a `delay`. A response written
  here must stay that of the junction voltage averaged along the light; optical delay belongs to the guide, not to it.
- `transfer` is per source voltage (1/2 for a matched line), `response` is 1 at 0 Hz, `port_transfer` per volt at the
  input. The drive of a PhaseSection with `time_response()` is `dc_transfer` x the source waveform.
- Formulas use Z and Y per length, never Z_c: 0 Hz, G = 0 and a shorted end stay regular. `bandwidth` is relative to
  0 Hz, not to a reference at 1 GHz.
- The electrode takes one pole of the junction from its `ShuntLoad.transfer`; do not add `first_order` of the same R C
  to the section. The load in the line and the laws of the section must come from the same bias.
- Extraction is quasi-TEM. Same conductor names in both physics, the return of both the same metal: the outer boundary
  of magnetic_fields_ac is a perfect shield (A = 0), of electric_currents_ac an insulator, so name the `ground`
  conductors unless every outer face is a ground. No mirror plane between conductors of different mirror factors.
  `line_from_parameters` takes a line_parameters result instead: the grounds of that model are the reference in both
  parts, `ground` only for lines used as a return.
- `em_modes` is no source for the line: it returns n_eff alone (no voltage, current or power integral, so no
  impedance), and at microwave frequencies k0^2 is lost beside 1 / h^2 of cells that resolve a skin depth. An index
  from elsewhere enters with its impedance through `line_from_wave` (n' - j n'').
- A skin-effect R without its internal inductance R / omega is not causal: its rational fit stays off by percents at
  any number of poles (the refusal is right; mend the table, not the tolerance).
- `RationalResponse` holds every pole and its conjugate; `sections()` one of each pair.

## Verilog-A export (`verilog_a`)
- It lives here, not beside `core.circuit_export`: it writes photonic_link objects and their voltage laws, which core
  may not import. core's own netlist engine does not read Verilog-A.
- Voltage convention: the port voltage V(p, n) (photodiode: V(cathode, anode)) has the sign of the laws, so a table with
  reverse bias positive wants the n contact on `p`, and a capacitance or leakage under that sign.
- One bandwidth limit once: series resistance and capacitance of the module, or `response` of the object (first order or
  a RationalResponse), not both for the same RC (refused when they agree).
- A new part writes only what `selftests_verilog_a.VerilogModule` reads (that evaluator is the only check of the text):
  current contributions, `V(node) <+` for outputs, ddt outside conditions. States are nodes scaled to the size of the
  light [sqrt(W)]: |a|^2 in joules would lie below every simulator's voltage tolerance.
- `electrode_section_verilog_a` writes the electrode as seen from its input (two rational fits), not a ladder: source
  impedance outside, termination inside, small-signal line at one bias. Its delay is a header note, not an element.
- Variables are assigned lower-case names found by pattern in the lines; names such as current, voltage, flow, small or
  split are words of the language or of disciplines.vams (`RESERVED_WORDS`).

## What raises
- ValueError: arrays that do not fit the pattern, a pattern without one of its levels or that fits at two delays, levels
  out of order (a modulator driven over its maximum), a noise-free estimate, responses complex at zero frequency.
- Overridable (`model_check`): light outside an S-parameter table (more than `outside` of its power), a table too coarse
  or of the other sign convention, a voltage outside a table, a section with gain, a ring detuned by more than a quarter
  of its free spectral range; in the Verilog-A writer a law sampled too coarsely, a negative capacitance, a doubled RC;
  a waveform beyond the band of a response, a response that is not causal, a load period near the stop band, a rational
  fit above its tolerance.
- ValueError also: a line with R < 0 or G < 0, conductors not named once, unsymmetric matrices, a bandwidth beyond the
  line table, a normalised response of an electrode without voltage at 0 Hz.

## Self-tests
- `photonic_link.selftests` holds `check_link_*(checks)`, which take the SubChecks object itself and use circuit and
  laser as references (`selftests_verilog_a`: those of the Verilog-A text; `selftests_travelling_wave`: electrodes); the
  SelfTestCases (photonic_link_*) live in `model.selftests_analytic`. Tolerances and their reasons: constants
  at the top of each module.
