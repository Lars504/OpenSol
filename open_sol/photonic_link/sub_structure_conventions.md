# open_sol/photonic_link — conventions & gotchas

Read the first three sections always, then the section of your file (`grep '^#'`). Root rules:
`structure_conventions.md`. Equations, methods and what they leave out are in the module headers.

## Layout and imports
- `signals` <- `modulators` <- `propagation`, `receiver`; `eye` needs `signals` only; `rational` <- `travelling_wave` <-
  `line_extraction`; `verilog_a` <- `modulators`, `rational`.
- `open_sol.laser` and `open_sol.circuit` are not imported: a waveform enters by its `envelope`, `time_step` and
  `reference_frequency`, an S-parameter result by `frequency` and one column of `s`, a Component as a function of the
  frequency.
- `open_sol.photonic_circuit` builds on `RingModulator.mode_response`, `tabulated_transmission` and
  `fibre_transmission`: a change of these is a change there.
- The recursion of the ring is a `core.kernels.host_twin` kernel with one source for both forms: keep out what numba
  cannot type.

## Signals
- exp(+j omega t): extra optical path multiplies by exp(-j phi), a causal pole is 1 / (1 + j f / B), a positive
  frequency shift turns the envelope forwards.
- Every waveform is one period of a repeating pattern; filters, fibre, delays and the ring wrap around. New blocks keep
  this rule: no zero padding, no transient from rest.
- A record that does not close (laser phase noise, a turn-on) is wrong near symbol 0: `skip` symbols at both ends,
  counted after the delay.
- A response known up to a highest frequency is a `BandLimitedResponse`. `filtered` checks the band only when it gets
  that object itself: a product written as a lambda loses the check.
- Interference is averaged over the pattern as sent: a link with more memory needs a longer sequence, not more repeats.

## Noise
- Densities are one-sided. Each noise exists once: relative intensity noise is either drawn in the envelope
  (`continuous_wave`, a Langevin run of the laser) or a number given to `detect` / `draw_noise`, never both.
- The number is white over the receiver band and no ring or dispersion converts it; the drawn one is converted.
- `estimate_ber` knows only the noise of DetectedSignal: drawn laser noise acts on it as interference of that one
  record. Repeats of `draw_noise` share the envelope.
- Thresholds for `count_errors` come from `estimate_ber` (`.levels`), not from the record that is counted.

## Inputs from simulations (modulators)
- em_modes over a bias sweep gives n_eff_1 and loss_1 for `phase_section_from_modes`. `loss_1` is dB/cm: x 100 for the
  dB/m of this package.
- The capacitance and series resistance of a small-signal run enter as `first_order(1 / (2 pi R C))`.
- A ring takes the index change dn of a phase section as `shift` = -f dn / n_g through `voltage_table`.
- The table and the drive must share one voltage sign. The example multiphysics/silicon_pn_modulator counts
  reverse bias positive.

## Travelling-wave electrode (travelling_wave, line_extraction, rational)
- The response is referred to light at z = 0 and must stay that of the junction voltage averaged along the light. The
  optical delay belongs to the guide, not to it. An electrode faster than the light leads: its causality check gets the
  transit time as `advance`, its rational fit a `delay`.
- `transfer` is per source voltage (1/2 for a matched line), `response` is 1 at 0 Hz, `port_transfer` is per volt at the
  input. The drive of a section with `time_response()` is `dc_transfer` x the source waveform.
- Formulas use Z and Y per length, never Z_c: only so 0 Hz, G = 0 and a shorted end stay regular.
- `bandwidth` is relative to 0 Hz, not to a reference at 1 GHz.
- The electrode takes the pole of the junction from its `ShuntLoad.transfer`: no `first_order` of the same R C on the
  section as well. The load in the line and the laws of the section must come from the same bias.
- Extraction is quasi-TEM with the same conductor names in both physics, and the return must be the same metal in both.
  The outer boundary of magnetic_fields_ac is a perfect shield, that of electric_currents_ac an insulator: name the
  `ground` conductors unless every outer face is a ground.
- `line_from_parameters`: the grounds of the line_parameters model are the reference in both parts; `ground` only for
  lines used as a return.
- `em_modes` is no source for the line: it gives no impedance, and at microwave frequencies k0^2 is lost beside 1 / h^2
  of cells that resolve a skin depth. An index from elsewhere enters with its impedance through `line_from_wave`.
- A skin-effect R without its internal inductance R / omega is not causal, and its rational fit stays off by percents at
  any number of poles: mend the table, not the tolerance.

## Verilog-A export (verilog_a)
- It lives here because it writes photonic_link objects, which core may not import (`core.circuit_export`).
- The port voltage has the sign of the laws: a table with reverse bias positive wants the n contact on `p`, and a
  capacitance and leakage under that sign.
- One bandwidth limit once: series resistance and capacitance of the module, or `response` of the object.
- The evaluator `selftests_verilog_a.VerilogModule` is the only check of the text, so a new part writes only what it
  reads: current contributions, `V(node) <+` for outputs, ddt outside conditions.
- States are nodes scaled to the size of the light [sqrt(W)]: |a|^2 in joules would lie below the voltage tolerance of
  every simulator.
- `electrode_section_verilog_a` is the electrode seen from its input at one bias: source impedance outside, termination
  inside, the delay only a note in the header of the text.
- Assigned variables are lower-case names found by pattern in the lines: keep new ones out of `RESERVED_WORDS` (current,
  voltage, flow, small ... are words of the language or of disciplines.vams).

## Self-tests
- `check_link_*(checks)` take the SubChecks object itself and use circuit and laser as references.
