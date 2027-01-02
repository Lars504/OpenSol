# open_sol/circuit — conventions & gotchas

Read the first two sections always, then the section of your file (`grep '^#'`). Root rules: `structure_conventions.md`.
Equations, sources of the signs, normalisations and schemes are in the module headers.

## Units
- rad/s for every frequency and rate. Exceptions in Hz: an argument named `frequency` (the column of a result table,
  converted once in `KerrResonator.from_duffing / from_resonance_row`) and all of `sparameter_network`.
- |a|^2 = stored energy [J], |s|^2 = power [W]. Planar 2D tables give energies, powers and drive rates per m and Kerr
  per (J/m): nothing checks that per-depth and whole-body numbers are not mixed.
- kappa is the energy decay rate (FWHM). The drive enters through kappa_in, which is kappa_e / 2 for the side and inline
  geometries: take it from the coupler of the solved structure, never assume 'reflection'. Two unequal ports are
  'two_port' (kappa_e in, kappa_out out); its kappa has three terms, so read `kappa`, never kappa_i + kappa_e.
- The drive rate R = kappa_in P [W] is shared by port drives and modal forces (R = F^2 / (8 m)); a portless
  KerrResonator takes drive rates only.

## Signs and frames
- exp(+j omega t) throughout; open_sol.quantum uses exp(-i omega t): conjugate a phase handed to it. Detuning Delta =
  omega - omega0, the sign of quantum's.
- Kerr K and X carry the sign of the frequency shift (> 0 hardening), the gamma of the envelope that of the wavenumber
  (delta k = +gamma P): they are opposite. `envelope.wavenumber_kerr` is the one conversion: a gamma with the
  frequency sign never goes into `propagate` directly.
- Only the couplers of modes (add_port, add_bus) obey time reversal (input coupling D^T). Junctions may be one-way: code
  on a CircuitNetwork never takes S, C or the matrices after an elimination as symmetric.
- Coupler phases are a gauge: S-parameters and energies are free of it, but complex mode amplitudes of a CircuitNetwork
  and of a KerrResonator differ by that phase.
- The time domain runs in the frame rotating at the carrier, and outputs are envelopes in it.

## Inputs from mechanics results
- Rows of the membrane's resonance_table, of duffing_coefficients and kerr_coefficients ->
  `KerrResonator.from_resonance_row`, which finds the columns by name (`_AMPLITUDE_COLUMNS`, `LOSS_PREFIX`): a renamed
  column is an edit there. It never guesses which part of omega0 / Q goes into a port.
- A frequency_response S table of a waveguide_port ->
  `fit_resonance`, `line_from_s21`; band_dispersion -> `guide_line`, `propagate`.
- kerr_coefficients of travelling modes: `gamma_nls` already has the wavenumber sign. Pass it to `propagate` and the
  soliton numbers unchanged: `wavenumber_kerr(frequency_gamma=)` would flip it. `shift_per_energy` of a cell goes
  through `wavenumber_kerr(shift_per_line_energy=)`.
- kerr_coefficients of resonators: `shift_per_energy` is K (self) or K_ij (cross) and already counts model mirror
  planes; `kerr_from_coefficient` with modal_mass does not.
- Cross rows (partner j != i) give the cross-phase gamma of channel i per power of channel j.

## Resonators and networks (resonators, resonator_dynamics, network, network_dynamics)
- Overrides go through `model_check`: gain, frequencies outside a tabulated component, an RK4 step beyond the stability
  bound. Not raised but marked: NaN fold values and middle roots where they do not exist, 'stable' None for a network
  with delays (integrate in time to decide); with direct joins only it is given.
- Compare energies away from folds, or take fold states from the continuation: a double root is only good to about 1e-8,
  although root counting places the fold itself to 1e-14.
- `max_step` of the continuation is in scaled units (amplitude over the largest linear response, mu in [0, 1]).
- `KerrResonator.fano_phase` turns the whole lossless background (`_background`), never the resonance term alone: that
  would break power conservation. It leaves kappa_in alone, so steady states and folds do not know it. A new geometry
  with two ports takes its background from the same matrix (module header).
- `KerrResonator.sweep` and `integrate` vectorise independent runs, `CircuitNetwork.integrate` too (30 us per step of
  one run; of thousands 0.3 to 0.5 us per step and run with 3 modes, 1 to 4 us with 10).
- Every loss of a network carries its noise: a new lossy or one-way element enters `network_dynamics._Setup._densities`,
  checked by S_aa = M + M^dag at one temperature (selftest circuit_network), which needs no statistics.
- A diode is a junction (`isolator`), not an option of a line. Junction matrices live in sparameter_network only.
- Matrix functions of a network never go through eigenvectors: a one-way chain of equal modes is defective.
- `state_loss` takes a lost run out; the share of `end_states` after `integrate(settle=)` counts runs that came back
  as kept, so it is the smaller one (0.19 against 0.25 in the case of the self-test).
- `KerrResonator.evolve` and `state_loss` take the exponential step of `resonator_dynamics._etdrk4`, shared with
  networks; `KerrResonator.integrate` and `sweep` stay plain RK4. Their thermal kicks have the variance k_B T
  tanh(kappa h / 2), not kappa k_B T h / 2: only that is exact at any step h, so a change of the splitting needs a new
  variance.
- Thermal noise is classical, <|b|^2> = k_B T, refused above hbar omega0 = k_B T; quantum noise is open_sol.quantum's.
- The delayed history is interpolated linearly between half steps (second order in dt, first order after a jump of the
  drive; exact for a constant state): checks against the frequency domain compare settled states.

## Pulses (envelope, pulse_propagation, interaction_picture)
- `envelope.propagate` stays the plain split step. `NonlinearGuide.propagate` adds the rest and solves the same equation
  with shock_time 0; shock_time None means 1 / omega0, so self-steepening is on by default.
- `photonic_link.fibre` has its own split step with beta3. No model file or GUI feature reaches any of the three.
- Literature values of beta_k, gamma, the shock time and f_R go in with their signs, but in SI (1 ps^k/km = 10^(-12 k -
  3) s^k/m). Lines of the spectrum are at the true frequency omega0 + Omega.
- The embedded error estimate alone is blind to a drive that turns against its line (dispersive waves, an undepleted
  pump): never drop `turning_error` from a solver without a cap on the step. The comb solver does without it: keep its
  max_step small where lines with a large D_int matter.
- `_PulseDrive` appends the loss rates of every call and the accepted step owns the last four: a call in between breaks
  the photon balance.
- The edge checks run at every accepted step: a pulse seeded with noise needs its noise at the edges below EDGE_SHARE of
  the energy.

## Lugiato-Lefever combs (lugiato_lefever)
- K has the frequency sign, so K < 0 for n2 > 0 optics, and zeta > 0 is the soliton side for either sign. psi_mu is the
  complex conjugate of the literature's: line powers carry over, phases conjugate.
- The pump enters through kappa_in = kappa_e ('travelling'), not kappa_e / 2, and kappa includes kappa_drop: a
  cross-check against KerrResonator uses kappa_i + kappa_drop as its kappa_i.
- Spectra are in FFT order everywhere; fftshift only for plots. The D_int table must be exactly the grid of N lines with
  D_int(0) = 0: the caller cuts a wider one, and a shifted pumped mode goes into the detuning.
- With odd D_int, Raman or shock the steady state drifts: the line spacing is then D1 - v kappa / 2, not D1.
- Newton is dense: N up to about 2000, 1000 with stability. Beyond that integrate in time.
- A 'stable' False from `soliton` means that neither phase sign of the guess gave a stable one (breathers: integrate in
  time).
- Thermal shift: Newton and `homogeneous` take the equilibrium, `stability` freezes it, the integrator relaxes it;
  thermal_time inf freezes it in time but not in Newton. The closed forms of the instability ignore it.
- The error estimate does not see the sweep rate, because the detuning is held inside the linear step: keep d zeta / d
  tau << 1 or cap max_step.
- Raman and shock act on the circular round trip, so h_R must decay within 2 pi / D1. The response is `core.raman`,
  shared with physics/nlfd.

## S-parameter circuits (sparameter_network)
- Components are S matrices of core.sparameters, separate from the coupled modes of `network`. core.circuit (SPICE) was
  not reused: its elements are voltages and currents, not waves.
- 'polar' interpolation assumes that the table samples each phase finer than pi per step: nothing can detect an aliased
  phase.
- Signals in time: `photonic_link.apply_transmission` is feed-forward, so resonances and reflections belong inside the
  circuit handed to it; `open_sol.photonic_circuit` has modulators inside the reflections and uses `solve_waves`.
- A nested `Circuit.component()` solves its netlist again at every evaluation and follows later edits of it.
- Compact ring models are circuits of couplers and guides, and the closed forms live only in the self-tests: no second
  model that could drift from the solver.
- `Component.matrix` is set only where S is the same at every frequency, `band` only for data: CircuitNetwork reads
  both.
- Coupler gauge: cross = -j kappa; partial reflector: real r, t = -j |t|.
