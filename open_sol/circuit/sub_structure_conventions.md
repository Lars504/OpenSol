# open_sol/circuit — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the circuit package only; the formulas
live in each module's header comment (resonators: coupled-mode equation, geometries, closed forms, table conversions,
line fit; network: couplers, lines, channel elimination, continuation, time domain; envelope: NLS signs, solitons, the
Kerr mapping; pulse_propagation: the generalised pulse equation, where each sign comes from, the optics form, the
photon balance, pump and second harmonic; lugiato_lefever: the LLE, its normalisation, the literature mapping, closed
forms, integrator, Newton; interaction_picture: the shared Runge-Kutta step and its error estimates).

## Units
- rad/s for every frequency and rate, inputs and outputs alike (unlike quantum's Hz factories). An argument named
  `frequency` is Hz (a result table's column) and is converted once, at `KerrResonator.from_duffing`.
- |a|^2 = stored energy [J], |s|^2 = power [W]. Planar 2D tables (mass per m of depth) make energies, powers and drive
  rates per m (J/m, W/m) and Kerr per (J/m): nothing checks that per-depth and whole-body numbers are not mixed.
- kappa is the energy decay rate (= FWHM, as in quantum). The drive enters through kappa_in, which is kappa_e / 2 for
  the side and inline geometries: P_c and the |S|^2 depths depend on the geometry, so take it from the coupler of the
  solved structure, never assume 'reflection'.
- The drive rate R = kappa_in P [W] is the one drive variable shared by port drives and modal forces (R = F^2 / (8 m));
  a portless KerrResonator (kappa_e = 0) takes drive rates only.

## Signs and frames
- exp(+j omega t) throughout (mechanics frequency_response, EM frequency domain); quantum uses exp(-i omega t): a
  phase handed to open_sol.quantum is conjugated. Detuning Delta = omega - omega0 (drive minus cold resonance), the
  sign of quantum's Delta = omega_L - omega_c.
- Kerr K / X carry the frequency-shift sign (> 0 hardening), like duffing's backbone; the envelope's gamma carries the
  wavenumber sign (delta k = +gamma P, optics meaning), so gamma = -(frequency-sign gamma). `envelope.wavenumber_kerr`
  is the one conversion: a frequency-sign gamma (the mechanics' gamma_nls) never goes into `propagate` directly. Bright
  solitons need beta2 gamma < 0 (a hardening guide: beta2 > 0).
- Coupler phases (D = -j sqrt(kappa_e / 2) on an even bus) are a gauge of the mode amplitude: S-parameters and energies
  are gauge free, but complex mode amplitudes of a CircuitNetwork and of a KerrResonator differ by that phase.
- Time domain runs in the frame rotating at the carrier (KerrResonator: the drive frequency; network.integrate: its
  `omega`); outputs are envelopes in that frame.

## What raises
- ValueError: non-finite or negative rates, an unknown geometry / parity, powers for a portless mode, the onset of a
  linear mode, a channel joined twice, an undamped loop (cond(1 - T C_ii) > 1e12 at some omega), a dispersive line or a
  delay below dt in the time domain, |S|^2 fits that need a regime or complex data, a fitted kappa_e outside [0,
  kappa], an S21 with negative group delay, beta2 gamma >= 0 for a soliton.
- ValueError unless the function's `model_check=ModelCheck('warning')` (default core.model_check.SCRIPT_STRICT)
  overrides it: gain (a line transmission > 1, attenuation, loss or alpha < 0), solve frequencies outside a tabulated
  component (its end value held), an RK4 dt beyond the stability bound.
- RuntimeError: Newton or the continuation corrector not converging, the arclength step below min_step, max_points
  reached, a sweep point that does not settle (it sits on a fold).
- Not raised but marked: NaN fold powers / detunings outside the bistable side, NaN middle roots where one real root
  exists, 'stable' None for networks with delay lines (a delay equation: integrate in time to decide).

## Numerics
- Root classification takes |Im u| <= 1e-7 (1 + |u|) as real: root counting locates folds to ~1e-14 of the parameter,
  but the double roots at a fold are themselves only ~1e-8 accurate (eigenvalues of a double root). Compare energies
  away from folds, or take fold states from the continuation.
- Continuation works in scaled units (amplitudes / the largest linear response over the range, residual / the largest
  |B s|, mu in [0, 1]); max_step is in those units. Frequency continuation with delay lines takes dR/domega by central
  differences (1e-6 of the span); without lines it is exact.
- KerrResonator.sweep / integrate vectorise a batch of independent runs; network.integrate is a Python RK4 loop (tens
  of us per step): long nonlinear runs of large networks belong to the steady-state / continuation paths.
- The delayed history is linearly interpolated at the RK4 stage times (second order in dt; a constant steady state is
  exact, so time-domain vs frequency-domain checks compare settled states).

## Stage inputs (result columns of the mechanics features)
- duffing_coefficients rows (frequency [Hz], modal_mass, backbone_coefficient; quality_factor) ->
  `KerrResonator.from_duffing`; kerr_coefficients (kerr_coefficient [1/m^2], peak-1-m modes, self or cross ->
  `kerr_from_coefficient`; shift_per_energy [rad/s per J] = K directly); damped modes' Q -> `decay_rate`.
- A waveguide_port feature's S table (frequency_response: one complex S per (port:mode) channel pair) ->
  `fit_resonance` (omega0, kappa_i, kappa_e of a coupler) and `line_from_s21` (a guide section).
- band_dispersion (group_velocity [m/s], gvd_beta2 [s^2/m], phase velocity) -> `guide_line`, `propagate`;
  `beta2_from_curvature` for a band given as d^2omega/dk^2; `attenuation_from_quality` for alpha.
- kerr_coefficients of travelling modes: gamma_nls [1/(W m)] is already this package's wavenumber-sign gamma (delta k
  = +gamma P; hardening gives gamma < 0): pass it to `propagate` / the soliton numbers unchanged, never through
  `wavenumber_kerr(frequency_gamma=)` (that would flip it); shift_per_energy [rad/s per (J/m)] of a cell goes through
  `wavenumber_kerr(shift_per_line_energy=)`. Cross rows (partner j != i) give the cross-phase gamma of channel i per
  power of channel j. Resonator rows: shift_per_energy [rad/s per J] is K (self) or K_ij (cross) directly and already
  counts model mirror planes (energy_coefficient x 2 per plane); kerr_from_coefficient with modal_mass would not.

## Short pulses (`pulse_propagation`, scripts only)
- `envelope.propagate` stays the plain split step (beta2, gamma, alpha; fixed steps). `NonlinearGuide.propagate` adds
  the rest; with shock_time 0 and the same three numbers it solves the same equation. shock_time None means 1 / omega0:
  self-steepening is on by default. No model file or GUI feature reaches either; `photonic_link.fibre` has its own
  split step with beta3.
- Lines of the spectrum are at omega0 + Omega (true frequency) here and in the optics form alike; only phases are
  conjugated. Literature values of beta_k, gamma, tau_shock and f_R go in unchanged, but in SI (1 ps^k/km = 10^(-12 k -
  3) s^k/m).
- `march` uses two error estimates. The embedded one alone is blind to a drive that turns against its line (dispersive
  waves, an undepleted pump): never drop `turning_error` from a solver without a cap on the step. The comb solver does
  without it: keep its max_step small where lines with a large D_int matter.
- `_PulseDrive` appends the loss rates of every call; the accepted step owns the last four. A solver that calls the
  drive in between breaks the photon balance.
- The edge checks run at every accepted step and raise in the middle of a run: a pulse seeded with noise needs its
  noise at the edges below EDGE_SHARE of the energy, or a larger band_edge / time_edge.
- A callable dispersion may carry `offset_band` (tabulated_wavenumber does): light outside it is refused.

## Lugiato-Lefever combs (`lugiato_lefever`)
- One sign rule with the rest of the package: exp(+j omega t), Delta = omega_p - omega0, K frequency sign (n2 > 0
  optics: K < 0; `kerr_from_nonlinear_index` / `_gamma` / `_photon_coefficient` return it). The normalised zeta = sign(K)
  Delta / (kappa / 2) is resonators' d, so zeta > 0 is the soliton side for either sign; the normalised psi_mu is the
  complex conjugate of the literature's (Herr / Chembo form) at the same mu: line powers carry over, phases conjugate.
  D_int itself has no sign convention (a frequency); bright solitons need K D2 < 0.
- The pump enters line 0 through kappa_e ('travelling' geometry: kappa_in = kappa_e, not kappa_e / 2); kappa includes
  kappa_drop. Cross-checks against KerrResonator use kappa_i + kappa_drop as its kappa_i.
- Spectra are in FFT order everywhere (inputs and outputs, `fft_mode_numbers`; fftshift only for plots). A D_int table
  handed to MicroringComb must be exactly the FFT grid of N lines (any order: it is reordered), with D_int(0) = 0: a
  wider mode-solver table is cut to that window by the caller, a shifted pumped mode goes into the detuning. Avoided
  crossings exist only as D_int entries; odd D_int (D3, crossings) or Raman / shock make steady states drift: Newton
  then solves for the frame velocity (line spacing D1 - v kappa / 2), and the comb lines of a drifting state need it.
- Newton is dense (2N + 1 unknowns, one LU per iteration, eig for stability): N up to ~2000 (~1000 with stability).
  Longer combs: time integration. A uniform state is solved with moving=False (the pin needs a non-uniform state);
  `soliton` tries both phase signs of the sech guess and keeps the stable one, so a 'stable' False result means
  neither converged soliton was stable (breathers: integrate in time).
- Thermal: Newton and `homogeneous` take the equilibrium shift (G acts as extra Kerr K + G), `stability` freezes it
  (fast stability only), the integrator relaxes it with E held at the step start; thermal_time inf freezes it in time
  but not in Newton. The MI closed forms ignore thermal (their zeta is the effective detuning).
- The integrator holds the detuning (sweep at the step midpoint, thermal at the step start) inside the exact linear
  step: second order in the sweep rate, which the error estimate does not see; keep d zeta / d tau << 1 (a soliton-step
  sweep at 1e-3 .. 1e-2 is fine) or cap max_step. Raman and shock act on the circular round trip (h_R must decay
  within 2 pi / D1; h_R and the silica data are `core.raman`, shared with physics/nlfd); shock factors
  1 + tau_s mu D1 must stay > 0 on the grid (raises).

## Self-tests
- `circuit.selftests` holds `check_circuit_*(add)`, `circuit.selftests_lle` the `check_circuit_lle_*(add)` of the comb
  solver and `circuit.selftests_pulses` those of pulse_propagation (both reuse `_close` / `_raises` of
  `circuit.selftests`); the SelfTestCases (circuit_bistability / network / envelope / pulse_propagation /
  second_harmonic_pulses / lle_steady / lle_dynamics) live in `model.selftests_analytic`. The selftests module imports
  model.selftest_helpers at module level and physics.mechanics.duffing inside its check (the Duffing cross-check against
  the solid's own formulas): contracts circuit_pure / circuit_module_level skip selftests modules; the rest of the
  package imports neither. Tolerances and their reasons: constants at the top of `selftests.py` / `selftests_lle.py`.

## S-parameter circuits (`sparameter_network`)
- Separate from network.py's coupled-mode resonators: components are S matrices (core.sparameters convention,
  exp(+j omega t), frequencies in Hz, not rad/s), solved by the connection formula of the module header. core.circuit
  (SPICE MNA) was not reused: its elements are voltages / currents, not travelling waves.
- Every port of every instance is connected once or exposed once (a loose port raises: terminate it with
  `termination()`); 'power' and 'power_wave' components never mix; connected 'power_wave' ports share their reference.
- Tabulated data (Touchstone files, solver results) are interpolated, never extrapolated (FREQUENCY_MATCH_RTOL of the
  top frequency), and must be complete (a port sweep first). 'polar' interpolation assumes the table samples each
  entry's phase finer than pi per step; nothing can detect an aliased phase.
- Signals in time through a solved circuit: `open_sol.photonic_link.apply_transmission` (feed-forward; resonances and
  reflections belong inside the circuit handed to it), or `open_sol.photonic_circuit` with modulators inside the
  reflections. That package uses `solve_waves` (waves on every connection; 1-norm condition test, cheaper than `solve`'s
  over thousands of lines); both go through `_solved`, in blocks of `_CHUNK_BYTES`.
- A nested `Circuit.component()` re-solves its netlist at every evaluation (and follows later netlist edits); its
  external names must be dot-free. Its evaluate hands S back in the caller's frequency order (`solve` sorts).
- Ring compact models are circuits of couplers and guides (no closed-form code to drift from the solver); the closed
  forms live only in the self-tests. Coupler gauge: cross = -j kappa; partial reflector: real r, t = -j |t|.
- Self-tests `selftests_sparameter_network` (`check_sparameter_format`, `check_sparameter_circuits`), cases
  sparameter_format / circuit_sparameter_network in model.selftests_analytic (`_circuit_check(name, module)`).
