# open_sol/quantum — conventions & gotchas

Read the first two sections always, then the section of your file (`grep '^#'`). Root rules: `structure_conventions.md`.
Formulas, noise models and numerical limits are in the module headers.

## Units: they differ by module
- `gaussian`, `feedback`, `measures`: hbar = 1, H and every rate in rad/s. Rates are FWHM energy decay rates, amplitudes
  decay at half. Spectra take analysis frequencies f in Hz.
- Factories of `optomechanics`, `parametric`, `transducer` and `counter_propagating` take Hz (linewidth = kappa / 2 pi,
  g0 / 2 pi) and their result dicts report Hz, but the attributes of their objects (`kappa`, `couplings`, `detuning_*`,
  `gain_rate`) stay in rad/s.
- `levitated`: plain 1/s, as the literature quotes them, but filter bandwidths in rad/s.

## Signs and angles
- Fourier f(W) = int f(t) exp(+i W t) dt with a ~ exp(-i omega t): the unsymmetrised S(+Omega) ~ n + 1.
- Detuning Delta = omega_L - omega_c (negative = red); an optical mode enters as `add_frequency(mode, -Delta)`.
  'effective' counts from the pulled resonance, 'bare' from the cold one.
- Quadrature angles are modulo pi, returned in (-pi/2, pi/2]. Optomechanical ones count from the intracavity amplitude
  quadrature; `carrier_phases` maps output carriers into it.
- `angle` has three meanings: `squeezed_input(angle)` names the squeezed quadrature, `add_squeezing(angle)` the
  amplified one, `rotated_input` rotates a frame.
- `spectrum` and `output_spectrum` are two-sided per Hz (integral over all f = covariance), homodyne in units of the
  vacuum. One-sided are only `displacement_spectrum` 'one_sided' and `noise_budget`.

## Models and noise (gaussian, optomechanics)
- `GaussianSystem.model()` compiles a new LinearModel per call, and so do its `steady_covariance` and
  `conditional_covariance`: keep one LinearModel for repeated spectra, its eigendecomposition is cached.
- The default mechanical bath 'brownian' breaks the commutator identities, and `output_commutator_error` refuses it: use
  'lindblad' for such checks. Its even part is white, so S can go negative far from the line (|W| > (2 n + 1) Omega_m).
- Dissipative coupling (`MechanicalMode.linewidth_g0`) needs the change per channel, never the total, because a port and
  an absorption act differently. A formula written for H = 2 g X_a X_j alone (`sideband_rates`, the cooperativity) is
  wrong with it: use `dissipative_force_noise`.
- Resonant optomechanics (Delta = 0, g != 0) is exactly defective: round-off decides whether 'auto' takes the 'eigen' or
  the 'solve' path, and both are good to about 1e-10. No test may rely on the path there.
- "Reordering of (A, B) failed" of scipy's Riccati is a numerical limit of a high-Q mode beside a broad cavity, not an
  undetectable mode; a stable drift falls back to Newton-Kleinman (`gaussian` header).
- Occupation split: 'thermal' is the excess n_th of the baths only, their zero-point share counts in 'backaction'.
- `noise_budget` rebuilds a one-mode model: the other mechanical modes are left out, 'cross' is the remainder.
- The unstable middle root of a bistable 'bare' detuning is never offered; an unstable branch raises when built.

## Feedback (feedback, levitated)
- An optimal feedback damping reported to users is the minimum of the closed loop
  (`LevitatedAxis.optimal_feedback_damping`, `model.quantum_seam.feedback`), never the rotating-wave closed form. With a
  strong measurement (eta Gamma_rec ~ Omega / 4) that form passes Omega and means nothing; it stays a `_rwa` reference.
- The realised damping comes from the closed-loop eigenvalue: the phase of the readout and the filter take a share of
  the requested one.
- The filter state is scaled to a variance of O(1) (b_f = sqrt(omega_f)): keep that for a new filter, the accuracy of
  the Lyapunov solve depends on it.
- The detector loss enters as the input '<channel>_detector'.

## Light turned around by running waves (counter_propagating)
- b and b' are complex amplitudes of waves that run around a ring, not displacements: 'lindblad' baths only, and no
  formula of `optomechanics` holds (one pump gives each wave one sideband; no sign of the detuning cools both).
- `sidebands` rates are exact at any coupling (photons that only this wave feeds), `rate_damping` is first order.
- Waves coupled by an uneven rim (`uneven`): `mode_eigenvalue` cannot tell the two apart. `lines` gives what is seen,
  `wave_numbers` the frequency, damping and spring of the wave on an even rim (`even`), occupations come from the whole.
- `LinearModel.output_flux` counts photons (0 for vacuum); `output_spectrum` is symmetrised, 1/2 for vacuum.

## Heat of the absorbed light (photothermal)
- zeta (heat force / radiation pressure) is meant in exp(+j omega t) everywhere. `heat_in_phase` and `heat_delayed` are
  real numbers of a filter in time and need no conversion; only Z = conj(zeta) appears in exp(-i omega t) formulas.
- The heat follows the OUTPUT of the absorption channel, which is therefore one of its own, apart from the other losses,
  and has no entry in `LinearModel.outputs` (`used_up`). Taking the resonator field alone loses the noise of the
  absorption; adding it as independent noise loses its correlation with the light.
- The filter knows zeta at the wave's own frequency only. Its value at rest is meaningless: never use it for the steady
  heating or a static shift (`oscillation` takes `static` for that).
- `mode_results` has the keys of `OptomechanicalSystem.mode_results` (plain = weak coupling, _exact = from the drift),
  so that the seam reads both alike. It works with growing modes, whose occupations are nan.
- `oscillation` balances the first harmonic of one wave, exact in kappa / omega. With a Q below about 30 or far above
  the onset the higher harmonics of the wave change the amplitude by a few percent.

## Bath against the light (photon_bath)
- The table holds the occupation of all baths of the vibration together, optical damping and back-action taken out. A
  hot bath beside a cold one from the literature is folded into it first (module header), never added to `temperature`.
- The occupation is a count: at another frequency (loaded by a circuit) convert it again with `occupation_temperature`.

## Transducer (transducer)
- The vibration baths are 'lindblad' here, so that the output commutators hold; a Brownian bath would break them.
- C_m, C_0 and the given frequency belong to the modes with the electrode shorted. A resonator is tuned to
  `loaded_frequency` (the capacitor in series): the short or open frequency detunes it.
- Without any conversion the added noise is inf. `Transducer.connected` decides that from the structure, never a
  round-off efficiency.
- The signal is one sideband (laser + microwave frequency): with a blue laser the other one carries most of it and shows
  as `amplification_noise_*`, not as efficiency.
