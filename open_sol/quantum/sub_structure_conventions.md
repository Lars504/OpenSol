# open_sol/quantum — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the quantum package only; the formulas
live in each module's header comment.

## Units
- `gaussian` / `feedback` / `measures`: hbar = 1, H and every rate in rad/s (energy / angular rates: kappa, Gamma_m
  are FWHM energy decay rates; amplitudes decay at half). Spectra take analysis frequencies f [Hz] (W = 2 pi f).
- `optomechanics` / `parametric` factories take Hz (mechanical frequency, linewidth = kappa / 2 pi, g0 / 2 pi,
  detunings, gains, Kerr shift per photon) and their result dicts report rates, couplings and shifts in Hz (angular /
  2 pi); object attributes (`kappa`, `couplings`, `detuning_*`, `gain_rate`) stay rad/s.
- `levitated`: plain 1/s (Gamma_gas, Gamma_rec [quanta/s], feedback damping), as the literature quotes them; filter
  bandwidths rad/s.

## Frames, signs, angles
- Detuning Delta = omega_L - omega_c (negative = red); an optical mode enters as `add_frequency(mode, -Delta)`.
  Optomechanics 'effective' detuning is from the pulled resonance (static pull s n), 'bare' from the cold one.
- Dissipative optomechanics (`MechanicalMode.linewidth_g0` {channel: d kappa_k / dx x_zpf / 2 pi}): needs the change per
  channel, never the total (a port and an absorption act differently), and all rates at the displaced point
  ('effective' only). L_k then holds X_j and H extra X_a X_j, P_a X_j, X_j X_l terms (header): a new formula written for
  H = 2 g X_a X_j alone (`sideband_rates`, the cooperativity) is wrong with it; use `dissipative_force_noise`.
- Quadrature X_t = X cos t + P sin t; angles modulo pi, returned in (-pi/2, pi/2]. Optomechanical angles are measured
  from the intracavity amplitude quadrature (pi/2 = phase quadrature); `carrier_phases` maps output carriers into it.
- Three angle meanings: `squeezed_input(angle)` names the squeezed quadrature, `add_squeezing(angle)` the amplified
  one (DPO: 0 amplified, pi/2 squeezed), `rotated_input` rotates a frame. Kerr squeezes at pi/4 at detuning K n.
- Fourier f(W) = int f(t) exp(+i W t) dt with a ~ exp(-i omega t): unsymmetrised S(+Omega) ~ n + 1.

## Spectra
- `spectrum` / `output_spectrum`: two-sided per Hz (int over all f = covariance); homodyne in SNU (vacuum 1). One-sided
  = S(+f) + S(-f): `displacement_spectrum` 'one_sided' and `noise_budget` [m^2/Hz]; its 'positive' / 'negative' series
  are the two-sided unsymmetrised sidebands.
- Brownian bath (default mechanical bath): damping on P only, Ohmic odd part W / (2 Omega_m) exact, even part white at
  n_th(Omega_m): right near the lines, can go negative for |W| > (2 n_th + 1) Omega_m. It breaks the commutator
  identities: `output_commutator_error` refuses it (use bath 'lindblad' for such checks).
- Occupation split: 'thermal' = the baths' excess n_th only; the baths' zero-point share counts in 'backaction'.
- `noise_budget` rebuilds a one-mode model: the other mechanical modes are left out; 'cross' is the remainder.

## What raises
- `UnstableSystemError` (a ValueError) at or above a threshold and for an undamped mode in `steady_covariance` /
  spectra; the factories (`optomechanics`, `LightSource`) check stability when built. `conditional_covariance` needs
  only detectability (a free measured oscillator works). Lyapunov / Riccati residual > 1e-8: RuntimeError, unless
  `LinearModel.model_check` (default STRICT; set it on the model, with_feedback hands it on) overrides a finite one.
- scipy's Schur Riccati cannot split Hamiltonian pairs whose damping is ~1e-8 of the largest rate (a high-Q mode
  beside a broad cavity: "Reordering of (A, B) failed ... very ill-conditioned"). It is a numerical limit, not an
  undetectable mode: a stable drift falls back to Newton-Kleinman (`gaussian` header). Only an unstable / undamped
  drift whose Schur solve fails still raises (that is the unseen-free-mode case).
- `method='eigen'` is refused when cond(U) > 1e6 (defective drift, exceptional points); 'auto' then solves per W.
  Resonant optomechanics (Delta = 0, g != 0) is exactly defective at -kappa / 2 (chain X_a -> x -> P_a): its cond(U)
  lands near the limit from round-off, so either path may run there (both ~1e-10).
- The 'bare' bistable middle root is never offered; a branch with an unstable linearisation raises.

## Models
- `GaussianSystem.model()` compiles a new LinearModel per call, as do its `steady_covariance` /
  `conditional_covariance` conveniences: keep one LinearModel for repeated spectra (its eigendecomposition is cached).
  LinearModel is immutable (`with_feedback` returns a new one); OptomechanicalSystem / LightSource cache `covariance`.
- Inputs order: channels as added, then Brownian baths; `inputs={name: covariance or None}` keeps only those inputs.

## Feedback
- `cold_damping` reads the transduction h at Omega_m (1 + 1e-6) (finite for an undamped open loop), uses it as a
  signed real and warns (RuntimeWarning and the result's 'warnings') at a readout phase > 60 degrees, refusing only a
  quadrature without the motion (|h| at round-off of the orthogonal one); a phase phi leaves damping Gamma_fb
  (cos phi - e sin phi), e = Omega_m / omega_f (default omega_f = 30 Omega_m). The realised damping comes from the closed-loop eigenvalue.
- An optimal feedback damping reported to users is the closed loop's minimum (`LevitatedAxis.optimal_feedback_damping`,
  `model.quantum_seam.feedback`), never the rotating-wave closed form alone: with a strong measurement (eta Gamma_rec
  ~ Omega / 4, a backward-detected levitated z axis) that form passes Omega and means nothing; it stays a `_rwa`
  reference.
- The filter state is scaled to O(1) variance (b_f = sqrt(omega_f)); keep that when adding filters (Lyapunov
  accuracy). The detector loss enters as input '<channel>_detector'.

## Transducer (`transducer.py`; circuit formulas and signs in its header)
- Everything outside is Hz, as in `optomechanics`. The vibration baths are 'lindblad' (rotating wave) here, so the
  output commutators hold; a Brownian bath would break them.
- C_m, C_0 and the tuned frequency belong to the modes with the electrode SHORTED (0 V). The total capacitance includes
  C_0 and is at least C_0. A resonator raises the vibration to `loaded_frequency` (the capacitor in series), which is
  what it is tuned to; feeding the short or open frequency detunes it.
- Added noise is referred to the input and counts everything but the vacuum of the signal itself; without any
  conversion it is inf, decided by the structure (`Transducer.connected`), never by a round-off efficiency.
- The signal is one sideband of the laser (laser + microwave frequency): with a blue laser the opposite sideband
  carries most of it and shows as `amplification_noise_*`, not as efficiency.

## Self-tests
- `selftests_transducer.check_quantum_transducer(add)`: case quantum_transducer, loaded like the ones below.
- `quantum.selftests` holds `check_quantum_*(add)`; the SelfTestCases (quantum_gaussian / optomechanics /
  dissipative_coupling / squeezing / feedback) live in `model.selftests_analytic` (quantum imports no model).
  Tolerances and their reasons: constants at the top of `selftests.py`.
