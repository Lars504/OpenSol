"""Self-test checks of the quantum package (CPU, no model run) against closed forms: linear open systems (damped cavity,
Lindblad and Brownian oscillators, eigen vs solve spectra, FDT weights, measures), optomechanics (sideband cooling,
ponderomotive squeezing, noise budget, bistable steady state; dissipative coupling), squeezing (DPO, two-mode, Kerr,
loss, sensing) and measurement / feedback (conditional Riccati states, static and cold-damping feedback, levitated
closed forms). The SelfTestCases that run them live in model.selftests_analytic, which passes its SubChecks.add
(quantum imports no model)."""
import math
import warnings

import numpy as np

from ..core.constants import C0, HBAR, K_B

_TWO_PI = 2.0 * math.pi
_TINY = 1e-300
_OPTICAL_FREQUENCY = 193.4e12   # Hz (1550 nm)
# Tolerances (relative errors unless named otherwise) and why:
_ROUND_OFF = 1e-12     # identities exact in exact arithmetic on O(1) numbers (vacuum in = vacuum out, commutators)
_EXACT = 1e-9          # exact closed forms through eig / Lyapunov solves: eps x largest rate / smallest damping < 1e-11
_RICCATI = 1e-7        # Schur Riccati solutions vs closed forms: eps x Omega / conditional bandwidth (~1e4) and margin
_METHODS = 1e-8        # eigen path vs batched solve: both eps x condition (cond(U), |A| / damping <~ 1e6)
_JACOBIAN = 1e-7       # drift vs central differences: (gamma step / kappa)^2 ~ 1e-10, round-off / step ~ 1e-12
_SIDEBAND = 1e-3       # weak-coupling cooling vs exact: 4 g^2 / kappa^2, Gamma_eff / kappa, Gamma / Omega: ~2e-4
_COLD_DAMPING = 1e-2   # filter loop vs rotating-wave n + 1/2: Gamma omega_f / Omega^2 + e^2 + Gamma / Omega ~ 4e-3
_LOOP_DAMPING = 3e-3   # closed-loop damping vs its first-order value: Gamma_fb / Omega, h(W) across the line <~ 1e-3
_RWA = 1e-4            # conditional occupation vs rotating-wave form: Gamma / Omega, (bandwidth / Omega)^2 < 1e-6
_PHASE = 1e-5          # readout phase read at Omega (1 + 1e-6) vs atan(2 Omega / kappa): ~1e-6
_PIXELS = 1e-3         # split detector on 400 midpoint pixels vs 2 / pi: midpoint rule at the split ~ (h / w)^2 / 12


# ---- helpers ----
def _max_relative(value, expected):
    """max |value - expected| / |expected| (NaN propagates)."""
    value = np.asarray(value, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(np.max(np.abs(value - expected) / np.maximum(np.abs(expected), _TINY)))


def _scalar(value):
    return float(value) if np.ndim(value) == 0 else None


def _close(add, name, value, expected, tolerance, **details):
    """Pass when the largest relative error is finite and <= tolerance."""
    error = _max_relative(value, expected)
    add(name, math.isfinite(error) and error <= tolerance, value=_scalar(value), expected=_scalar(expected),
        error=error, tolerance=tolerance, **details)


def _small(add, name, error, tolerance, **details):
    """Pass when a (normalised) error is finite and <= tolerance."""
    error = float(error)
    add(name, math.isfinite(error) and error <= tolerance, error=error, tolerance=tolerance, **details)


def _raises(add, name, function, exceptions=ValueError):
    """Pass when function() raises one of `exceptions` (anything else propagates: a loud case error)."""
    try:
        function()
    except exceptions as exc:
        add(name, True, message=str(exc))
        return
    add(name, False, message='nothing raised')


def _physical(add, name, covariance):
    """Pass when gaussian.physical_check accepts the covariance (smallest symplectic eigenvalue >= 1/2 within 1e-9)."""
    from .gaussian import physical_check
    try:
        value = physical_check(covariance)
    except ValueError as exc:
        add(name, False, message=str(exc))
        return
    add(name, True, value=value)


def _drive_power(linewidth, port_linewidth, detuning, photons, pull):
    """Power [W] putting `photons` into the cavity at the 'effective' detuning [Hz] (inverse of the steady state)."""
    kappa, kappa_in, delta = _TWO_PI * linewidth, _TWO_PI * port_linewidth, _TWO_PI * detuning
    omega_laser = _TWO_PI * _OPTICAL_FREQUENCY + delta - pull * photons
    return photons * HBAR * omega_laser * (delta * delta + 0.25 * kappa * kappa) / kappa_in


# ---- closed forms ----
def _lindblad_spectrum(omegas, omega, gamma, n):
    """Unsymmetrised S_XX(W) of an oscillator with a rotating-wave thermal bath: (gamma / 2) [(n + 1) / (gamma^2 / 4 +
    (W - Omega)^2) + n / (gamma^2 / 4 + (W + Omega)^2)] (S(+Omega) ~ n + 1)."""
    quarter = 0.25 * gamma * gamma
    return 0.5 * gamma * ((n + 1.0) / (quarter + (omegas - omega) ** 2) + n / (quarter + (omegas + omega) ** 2))


def _brownian_spectrum(omegas, omega, gamma, n):
    """Unsymmetrised S_XX(W) of a Brownian oscillator: |chi|^2 2 gamma (n + 1/2 + W / (2 Omega)), chi = Omega / (Omega^2
    - W^2 - i W gamma)."""
    return (2.0 * gamma * omega * omega * (n + 0.5 + omegas / (2.0 * omega))
            / ((omega * omega - omegas * omegas) ** 2 + (omegas * gamma) ** 2))


def _ponderomotive_terms(omegas, g, kappa, omega, gamma, n):
    """(K, T) of the single-port Delta = 0 output with a Brownian mirror: K = (16 g^2 / kappa) chi / (1 + 4 W^2 /
    kappa^2), T = (64 g^2 gamma (n + 1/2) / kappa) |chi|^2 / (1 + 4 W^2 / kappa^2)."""
    chi = omega / (omega * omega - omegas * omegas - 1j * omegas * gamma)
    lorentz = 1.0 + (2.0 * omegas / kappa) ** 2
    heating = (64.0 * g * g * gamma * (n + 0.5) / kappa) * np.abs(chi) ** 2 / lorentz
    return (16.0 * g * g / kappa) * chi / lorentz, heating


def _ponderomotive_spectrum(omegas, angle, g, kappa, omega, gamma, n):
    """Homodyne noise [SNU] at quadrature angle: 1 + sin(2 angle) Re K + sin^2(angle) (|K|^2 + T) (exact)."""
    k, t = _ponderomotive_terms(omegas, g, kappa, omega, gamma, n)
    return 1.0 + math.sin(2.0 * angle) * k.real + math.sin(angle) ** 2 * (np.abs(k) ** 2 + t)


def _ponderomotive_minimum(omegas, g, kappa, omega, gamma, n):
    """Minimum over the angle: 1 + Q / 2 - sqrt(Re(K)^2 + Q^2 / 4), Q = |K|^2 + T."""
    k, t = _ponderomotive_terms(omegas, g, kappa, omega, gamma, n)
    q = np.abs(k) ** 2 + t
    return 1.0 + 0.5 * q - np.sqrt(k.real ** 2 + 0.25 * q * q)


def _cavity_conditional(kappa_1, kappa_2, n, eta):
    """(V_xx, V_pp) of a resonant cavity whose port-1 X output is homodyned (efficiency eta), port 2 thermal n: 2 eta
    kappa_1 v^2 + (kappa - 2 eta kappa_1) v + eta kappa_1 / 2 - d = 0, d = kappa_1 / 2 + kappa_2 (n + 1/2); V_pp =
    d / kappa."""
    kappa = kappa_1 + kappa_2
    d = 0.5 * kappa_1 + kappa_2 * (n + 0.5)
    a, b, c = 2.0 * eta * kappa_1, kappa - 2.0 * eta * kappa_1, 0.5 * eta * kappa_1 - d
    return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a), d / kappa


def _free_conditional(omega, k, k2, eta):
    """Conditional covariance of a free oscillator (dX = Omega P, force noise D_pp = k + k2) whose X is measured at c^2
    = 4 eta k: y = (-Omega + sqrt(Omega^2 + c^2 D)) / c^2 = D / (Omega + sqrt(Omega^2 + c^2 D)) (the second form: no
    cancellation when c^2 D << Omega^2), x = sqrt(2 Omega y) / c, z = x + c^2 x y / Omega."""
    c2 = 4.0 * eta * k
    y = (k + k2) / (omega + math.sqrt(omega * omega + c2 * (k + k2)))
    x = math.sqrt(2.0 * omega * y / c2)
    return np.array([[x, y], [y, x + c2 * x * y / omega]])


def _static_feedback_occupation(omega, gamma_m, n_thermal, k, gamma_fb, eta):
    """Occupation of a Brownian oscillator whose P is measured (L = sqrt(k) P, efficiency eta) and fed back as a force
    -Gamma_fb P_estimate: n = ((D_x + D_p) / G + G D_x / (2 Omega^2) - 1) / 2, G = Gamma_m + Gamma_fb, D_x = k, D_p =
    Gamma_m (2 n_th + 1) + Gamma_fb^2 / (4 eta k)."""
    total = gamma_m + gamma_fb
    d_x = k
    d_p = gamma_m * (2.0 * n_thermal + 1.0) + gamma_fb * gamma_fb / (4.0 * eta * k)
    return 0.5 * ((d_x + d_p) / total + total * d_x / (2.0 * omega * omega) - 1.0)


# ---- checks ----
def check_quantum_gaussian(add):
    """Linear-system core and measures; fill the sub-checks through add(name, passed, **details)."""
    from .gaussian import (GaussianSystem, UnstableSystemError, input_covariance, physical_check, squeezed_input,
                           thermal_input)
    from .measures import (fdt_energy, fdt_prefactor, fdt_sideband_prefactors, logarithmic_negativity, occupation,
                           purity, symplectic_eigenvalues, thermal_occupation, variance_extremes)

    # a detuned two-port cavity: vacuum in, vacuum out; thermal inputs; commutators
    kappa_in, kappa_loss, delta = _TWO_PI * 0.7e6, _TWO_PI * 0.3e6, _TWO_PI * 0.4e6
    frequencies = np.linspace(-3e6, 3e6, 31)
    cavity = GaussianSystem('a')
    cavity.add_frequency('a', -delta)
    cavity.add_port('in', 'a', kappa_in)
    cavity.add_port('loss', 'a', kappa_loss)
    model = cavity.model()
    covariance = model.steady_covariance()
    _small(add, 'cavity_vacuum_stays_vacuum', np.max(np.abs(covariance - 0.5 * np.eye(2))) / 0.5, _ROUND_OFF)
    output = model.output_spectrum(frequencies, ['in', 'loss'])
    _small(add, 'cavity_vacuum_output_spectrum', np.max(np.abs(output - 0.5 * np.eye(4))) / 0.5, _ROUND_OFF)
    n_hot = 7.0
    hot = model.steady_covariance({'in': thermal_input(n_hot), 'loss': thermal_input(n_hot)})
    _close(add, 'cavity_thermal_inputs_give_n_th', occupation(hot), n_hot, _ROUND_OFF)
    one_hot = model.steady_covariance({'in': None, 'loss': thermal_input(n_hot)})
    _close(add, 'cavity_one_thermal_port', occupation(one_hot), n_hot * kappa_loss / (kappa_in + kappa_loss),
           _ROUND_OFF)
    _small(add, 'cavity_commutator_residual', cavity.commutator_residual(), _ROUND_OFF)
    _small(add, 'cavity_output_commutator', model.output_commutator_error(frequencies), _ROUND_OFF)
    _physical(add, 'thermal_state_physical', hot)
    _raises(add, 'unphysical_input_covariance_raises', lambda: input_covariance([[0.2, 0.0], [0.0, 1.0]]))
    _raises(add, 'unphysical_state_raises', lambda: physical_check(0.2 * np.eye(2)))
    _raises(add, 'negative_kappa_raises', lambda: GaussianSystem('a').add_port('x', 'a', -1.0))
    _raises(add, 'unknown_mode_raises', lambda: GaussianSystem('a').add_frequency('b', 1.0))
    free = GaussianSystem('m')
    free.add_frequency('m', 1.0)
    _raises(add, 'undamped_mode_raises', free.steady_covariance, UnstableSystemError)
    # a general complex channel keeps the drift and the input matrices consistent
    mixed = GaussianSystem(('a', 'b'))
    mixed.add_frequency('a', 1.3)
    mixed.add_frequency('b', -0.4)
    mixed.add_beam_splitter('a', 'b', 0.2, 0.7)
    mixed.add_two_mode_squeezing('a', 'b', 0.1, 0.3)
    mixed.add_squeezing('a', 0.05, -0.2)
    mixed.add_channel('mix', [0.3 + 0.1j, 0.2j, -0.4, 0.5 + 0.2j])
    mixed.add_port('pa', 'a', 0.8)
    _small(add, 'general_channel_commutator_residual', mixed.commutator_residual(), _ROUND_OFF)
    # a squeezed input through an empty resonant single-port cavity leaves unchanged (the transfer is a phase)
    squeezer = GaussianSystem('a')
    squeezer.add_port('in', 'a', kappa_in, squeezed_input(6.0, 0.4))
    _close(add, 'squeezed_input_through_cavity', squeezer.model().homodyne_spectrum(frequencies, 'in', 0.4),
           10.0 ** -0.6, _ROUND_OFF)

    # oscillators: rotating-wave thermal bath and Brownian bath (exact sideband spectra)
    omega_m, gamma_m, n_m = _TWO_PI * 1e5, _TWO_PI * 1e3, 3.0
    spectral = np.linspace(-2e5, 2e5, 41)
    omegas = _TWO_PI * spectral
    lindblad = GaussianSystem('m')
    lindblad.add_frequency('m', omega_m)
    lindblad.add_port('bath', 'm', gamma_m, thermal_input(n_m))
    lindblad_model = lindblad.model()
    value = lindblad_model.spectrum(spectral, lindblad_model.quadrature('m'), symmetrized=False)[:, 0, 0].real
    _close(add, 'lindblad_oscillator_sideband_spectrum', value, _lindblad_spectrum(omegas, omega_m, gamma_m, n_m),
           _EXACT)
    brownian = GaussianSystem('m')
    brownian.add_frequency('m', omega_m)
    brownian.add_brownian_bath('gas', 'm', omega_m / 1e3, n_m, omega_m)
    brownian_model = brownian.model()
    equilibrium = brownian_model.steady_covariance()
    _small(add, 'brownian_equilibrium', np.max(np.abs(equilibrium - (n_m + 0.5) * np.eye(2))) / (n_m + 0.5), _EXACT)
    value = brownian_model.spectrum(spectral, brownian_model.quadrature('m'), symmetrized=False)[:, 0, 0].real
    _close(add, 'brownian_oscillator_spectrum', value, _brownian_spectrum(omegas, omega_m, omega_m / 1e3, n_m), _EXACT)
    _raises(add, 'brownian_commutator_check_refused', lambda: brownian_model.output_commutator_error(spectral))

    # eigen path vs batched solve on a hybridised three-mode system; a defective drift falls back to solve. Mode a is
    # red-detuned (H = +omega_b a^dag a, beam-splitter resonance with b): blue (-omega_b) would anti-damp b by 4 g^2 /
    # kappa = 0.01 kappa >> gamma_3 and the spectra would raise UnstableSystemError
    omega_b, kappa_3, gamma_3 = _TWO_PI * 1e6, _TWO_PI * 2e5, _TWO_PI * 1e2
    three = GaussianSystem(('a', 'b', 'c'))
    three.add_frequency('a', omega_b)
    three.add_frequency('b', omega_b)
    three.add_frequency('c', 1.3 * omega_b)
    three.add_position_coupling('a', 'b', 0.05 * kappa_3)
    three.add_beam_splitter('b', 'c', 0.02 * omega_b, 0.3)
    three.add_squeezing('a', 0.1 * kappa_3, 0.2)
    three.add_port('in', 'a', kappa_3)
    three.add_port('bath_b', 'b', gamma_3, thermal_input(5.0))
    three.add_port('bath_c', 'c', gamma_3, thermal_input(2.0))
    three_model = three.model()
    rows = np.vstack([three_model.quadrature('a', 0.3), three_model.quadrature('b'), three_model.quadrature('c', 1.1)])
    sweep = np.linspace(-1.5e6, 1.5e6, 61)
    worst = 0.0
    for symmetrized in (True, False):
        eigen = three_model.spectrum(sweep, rows, symmetrized, method='eigen')
        solved = three_model.spectrum(sweep, rows, symmetrized, method='solve')
        error = np.max(np.abs(eigen - solved), axis=(1, 2)) / np.max(np.abs(solved), axis=(1, 2))
        worst = max(worst, float(np.max(error)))
    _small(add, 'eigen_vs_solve_spectra', worst, _METHODS)
    critical = GaussianSystem('m')
    critical.add_frequency('m', omega_m)
    critical.add_brownian_bath('gas', 'm', 2.0 * omega_m, n_m, omega_m)   # critically damped: defective drift
    critical_model = critical.model()
    row = critical_model.quadrature('m')
    _raises(add, 'defective_drift_refuses_eigen_path',
            lambda: critical_model.spectrum(spectral, row, symmetrized=False, method='eigen'))
    value = critical_model.spectrum(spectral, row, symmetrized=False)[:, 0, 0].real
    _close(add, 'defective_drift_solve_fallback', value, _brownian_spectrum(omegas, omega_m, 2.0 * omega_m, n_m),
           _EXACT)

    # quantum FDT weights and the classical limit (x = hbar Omega / k_B T)
    temperature = 300.0
    for branch, x in (('general', 1e-3), ('series', 1e-8)):
        omega = x * K_B * temperature / HBAR
        expected = 1.0 + x * x / 12.0 - x ** 4 / 720.0   # (x / 2) coth(x / 2)
        _close(add, f'fdt_classical_limit_{branch}', fdt_energy(omega, temperature) / (2.0 * K_B * temperature),
               expected, _ROUND_OFF)
        _close(add, f'fdt_prefactor_classical_{branch}',
               fdt_prefactor(omega, temperature) / (4.0 * K_B * temperature), expected, _ROUND_OFF)
    omega = 1e-3 * K_B * temperature / HBAR
    positive, negative = fdt_sideband_prefactors(omega, temperature)
    _close(add, 'fdt_sidebands_sum', positive + negative, fdt_prefactor(omega, temperature), _ROUND_OFF)
    _close(add, 'fdt_sidebands_difference', positive - negative, 2.0 * HBAR * omega, _EXACT)
    _close(add, 'fdt_zero_temperature', fdt_energy(omega, 0.0), HBAR * omega, _ROUND_OFF)
    _close(add, 'thermal_occupation_classical', thermal_occupation(omega, temperature), 1e3 - 0.5 + 1e-3 / 12.0,
           _ROUND_OFF)

    # measures: squeezed state, two-mode squeezed vacuum
    extremes = variance_extremes(squeezed_input(6.0, 0.3, 9.0))
    _close(add, 'squeezed_input_minimum', extremes['min'], 10.0 ** -0.6, _ROUND_OFF)
    _close(add, 'squeezed_input_maximum', extremes['max'], 10.0 ** 0.9, _ROUND_OFF)
    _small(add, 'squeezed_input_angle', abs(math.sin(extremes['min_angle'] - 0.3)), _ROUND_OFF)
    _close(add, 'squeezed_input_purity', purity(squeezed_input(6.0, 0.3, 9.0)), 10.0 ** -0.15, _ROUND_OFF)
    r = 0.7
    c, s = math.cosh(2.0 * r), math.sinh(2.0 * r)
    tmsv = 0.5 * np.array([[c, 0.0, s, 0.0], [0.0, c, 0.0, -s], [s, 0.0, c, 0.0], [0.0, -s, 0.0, c]])
    _close(add, 'two_mode_squeezed_vacuum_log_negativity', logarithmic_negativity(tmsv, 0, 1), 2.0 * r, _EXACT)
    _small(add, 'two_mode_squeezed_vacuum_pure', np.max(np.abs(symplectic_eigenvalues(tmsv) - 0.5)) / 0.5, _EXACT)


def _classical_jacobian(system, rates, shifts):
    """Central-difference Jacobian, in the quadratures (X_a, P_a, X_1, P_1, ...) about the steady state, of the
    classical motion with kappa_k(x) = kappa_k + sum_j gamma_kj x_j (x = sqrt(2) X from the working point,
    rotating-wave damping):
    da/dt = (i Delta - i sum_j g0_j x_j - kappa(x) / 2) a - sqrt(kappa_in(x)) beta, dP_j/dt = -Omega_j X_j - sqrt(2)
    [g0_j |a|^2 + 2 (d sqrt(kappa_in) / dx_j) Im(beta a*)] minus its steady value; rates = {channel: kappa_k}, shifts =
    {mode: {channel: gamma_kj}} [rad/s]."""
    port, delta, modes = system.drive.port, system.detuning_effective, system.modes
    alpha = math.sqrt(system.n_cav)
    beta = complex(-0.5 * system.kappa, delta) * alpha / math.sqrt(rates[port])

    def motion(state):
        field = complex(state[0], state[1]) / math.sqrt(2.0)
        positions = math.sqrt(2.0) * state[2::2]
        now = {channel: rate + sum(shifts[mode.name].get(channel, 0.0) * x for mode, x in zip(modes, positions))
               for channel, rate in rates.items()}
        shift = sum(mode.g0_angular * x for mode, x in zip(modes, positions))
        slope = complex(-0.5 * sum(now.values()), delta - shift) * field - math.sqrt(now[port]) * beta
        out = [math.sqrt(2.0) * slope.real, math.sqrt(2.0) * slope.imag]
        for index, mode in enumerate(modes):
            x_quadrature, p_quadrature = state[2 + 2 * index], state[3 + 2 * index]
            root_slope = 0.5 * shifts[mode.name].get(port, 0.0) / math.sqrt(now[port])
            force = mode.g0_angular * abs(field) ** 2 + 2.0 * root_slope * (beta * field.conjugate()).imag
            out.append(mode.omega * p_quadrature - 0.5 * mode.gamma * x_quadrature)
            out.append(-mode.omega * x_quadrature - math.sqrt(2.0) * force - 0.5 * mode.gamma * p_quadrature)
        return np.array(out)

    state = np.zeros(2 + 2 * len(modes))
    state[0] = math.sqrt(2.0) * alpha
    columns = []
    for slot in range(state.size):
        step = np.zeros(state.size)
        step[slot] = 1e-3
        columns.append((motion(state + step) - motion(state - step)) / 2e-3)
    return np.column_stack(columns)


def check_quantum_dissipative_coupling(add):
    """Motion that changes the decay rates (MechanicalMode.linewidth_g0) against the classical equations of motion, the
    commutators, the weak-coupling rates and the single-port closed form; through add(name, passed, **details)."""
    from .gaussian import DecayChannel
    from .optomechanics import (Drive, MechanicalMode, dissipative_force_noise, optomechanics, sideband_rates,
                                static_pull)

    # the linearised drift = the Jacobian of the classical motion (two ports of loss, two modes, both signs)
    linewidth, frequency = 1e6, 1e6
    channels = (DecayChannel('port', 0.7 * linewidth), DecayChannel('loss', 0.3 * linewidth, kind='absorption'))
    modes = (MechanicalMode('one', frequency, 1e3, 1e4, temperature=0.01, effective_mass=1e-12,
                            bath='lindblad', linewidth_g0={'port': 6e3, 'loss': -4e3}),
             MechanicalMode('two', 1.5 * frequency, 1e3, -5e3, temperature=0.01, effective_mass=1e-12,
                            bath='lindblad', linewidth_g0={'port': 3e3}))
    rates = {channel.name: channel.kappa for channel in channels}
    pull = static_pull(modes, 'port', rates['port'], -_TWO_PI * frequency)
    power = _drive_power(linewidth, 0.7 * linewidth, -frequency, 100.0, pull)
    strong = optomechanics(_OPTICAL_FREQUENCY, channels, modes, Drive('port', power, -frequency))
    _close(add, 'photon_number', strong.n_cav, 100.0, _EXACT)
    drift = strong.system.drift()
    jacobian = _classical_jacobian(strong, rates, {mode.name: mode.linewidth_g0_angular for mode in modes})
    _small(add, 'drift_is_the_classical_jacobian', np.max(np.abs(drift - jacobian)) / np.max(np.abs(drift)),
           _JACOBIAN)
    _small(add, 'commutator_residual', strong.system.commutator_residual(), _ROUND_OFF)
    _small(add, 'output_commutators', strong.model.output_commutator_error(frequency * np.array([0.0, 0.5, 1.0, 1.6])),
           _EXACT)
    _physical(add, 'state_physical', strong.covariance)

    # exact damping, spring and occupation against the weak-coupling rates (both couplings of similar strength)
    linewidth = 1e5
    channels = (DecayChannel('port', 0.8 * linewidth), DecayChannel('loss', 0.2 * linewidth, kind='absorption'))
    mode = MechanicalMode('m', frequency, 3e5, 30.0, temperature=0.1, effective_mass=1e-12,
                          linewidth_g0={'port': 2.0, 'loss': -8.0})
    pull = static_pull((mode,), 'port', channels[0].kappa, -_TWO_PI * frequency)
    power = _drive_power(linewidth, 0.8 * linewidth, -frequency, 100.0, pull)
    drive = Drive('port', power, -frequency)
    results = optomechanics(_OPTICAL_FREQUENCY, channels, mode, drive).mode_results('m')
    weak = complex(results['optical_spring'], 0.5 * results['optical_damping'])
    exact = complex(results['optical_spring_exact'], 0.5 * results['optical_damping_exact'])
    _small(add, 'self_energy_exact_vs_weak', abs(exact - weak) / abs(weak), _SIDEBAND)
    _close(add, 'occupation_exact_vs_weak', results['occupation'], results['occupation_weak'], _SIDEBAND)

    # one port: S(W) = kappa [g + (Gamma / kappa)(Delta + W / 2)]^2 / (kappa^2 / 4 + (Delta + W)^2)
    kappa, g, change, delta = 2.0, 0.3, -0.4, 0.7
    for frequency_now in (1.3, -1.3, 0.0):
        expected = (kappa * (g + change / kappa * (delta + 0.5 * frequency_now)) ** 2
                    / (0.25 * kappa ** 2 + (delta + frequency_now) ** 2))
        _close(add, f'one_port_force_noise_{frequency_now:g}',
               dissipative_force_noise(g, {'port': change}, {'port': kappa}, 'port', delta, frequency_now), expected,
               _ROUND_OFF)
    split = [dissipative_force_noise(g, {}, {'port': 1.5, 'loss': 0.5}, 'port', delta, w) for w in (1.3, -1.3)]
    _close(add, 'without_linewidth_change_the_sideband_rates', split, sideband_rates(g, kappa, delta, 1.3), _ROUND_OFF)

    # purely dissipative, one port, kappa = 10 Omega, Delta = Omega / 2: the heating rate vanishes, the ground state is
    # reached where dispersive cooling stops at about kappa / (4 Omega) = 2.5 quanta
    linewidth = 10.0 * frequency
    ground = MechanicalMode('m', frequency, 1e9, 0.0, effective_mass=1e-12, bath='lindblad',
                            linewidth_g0={'port': 1e3})
    power = _drive_power(linewidth, linewidth, 0.5 * frequency, 1e4, 0.0)
    cooled = optomechanics(_OPTICAL_FREQUENCY, DecayChannel('port', linewidth), ground,
                           Drive('port', power, 0.5 * frequency)).mode_results('m')
    _small(add, 'interference_no_heating', cooled['stokes_rate'] / cooled['anti_stokes_rate'], _ROUND_OFF)
    _close(add, 'interference_cooling_rate', cooled['anti_stokes_rate'],
           (1e3 * 1e2) ** 2 / linewidth * frequency ** 2 / (0.25 * linewidth ** 2 + (1.5 * frequency) ** 2), _EXACT)
    _small(add, 'unresolved_ground_state', abs(cooled['occupation']), 1e-2)

    # a zero change is no change; refusals
    def cooling(linewidth_g0, detuning=drive, used=channels):
        return optomechanics(_OPTICAL_FREQUENCY, used, MechanicalMode(
            'm', frequency, 3e5, 30.0, temperature=0.1, effective_mass=1e-12, linewidth_g0=linewidth_g0),
            detuning).mode_results('m')

    add('zero_change_is_dispersive', cooling({'port': 0.0})['occupation'] == cooling(None)['occupation'])
    _raises(add, 'unknown_channel_raises', lambda: cooling({'other': 1.0}))
    _raises(add, 'not_finite_raises', lambda: cooling({'port': math.nan}))
    _raises(add, 'bare_detuning_raises',
            lambda: cooling({'port': 1.0}, Drive('port', power, -frequency, detuning_reference='bare')))
    _raises(add, 'lossless_channel_raises',
            lambda: cooling({'none': 1.0}, used=channels + (DecayChannel('none', 0.0, kind='absorption'),)))


def check_quantum_optomechanics(add):
    """Optomechanics against weak-coupling and exact closed forms; fill the sub-checks through add(name, passed,
    **details)."""
    from .gaussian import DecayChannel, UnstableSystemError
    from .optomechanics import (Drive, MechanicalMode, classical_steady_state, optomechanics, resolved_sideband_limit,
                                sideband_cooling_occupation, sideband_rates, static_pull)

    # resolved-sideband cooling (kappa / Omega = 0.1, g / kappa = 3e-3, C ~ 1, n_th ~ 2e3)
    linewidth, frequency = 1e5, 1e6
    channels = (DecayChannel('port', 0.8 * linewidth), DecayChannel('loss', 0.2 * linewidth, kind='absorption'))
    mode = MechanicalMode('m', frequency, 3e5, 30.0, temperature=0.1, effective_mass=1e-12)
    power = _drive_power(linewidth, 0.8 * linewidth, -frequency, 100.0, static_pull((mode,)))
    cooled = optomechanics(_OPTICAL_FREQUENCY, channels, mode, Drive('port', power, -frequency))
    _close(add, 'drive_photon_number', cooled.n_cav, 100.0, _EXACT)
    results = cooled.mode_results('m')
    g, kappa = cooled.couplings['m'], cooled.kappa
    expected = sideband_cooling_occupation(g, kappa, -mode.omega, mode.omega, mode.gamma, mode.n_thermal)
    _close(add, 'sideband_cooling_occupation', results['occupation'], expected, _SIDEBAND,
           cooperativity=results['cooperativity'])
    _close(add, 'optical_damping_exact_vs_weak', results['optical_damping_exact'], results['optical_damping'],
           _SIDEBAND)
    self_energy = complex(results['optical_spring'], 0.5 * results['optical_damping'])
    exact_energy = complex(results['optical_spring_exact'], 0.5 * results['optical_damping_exact'])
    _small(add, 'optical_self_energy_exact_vs_weak', abs(exact_energy - self_energy) / abs(self_energy), _SIDEBAND)
    _close(add, 'occupation_split_adds_up', results['occupation_thermal'] + results['occupation_backaction'],
           results['occupation'], _EXACT)
    cooling, heating = sideband_rates(g, kappa, -mode.omega, mode.omega)
    _close(add, 'red_sideband_backaction_limit', heating / (cooling - heating),
           resolved_sideband_limit(kappa, mode.omega), _ROUND_OFF)
    _physical(add, 'cooled_state_physical', cooled.covariance)
    _raises(add, 'blue_detuned_instability_raises',
            lambda: optomechanics(_OPTICAL_FREQUENCY, channels, mode, Drive('port', 3.0 * power, frequency)),
            UnstableSystemError)

    # ponderomotive squeezing at Delta = 0 (single port, eta = 1): exact closed form and the noise budget
    pond_mode = MechanicalMode('m', 1e6, 1e4, 100.0, temperature=4.0, effective_mass=1e-15)
    pond_power = _drive_power(1e7, 1e7, 0.0, 1e6, static_pull((pond_mode,)))
    pond = optomechanics(_OPTICAL_FREQUENCY, DecayChannel('port', 1e7), pond_mode, Drive('port', pond_power, 0.0))
    analysis = pond_mode.frequency * np.array([0.97, 0.99, 0.995, 1.005, 1.01, 1.03])
    omegas = _TWO_PI * analysis
    terms = (pond.couplings['m'], pond.kappa, pond_mode.omega, pond_mode.gamma, pond_mode.n_thermal)
    worst = 0.0
    for angle in (0.0, 0.25 * math.pi, 0.5 * math.pi, -0.3, 2.0):
        worst = max(worst, _max_relative(pond.output_spectrum('port', analysis, angle),
                                         _ponderomotive_spectrum(omegas, angle, *terms)))
    _small(add, 'ponderomotive_spectrum_closed_form', worst, _EXACT)
    best = pond.optimal_output_spectrum('port', analysis)['min']
    _close(add, 'ponderomotive_optimal_quadrature', best, _ponderomotive_minimum(omegas, *terms), _EXACT)
    add('ponderomotive_squeezing_below_shot_noise', bool(np.min(best) < 1.0), value=float(np.min(best)))
    budget = pond.noise_budget('m', 'port', analysis)
    _close(add, 'noise_budget_imprecision_backaction_product', budget['imprecision'] * budget['backaction'],
           (0.5 * budget['sql']) ** 2, _EXACT)
    _small(add, 'noise_budget_no_cross_term', np.max(np.abs(budget['cross']) / budget['measured']), _EXACT)
    add('noise_budget_above_sql', bool(np.all(budget['imprecision'] + budget['backaction']
                                              >= budget['sql'] * (1.0 - _ROUND_OFF))))

    # an uncoupled mode: displacement sideband series = the Brownian closed form (x = sqrt(2) x_zpf X)
    bare_mode = MechanicalMode('m', 1e6, 1e3, 0.0, temperature=1e-3, effective_mass=1e-15)
    bare = optomechanics(_OPTICAL_FREQUENCY, DecayChannel('port', 1e7), bare_mode, Drive('port', 0.0, 0.0))
    analysis = np.linspace(0.0, 2e6, 21)
    omegas = _TWO_PI * analysis
    spectra = bare.displacement_spectrum('m', analysis)
    scale = 2.0 * bare_mode.x_zpf ** 2
    reference = (bare_mode.omega, bare_mode.gamma, bare_mode.n_thermal)
    _close(add, 'displacement_positive_sideband', spectra['positive'], scale * _brownian_spectrum(omegas, *reference),
           _EXACT)
    _close(add, 'displacement_negative_sideband', spectra['negative'], scale * _brownian_spectrum(-omegas, *reference),
           _EXACT)

    # bistable bare drive: three roots of y ((d + y)^2 + 1) = p (d = -6, p = 15); the effective drive finds them back
    kappa_b = _TWO_PI * 1e6
    pull = _TWO_PI * 2e3
    delta_bare = -3.0 * kappa_b
    omega_laser = _TWO_PI * _OPTICAL_FREQUENCY + delta_bare
    bistable_power = 15.0 * HBAR * omega_laser * (0.5 * kappa_b) ** 3 / (kappa_b * pull)
    state = classical_steady_state(_OPTICAL_FREQUENCY, kappa_b, kappa_b, bistable_power, delta_bare / _TWO_PI, pull,
                                   'bare', 'highest')
    roots = np.asarray(state['roots'])
    add('bistable_three_roots', roots.size == 3, value=roots.tolist())
    balance = roots * ((delta_bare + pull * roots) ** 2 + 0.25 * kappa_b ** 2)
    _close(add, 'bistable_roots_solve_balance', balance, kappa_b * bistable_power / (HBAR * omega_laser), _EXACT)
    back = classical_steady_state(_OPTICAL_FREQUENCY, kappa_b, kappa_b, bistable_power,
                                  state['detuning_effective'] / _TWO_PI, pull, 'effective')
    _close(add, 'effective_detuning_round_trip', back['n_cav'], state['n_cav'], _EXACT)


def check_quantum_squeezing(add):
    """Squeezed-light sources, loss and sensing against closed forms; fill the sub-checks through add(name, passed,
    **details)."""
    from .gaussian import DecayChannel, GaussianSystem, UnstableSystemError, squeezed_input
    from .parametric import (after_loss, degenerate_parametric_oscillator, dpo_spectrum_reference,
                             kerr_parametric_pair, kerr_squeezer, nondegenerate_parametric_oscillator,
                             squeezing_after_loss_db, total_efficiency)
    from .sensing import (detection_efficiency, homodyne_fisher_rate, intensity_fisher_rate, quantum_fisher_rate,
                          squeezed_fisher_rate, squeezed_noise)

    linewidth = 1e6
    analysis = np.linspace(0.0, 3e6, 16)
    # degenerate parametric oscillator: escape 0.9, detection 0.9, sigma 0.5
    channels = (DecayChannel('out', 0.9 * linewidth), DecayChannel('loss', 0.1 * linewidth, kind='absorption'))
    dpo = degenerate_parametric_oscillator(channels, pump_parameter=0.5)
    for quadrature, angle in (('squeezed', 0.5 * math.pi), ('antisqueezed', 0.0)):
        _close(add, f'dpo_{quadrature}_spectrum', dpo.spectrum('out', analysis, angle, 0.9),
               dpo_spectrum_reference(analysis, linewidth, 0.5, 0.81, quadrature), _EXACT)
    best = dpo.optimal('out', analysis, 0.9)
    _close(add, 'dpo_optimal_quadrature', best['min'], dpo_spectrum_reference(analysis, linewidth, 0.5, 0.81), _EXACT)
    _small(add, 'dpo_optimal_angle', np.max(np.abs(np.sin(best['min_angle'] - 0.5 * math.pi))), _EXACT)
    _small(add, 'dpo_output_commutator', dpo.model.output_commutator_error(analysis), _EXACT)
    _physical(add, 'dpo_state_physical', dpo.covariance)
    _raises(add, 'dpo_threshold_raises', lambda: degenerate_parametric_oscillator(channels, pump_parameter=1.0),
            UnstableSystemError)
    detuned = degenerate_parametric_oscillator(channels, pump_parameter=1.3, detuning=0.5 * linewidth)
    _close(add, 'detuned_dpo_threshold', detuned.threshold_pump_parameter, math.sqrt(2.0), _ROUND_OFF)
    _raises(add, 'detuned_dpo_threshold_raises',
            lambda: degenerate_parametric_oscillator(channels, pump_parameter=1.45, detuning=0.5 * linewidth),
            UnstableSystemError)

    # loss: a resonant two-port cavity is a beam splitter of transmission 1 - kappa_1 kappa_2 / (kappa^2 / 4 + W^2)
    kappa_1, kappa_2 = _TWO_PI * 0.8 * linewidth, _TWO_PI * 0.2 * linewidth
    lossy = GaussianSystem('a')
    lossy.add_port('in', 'a', kappa_1, squeezed_input(10.0, 0.0))
    lossy.add_port('loss', 'a', kappa_2)
    omegas = _TWO_PI * analysis
    transmission = 1.0 - kappa_1 * kappa_2 / (0.25 * (kappa_1 + kappa_2) ** 2 + omegas ** 2)
    _close(add, 'cavity_loss_is_beam_splitter', lossy.model().homodyne_spectrum(analysis, 'in', 0.0),
           [after_loss(0.1, value) for value in transmission], _EXACT)
    _close(add, 'losses_in_series', after_loss(after_loss(0.1, 0.9), 0.8), after_loss(0.1, total_efficiency(0.9, 0.8)),
           _ROUND_OFF)
    _close(add, 'thermal_loss_port', after_loss(1.0, 0.7, 2.0), 2.2, _ROUND_OFF)
    _close(add, 'squeezing_after_loss_db', squeezing_after_loss_db(10.0, 0.5), -10.0 * math.log10(0.55), _ROUND_OFF)

    # two-mode squeezing: (X_s - X_i) / sqrt(2) and (P_s + P_i) / sqrt(2) are the DPO's squeezed quadrature
    pair_channels = ([DecayChannel('s_out', linewidth)], [DecayChannel('i_out', linewidth)])
    nopo = nondegenerate_parametric_oscillator(*pair_channels, pump_parameter=0.6)
    squeezed = dpo_spectrum_reference(analysis, linewidth, 0.6)
    _close(add, 'two_mode_x_difference', nopo.joint_spectrum('s_out', 'i_out', analysis, 0.0, 0.0, -1.0), squeezed,
           _EXACT)
    _close(add, 'two_mode_p_sum', nopo.joint_spectrum('s_out', 'i_out', analysis, 0.5 * math.pi, 0.5 * math.pi, 1.0),
           squeezed, _EXACT)
    _close(add, 'two_mode_duan', nopo.duan('s_out', 'i_out', analysis), 2.0 * squeezed, _EXACT)
    _close(add, 'two_mode_log_negativity', nopo.log_negativity(), math.log1p(0.6), _EXACT)
    _small(add, 'two_mode_output_commutator', nopo.model.output_commutator_error(analysis), _EXACT)
    _raises(add, 'two_mode_threshold_raises',
            lambda: nondegenerate_parametric_oscillator(*pair_channels, pump_parameter=1.0), UnstableSystemError)

    # Kerr: at detuning K n from the shifted resonance a DPO of sigma = K n / (kappa / 2) squeezed at pi / 4; the
    # four-wave-mixing pair at detunings 2 K n squeezes (X_s + P_i) / sqrt(2)
    kerr = kerr_squeezer([DecayChannel('out', linewidth)], 1.0, 2e5, detuning=2e5)
    _close(add, 'kerr_pump_parameter', kerr.pump_parameter, 0.4, _ROUND_OFF)
    _close(add, 'kerr_squeezing_is_dpo', kerr.spectrum('out', analysis, 0.25 * math.pi),
           dpo_spectrum_reference(analysis, linewidth, 0.4), _EXACT)
    pair = kerr_parametric_pair(*pair_channels, 1.0, 2e5, signal_detuning=4e5, idler_detuning=4e5)
    _close(add, 'four_wave_mixing_pair_is_two_mode_squeezer',
           pair.joint_spectrum('s_out', 'i_out', analysis, 0.0, 0.5 * math.pi, 1.0),
           dpo_spectrum_reference(analysis, linewidth, 0.4), _EXACT)

    # sensing: a Gaussian beam's lateral displacement on 400 pixels (w = 1, 4 w each side)
    width, photons, pixels = 1.0, 1e6, 400
    step = 8.0 * width / pixels
    x = (np.arange(pixels) + 0.5 - 0.5 * pixels) * step
    profile = (2.0 / math.pi) ** 0.25 / math.sqrt(width) * np.exp(-(x / width) ** 2)
    field = math.sqrt(photons * step) * profile
    derivative = (2.0 * x / width ** 2) * field   # d field(x - delta) / d delta
    quantum = quantum_fisher_rate(derivative)
    _close(add, 'quantum_fisher_rate_gaussian_beam', quantum, 4.0 * photons / width ** 2, _EXACT)
    split = intensity_fisher_rate(field, derivative, np.sign(x))
    _close(add, 'split_detector_efficiency', detection_efficiency(derivative, split), 2.0 / math.pi, _PIXELS)
    _close(add, 'matched_homodyne_efficiency', homodyne_fisher_rate(derivative, derivative, None, 0.8), 0.8 * quantum,
           _ROUND_OFF)
    _small(add, 'homodyne_wrong_phase_blind', homodyne_fisher_rate(derivative, derivative, 0.5 * math.pi) / quantum,
           _ROUND_OFF)
    _close(add, 'squeezed_noise_overlap_loss', squeezed_noise(10.0, 0.9, 0.8), 0.8 * (0.81 * 0.1 + 0.19) + 0.2,
           _ROUND_OFF)
    _close(add, 'squeezed_fisher_gain', squeezed_fisher_rate(quantum, 10.0), 10.0 * quantum, _ROUND_OFF)


def check_quantum_feedback(add):
    """Conditional states, feedback and the levitated closed forms; fill the sub-checks through add(name, passed,
    **details)."""
    from .feedback import minimum_occupation
    from .gaussian import DecayChannel, GaussianSystem, thermal_input
    from .levitated import LevitatedAxis, dipole_detection_efficiency, dipole_recoil_heating
    from .measures import occupation
    from .optomechanics import Drive, MechanicalMode, optomechanics, static_pull

    # conditional covariance of a resonant cavity (Riccati with the input cross term)
    kappa_1, kappa_2, n_hot, eta = _TWO_PI * 0.6e6, _TWO_PI * 0.4e6, 3.0, 0.7
    cavity = GaussianSystem('a')
    cavity.add_port('in', 'a', kappa_1)
    cavity.add_port('loss', 'a', kappa_2, thermal_input(n_hot))
    conditional = cavity.model().conditional_covariance([('in', 0.0, eta)])
    v_x, v_p = _cavity_conditional(kappa_1, kappa_2, n_hot, eta)
    _close(add, 'cavity_conditional_variance', [conditional[0, 0], conditional[1, 1]], [v_x, v_p], _RICCATI)

    # conditional covariance of a free oscillator measured in X with an unmonitored force channel
    omega = _TWO_PI * 1e5
    meter, force, eta = 50.0, 20.0, 0.4
    free = GaussianSystem('m')
    free.add_frequency('m', omega)
    free.add_channel('meter', [math.sqrt(2.0 * meter), 0.0])   # D_pp = 2 meter, c^2 = 8 eta meter
    free.add_channel('force', [math.sqrt(2.0 * force), 0.0])
    conditional = free.model().conditional_covariance([('meter', 0.0, eta)])
    expected = _free_conditional(omega, 2.0 * meter, 2.0 * force, eta)
    _small(add, 'free_oscillator_conditional_covariance',
           np.max(np.abs(conditional - expected)) / np.max(np.abs(expected)), _RICCATI)

    # static feedback of a measured P (no filter): exact Lyapunov closed form
    gamma_m, n_thermal, k, gamma_fb, eta = omega / 1e4, 100.0, 200.0, 2e3, 0.5
    static = GaussianSystem('m')
    static.add_frequency('m', omega)
    static.add_brownian_bath('bath', 'm', gamma_m, n_thermal, omega)
    static.add_channel('meter', [0.0, math.sqrt(k)])
    actuator = np.array([0.0, -gamma_fb / (2.0 * math.sqrt(eta * k))])
    closed = static.model().with_feedback(('meter', 0.0, eta), actuator, filter_feedthrough=1.0)
    _close(add, 'static_feedback_occupation', occupation(closed.steady_covariance()),
           _static_feedback_occupation(omega, gamma_m, n_thermal, k, gamma_fb, eta), _EXACT)

    # levitated axis without gas: cold damping at the rotating-wave optimum and the conditional state both reach
    # (1 / sqrt(eta) - 1) / 2 = 0.5 at eta = 0.25
    axis = LevitatedAxis(1e-18, 0.0, 0.0, 30.0, 0.25, frequency=1e5)
    optimum = axis.optimal_feedback_damping_rwa()
    _close(add, 'rwa_cold_damping_optimum_is_measurement_limit', axis.cold_damping_occupation_rwa(optimum),
           minimum_occupation(0.25), _ROUND_OFF)
    _close(add, 'rwa_conditional_is_measurement_limit', axis.conditional_occupation_rwa(), minimum_occupation(0.25),
           _ROUND_OFF)
    loop = axis.cold_damping(optimum)
    _close(add, 'cold_damping_vs_rwa', loop['occupation'] + 0.5, axis.cold_damping_occupation_rwa(optimum) + 0.5,
           _COLD_DAMPING, occupation=loop['occupation'])
    _close(add, 'cold_damping_realised_damping', loop['damping'], optimum, _LOOP_DAMPING)
    conditional_n = axis.conditional_occupation()
    exact = _free_conditional(axis.omega, 2.0 * axis.recoil_heating, 0.0, axis.efficiency)
    _close(add, 'levitated_conditional_exact', conditional_n, 0.5 * (exact[0, 0] + exact[1, 1] - 1.0), _RICCATI)
    _close(add, 'levitated_conditional_vs_rwa', conditional_n + 0.5, axis.conditional_occupation_rwa() + 0.5, _RWA)

    # levitated axis with gas: equilibrium n_th + Gamma_rec / Gamma_gas (exact); conditional vs rotating-wave form
    damped = LevitatedAxis(1e-18, 10.0, 300.0, 30.0, 0.3, frequency=1e5)
    _close(add, 'levitated_equilibrium', damped.equilibrium_occupation(), damped.equilibrium_occupation_reference(),
           _EXACT)
    gas = LevitatedAxis(1e-18, 1e-5, 300.0, 30.0, 0.3, frequency=1e5)
    _close(add, 'levitated_conditional_with_gas_vs_rwa', gas.conditional_occupation() + 0.5,
           gas.conditional_occupation_rwa() + 0.5, _RWA)

    # dipole closed forms: the two hemispheres collect all the information (NA = 1); recoil heats at P hbar
    # omega_L (1 + A^2) / (2 m c^2) in total
    for direction_sum, axis_name in zip(dipole_detection_efficiency(1.0, 'backward', 0.8)
                                        + dipole_detection_efficiency(1.0, 'forward', 0.8), ('x', 'y', 'z')):
        _close(add, f'dipole_hemispheres_sum_{axis_name}', direction_sum, 1.0, _ROUND_OFF)
    frequencies = np.array([1.5e5, 1.7e5, 0.5e5])
    wavelength, scattered, mass = 1064e-9, 1e-12, 1e-18
    rates = dipole_recoil_heating(scattered, wavelength, mass, frequencies, 0.8)
    omega_laser = _TWO_PI * C0 / wavelength
    _close(add, 'dipole_recoil_energy_rate', float(np.sum(rates * HBAR * _TWO_PI * frequencies)),
           scattered * HBAR * omega_laser * (1.0 + 0.8 ** 2) / (2.0 * mass * C0 ** 2), _ROUND_OFF)

    # optomechanical cold damping through the cavity (Delta = 0, kappa = 10 Omega): damping Gamma_m + Gamma_fb (cos phi
    # - e sin phi), phi = atan(2 Omega / kappa) the readout phase, e = Omega / omega_f
    fb_mode = MechanicalMode('m', 1e6, 1e5, 100.0, temperature=1.0, effective_mass=1e-15)
    fb_power = _drive_power(1e7, 1e7, 0.0, 1e4, static_pull((fb_mode,)))
    fb_system = optomechanics(_OPTICAL_FREQUENCY, DecayChannel('port', 1e7), fb_mode, Drive('port', fb_power, 0.0))
    fb_loop = fb_system.cold_damping('m', 'port', 50.0, efficiency=0.8)
    h = -fb_loop['transduction'] if fb_loop['transduction'].real < 0.0 else fb_loop['transduction']
    phase = math.atan2(h.imag, h.real)
    _close(add, 'optomechanical_readout_phase', abs(phase), math.atan(2.0 * fb_mode.omega / fb_system.kappa), _PHASE)
    ratio = fb_mode.omega / fb_loop['filter_bandwidth']
    expected = fb_mode.gamma * (1.0 + 50.0 * (math.cos(phase) - ratio * math.sin(phase)))
    _close(add, 'optomechanical_loop_damping', fb_loop['damping'], expected, _LOOP_DAMPING)
    open_loop = occupation(fb_system.covariance, 1)
    conditional_n = fb_system.conditional_occupation('m', 'port', efficiency=0.8)
    add('feedback_cools', bool(fb_loop['occupation'] < open_loop), value=fb_loop['occupation'], open_loop=open_loop)
    add('conditional_below_feedback', bool(conditional_n <= fb_loop['occupation']), value=conditional_n)

    # kappa = Omega: the readout phase atan(2) = 63.4 deg lies above MAX_READOUT_PHASE, so the loop warns and keeps the
    # same damping law; the amplitude quadrature carries no motion at zero detuning and is refused
    lag_power = _drive_power(1e6, 1e6, 0.0, 1e4, static_pull((fb_mode,)))
    lag_system = optomechanics(_OPTICAL_FREQUENCY, DecayChannel('port', 1e6), fb_mode, Drive('port', lag_power, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lag_loop = lag_system.cold_damping('m', 'port', 50.0, efficiency=0.8)
        _raises(add, 'blind_quadrature_raises', lambda: lag_system.cold_damping('m', 'port', 50.0, angle=0.0))
    expected = fb_mode.gamma * (1.0 + 50.0 * (1.0 - 2.0 * ratio) / math.sqrt(5.0))   # phi = atan 2, same ratio e
    _close(add, 'late_readout_loop_damping', lag_loop['damping'], expected, _LOOP_DAMPING)
    add('late_readout_warns', len(lag_loop['warnings']) == 1 and not fb_loop['warnings'],
        warnings=list(lag_loop['warnings']))
