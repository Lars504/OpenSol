"""Self-test checks of circuit.lugiato_lefever (CPU, no model run) against closed forms: the homogeneous steady state
(cubic, KerrResonator travelling geometry, thermal equilibrium), modulational instability (threshold f^2 = 1, first
sideband, Jacobian spectrum and time-integrated sideband growth), the bright soliton (Newton vs the sech approximation,
photon and power balance, a fixed point of the integrator, the existence limit pi^2 f^2 / 8), the integrator (photon
number and Hamiltonian in the lossless unpumped limit, fourth order, adaptive steps, detuning sweeps) and the sign and
size of the Raman self-frequency shift. The SelfTestCases that run them live in model.selftests_analytic, which passes
its SubChecks.add."""
import dataclasses
import math

import numpy as np

from .selftests import _close, _raises

# Numbers (normalised units of the lugiato_lefever header unless named)
_SOLITON_LINES = 256
_SOLITON_D2 = 0.4        # canonical d2 = D2 / (kappa / 2)
_SOLITON_DRIVE = 4.5     # f: pi^2 f^2 / 8 = 25.0; f^2 = 1.25 x the existence minimum 8 zeta / pi^2 (far from breathers)
_SOLITON_ZETA = 20.0     # w = 0.1 rad: 3 dB width 11 lines, lines down to ~1e-17 at mu = 128
_MI_D2 = 1.0 / 32.0      # c_8 = zeta + d2 64 / 2 = 2 at zeta = 1: line 8 sits on the gain peak at threshold
_RAMAN_D1 = 2.0 * math.pi * 200e9   # rad/s (FSR 200 GHz): soliton 80 fs, Raman shift ~2 lines
_CARRIER = 2.0 * math.pi * 193.4e12  # rad/s
# Tolerances (relative unless named otherwise) and why:
_EXACT = 1e-12          # closed-form identities on the same numbers (round-off)
_CUBIC = 1e-9           # states vs the cubic / KerrResonator (polished roots)
_SETTLED = 1e-8         # time-integrated homogeneous states (slowest decay rate >= 0.74: e^-44 left at tau = 60)
_EIGEN = 1e-9           # Jacobian eigenvalue real parts vs -1 +- Re sqrt(rho^2 - k_mu^2) (absolute, kappa / 2)
_GROWTH = 1e-3          # sideband growth between tau = 10 and 30 (absolute; nonlinear terms ~1e-7, decaying partner
#                         e^-30)
_BALANCE = 1e-9         # photon / power balance of Newton states (residual <= 1e-12 f)
_SECH = 0.15            # Newton soliton vs the sech approximation at zeta = 20 (corrections O(1 / zeta) ~ 5 %)
_EXISTENCE = 0.1        # upper existence end vs pi^2 f^2 / 8 (leading order in 1 / zeta at zeta ~ 25)
_FIXED_POINT = 1e-6     # Newton soliton after tau = 5 of the integrator (tolerance 1e-10: steady bias ~1e-8), of its
#                         peak amplitude
_CONSERVED = 1e-8       # photon number / Hamiltonian over tau = 2, lossless and unpumped (tolerance 1e-11)
_ORDER = (3.3, 4.7)     # observed order of fixed steps h = 0.04 vs 0.02 (largest rate x h ~ 0.3 and 0.15)
_ADAPTIVE = 1e-6        # adaptive run (tolerance 1e-10) vs the h = 0.0025 reference, of the rms field
_SWEEP = 3e-2           # sweep d zeta / d tau = 0.01 vs the cubic (quasi-static lag ~3e-3), after tau = 20
_THERMAL = 1e-6         # thermal equilibrium after 24 thermal times vs KerrResonator with K + G
_RAMAN = (0.5, 2.0)     # Raman centroid vs its first-moment estimate (80 fs pulse vs a 32 fs response: ~10 %)
_NEWTON_POLISH = 1e-4   # Newton (Raman, moving frame) vs the integrated drifting soliton centroid (tau = 12: internal
#                         modes e^-12 left)


# ---- helpers ----
def _lle(n, d2, drive, kerr_sign=-1.0, d3=0.0, **options):
    from .lugiato_lefever import NormalisedLLE, fft_mode_numbers, integrated_dispersion
    return NormalisedLLE(integrated_dispersion(fft_mode_numbers(n), d2, d3), drive=drive, kerr_sign=kerr_sign,
                         **options)


def _ring(n):
    """A 1 THz silicon nitride ring: kappa_i = kappa_e = 2 pi 40 MHz, drop 2 pi 20 MHz (kappa / 2 = 2 pi 50 MHz), n2 =
    2.4e-19 m^2/W, A_eff = 1 um^2, n_g = 2.1, D2 = 0.4 kappa / 2; the D_int table handed over in fftshift order."""
    from .lugiato_lefever import MicroringComb, fft_mode_numbers, integrated_dispersion, kerr_from_nonlinear_index
    d1 = 2.0 * math.pi * 1e12
    kappa_i, kappa_e, kappa_drop = (2.0 * math.pi * 40e6, 2.0 * math.pi * 40e6, 2.0 * math.pi * 20e6)
    half = 0.5 * (kappa_i + kappa_e + kappa_drop)
    kerr = kerr_from_nonlinear_index(_CARRIER, 2.4e-19, 1e-12, 2.1, d1)
    modes = np.fft.fftshift(fft_mode_numbers(n))
    return MicroringComb(_CARRIER, d1, kappa_i, kappa_e, kerr, integrated_dispersion(modes, _SOLITON_D2 * half),
                         mode_numbers=modes, kappa_drop=kappa_drop)


def _resonator(ring, kerr=None):
    from .resonators import KerrResonator
    return KerrResonator(ring.omega0, ring.kappa_i + ring.kappa_drop, ring.kappa_e,
                         ring.kerr if kerr is None else kerr, 'travelling')


def _rms(values):
    return float(np.sqrt(np.mean(np.abs(values) ** 2)))


def _attempt(add, name, function):
    """Run function(); a raised error becomes a failed sub-check `name` (the case keeps its other sub-checks)."""
    try:
        return function()
    except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        add(name, False, message=f'{type(error).__name__}: {error}')
        return None


def _fwhm(values, spacing):
    """Full width at half maximum [spacing units] of the one peak of a periodic sample row (linear crossings)."""
    values = np.roll(values, values.size // 2 - int(np.argmax(values)))
    centre = values.size // 2
    half = 0.5 * values[centre]
    edges = []
    for direction in (1, -1):
        index = centre
        while values[index + direction] >= half:
            index += direction
        inside, outside = values[index], values[index + direction]
        edges.append(index + direction * (inside - half) / (inside - outside))
    return abs(edges[0] - edges[1]) * spacing


# ---- steady states ----
def check_circuit_lle_steady(add):
    """Homogeneous states, modulational instability, the Newton soliton and its existence range, and the physical
    ring (conversions, KerrResonator cross-check, thermal equilibrium, power balance at a soliton)."""
    from .lugiato_lefever import NormalisedLLE, fft_mode_numbers
    _check_homogeneous(add)
    _check_instability(add)
    _check_soliton(add)
    _check_physical(add)
    lle = _lle(32, 0.4, 5.0)
    _raises(add, 'refuses_shifted_pumped_mode', lambda: NormalisedLLE(np.linspace(0.1, 1.0, 32), drive=1.0))
    _raises(add, 'refuses_raman_without_response', lambda: _lle(32, 0.4, 1.0, raman_fraction=0.18))
    _raises(add, 'refuses_normal_dispersion_soliton', lambda: _lle(32, 0.4, 5.0, kerr_sign=1.0).soliton_guess(20.0))
    _raises(add, 'refuses_soliton_beyond_existence', lambda: lle.soliton_guess(40.0))
    _raises(add, 'refuses_unpumped_steady_state',
            lambda: _lle(32, 0.4, 0.0).steady_state(np.ones(32), 1.0, moving=False))
    _raises(add, 'refuses_unsorted_records',
            lambda: lle.integrate(np.zeros(32), 1.0, 0.0, record_times=[0.5, 0.2]))
    _raises(add, 'refuses_off_grid_modes', lambda: dataclasses.replace(_ring(16), mode_numbers=fft_mode_numbers(16) + 1))


def _check_homogeneous(add):
    """Roots of rho (1 + (zeta - rho)^2) = f^2 at f^2 = 3 (zeta 2.5: three roots; 4: one), both Kerr signs: the cubic
    holds and each root's single line is a zero of the right-hand side."""
    from .resonators import scaled_roots
    zetas = np.array([-1.0, 0.5, 2.5, 4.0])
    power = 3.0
    expected = scaled_roots(zetas, power)
    for sign in (-1.0, 1.0):
        lle = _lle(16, 0.05, math.sqrt(power), kerr_sign=sign)
        state = lle.homogeneous(zetas)
        rho = state['rho']
        tag = 'minus' if sign < 0.0 else 'plus'
        same = np.array_equal(np.isnan(rho), np.isnan(expected))
        add(f'homogeneous_branches_{tag}', same and int(np.sum(np.isfinite(rho[:, 1]))) == 1,
            value=int(np.sum(np.isfinite(rho[:, 1]))), note='three roots at zeta = 2.5 only')
        cubic = rho * (1.0 + (zetas[:, None] - rho) ** 2) - power
        _close(add, f'homogeneous_cubic_{tag}', np.nan_to_num(cubic), 0.0, _CUBIC, scale=power)
        residuals = [np.max(np.abs(lle.rate(lle.uniform_spectrum(amplitude), zeta)))
                     for zeta, row in zip(zetas, state['amplitude']) for amplitude in row if np.isfinite(amplitude)]
        _close(add, f'homogeneous_stationary_{tag}', residuals, 0.0, _EXACT, scale=math.sqrt(power))


def _check_instability(add):
    """Closed-form thresholds (f^2 = 1 at zeta = 1 on line 8; the window of line 6 at zeta = 1.5), the Jacobian of the
    homogeneous state stable just below and unstable just above f^2 = 1, and its whole spectrum at rho = 1.5."""
    lle = _lle(64, _MI_D2, 1.0)
    result = lle.modulational_instability(1.0)
    _close(add, 'mi_threshold_power', result['threshold_power'], 1.0, _EXACT)
    _close(add, 'mi_threshold_rho', result['threshold_rho'], 1.0, _EXACT)
    add('mi_first_sideband', result['first_sideband'] == 8, value=result['first_sideband'])
    result = lle.modulational_instability(1.5)
    c = 1.5 + 36.0 * _MI_D2 / 2.0
    _close(add, 'mi_window_zeta_1.5', result['threshold_rho'], (2.0 * c - math.sqrt(c * c - 3.0)) / 3.0, _EXACT)
    add('mi_first_sideband_zeta_1.5', result['first_sideband'] == 6, value=result['first_sideband'])
    for factor, name in ((1.0 - 1e-4, 'below'), (1.0 + 1e-4, 'above')):
        driven = _lle(64, _MI_D2, math.sqrt(factor))
        state = driven.homogeneous(1.0)
        rho = float(state['rho'][0])
        growth = driven.stability(driven.uniform_spectrum(state['amplitude'][0]), 1.0)['growth']
        gain = float(np.max(driven.sideband_gain(1.0, rho)))
        add(f'mi_jacobian_{name}', (growth > 0.0) == (name == 'above') and abs(growth - gain) <= _EIGEN,
            value=growth, expected=gain, tolerance=_EIGEN, note='growth ~ -+1e-4 at f^2 = 1 -+ 1e-4')
    rho, zeta = 1.5, 1.0
    driven = _lle(64, _MI_D2, math.sqrt(rho * (1.0 + (zeta - rho) ** 2)))
    state = driven.homogeneous(zeta)
    _close(add, 'mi_state_rho', state['rho'][0], rho, _CUBIC)
    numeric = driven.stability(driven.uniform_spectrum(state['amplitude'][0]), zeta)['eigenvalues']
    k = zeta + driven.even_dispersion() - 2.0 * rho
    root = np.sqrt(rho * rho - k * k + 0j)
    analytic = np.concatenate([-1.0 + root, -1.0 - root])
    _close(add, 'mi_jacobian_spectrum', np.sort(numeric.real), np.sort(analytic.real), _EIGEN, scale=1.0,
           note='lines +-mu pair: each -1 +- sqrt(rho^2 - k_mu^2) twice; 0 and N/2 once each')


def _check_soliton(add):
    """Newton soliton at zeta = 20, f = 4.5 (d2 = 0.4, 256 lines) against the sech approximation, its balances, and the
    upper end of its branch against pi^2 f^2 / 8."""
    from .envelope import SECH_FWHM
    from .lugiato_lefever import soliton_approximation
    lle = _lle(_SOLITON_LINES, _SOLITON_D2, _SOLITON_DRIVE)
    zeta = _SOLITON_ZETA
    state = _attempt(add, 'soliton_newton', lambda: lle.soliton(zeta, tolerance=1e-12))
    if state is None:
        return
    spectrum = state['spectrum']
    psi = lle.field(spectrum)
    add('soliton_stable', bool(state['stable']), value=state['growth'], tolerance=1e-6)
    _close(add, 'soliton_residual', np.abs(lle.rate(spectrum, zeta)), 0.0, 1e-11, scale=_SOLITON_DRIVE)
    add('soliton_velocity', abs(state['velocity']) <= 1e-9, value=state['velocity'], note='even dispersion: at rest')
    _close(add, 'soliton_photon_balance', state['energy'], _SOLITON_DRIVE * spectrum[0].real, _BALANCE,
           note='sum |psi_mu|^2 = f Re psi_0 at a steady state')
    approximation = soliton_approximation(zeta, _SOLITON_DRIVE, _SOLITON_D2)
    background = lle.homogeneous(zeta)['amplitude'][0]
    excess = np.abs(psi - background) ** 2
    _close(add, 'soliton_peak', float(np.max(excess)), approximation['peak'], _SECH, note='|psi - psi_bg|^2 vs 2 zeta')
    _close(add, 'soliton_fwhm', _fwhm(excess, 2.0 * math.pi / _SOLITON_LINES), approximation['fwhm'], _SECH,
           note=f'{SECH_FWHM:.4f} sqrt(d2 / (2 zeta)) rad')
    modes = np.arange(10, 41)
    lines = np.abs(spectrum) ** 2
    decay = -0.5 * (np.polyfit(modes, np.log(lines[modes]), 1)[0] + np.polyfit(modes, np.log(lines[-modes]), 1)[0])
    _close(add, 'soliton_tail_decay', decay, approximation['tail_decay'], _SECH,
           note='ln line power falls by pi w per line (lines 10-40, both sides)')
    path = _attempt(add, 'soliton_existence_high', lambda: lle.continue_detuning(
        state, 1.5 * approximation['max_detuning'] + 0.5, step=0.5, min_step=1e-3))
    if path is not None:
        add('soliton_existence_fold', path['ended'] == 'fold', value=path['ended'])
        _close(add, 'soliton_existence_high', float(path['zeta'][-1]), approximation['max_detuning'], _EXISTENCE,
               note='pi^2 f^2 / 8')


def _check_physical(add):
    """Ring conversions and tables, homogeneous states vs KerrResonator 'travelling' (with K + G at thermal
    equilibrium), and the power balance and line spacing of a physical soliton."""
    from ..core.constants import C0, HBAR
    from .lugiato_lefever import (dispersion_from_resonances, fft_mode_numbers, integrated_dispersion, kerr_from_gamma,
                                  kerr_from_photon_coefficient)
    ring = _ring(_SOLITON_LINES)
    half = ring.rate_scale
    modes = fft_mode_numbers(_SOLITON_LINES)
    _close(add, 'ring_table_order', ring.dint, integrated_dispersion(modes, _SOLITON_D2 * half), _EXACT)
    gamma = _CARRIER * 2.4e-19 / (C0 * 1e-12)
    _close(add, 'kerr_from_gamma', kerr_from_gamma(gamma, C0 / 2.1, ring.d1), ring.kerr, _EXACT)
    _close(add, 'kerr_from_photon', kerr_from_photon_coefficient(-ring.kerr * HBAR * _CARRIER, _CARRIER), ring.kerr,
           _EXACT)
    table = np.arange(-20, 21)
    d2, d3 = 2.0 * math.pi * 20e6, 2.0 * math.pi * 0.5e6
    resonances = _CARRIER + ring.d1 * table + d2 * table ** 2 / 2.0 + d3 * table ** 3 / 6.0
    fitted = dispersion_from_resonances(table, resonances)
    _close(add, 'dispersion_from_resonances', [fitted['d1'], fitted['omega0']], [ring.d1 + d3 / 6.0, _CARRIER], _EXACT)
    _close(add, 'dispersion_table', fitted['dint'], d2 * table ** 2 / 2.0 + d3 * (table ** 3 - table) / 6.0, _CUBIC,
           note='D1 by the central difference absorbs D3 / 6')

    resonator = _resonator(ring)
    power = 3.0 * resonator.bistability_onset()['power']
    detunings = ring.detuning(np.linspace(-2.0, 8.0, 41))
    expected = resonator.steady_state(detunings, power)
    state = ring.homogeneous_state(detunings, power)
    same = np.array_equal(np.isnan(state['energy']), np.isnan(expected['energy']))
    add('ring_homogeneous_branches', same and bool(np.any(np.isfinite(expected['energy'][:, 1]))))
    _close(add, 'ring_homogeneous_energy', np.nan_to_num(state['energy']), np.nan_to_num(expected['energy']), _CUBIC)
    _close(add, 'ring_homogeneous_amplitude', np.nan_to_num(state['amplitude']), np.nan_to_num(expected['amplitude']),
           _CUBIC, note='b_0 = sqrt(kappa_e P) / (j (Delta - K E) + kappa / 2)')
    transmission = resonator.scattering(detunings, expected['energy'][:, 0])['S21']
    _close(add, 'ring_homogeneous_through', state['through_power'][:, 0], np.abs(transmission) ** 2 * power, _CUBIC)
    heated = dataclasses.replace(ring, thermal_shift=0.5 * ring.kerr, thermal_time=10.0 / ring.kappa)
    expected = _resonator(ring, 1.5 * ring.kerr).steady_state(detunings, power)['energy']
    _close(add, 'ring_thermal_equilibrium', np.nan_to_num(heated.homogeneous_state(detunings, power)['energy']),
           np.nan_to_num(expected), _CUBIC, note='thermal G = K / 2 at equilibrium acts as Kerr K + G')

    pump = ring.pump_power(_SOLITON_DRIVE)
    soliton = _attempt(add, 'ring_soliton', lambda: ring.soliton(ring.detuning(_SOLITON_ZETA), pump, tolerance=1e-12))
    if soliton is None:
        return
    lines = soliton['lines']
    total = float(np.sum(lines['through_power']) + np.sum(lines['drop_power'])) + ring.kappa_i * soliton['energy']
    _close(add, 'ring_power_balance', total, pump, _BALANCE, note='P = through + drop + kappa_i E')
    _close(add, 'ring_repetition_rate', soliton['repetition_rate'], ring.d1, _EXACT)
    _close(add, 'ring_soliton_detuning', soliton['detuning'], -_SOLITON_ZETA * half, _EXACT,
           note='Delta = sign(K) zeta kappa / 2 < 0: red-detuned pump')


# ---- dynamics ----
def check_circuit_lle_dynamics(add):
    """The integrator: settling on homogeneous states (both Kerr signs, a batch of detunings, the physical ring),
    sideband growth, conservation laws, order and adaptive steps, a detuning sweep, thermal equilibrium, the soliton as
    a fixed point and the Raman shift."""
    _check_settling(add)
    _check_growth(add)
    _check_conservation(add)
    _check_order(add)
    _check_sweep(add)
    _check_thermal(add)
    _check_soliton_dynamics(add)


def _check_settling(add):
    """From zero to the single homogeneous root (f^2 = 0.5, zeta = -1 and 0.5 as one batch) for both Kerr signs, and
    the physical ring at half its bistability onset power (energy and through power vs KerrResonator)."""
    zetas = np.array([-1.0, 0.5])
    for sign in (-1.0, 1.0):
        tag = 'minus' if sign < 0.0 else 'plus'
        lle = _lle(16, 0.05, math.sqrt(0.5), kerr_sign=sign)
        run = lle.integrate(np.zeros((2, 16)), 60.0, zetas, max_step=0.1, tolerance=1e-11, trace=False)
        _close(add, f'settled_amplitude_{tag}', run['final'][:, 0], lle.homogeneous(zetas)['amplitude'][:, 0],
               _SETTLED)
        _close(add, f'settled_sidebands_{tag}', np.abs(run['final'][:, 1:]), 0.0, _EXACT, scale=1.0)
    ring = _ring(16)
    resonator = _resonator(ring)
    power = 0.5 * resonator.bistability_onset()['power']
    detuning = float(ring.detuning(1.0))
    run = ring.integrate(power, detuning, 60.0 / ring.rate_scale, tolerance=1e-11, trace=False)
    expected = resonator.steady_state(detuning, power)
    _close(add, 'settled_ring_energy', float(np.sum(np.abs(run['final']) ** 2)), expected['energy'][0], _SETTLED)
    transmission = resonator.scattering(detuning, expected['energy'][0])['S21']
    _close(add, 'settled_ring_through', run['through_power'][-1, 0], abs(transmission) ** 2 * power, _SETTLED)


def _check_growth(add):
    """Sidebands of the homogeneous state rho = 1.5 at zeta = 1 (64 lines, d2 = 1/32) seeded with 1e-10 noise grow at
    the analytic rates between tau = 10 and 30; the fastest is line 11."""
    rho, zeta = 1.5, 1.0
    lle = _lle(64, _MI_D2, math.sqrt(rho * (1.0 + (zeta - rho) ** 2)))
    amplitude = lle.homogeneous(zeta)['amplitude'][0]
    generator = np.random.default_rng(1)
    start = lle.uniform_spectrum(amplitude) + 1e-10 * (generator.standard_normal(64)
                                                       + 1j * generator.standard_normal(64))
    run = lle.integrate(start, 30.0, zeta, tolerance=1e-11, record_times=[10.0, 30.0], trace=False)
    early, late = run['spectra']
    modes = np.arange(1, 32)
    measured = np.log(np.abs(late[modes]) / np.abs(early[modes])) / 20.0
    analytic = lle.sideband_gain(zeta, rho)[modes]
    growing = analytic > 0.2
    _close(add, 'mi_growth_rates', measured[growing], analytic[growing], _GROWTH, scale=1.0,
           note='-1 + sqrt(rho^2 - k_mu^2), k_mu = zeta + d2 mu^2 / 2 - 2 rho')
    # the fastest of the growing lines: the others are driven by four-wave mixing of these, not at their own rate
    fastest = int(modes[growing][np.argmax(measured[growing])])
    add('mi_fastest_sideband', fastest == int(modes[np.argmax(analytic)]) == 11, value=fastest)


def _check_conservation(add):
    """Lossless, unpumped (128 lines, d2 = 0.1, d3 = 0.02): the photon number sum |psi_mu|^2 / (1 + tau_s mu D1) with
    Raman and self-steepening, and the Hamiltonian sum (d_mu - s zeta) |psi_mu|^2 + (s / 2) mean |psi|^4 of Kerr
    alone, over tau = 2 from a 1.5 sech(theta / 0.3) pulse."""
    from .lugiato_lefever import fft_mode_numbers, raman_spectrum
    modes = fft_mode_numbers(128)
    shock = 1.0 + modes * _RAMAN_D1 / _CARRIER
    full = _lle(128, 0.1, 0.0, d3=0.02, loss=0.0, raman_fraction=0.18, raman_spectrum=raman_spectrum(modes * _RAMAN_D1),
                shock=shock)
    start = full.spectrum(1.5 / np.cosh((full.angles - math.pi) / 0.3))

    def photons(spectrum):
        return float(np.sum(np.abs(spectrum) ** 2 / shock))
    run = full.integrate(start, 2.0, 0.7, tolerance=1e-11, trace=False)
    _close(add, 'conserved_photon_number', photons(run['final']), photons(start), _CONSERVED,
           note='Raman and shock on: sum |psi_mu|^2 / (1 + tau_s mu D1)')
    kerr = _lle(128, 0.1, 0.0, d3=0.02, loss=0.0)
    zeta = 3.0

    def hamiltonian(spectrum):
        linear = float(np.sum((kerr.dispersion - kerr.kerr_sign * zeta) * np.abs(spectrum) ** 2))
        nonlinear = 0.5 * kerr.kerr_sign * float(np.mean(np.abs(kerr.field(spectrum)) ** 4))
        return linear + nonlinear, abs(linear) + abs(nonlinear)
    run = kerr.integrate(start, 2.0, zeta, tolerance=1e-11, trace=False)
    after, before = hamiltonian(run['final']), hamiltonian(start)
    _close(add, 'conserved_hamiltonian', after[0], before[0], _CONSERVED, scale=before[1])


def _check_order(add):
    """Fixed steps h = 0.04 / 0.02 against h = 0.0025 (64 lines, f = 1, zeta = 3, from 2 sech(theta / 0.5) over tau =
    1): fourth order; an adaptive run at tolerance 1e-10 on the reference."""
    lle = _lle(64, 0.05, 1.0)
    start = lle.spectrum(2.0 / np.cosh((lle.angles - math.pi) / 0.5))

    def final(step):
        return lle.integrate(start, 1.0, 3.0, max_step=step, tolerance=None, trace=False)['final']
    reference = final(0.0025)
    errors = [_rms(final(step) - reference) for step in (0.04, 0.02)]
    order = math.log2(errors[0] / errors[1]) if errors[1] > 0.0 else math.nan
    add('integrator_order', _ORDER[0] <= order <= _ORDER[1], value=order, errors=errors, bounds=list(_ORDER))
    adaptive = lle.integrate(start, 1.0, 3.0, tolerance=1e-10, trace=False)['final']
    _close(add, 'integrator_adaptive', adaptive, reference, _ADAPTIVE, scale=_rms(reference))


def _check_sweep(add):
    """A linear sweep zeta = -3 -> 3 over tau = 600 at f^2 = 0.5 (single-valued, no instability): the traced detuning
    is the line and the traced energy follows the cubic (quasi-static)."""
    from .resonators import scaled_roots
    lle = _lle(16, 0.05, math.sqrt(0.5))
    run = lle.integrate(np.zeros(16), 600.0, -3.0, 3.0, max_step=0.5, tolerance=1e-8)
    times = run['trace_times']
    _close(add, 'sweep_detuning_trace', run['trace_detuning'], -3.0 + 6.0 * times / 600.0, _EXACT, scale=3.0)
    late = times >= 20.0
    rho = scaled_roots(run['trace_detuning'][late], 0.5)[:, 0]
    _close(add, 'sweep_quasi_static', run['trace_energy'][late], rho, _SWEEP, scale=float(np.max(rho)))


def _check_thermal(add):
    """The physical ring (8 lines) with a thermal shift G = K / 2 and tau_th = 10 / kappa pumped on the cold resonance
    at f^2 = 0.3: after 24 thermal times the energy is KerrResonator's with K + G and the shift is G E."""
    ring = _ring(8)
    heated = dataclasses.replace(ring, thermal_shift=0.5 * ring.kerr, thermal_time=10.0 / ring.kappa)
    power = heated.pump_power(math.sqrt(0.3))
    expected = _resonator(ring, 1.5 * ring.kerr).steady_state(0.0, power)['energy'][0]
    run = heated.integrate(power, 0.0, 120.0 / heated.rate_scale, max_step=0.5 / heated.rate_scale, tolerance=1e-10,
                           trace=False)
    energy = float(np.sum(np.abs(run['final']) ** 2))
    _close(add, 'thermal_equilibrium_energy', energy, expected, _THERMAL)
    _close(add, 'thermal_equilibrium_shift', run['thermal_shift'][-1], 0.5 * ring.kerr * energy, _THERMAL)


def _check_soliton_dynamics(add):
    """The Newton soliton (zeta = 20, f = 4.5) stays put under the integrator; with silica Raman at D1 = 2 pi 200 GHz it
    shifts to lower frequencies (negative centroid sum mu |psi_mu|^2) by about the first-moment estimate t_R mean
    (d|psi|^2 / dtheta)^2 / 2 (t_R = f_R D1 int t h_R), stays a soliton, and Newton in a moving frame polishes it."""
    from .lugiato_lefever import fft_mode_numbers, raman_delay, raman_spectrum
    lle = _lle(_SOLITON_LINES, _SOLITON_D2, _SOLITON_DRIVE)
    zeta = _SOLITON_ZETA
    state = _attempt(add, 'dynamics_soliton_newton', lambda: lle.soliton(zeta, tolerance=1e-12))
    if state is None:
        return
    run = lle.integrate(state['spectrum'], 5.0, zeta, tolerance=1e-10, trace=False)
    _close(add, 'soliton_fixed_point', lle.field(run['final']), lle.field(state['spectrum']), _FIXED_POINT,
           scale=math.sqrt(state['peak']))
    modes = fft_mode_numbers(_SOLITON_LINES)
    resting = float(np.sum(modes * np.abs(state['spectrum']) ** 2))
    add('raman_free_centroid', abs(resting) <= 1e-9 * state['energy'], value=resting)
    fraction = 0.18
    raman = _lle(_SOLITON_LINES, _SOLITON_D2, _SOLITON_DRIVE, raman_fraction=fraction,
                 raman_spectrum=raman_spectrum(modes * _RAMAN_D1))
    shifted = raman.integrate(state['spectrum'], 12.0, zeta, tolerance=1e-8, trace=False)['final']
    centroid = float(np.sum(modes * np.abs(shifted) ** 2))
    intensity = np.abs(raman.field(shifted)) ** 2
    slope = raman.field(1j * modes * raman.spectrum(intensity)).real
    estimate = -fraction * _RAMAN_D1 * raman_delay() * float(np.mean(slope ** 2)) / 2.0
    add('raman_red_shift', centroid < 0.0, value=centroid, note='lines mu at omega_p + mu D1: red = negative')
    ratio = centroid / estimate
    add('raman_shift_size', _RAMAN[0] <= ratio <= _RAMAN[1], value=ratio, estimate=estimate, bounds=list(_RAMAN))
    add('raman_soliton_kept', float(np.max(intensity)) > zeta, value=float(np.max(intensity)), note='peak > zeta')
    polished = _attempt(add, 'raman_newton', lambda: raman.steady_state(shifted, zeta, moving=True))
    if polished is not None:
        _close(add, 'raman_newton_centroid', float(np.sum(modes * np.abs(polished['spectrum']) ** 2)), centroid,
               _NEWTON_POLISH)
        add('raman_newton_moving', polished['velocity'] != 0.0, value=polished['velocity'])
