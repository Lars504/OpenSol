"""Self-test checks of circuit.pulse_propagation (CPU, no model run) against closed forms: the split step of
circuit.envelope and the fundamental soliton, third-order dispersion, tabulated dispersion, two-photon absorption and
its carriers, the steepening of a pulse without dispersion, the Raman shift of a soliton, photon number, dispersive
waves, shot noise, refusals; second-harmonic pulses (depleted, with walk-off, poled, photon number). The SelfTestCases
that run them live in model.selftests_analytic, which passes its SubChecks.add."""
import math

import numpy as np

from .selftests import _close, _raises

# Tolerances (relative unless named otherwise) and why; estimated, not yet calibrated by a run:
_EXACT = 1e-10          # closed forms the scheme reproduces to round-off (linear propagation, sums)
_SPLIT_STEP = 1e-4      # the old split step at h = L_D / 400: its own error ~1e-5 of the peak amplitude
_SOLITON = 1e-6         # fundamental soliton over 2 L_D at 1e-10 per step
_TPA = 1e-7             # uniform light at 1e-11 per step
_WEAK = 1e-5            # first-order formulas at phases and losses of 1e-3 (absolute, their square 1e-6)
_CARRIERS = 1e-3        # carrier density by the trapezoidal rule at dt = T0 / 25: ~1e-4
_STEEPENING = 1e-5      # P(T) = P0(T - 3 gamma tau_s P z), 0.3 of the shock distance
_RAMAN = 1e-2           # Gordon's formula at T0 = 1 ps: the terms left out are ~2e-3
_PHOTONS = 1e-7         # conserved sums and loss balances at 1e-9 per step or finer
_DISPERSIVE = 0.04      # resonance with the soliton at rest in frequency; its recoil and the line spacing ~ 1 - 2 %
_NOISE = 0.1            # mean photons per line over 8 x 512 lines: standard error 1 / 64
_TANH = 1e-7            # depleted harmonic
_UNDEPLETED = 5e-6      # weak conversion: depletion (1e-3)^2


def _centroid(result):
    """Mean offset [rad/s] of the spectrum of a run."""
    power = np.abs(result['spectrum']) ** 2
    return float(np.sum(result['omega'] * power) / np.sum(power))


# ---- one pulse ----
def check_pulse_propagation(add):
    _check_split_step(add)
    _check_dispersion(add)
    _check_two_photon(add)
    _check_carriers(add)
    _check_steepening(add)
    _check_raman(add)
    _check_photons(add)
    _check_dispersive_wave(add)
    _check_noise(add)
    _check_refusals(add)


def _check_split_step(add):
    """beta2 = -20 ps^2/km, gamma = 2 1/(W km), T0 = 100 fs (L_D = 0.5 m): an N = 1.5 pulse with loss against
    envelope.propagate over L_D; the fundamental soliton over 2 L_D; two runs in one batch."""
    from .envelope import dispersion_length, fundamental_soliton, propagate, sech_pulse, soliton_power, time_grid
    from .pulse_propagation import NonlinearGuide
    beta2, gamma, t0 = -2e-26, 2e-3, 1e-13
    length = dispersion_length(t0, beta2)
    times, dt = time_grid(256, 40.0 * t0)
    peak = soliton_power(t0, beta2, gamma)
    pulses = np.stack([sech_pulse(times, t0, 2.25 * peak), sech_pulse(times, t0, peak)])
    lossy = NonlinearGuide(1.2e15, gamma, beta2, alpha=0.4, shock_time=0.0).propagate(pulses, dt, length, 1e-9)
    old = propagate(pulses, dt, length, 400, beta2, gamma, alpha=0.4)['envelope']
    _close(add, 'split_step_equation', lossy['envelope'], old, _SPLIT_STEP, scale=1.5 * math.sqrt(peak))
    _close(add, 'loss_energy', lossy['energy'][-1] / lossy['energy'][0], np.full(2, math.exp(-0.4 * length)), _TPA)
    _close(add, 'loss_balance', lossy['balance_error'], np.zeros(2), _PHOTONS, scale=1.0)
    run = NonlinearGuide(1.2e15, gamma, beta2, shock_time=0.0).propagate(pulses[1], dt, 2.0 * length, 1e-10,
                                                                    n_records=2)
    _close(add, 'soliton', run['records'], [fundamental_soliton(times, z, t0, beta2, gamma) for z in run['z']],
           _SOLITON, scale=math.sqrt(peak))


def _check_dispersion(add):
    """Linear guides: one line picks exp(-j beta3 Omega^3 L / 6) at its true side of the carrier, a Gaussian exp(-T^2 /
    (2 T0^2)) is delayed by beta3 L / (4 T0^2) on average; k(omega) = 1.5 omega / c + (beta2 / 2) x^2 + (beta3 / 6) x^3,
    x = omega - omega1, tabulated and re-expanded around another carrier."""
    from ..core.constants import C0
    from ..core.model_check import ModelCheck
    from .envelope import time_grid
    from .pulse_propagation import NonlinearGuide, dispersion_operator, tabulated_wavenumber
    beta3, t0 = 1e-40, 5e-14
    times, dt = time_grid(256, 40.0 * t0)
    guide = NonlinearGuide(1.2e15, dispersion=(0.0, beta3))
    offset = 2.0 * math.pi * 5.0 / (256 * dt)
    line = guide.propagate(np.exp(1j * offset * times), dt, 10.0, time_edge=None)['envelope']
    _close(add, 'third_order_line', line, np.exp(1j * (offset * times - beta3 * offset ** 3 * 10.0 / 6.0)), _EXACT)
    power = np.abs(guide.propagate(np.exp(-0.5 * (times / t0) ** 2), dt, 1.0)['envelope']) ** 2
    _close(add, 'third_order_delay', np.sum(times * power) / np.sum(power), beta3 / (4.0 * t0 * t0), 1e-8,
           note='1 m: 0.2 T0')
    omega1, omega0, beta2 = 1.2e15, 1.3e15, -2e-26
    frequencies = np.linspace(0.8e15, 1.7e15, 60)
    x, shift = frequencies - omega1, omega0 - omega1
    wavenumbers = 1.5 * frequencies / C0 + 0.5 * beta2 * x ** 2 + beta3 / 6.0 * x ** 3
    table = tabulated_wavenumber(frequencies, wavenumbers, omega0)
    local = beta2 + beta3 * shift
    offsets = np.linspace(-4e14, 3e14, 29)
    _close(add, 'table_dispersion', table['dispersion'](offsets), dispersion_operator((local, beta3), offsets), 1e-7,
           note='a cubic: the spline holds it up to the round-off of k ~ 1e7 1/m')
    _close(add, 'table_slope', table['k1'], 1.5 / C0 + beta2 * shift + 0.5 * beta3 * shift ** 2, _EXACT)
    _close(add, 'table_beta2', table['beta2'], local, 1e-7)
    # 1 / T0 = 2e14 rad/s: 0.2 % of the light lies above the table (+4e14 rad/s), nothing at the end of the band
    short = np.exp(-0.5 * ((np.arange(256) - 128) * 4e-15 / 5e-15) ** 2)
    texts = []
    NonlinearGuide(omega0, dispersion=table['dispersion']).propagate(short, 4e-15, 1e-3,
                                                                     model_check=ModelCheck('warning', texts.append))
    add('light_outside_table_reported', len(texts) == 1 and 'dispersion is known' in texts[0], value=len(texts))


def _check_two_photon(add):
    """Uniform light: P = P0 / (1 + r P0 z), phase -(gamma / r) ln(1 + r P0 z) at r P0 z = 2; the shock factor leaves
    both alone and the energy lost is counted."""
    from .pulse_propagation import NonlinearGuide
    gamma, r, power, length = 300.0, 100.0, 1.0, 0.02
    run = NonlinearGuide(1.2e15, gamma, two_photon=r).propagate(np.full(16, math.sqrt(power)), 1e-13, length, 1e-11,
                                                                time_edge=None)
    growth = 1.0 + r * power * length
    expected = math.sqrt(power / growth) * np.exp(-1j * gamma / r * math.log(growth))
    _close(add, 'two_photon_closed_form', run['envelope'], np.full(16, expected), _TPA, scale=abs(expected))
    _close(add, 'two_photon_lost', run['lost_two_photon'], 16e-13 * power * (1.0 - 1.0 / growth), _TPA)


def _check_carriers(add):
    """A silicon-like guide: density behind a sech pulse r P0^2 T0 (tanh - tanh^3 / 3 + 2 / 3) / (2 hbar omega0 A_c);
    over a length of small phases ln(A / A0) = -(r P + sigma N) z / 2 - j (gamma P + k_c N) z; the counted losses
    close."""
    from ..core.constants import C0, HBAR
    from .envelope import sech_pulse, time_grid
    from .pulse_propagation import NonlinearGuide
    omega0, r, area, t0, power = 1.2e15, 50.0, 1e-13, 1e-12, 10.0
    guide = NonlinearGuide(omega0, 200.0, two_photon=r, shock_time=0.0, carrier_area=area, carrier_absorption=1.45e-21,
                           carrier_index=-1.35e-27)
    times, dt = time_grid(1024, 40.0 * t0)
    pulse = sech_pulse(times, t0, power)
    front = np.tanh(times / t0)
    density = r * power ** 2 * t0 / (2.0 * HBAR * omega0 * area) * (front - front ** 3 / 3.0 + 2.0 / 3.0)
    _close(add, 'carrier_density', guide.carrier_density(pulse, dt), density, _CARRIERS)
    length = 5e-7                                       # gamma P0 z = 1e-3
    profile = np.abs(pulse) ** 2
    central = np.abs(times) < 5.0 * t0
    change = np.log(guide.propagate(pulse, dt, length)['envelope'][central] / pulse[central])
    expected = (-0.5 * (r * profile + 1.45e-21 * density) - 1j * (200.0 * profile - omega0 / C0 * 1.35e-27 * density)
                )[central] * length
    _close(add, 'carrier_loss_and_index', change, expected, _WEAK, scale=1.0)
    long = guide.propagate(pulse, dt, 2e-3, 1e-9)
    _close(add, 'carrier_balance', long['balance_error'], 0.0, _PHOTONS, scale=1.0)
    add('carriers_absorb', float(long['lost_carriers']) > 0.0, value=float(long['lost_carriers'] / long['action'][0]))


def _check_steepening(add):
    """Gaussian exp(-(T / T0)^2) of power, tau_s = 0.01 T0, no dispersion, 0.3 of the shock distance sqrt(e / 2) T0 /
    (3 gamma tau_s P0): P(T) = P0(T - 3 gamma tau_s P(T) z), the peak later by 3 gamma tau_s P0 z."""
    from .envelope import time_grid
    from .pulse_propagation import NonlinearGuide
    t0, shock, gamma, power = 1e-12, 1e-14, 1.0, 1.0
    times, dt = time_grid(512, 17.0 * t0)
    length = 0.3 * math.sqrt(math.e / 2.0) * t0 / (3.0 * gamma * shock * power)
    run = NonlinearGuide(1e14, gamma, shock_time=shock).propagate(
        math.sqrt(power) * np.exp(-0.5 * (times / t0) ** 2), dt, length, 1e-10)
    steep = np.abs(run['envelope']) ** 2
    _close(add, 'steepening', steep, power * np.exp(-((times - 3.0 * gamma * shock * steep * length) / t0) ** 2),
           _STEEPENING)
    add('steep_trailing_edge', -np.min(np.diff(steep)) > 1.3 * np.max(np.diff(steep)),
        value=float(-np.min(np.diff(steep)) / np.max(np.diff(steep))), note='slope of the back over the front')


def _check_raman(add):
    """Fundamental soliton T0 = 1 ps with the response of silica over 5 L_D: centroid -8 |beta2| T_R z / (15 T0^4)."""
    from .envelope import dispersion_length, sech_pulse, soliton_power, time_grid
    from .lugiato_lefever import raman_delay
    from .pulse_propagation import NonlinearGuide
    beta2, gamma, t0, fraction = -2e-26, 2e-3, 1e-12, 0.18
    length = 5.0 * dispersion_length(t0, beta2)
    times, dt = time_grid(256, 30.0 * t0)
    run = NonlinearGuide(1.2e15, gamma, beta2, raman_fraction=fraction, shock_time=0.0).propagate(
        sech_pulse(times, t0, soliton_power(t0, beta2, gamma)), dt, length, 1e-10)
    _close(add, 'raman_soliton_shift', _centroid(run),
           -8.0 * abs(beta2) * fraction * raman_delay() * length / (15.0 * t0 ** 4), _RAMAN, note='rad/s, red')


def _check_photons(add):
    """An N = 2 pulse of 50 fs over 2 L_D with third-order dispersion, Raman response and self-steepening: photons kept,
    energy lost to the glass; without Raman the energy is kept too."""
    from .envelope import dispersion_length, sech_pulse, soliton_power, time_grid
    from .pulse_propagation import NonlinearGuide
    beta2, gamma, t0 = -2e-26, 2e-3, 5e-14
    length = 2.0 * dispersion_length(t0, beta2)
    times, dt = time_grid(512, 40.0 * t0)
    pulse = sech_pulse(times, t0, soliton_power(t0, beta2, gamma, 2.0))
    for name, fraction in (('raman', 0.18), ('prompt', 0.0)):
        run = NonlinearGuide(1.2e15, gamma, (beta2, 5e-41), raman_fraction=fraction).propagate(
            pulse, dt, length, 1e-9)
        _close(add, f'photon_number_{name}', run['action'][-1], run['action'][0], _PHOTONS)
        kept = float(run['energy'][-1] / run['energy'][0])
        if fraction:
            add('raman_takes_energy', 0.5 < kept < 1.0 - 1e-4, value=kept)
        else:
            _close(add, 'energy_without_raman', kept, 1.0, _PHOTONS)


def _check_dispersive_wave(add):
    """Fundamental soliton with delta3 = beta3 / (6 |beta2| T0) = 0.08 over 10 L_D: the wave it sheds on the blue side
    peaks where D(Omega) - beta3 Omega / (6 T0^2) = gamma P0 / 2."""
    from .envelope import dispersion_length, sech_pulse, soliton_power, time_grid
    from .pulse_propagation import NonlinearGuide, dispersive_wave_offsets
    beta2, gamma, t0 = -2e-26, 2e-3, 1e-13
    beta3 = 0.08 * 6.0 * abs(beta2) * t0
    times, dt = time_grid(1024, 120.0 * t0)
    peak = soliton_power(t0, beta2, gamma)
    run = NonlinearGuide(1.2e15, gamma, (beta2, beta3), shock_time=0.0).propagate(
        sech_pulse(times, t0, peak), dt, 10.0 * dispersion_length(t0, beta2), 1e-9)
    offsets = dispersive_wave_offsets((beta2, beta3), 0.5 * gamma * peak, beta3 / (6.0 * t0 * t0))
    add('dispersive_wave_roots', offsets.size == 1, value=int(offsets.size))
    side = run['omega'] > 4.5 / t0
    found = float(run['omega'][side][np.argmax(np.abs(run['spectrum'][side]) ** 2)])
    _close(add, 'dispersive_wave', found, float(offsets[-1]), _DISPERSIVE)


def _check_noise(add):
    from ..core.constants import HBAR
    from .pulse_propagation import shot_noise
    n, dt, omega0 = 512, 5e-15, 2e15
    noise = shot_noise(n, dt, omega0, seed=3, shape=(8,))
    add('noise_repeats', bool(np.array_equal(noise, shot_noise(n, dt, omega0, seed=3, shape=(8,)))))
    frequencies = omega0 + 2.0 * math.pi * np.fft.fftfreq(n, dt)
    photons = np.abs(np.fft.fft(noise, axis=-1, norm='forward')) ** 2 * n * dt / (HBAR * frequencies)
    _close(add, 'noise_photons', np.mean(photons), 0.5, _NOISE)


def _check_refusals(add):
    from ..core.model_check import ModelCheck
    from .envelope import sech_pulse, time_grid
    from .pulse_propagation import NonlinearGuide
    times, dt = time_grid(128, 40e-13)
    pulse = sech_pulse(times, 1e-13, 1.0)
    guide = NonlinearGuide(1.2e15, 2e-3, -2e-26, alpha=-0.1)
    _raises(add, 'refuses_gain', lambda: guide.propagate(pulse, dt, 0.1))
    texts = []
    gain = guide.propagate(pulse, dt, 0.1, model_check=ModelCheck('warning', texts.append))
    _close(add, 'gain_overridden', gain['energy'][-1] / gain['energy'][0], math.exp(0.01), _TPA)
    add('gain_reported', len(texts) == 1, value=len(texts))
    passive = NonlinearGuide(1.2e15, 2e-3, -2e-26)
    _raises(add, 'refuses_time_edge', lambda: passive.propagate(np.roll(pulse, 64), dt, 0.1))
    _raises(add, 'refuses_band_edge', lambda: passive.propagate(pulse * np.exp(1j * math.pi / dt * times), dt, 0.1))
    _raises(add, 'refuses_frequencies_below_zero', lambda: passive.propagate(pulse, 2e-15, 0.1))
    _raises(add, 'refuses_carriers_without_area', lambda: NonlinearGuide(1.2e15, two_photon=1.0, carrier_index=-1e-27))


# ---- second harmonic ----
def check_second_harmonic_pulses(add):
    """Pulses of 1 ps at 193 THz and their second harmonic: matched and depleted (each instant on its own), weak with
    walk-off and dispersion, poled in ten domains, and photon number with everything on."""
    from .envelope import time_grid
    from .pulse_propagation import poling_walls, propagate_second_harmonic
    t0, coupling, power, omega0 = 1e-12, 100.0, 1.0, 1.2e15        # s, 1/(sqrt(W) m), W, rad/s
    times, dt = time_grid(256, 30.0 * t0)
    pulse = math.sqrt(power) * np.exp(-0.5 * (times / t0) ** 2)
    length = 1.2 / (coupling * math.sqrt(power))
    run = propagate_second_harmonic(pulse, dt, length, coupling, tolerance=1e-11)
    _close(add, 'depleted_tanh', np.abs(run['harmonic']) ** 2, (pulse * np.tanh(coupling * pulse * length)) ** 2, _TANH)
    _close(add, 'depleted_phase', run['harmonic'][128] / abs(run['harmonic'][128]), -1j, _TANH)

    # weak: kappa sqrt(P) L = 1e-3; 3 ps of walk-off, Delta k L = 2, harmonic beta2 L = 0.2 ps^2
    weak, length = 1e-3 * pulse, 0.01
    mismatch, walk_off, beta2 = 2.0 / length, 3e-12 / length, 0.2e-24 / length
    run = propagate_second_harmonic(weak, dt, length, coupling, mismatch, walk_off, harmonic_dispersion=beta2,
                                    tolerance=1e-11)
    omega = run['omega']
    turn = (mismatch + walk_off * omega + 0.5 * beta2 * omega ** 2) * length
    square = np.fft.fft(weak ** 2, norm='forward')
    expected = -1j * coupling * length * square * np.sinc(0.5 * turn / math.pi) * np.exp(-0.5j * turn)
    _close(add, 'walk_off_spectrum', np.fft.fft(run['harmonic'], norm='forward'), expected, _UNDEPLETED)
    period = 2.0 * math.pi / (2000.0 / length)
    guide = 5.0 * period
    walls = poling_walls(guide, period)
    add('poling_walls', walls.size == 9, value=int(walls.size))
    uniform = np.full(16, 1e-3 / (coupling * guide))
    poled = propagate_second_harmonic(uniform, dt, guide, coupling, 2000.0 / length, walls=walls, tolerance=1e-11,
                                      time_edge=None)
    amplitude = coupling * uniform[0] ** 2 * guide * 2.0 / math.pi
    _close(add, 'poled_two_over_pi', np.abs(poled['harmonic']), np.full(16, amplitude), _UNDEPLETED)

    # everything on: energy, and photons with the frequency factors
    run = propagate_second_harmonic(pulse, dt, 0.02, coupling, 50.0, 1e-10, (-2e-24, 1e-37), 5e-24, omega0=omega0,
                                    tolerance=1e-10, n_records=2)
    energy = run['pump_energy'] + run['harmonic_energy']
    _close(add, 'pair_energy', energy[-1], energy[0], _PHOTONS)
    omega = run['omega']

    def photons(first, second):
        lines = np.abs(np.fft.fft(first)) ** 2 / (1.0 + omega / omega0)
        return float(np.sum(lines + np.abs(np.fft.fft(second)) ** 2 / (1.0 + omega / (2.0 * omega0))))
    counts = [photons(*pair) for pair in zip(run['pump_records'], run['harmonic_records'])]
    _close(add, 'pair_photons', counts, np.full(3, counts[0]), _PHOTONS, note='N_1 + 2 N_2')
    add('pair_converts', float(run['harmonic_energy'][-1]) > 0.05 * float(energy[0]),
        value=float(run['harmonic_energy'][-1] / energy[0]))
    _raises(add, 'refuses_walls_outside', lambda: propagate_second_harmonic(pulse, dt, 0.01, coupling, walls=[0.02]))
