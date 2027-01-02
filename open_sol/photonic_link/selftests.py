"""Self-test checks of the optical link package (CPU, no model run) against closed forms: pattern and filter properties,
modulator transfer and small-signal response, dispersion, Kerr effect and S-parameter blocks, receiver noise, bit error
rates of ideal two- and four-level signals, and one complete link from a laser transient to an eye diagram. The
SelfTestCases that run them live in model.selftests_analytic, which passes its SubChecks (photonic_link imports no
model)."""
import math

import numpy as np

from ..core.constants import C0, ELEMENTARY_CHARGE, K_B

# Tolerances and why (reasoned, not calibrated):
_EXACT = 1e-9            # products and transforms at round-off
_RING = 1e-3             # one resonance against all of the ring: (kappa / 2 FSR)^2 / 24 = 7e-5, detuning (0.1)^2 / 24
_RING_STEP = 3e-3        # and linear interpolation of a 20 ps pulse in 1 ps steps, 3e-4
_SOLITON = 5e-3          # split steps of 1/20 of the dispersion length, second order
_NOISE = 2e-5            # a real filter has no imaginary part at the highest frequency: 3e-6; ringing of the step
_THRESHOLD = 3e-3        # threshold search and the one missing symbol of a sequence of 127
_CONFIDENCE = 1.0 - 1e-5     # of the intervals that must hold the known rate
_CARRIER = C0 / 1.55e-6


def _close(checks, name, value, expected, tolerance, scale=None):
    """max |value - expected| / scale (default: the largest |expected|) within the tolerance."""
    value, expected = np.asarray(value), np.asarray(expected)
    scale = np.max(np.abs(expected)) if scale is None else scale
    checks.add_error(name, np.max(np.abs(value - expected)) / scale, tolerance,
                     value=str(value) if value.ndim == 0 else None)


def _tail(x):
    """1/2 erfc(x / sqrt(2)): a Gaussian beyond x standard deviations."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _phasor(signal, cycles=1):
    """Complex amplitude p of Re{p exp(j w t)} at `cycles` periods in the record."""
    return 2.0 * np.fft.fft(signal)[cycles] / signal.size


def check_link_signals(checks):
    """Pseudo-random sequences, Gray code, edges of the drive waveform, low-pass responses."""
    from .signals import (PRBS_TAPS, bessel_thomson, drive_waveform, filtered, first_order, prbs, second_order,
                          symbols_from_bits)
    for order in (7, 9, 11, 13, 15):       # balance and the flat autocorrelation -1 of a maximal-length sequence
        bits = prbs(order)
        spectrum = np.abs(np.fft.fft(1.0 - 2.0 * bits)) ** 2
        off_peak = np.fft.ifft(spectrum).real[1:]
        checks.add(f'sequence_{order}', bits.size == 2 ** order - 1 and int(bits.sum()) == 2 ** (order - 1)
                   and np.max(np.abs(off_peak + 1.0)) < 1e-6)
        longer, lags = prbs(order, bits.size + 40, register=5), PRBS_TAPS[order]
        parity = sum(longer[order - lag:longer.size - lag].astype(int) for lag in lags) % 2
        checks.add(f'polynomial_{order}', np.array_equal(parity, longer[order:])
                   and np.array_equal(longer[-40:], longer[:40]))
    checks.add('gray_code', symbols_from_bits([0, 0, 0, 1, 1, 1, 1, 0], levels=4).tolist() == [0, 1, 2, 3])
    checks.add_raises('odd_pairs', lambda: symbols_from_bits(prbs(7), levels=4))
    checks.add_raises('no_period_of_31', lambda: prbs(31))

    wave = drive_waveform(np.array([0, 1, 1, 0]), (-1.0, 3.0), 8, rise=0.5).reshape(4, 8)
    expected = -1.0 + 4.0 * np.array([[0.0] * 7 + [0.25], [0.5, 0.75] + [1.0] * 6, [1.0] * 7 + [0.75],
                                      [0.5, 0.25] + [0.0] * 6])
    _close(checks, 'linear_edges', wave, expected, 1e-12)
    cosine = drive_waveform(np.array([0, 1]), (0.0, 1.0), 8, rise=0.5, cosine=True)
    checks.add_relative('cosine_edge', cosine[9], 0.5 + 0.5 * math.sin(0.25 * math.pi), 1e-12)

    band, cycles, size = 10e9, 4, 256
    step = cycles / (size * band)
    cycle = 2.0 * math.pi * cycles * np.arange(size) / size
    for name, response in (('first', first_order(band)), ('second', second_order(band)),
                           ('bessel', bessel_thomson(band))):
        checks.add_relative(f'{name}_half_power', abs(response(band)) ** 2, 0.5, 1e-12)
    _close(checks, 'filter_lags', filtered(np.cos(cycle), step, first_order(band)),
           math.sqrt(0.5) * np.cos(cycle - 0.25 * math.pi), _EXACT)
    low = 0.1 * band                       # delay 1 / w_0 of the Bessel filter, flat to the 8th order of f / w_0
    checks.add_relative('bessel_delay', -np.angle(bessel_thomson(band)(low)) / low, 2.113917674904216 / band, 1e-8)


def check_link_modulators(checks):
    """Mach-Zehnder transfer, chirp, extinction and bandwidth; the ring against circuit.ring_all_pass, its static
    limit, its linearised response and its energy balance."""
    from ..circuit import ring_add_drop, ring_all_pass
    from .modulators import MachZehnder, PhaseSection, phase_section_from_modes, ring_modulator
    from .signals import first_order
    v_pi = 4.0
    arm = PhaseSection((0.0, math.pi / v_pi))
    voltage = np.linspace(-6.0, 6.0, 25)
    both = MachZehnder(arm, arm, bias_phase=0.3, loss_db=3.0)
    ports = [np.abs(port) ** 2 for port in both.transmission(0.5 * voltage, -0.5 * voltage)]
    loss = 10.0 ** -0.3
    _close(checks, 'transfer', ports[0], loss * np.cos(0.5 * (math.pi * voltage / v_pi + 0.3)) ** 2, 1e-12)
    _close(checks, 'complementary_port', ports[1], loss - ports[0], 1e-12, scale=loss)
    single = MachZehnder(arm, arm).transmission(voltage, 0.0)[0]
    half = 0.5 * math.pi * voltage / v_pi
    _close(checks, 'single_drive_chirp', single, np.cos(half) * np.exp(-1j * half), 1e-12)
    uneven = [abs(MachZehnder(arm, arm, split=0.6, combine=0.6).transmission(v, 0.0)[0]) ** 2 for v in (0.0, v_pi)]
    checks.add_relative('extinction', uneven[0] / uneven[1], 1.0 / 0.2 ** 2, 1e-9)

    band, size, cycles = 20e9, 256, 4      # half of the electrical power is left at the bandwidth, 45 deg late
    step, tone = cycles / (size * band), np.cos(2.0 * math.pi * cycles * np.arange(size) / size)
    slow = PhaseSection((0.0, math.pi / v_pi), response=first_order(band))
    drive = 1e-3 * v_pi * tone
    light = MachZehnder(slow, slow, bias_phase=0.5 * math.pi).modulate(np.ones(size), 0.5 * drive, -0.5 * drive, step)
    _close(checks, 'small_signal_bandwidth', _phasor(np.abs(light) ** 2, cycles),
           -0.5e-3 * math.pi * math.sqrt(0.5) * np.exp(-0.25j * math.pi), 1e-5)

    bias = np.linspace(0.0, 4.0, 5)
    section = phase_section_from_modes(bias, 2.4 + 5e-5 * bias, 2e-3, 1.55e-6, loss_db_per_m=500.0 + 100.0 * bias)
    _close(checks, 'section_from_modes', section.transmission(2.5),
           10.0 ** (-0.05 * 1.5) * np.exp(-2j * math.pi / 1.55e-6 * 5e-5 * 2.5 * 2e-3), 1e-9)
    checks.add_raises('outside_the_table', lambda: section.transmission(4.5))
    checks.add_raises('gain', lambda: PhaseSection((0.0, 1.0), loss_db=-1.0).transmission(0.0))

    # the ring of 62 um: resonance of order 100 at the carrier, linewidth 16 GHz
    geometry = dict(length=62e-6, coupling=0.05, loss_db_per_m=2000.0)
    ring = ring_modulator(_CARRIER, (0.0, 5e9), group_index=4.0, **geometry)
    offsets = np.linspace(-20e9, 20e9, 41)
    exact = ring_all_pass(n_eff=2.5, center_wavelength=C0 / _CARRIER, n_g=4.0, **geometry).s(_CARRIER + offsets)
    through = np.array([ring.transmission(0.0, _CARRIER + offset)[0] for offset in offsets])
    _close(checks, 'ring_through', through, exact[:, 1, 0], _RING, scale=1.0)
    dropping = ring_modulator(_CARRIER, (0.0, 5e9), 62e-6, 4.0, 0.05, 2000.0, drop_coupling=0.03)
    exact = ring_add_drop(62e-6, 2.5, C0 / _CARRIER, 0.05, 0.03, 4.0, 2000.0).s(_CARRIER + offsets)
    dropped = np.array([dropping.transmission(0.0, _CARRIER + offset)[1] for offset in offsets])
    _close(checks, 'ring_drop', np.abs(dropped) ** 2, np.abs(exact[:, 3, 0]) ** 2, 1e-2)

    # light 8 GHz above the resonance, its frequency shifted by 1 MHz x cos(w t) at 20 GHz
    size, tone_frequency, reference = 256, 20e9, _CARRIER + 8e9
    step = 1.0 / (size * tone_frequency)
    steady = ring.modulate(np.full(size, 1.0 + 1.0j), np.full(size, 0.4), step, reference)
    _close(checks, 'ring_static_limit', steady, (1.0 + 1.0j) * ring.transmission(0.4, reference)[0], 1e-10)
    tone = 2e-4 * np.cos(2.0 * math.pi * np.arange(size) / size)
    power = np.abs(ring.modulate(np.ones(size), tone, step, reference)) ** 2
    velocity = C0 / 4.0
    external = -math.log(0.95) * velocity / 62e-6
    half_width = 0.5 * (external + velocity * 2000.0 * math.log(10.0) / 10.0)
    omega, detuning = 2.0 * math.pi * tone_frequency, -2.0 * math.pi * 8e9
    stored = math.sqrt(external) / (half_width - 1j * detuning)
    upper, lower = (0.5j * 2.0 * math.pi * 1e6 * stored / (half_width - 1j * detuning + sign * 1j * omega)
                    for sign in (1.0, -1.0))
    field = 1.0 - math.sqrt(external) * stored
    _close(checks, 'ring_small_signal', _phasor(power),
           -2.0 * math.sqrt(external) * (np.conj(field) * upper + field * np.conj(lower)), 1e-3)

    lossless = ring_modulator(_CARRIER, (0.0, 5e9), 62e-6, 4.0, 0.05, 0.0, drop_coupling=0.03)
    through, drop = lossless.outputs(np.ones(size), 1e4 * tone, step, reference)
    checks.add_relative('ring_energy', np.mean(np.abs(through) ** 2 + np.abs(drop) ** 2), 1.0, 2e-3)
    checks.add_bound('ring_modulation', np.ptp(np.abs(drop) ** 2), 0.05, at_least=True)
    checks.add_raises('beyond_one_resonance', lambda: ring.transmission(0.0, _CARRIER + 400e9))


def check_link_propagation(checks):
    """Gaussian pulses in a dispersive fibre, loss, Kerr phase and soliton; S-parameter tables of a guide and a ring;
    refusals; the time grid."""
    from ..circuit import fundamental_soliton, ring_all_pass, waveguide
    from .modulators import ring_modulator
    from .propagation import apply_transmission, fibre, resample
    wavelength = C0 / _CARRIER
    size, step = 1024, 1e-12
    times = (np.arange(size) - size // 2) * step
    width, dispersion, length = 20e-12, 17e-6, 20e3
    pulse = np.exp(-0.5 * (times / width) ** 2)
    beta2 = -dispersion * wavelength ** 2 / (2.0 * math.pi * C0)
    no_third = -2.0 * dispersion / wavelength                             # slope without third-order dispersion
    square = width ** 2 + 1j * beta2 * length
    broadened = width / np.sqrt(square) * np.exp(-0.5 * times ** 2 / square)
    sent = dict(time_step=step, reference_frequency=_CARRIER, length=length)
    received = fibre(pulse, dispersion=dispersion, dispersion_slope=no_third, **sent)
    _close(checks, 'dispersed_pulse', received, broadened, _EXACT)
    spread = math.sqrt(2.0 * np.sum(times ** 2 * np.abs(received) ** 2) / np.sum(np.abs(received) ** 2))
    checks.add_relative('broadening', spread / width, math.hypot(1.0, beta2 * length / width ** 2), 1e-8)
    lossy = fibre(pulse, loss_db_per_m=2e-4, dispersion=dispersion, **sent)
    checks.add_relative('energy', np.sum(np.abs(lossy) ** 2) / np.sum(pulse ** 2), 10.0 ** -0.4, 1e-12)
    # third order alone: the pulse arrives late by beta_3 L <Omega^2> / 2
    fine_step, short = 1e-13, 1e-12
    fine = (np.arange(2048) - 1024) * fine_step
    late = np.abs(fibre(np.exp(-0.5 * (fine / short) ** 2), fine_step, _CARRIER, length, dispersion_slope=60.0)) ** 2
    beta3 = 60.0 * (wavelength ** 2 / (2.0 * math.pi * C0)) ** 2
    checks.add_relative('dispersion_slope', np.sum(fine * late) / np.sum(late), beta3 * length / (4.0 * short ** 2),
                        1e-6)
    kerr, alpha = 1.3e-3, 2e-4 * math.log(10.0) / 10.0
    rotated = fibre(np.full(16, 0.3 + 0.0j), step, _CARRIER, length, 2e-4, dispersion, kerr=kerr, steps=4)
    _close(checks, 'kerr_phase', rotated, np.full(16, 0.3 * 10.0 ** -0.2 * np.exp(
        -1j * kerr * 0.09 * -math.expm1(-alpha * length) / alpha)), 1e-10)
    soliton_width, distance = 10e-12, 1e-22 / abs(beta2)
    start = fundamental_soliton(times, 0.0, soliton_width, beta2, kerr)
    _close(checks, 'soliton', fibre(start, step, _CARRIER, distance, 0.0, dispersion, no_third, kerr),
           fundamental_soliton(times, distance, soliton_width, beta2, kerr), _SOLITON)

    # 1 cm of guide: 133 ps late, a phase step of 1.7 rad between the points of the table
    frequencies = _CARRIER + 2e9 * np.arange(-50, 51)
    guide = waveguide(0.01, 2.4, wavelength, n_g=4.0, loss_db_per_m=100.0)
    arrival = times - 0.01 * 4.0 / C0
    delayed = (10.0 ** -0.05 * np.exp(-2j * math.pi * 2.4 * 0.01 / wavelength)
               * np.exp(-0.5 * (arrival / width) ** 2))
    table = guide.s(frequencies)[:, 1, 0]
    block = dict(time_step=step, reference_frequency=_CARRIER)
    _close(checks, 'guide_table', apply_transmission(pulse, transmission=table, frequencies=frequencies, **block),
           delayed, 1e-6)
    _close(checks, 'guide_function', apply_transmission(pulse, transmission=lambda f: guide.s(f)[:, 1, 0], **block),
           delayed, 1e-6)
    checks.add_raises('other_sign_convention', lambda: apply_transmission(
        pulse, transmission=table.conj(), frequencies=frequencies, **block))
    checks.add_raises('band_too_narrow', lambda: apply_transmission(
        pulse, transmission=table[45:56], frequencies=frequencies[45:56], **block))

    # a ring as a table, as a function and as the time-domain modulator at rest
    ring = ring_all_pass(62e-6, 2.5, wavelength, 0.05, n_g=4.0, loss_db_per_m=2000.0)
    frequencies = _CARRIER + 1e9 * np.arange(-100, 101)
    exact = apply_transmission(pulse, transmission=lambda f: ring.s(f)[:, 1, 0], **block)
    tabulated = apply_transmission(pulse, transmission=ring.s(frequencies)[:, 1, 0], frequencies=frequencies, **block)
    _close(checks, 'ring_table', tabulated, exact, 1e-3)
    modulator = ring_modulator(_CARRIER, 0.0, 62e-6, 4.0, 0.05, 2000.0)
    _close(checks, 'ring_in_time', modulator.modulate(pulse, np.zeros(size), step, _CARRIER), exact, _RING_STEP,
           scale=1.0)
    checks.add_raises('coarse_table', lambda: apply_transmission(
        pulse, transmission=ring.s(frequencies[::10])[:, 1, 0], frequencies=frequencies[::10], **block))

    cycles = 2j * math.pi * np.array([5.0, -3.0]) / 256e-12
    old, new = np.arange(256)[:, None] * step, np.arange(90)[:, None] * 2.7e-12
    _close(checks, 'time_grid', resample(np.exp(old * cycles).sum(axis=1), step, 2.7e-12, 90),
           np.exp(new * cycles).sum(axis=1), 2e-4)


def check_link_receiver(checks):
    """Noise after filters of known noise bandwidth against the densities, drawn against computed, laser noise."""
    from .modulators import continuous_wave
    from .receiver import Receiver, resistor_noise
    from .signals import first_order
    checks.add_relative('resistor', resistor_noise(50.0, 300.0) ** 2, 4.0 * K_B * 300.0 / 50.0, 1e-12)
    # 0.8 mA of light and 0.1 mA of dark current: three densities of about the same size
    size, step, band = 4096, 1e-12, 10e9
    shot, intensity, thermal = 2.0 * ELEMENTARY_CHARGE * 0.9e-3, 4e-16 * 0.8e-3 ** 2, 1.5e-11 ** 2
    light, highest = np.full(size, math.sqrt(1e-3)), 0.5 / step
    receiver = Receiver(0.8, first_order(band), None, 1e-4, 1.5e-11, gain=100.0)
    detected = receiver.detect(light, step, 4e-16)
    bandwidth = band * math.atan(highest / band)               # integral of 1 / (1 + (f / B)^2), pi / 2 B if unsampled
    checks.add_relative('signal', detected.signal[0], 100.0 * 0.9e-3, 1e-12)
    checks.add_relative('noise', detected.noise[0] ** 2, 1e4 * (shot + intensity + thermal) * bandwidth, _NOISE)
    # detector and receiver in series: the light's noise passes both, the thermal noise only the second
    other = 30e9
    series = Receiver(0.8, first_order(band), first_order(other), 1e-4, 1.5e-11)
    both = ((other ** 2 * bandwidth - band ** 2 * other * math.atan(highest / other)) / (other ** 2 - band ** 2))
    checks.add_relative('detector_response', series.detect(light, step, 4e-16).noise[0] ** 2,
                        (shot + intensity) * both + thermal * bandwidth, _NOISE)
    # light in the first half only: the noise follows it
    dark = light * (np.arange(size) < size // 2)
    noise = receiver.detect(dark, step, 4e-16).noise ** 2 / (1e4 * bandwidth)
    _close(checks, 'noise_follows_the_light', noise[[size // 2 - 500, -500]],        # clear of the ringing at the step
           [shot + intensity + thermal, 2.0 * ELEMENTARY_CHARGE * 1e-4 + thermal], _NOISE)
    drawn = receiver.draw_noise(light, step, 64, 4e-16, seed=1)            # about 8000 independent values: 1.6 %
    checks.add_relative('drawn_noise', np.mean(drawn ** 2), detected.noise[0] ** 2, 0.08)

    wave = continuous_wave(2e-3, 200_000, step, linewidth=1e9, relative_intensity_noise=2e-15, seed=2)
    power = np.abs(wave) ** 2
    checks.add_relative('mean_power', np.mean(power), 2e-3, 1e-3)
    checks.add_relative('intensity_noise', np.var(power) / 4e-6, 2e-15 * highest, 0.02)
    checks.add_relative('phase_noise', np.var(np.angle(wave[1:] / wave[:-1])), 2.0 * math.pi * 1e9 * step, 0.02)


def check_link_errors(checks):
    """Bit error rates of ideal signals with Gaussian noise, estimated and counted, thresholds, delay and polarity,
    refusals, eye diagram."""
    from .eye import count_errors, estimate_ber, eye_diagram, eye_levels, find_delay
    from .signals import drive_waveform, prbs, symbols_from_bits
    symbols, samples = symbols_from_bits(prbs(7)), 4
    signal = drive_waveform(symbols, (-1.0, 1.0), samples)
    for quality in (2.0, 7.0):
        estimate = estimate_ber(signal, 1.0 / quality, symbols, samples)
        checks.add_relative(f'two_levels_{quality:g}', estimate.ber, _tail(quality), _THRESHOLD)
    checks.add_relative('equivalent_q', estimate.equivalent_q, 7.0, 1e-4)
    _close(checks, 'q_factor', estimate.levels.q_factors, [7.0], 1e-12)
    deep = estimate_ber(signal, 0.02, symbols, samples)              # Q = 50: ln BER = -Q^2 / 2 - ln(Q sqrt(2 pi)) ...
    checks.add_relative('below_the_smallest_float', deep.log10_ber * math.log(10.0),
                        -1250.0 - math.log(50.0 * math.sqrt(2.0 * math.pi)) - 1.0 / 2500.0, 1e-5)
    # noise doubled on the ones, (m_1 - m_0) / (s_1 + s_0) = 6: the best threshold lies 5.962 s_1 and 6.077 s_0 away
    uneven = estimate_ber(signal, np.where(signal > 0.0, 2.0, 1.0) / 9.0, symbols, samples)
    checks.add_relative('uneven_noise', uneven.ber, (64.0 * _tail(5.9616) + 63.0 * _tail(6.0767)) / 127.0, 1e-2)
    checks.add_relative('uneven_threshold', uneven.levels.thresholds[0], 1.0 - 5.9616 * 2.0 / 9.0, 1e-2)
    # a fifth of the previous symbol: 64 of the 127 symbols follow a different one
    disturbed = signal + 0.2 * np.roll(signal, samples)
    checks.add_relative('interference', estimate_ber(disturbed, 0.25, symbols, samples).ber,
                        (64.0 * _tail(3.2) + 63.0 * _tail(4.8)) / 127.0, 1e-2)

    # four levels: 3/4 T(d) + 1/2 T(3 d) - 1/4 T(5 d) for equally frequent symbols; here one pair 00 is missing
    quads = symbols_from_bits(np.tile(prbs(7), 2), levels=4)
    staircase = drive_waveform(quads, (-3.0, -1.0, 1.0, 3.0), samples)
    four = estimate_ber(staircase, 0.5, quads, samples)
    near, far, farthest = _tail(2.0), _tail(6.0), _tail(10.0)
    outer, inner = near + far - farthest, 2.0 * near + far
    expected = (63.0 * outer + 64.0 * inner) / 254.0
    checks.add_relative('four_levels', four.ber, expected, _THRESHOLD)
    _close(checks, 'four_level_thresholds', four.levels.thresholds, [-2.0, 0.0, 2.0], 0.02)
    wrong_sign = estimate_ber(-staircase, 0.05, quads, samples, polarity='normal')
    checks.add_error('four_levels_mirrored', abs(wrong_sign.ber - 0.5), 1e-12)

    generator = np.random.default_rng(3)
    for name, sent, wave, sigma, at, rate in (
            ('two', symbols, signal, 0.5, estimate_ber(signal, 0.5, symbols, samples).levels, _tail(2.0)),
            ('four', quads, staircase, 0.5, four.levels, expected)):
        noisy = wave + sigma * generator.standard_normal((400, wave.size))
        count = count_errors(noisy, sent, samples, at, confidence=_CONFIDENCE)
        checks.add(f'counted_{name}_levels', count.lower <= rate <= count.upper and count.upper < 1.5 * count.lower,
                   value=[count.errors, count.bits, count.lower, count.upper], expected=rate)
    clean = count_errors(np.tile(signal, (10, 1)), symbols, samples, estimate.levels)
    checks.add('no_errors', clean.errors == 0 and clean.lower == 0.0 and clean.bits == 1270)
    checks.add_relative('bound_without_errors', clean.upper, 1.0 - 0.025 ** (1.0 / 1270.0), 1e-9)

    turned = 0.3 - np.roll(signal, 37)
    checks.add('delay_and_polarity', find_delay(turned, symbols, samples) == (37, True))
    back = estimate_ber(turned, 0.5, symbols, samples)
    checks.add_relative('inverted_signal', back.ber, _tail(2.0), _THRESHOLD)
    checks.add('inverted_decision', count_errors(turned, symbols, samples, back.levels).errors == 0)
    checks.add_raises('ambiguous_pattern', lambda: find_delay(
        drive_waveform(np.array([0, 1, 0, 1]), (0.0, 1.0), samples), np.array([0, 1, 0, 1]), samples))
    checks.add_raises('no_noise', lambda: estimate_ber(signal, 0.0, symbols, samples))
    levels = eye_levels(2.0 + signal, symbols, samples)
    checks.add_relative('extinction_ratio', levels.extinction_ratio, 3.0, 1e-12)
    checks.add_relative('modulation_amplitude', levels.modulation_amplitude, 2.0, 1e-12)
    eye = eye_diagram(turned, samples, back.levels, bins=10)
    middle = eye.traces[:, samples]
    checks.add('eye_diagram', eye.traces.shape == (127, 9) and np.all(eye.histogram.sum(axis=1) == 127)
               and eye.times[samples] == 0.0 and np.array_equal(middle < 0.3, symbols == 1)
               and eye.histogram[samples, 0] == 64 and eye.histogram[samples, -1] == 63)


def check_link_complete(checks):
    """10 Gb/s from a laser transient with noise through a Mach-Zehnder and 10 km of fibre: extinction, eye, estimated
    and counted bit error rate, sensitivity."""
    from ..laser import LaserDiode, LogGain, LumpedLaser, Recombination
    from .eye import count_errors, estimate_ber, eye_diagram, eye_levels, sensitivity
    from .modulators import MachZehnder, PhaseSection
    from .propagation import fibre
    from .receiver import Receiver
    from .signals import bessel_thomson, drive_waveform, first_order, prbs, symbols_from_bits
    symbols, samples, rate, skip = symbols_from_bits(prbs(7)), 32, 10e9, 2
    step = 1.0 / (rate * samples)
    diode = LaserDiode(length=300e-6, width=2e-6, active_thickness=35e-9, confinement=0.05, group_index=3.5,
                       wavelength=1.55e-6, gain=LogGain(1.5e5, 1.5e24), recombination=Recombination(1e-16, 1e8, 5e-41),
                       spontaneous_factor=4e-5, internal_loss=1000.0, left_reflectivity=0.32, right_reflectivity=0.6,
                       injection_efficiency=0.8, linewidth_enhancement=3.0)
    current = np.full(symbols.size * samples, 3.0 * diode.threshold_current)
    light = LumpedLaser(diode).transient(current, step, noise=True, seed=4).right
    v_pi = 4.0
    arm = PhaseSection((0.0, math.pi / v_pi), response=first_order(40e9))
    modulator = MachZehnder(arm, arm, bias_phase=-0.5 * math.pi)
    drive = drive_waveform(symbols, (-0.4 * v_pi, 0.4 * v_pi), samples, rise=0.2)
    sent = modulator.modulate(light.envelope, 0.5 * drive, -0.5 * drive, light.time_step)
    optical = eye_levels(np.abs(sent) ** 2, symbols, samples, skip=skip)
    swing = math.sin(0.4 * math.pi)
    checks.add_relative('optical_extinction', optical.extinction_ratio, (1.0 + swing) / (1.0 - swing), 0.1)
    checks.add('rising_slope', not optical.inverted)

    received = fibre(sent, light.time_step, light.reference_frequency, 10e3, 2e-4, 17e-6, 60.0)
    checks.add_relative('fibre_loss', np.mean(np.abs(received) ** 2) / np.mean(np.abs(sent) ** 2), 10.0 ** -0.2, 1e-9)
    # thermal noise for a Q factor of 2.5 between the received levels
    front = bessel_thomson(0.75 * rate)
    unit = Receiver(0.8, front, noise_current=1.0).detect(np.zeros(received.size), step).noise[0]
    noise_current = 0.8 * 10.0 ** -0.2 * optical.modulation_amplitude / (2.0 * 2.5 * unit)
    receiver = Receiver(0.8, front, first_order(30e9), 1e-8, noise_current)
    detected = receiver.detect(received, step)
    estimate = estimate_ber(detected.signal, detected.noise, symbols, samples, skip=skip)
    checks.add('estimated_rate', 0.8 * _tail(2.5) < estimate.ber < 4.0 * _tail(2.5), value=estimate.ber,
               expected=_tail(2.5))                                     # interference of the filter only adds errors
    noisy = detected.signal + receiver.draw_noise(received, step, repeats=200, seed=5)
    count = count_errors(noisy, symbols, samples, estimate.levels, skip=skip, confidence=_CONFIDENCE)
    checks.add('counted_rate', count.lower <= estimate.ber <= count.upper and count.errors > 50,
               value=[count.errors, count.bits, count.lower, count.upper], expected=estimate.ber)
    eye = eye_diagram(noisy, samples, estimate.levels, skip=skip)
    checks.add('noisy_eye', eye.traces.shape == (200 * 123, 65) and int(eye.histogram.sum()) == eye.traces.size)
    clean = eye_diagram(detected.signal, samples, estimate.levels, skip=skip)
    middle, one = clean.traces[:, samples], symbols[skip:-skip] == 1
    checks.add_bound('eye_opening', (np.min(middle[one]) - np.max(middle[~one])) / np.ptp(estimate.levels.means), 0.6,
                     at_least=True)
    mean = np.mean(np.abs(received) ** 2)
    rates = sensitivity(received, step, receiver, symbols, samples, mean * np.array([1.0, 2.0, 4.0]), skip=skip)
    checks.add_relative('sensitivity_start', rates[0], estimate.log10_ber, 1e-9)
    checks.add('sensitivity', rates[2] < rates[1] < rates[0] and rates[2] < -12.0, value=rates.tolist())
