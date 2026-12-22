"""Self-test checks of the laser package (CPU, no model run) against closed forms: threshold, slope efficiency,
balances, chirp, relaxation oscillation and linewidth of the lumped rate equations; Fabry-Perot and
quarter-wave-shifted grating thresholds, gain filter, stopband and carrier frequency shift of the travelling-wave model;
the two models against each other and a diode made from a computed gain map. The SelfTestCases that run them live in
model.selftests_analytic, which passes its SubChecks (laser imports no model)."""
import math
import warnings

import numpy as np

from ..core.constants import C0, ELEMENTARY_CHARGE, K_B, PLANCK

# Tolerances and why (reasoned, not calibrated):
_THRESHOLD = 1e-6        # terms of the order of beta = 1e-9 are left out of the closed forms
_BALANCE = 1e-9          # identities of the solved equations: round-off, amplified near threshold
_CHIRP = 1e-5            # beta R_rad / (S / tau_p) over epsilon S: about 1e-7
_STEP_RESPONSE = 3e-3    # second order of a 1e-4 current step; RK4 at 0.2 of the photon lifetime
_FILTERED_GAIN = 5e-3    # exponential against linear gain of a cell: 0.5 / 200
_STOPBAND = 1e-3         # (kappa dz)^2 / 6 = 1e-4
_GRATING_THRESHOLD = 5e-3   # (kappa dz)^2 / 6 = 1e-4, times the sensitivity of the threshold; residual side modes
_LUMPED = 1e-2           # field variation along a cavity of R = 0.9: square of (1 - R) / 2
_LUMPED_STEP = 0.1       # delay of a few ps between carriers and facets on a 150 ps oscillation
_SLOPE = 0.15            # longitudinal hole burning of a kappa L = 2 grating laser, power noise


def _diode(**values):
    """A 1.55 um diode of made-up but usual numbers; keywords override."""
    from .diode import LaserDiode, LogGain, Recombination
    data = dict(length=300e-6, width=2e-6, active_thickness=35e-9, confinement=0.05, group_index=3.5,
                wavelength=1.55e-6, gain=LogGain(1.5e5, 1.5e24), recombination=Recombination(1e-16, 1e8, 5e-41),
                spontaneous_factor=1e-9, internal_loss=1000.0, left_reflectivity=0.32, right_reflectivity=0.6,
                injection_efficiency=0.8, linewidth_enhancement=3.0)
    return LaserDiode(**dict(data, **values))


def _close(checks, name, value, expected, tolerance, scale=None):
    """max |value - expected| / scale (default: the largest |expected|) within the tolerance."""
    value, expected = np.asarray(value), np.asarray(expected)
    scale = np.max(np.abs(expected)) if scale is None else scale
    checks.add_error(name, np.max(np.abs(value - expected) / scale), tolerance,
                     value=str(value) if value.ndim == 0 else None)


def _hold(diode, modal_gain):
    """(density, current) of a cavity whose carriers rest, without light, at a modal gain [1/m]."""
    density = float(diode.gain.density(modal_gain / diode.confinement))
    return density, diode.current(diode.recombination.rate(density))


def check_laser_lumped(checks):
    """Threshold, slopes, balances, chirp, small-signal closed forms and a small current step."""
    from .diode import LaserDiode, LogGain, Recombination, TabulatedGain
    from .lumped import LumpedLaser

    diode = _diode()
    laser = LumpedLaser(diode)
    mirror = math.log(1.0 / math.sqrt(0.32 * 0.6)) / 300e-6
    gain = (mirror + 1000.0) / 0.05
    density = 1.5e24 * math.exp(gain / 1.5e5)
    threshold = (ELEMENTARY_CHARGE * 2e-6 * 35e-9 * 300e-6 / 0.8
                 * (1e8 * density + 1e-16 * density ** 2 + 5e-41 * density ** 3))
    checks.add_relative('threshold_current', diode.threshold_current, threshold, _THRESHOLD)
    curve = laser.light_current(np.array([2.0, 4.0]) * threshold)
    slope = 0.8 * PLANCK * C0 / 1.55e-6 / ELEMENTARY_CHARGE * mirror / (mirror + 1000.0)
    _close(checks, 'light_above_threshold', curve.total_power, slope * threshold * np.array([1.0, 3.0]), _THRESHOLD)
    _close(checks, 'facet_split', curve.left_power / curve.right_power,
           np.full(2, math.sqrt(0.6 / 0.32) * (1.0 - 0.32) / (1.0 - 0.6)), 1e-12)
    checks.add_relative('slope_efficiency', sum(laser.slope_efficiency), slope, 1e-12)

    # with spontaneous emission and compression, below, at and above threshold: photons and carriers
    full = _diode(spontaneous_factor=1e-4, compression=1e-23)
    rates, currents = full.recombination, np.array([0.5, 1.0, 3.0]) * threshold
    curve = LumpedLaser(full).light_current(currents)
    n, s = curve.density, curve.photon_density
    source = 0.05 * 1e-4 * 1e-16 * n ** 2
    growth = 0.05 * full.group_velocity * full.gain.gain(n) / (1.0 + 1e-23 * s)
    loss = full.group_velocity * (mirror + 1000.0)
    _close(checks, 'photon_balance', (growth - loss) * s + source, np.zeros(3), _BALANCE, scale=loss * s)
    leaving = curve.total_power / full.photon_energy * (mirror + 1000.0) / mirror
    recombined = full.active_volume * (rates.rate(n) - 1e-4 * rates.radiative_rate(n))
    _close(checks, 'carrier_balance', leaving + recombined, 0.8 * currents / ELEMENTARY_CHARGE, _BALANCE)

    # adiabatic chirp, step response against exp(J t), relaxation resonance
    compressed = LumpedLaser(_diode(compression=1e-23))
    bias = 3.0 * threshold
    signal = compressed.small_signal(bias)
    shift = 3.0 / (4.0 * math.pi) * 1e-23 * signal.photon_density * loss
    checks.add_relative('adiabatic_chirp', compressed.light_current(bias).frequency_shift[0], shift, _CHIRP)
    step, currents = 1e-4 * bias, np.full(1501, (1.0 + 1e-4) * bias)
    run = compressed.transient(currents, 1e-12, state=compressed.state(bias))
    rates, vectors = np.linalg.eig(signal.matrix)
    drive = np.linalg.solve(vectors, np.array([0.8 * step / (ELEMENTARY_CHARGE * diode.active_volume), 0.0]))
    linear = ((vectors[1] * drive / rates) @ np.expm1(rates[:, None] * run.times)).real
    _close(checks, 'step_response', run.photon_density - signal.photon_density, linear, _STEP_RESPONSE)
    checks.add_relative('transient_frequency', run.left.frequency_shift[-2],
                        compressed.light_current(currents[-1]).frequency_shift[0], 1e-3)
    _close(checks, 'envelope_power', run.right.power[-1],
           (1.0 - diode.left_share) * compressed.light_current(currents[-1]).total_power[0], 1e-4)
    plain = laser.small_signal(bias)
    stimulated = diode.group_velocity * 1.5e5 / plain.density * plain.photon_density
    checks.add_relative('relaxation_frequency', plain.relaxation_frequency,
                        math.sqrt(stimulated * loss) / (2.0 * math.pi), _THRESHOLD)
    checks.add_relative('damping', plain.damping, stimulated + float(diode.recombination.slope(plain.density)),
                        _THRESHOLD)
    checks.add_relative('bandwidth', abs(plain.response(plain.bandwidth)) ** 2, 0.5, 1e-9)

    densities = np.geomspace(0.5e24, 6e24, 8)
    table = TabulatedGain(densities, 1.5e5 * np.log(densities / 1.5e24))
    _close(checks, 'tabulated_gain', table.gain(np.array([1e24, 3.3e24])),
           1.5e5 * np.log(np.array([1e24, 3.3e24]) / 1.5e24), 1e-9)
    checks.add_relative('tabulated_transparency', table.transparency_density, 1.5e24, 1e-9)
    checks.add_raises('beyond_table', lambda: table.gain(7e24))
    checks.add_raises('falling_gain', lambda: TabulatedGain(densities, [-2.0, 1.0, 3.0, 5.0, 4.0, 3.5, 3.2, 3.1]))
    checks.add_raises('open_facet', lambda: LumpedLaser(_diode(left_reflectivity=0.0)))
    checks.add_raises('negative_current', lambda: laser.light_current(-1e-3))
    checks.add_raises('no_noise_below_threshold', lambda: laser.small_signal(0.5 * threshold))
    checks.add_raises('no_spontaneous_emission', lambda: LaserDiode(
        3e-4, 2e-6, 3e-8, 0.05, 3.5, 1.55e-6, LogGain(1e5, 1e24), Recombination(1e-16), 0.0, 1e3))


def check_laser_noise(checks):
    """Integral of the intensity noise, Schawlow-Townes-Henry linewidth, and both against a Langevin run."""
    from ..core.kernels import numba_available
    from .lumped import LumpedLaser

    diode = _diode(spontaneous_factor=4e-5)
    laser = LumpedLaser(diode)
    bias = 3.0 * diode.threshold_current
    signal = laser.small_signal(bias)
    frequencies = np.geomspace(1e4, 1e14, 20001)
    checks.add_relative('intensity_noise_integral', np.trapezoid(signal.rin(frequencies), frequencies),
                        signal.intensity_variance, 2e-3)
    source = 0.05 * 4e-5 * 1e-16 * signal.density ** 2
    checks.add_relative('linewidth', signal.linewidth,
                        source / (4.0 * math.pi * signal.photon_density) * (1.0 + 3.0 ** 2), 1e-3)

    # relative error of the variance: about sqrt(2 / (gamma T)), 4 % in 400 ns and 11 % in 40 ns
    compiled = numba_available()
    samples = 400_001 if compiled else 40_001
    run = laser.transient(np.full(samples, bias), 1e-12, noise=True, seed=1)
    relative = run.photon_density / signal.photon_density
    checks.add_error('mean_intensity', abs(np.mean(relative) - 1.0), 1e-2)
    checks.add_relative('intensity_variance', np.var(relative), signal.intensity_variance, 0.15 if compiled else 0.5)
    if compiled:                                              # 200 independent phase steps of 2 ns: 10 % scatter
        steps = np.diff(np.unwrap(np.angle(run.left.envelope))[::2000])
        checks.add_relative('phase_diffusion', np.var(steps) / (2.0 * math.pi * 2e-9), signal.linewidth, 0.4)


def check_laser_waves_linear(checks):
    """Light too weak to change the carriers, held at chosen modal gains: pulses in a Fabry-Perot cavity at threshold,
    gain filter, stopband reflection, threshold of a quarter-wave-shifted grating."""
    from .travelling_wave import Grating, TravellingWaveLaser, quarter_wave_mirror_loss
    weak = 1e-12                                                                                  # [W]

    # a pulse in a cavity at threshold leaves on the right after 1, 3, 5 passes with equal power, turned by
    # alpha_H / 2 x (modal gain - reference) x 2 L per round trip (more gain: higher frequency, phase forwards)
    diode, cells = _diode(), 40
    modal = diode.internal_loss + diode.mirror_loss
    density, current = _hold(diode, modal)
    cavity = TravellingWaveLaser(diode, cells, reference_gain=modal - 1000.0)
    pulse = np.zeros(6 * cells, dtype=np.complex128)
    pulse[0] = math.sqrt(weak)
    run = cavity.run(current, 6 * cells * cavity.time_step, cavity.start(density), injection=pulse, noise=False)
    passes = np.array([1, 3, 5]) * cells
    _close(checks, 'fabry_perot_threshold', run.right_power[passes],
           np.full(3, weak * (1.0 - 0.32) * (1.0 - 0.6) / math.sqrt(0.32 * 0.6)), 1e-8)
    checks.add_error('mode_spacing', (run.right_power.sum() - run.right_power[passes].sum()) / weak, 1e-12)
    checks.add_relative('round_trip_time', 2 * cells * cavity.time_step, 2.0 * 300e-6 * 3.5 / C0, 1e-12)
    envelope = run.right.envelope[passes]
    _close(checks, 'carrier_frequency_shift', envelope[1:] / envelope[:-1], np.full(2, np.exp(0.9j)), 1e-8)
    checks.add_error('pulse_photon_balance', run.photon_balance['error'], _BALANCE)

    # amplifier with exp(1) gain at the centre, half the logarithm at half the bandwidth
    open_ends = dict(left_reflectivity=0.0, right_reflectivity=0.0, linewidth_enhancement=0.0)
    diode, bandwidth = _diode(internal_loss=0.0, **open_ends), 2e12
    density, current = _hold(diode, 1.0 / 300e-6)
    amplifier = TravellingWaveLaser(diode, 100, gain_bandwidth=bandwidth)
    for name, offset, expected, tolerance in (('amplifier_gain', 0.0, 1.0, 1e-8),
                                              ('gain_bandwidth', 0.5 * bandwidth, 0.5, _FILTERED_GAIN)):
        run = amplifier.run(current, 400 * amplifier.time_step, amplifier.start(density), noise=False,
                            injection=lambda t: math.sqrt(weak) * np.exp(2j * math.pi * offset * t))
        checks.add_relative(name, math.log(run.right_power[-1] / weak), expected, tolerance)

    # grating without net gain: tanh^2(kappa L) at the Bragg frequency, nothing lost
    diode = _diode(**open_ends)
    density, current = _hold(diode, diode.internal_loss)
    mirror = TravellingWaveLaser(diode, 60, Grating(1.5 / 300e-6))
    run = mirror.run(current, 2400 * mirror.time_step, mirror.start(density), injection=math.sqrt(weak), noise=False)
    checks.add_relative('bragg_reflection', run.left_power[-1] / weak, math.tanh(1.5) ** 2, _STOPBAND)
    checks.add_relative('bragg_power', (run.left_power[-1] + run.right_power[-1]) / weak, 1.0, 1e-6)

    # quarter-wave-shifted grating: at the threshold gain of the characteristic equation the light neither grows nor
    # decays; its growth over 20 passes as an error of that gain
    loss = quarter_wave_mirror_loss(2.0 / 300e-6, 300e-6)
    density, current = _hold(diode, diode.internal_loss + loss)
    shifted = TravellingWaveLaser(diode, 80, Grating(2.0 / 300e-6, phase_shifts=((150e-6, 0.5 * math.pi),)))
    run = shifted.run(current, 6400 * shifted.time_step, shifted.start(density, weak), noise=False, every=80)
    power = run.left_power + run.right_power
    checks.add_error('grating_threshold', abs(math.log(power[-1] / power[-21])) / (20.0 * 300e-6 * loss),
                     _GRATING_THRESHOLD, value=loss)
    checks.add_raises('shift_off_the_cells', lambda: TravellingWaveLaser(
        diode, 81, Grating(2.0 / 300e-6, phase_shifts=((150e-6, 0.5 * math.pi),))))
    checks.add_raises('coarse_grating', lambda: TravellingWaveLaser(diode, 5, Grating(2.0 / 300e-6)))
    checks.add_raises('dark_run', lambda: shifted.run(current, 1e-12, noise=False))


def check_laser_waves_lasing(checks):
    """Saturated lasers: a high-reflectivity cavity against the rate equations (steady state and a current step), the
    grating laser's slope and frequency, the two forms of the time loop."""
    from ..core.kernels import numba_available
    from .lumped import LumpedLaser
    from .travelling_wave import Grating, TravellingWaveLaser, _march, quarter_wave_mirror_loss

    diode = _diode(left_reflectivity=0.9, right_reflectivity=0.9, spontaneous_factor=1e-7, compression=1e-23)
    lumped, waves = LumpedLaser(diode), TravellingWaveLaser(diode, 20)
    bias, after = np.array([4.0, 4.2]) * diode.threshold_current
    point = lumped.light_current([bias, after])
    stored = point.photon_density[0] * diode.active_volume / diode.confinement * diode.photon_energy
    settled = waves.run(bias, 2e-9, waves.start(point.density[0], 0.5 * stored * diode.group_velocity / diode.length),
                        noise=False, every=20)
    power = settled.left_power + settled.right_power
    checks.add_relative('steady_power', power[-1], point.total_power[0], _LUMPED)
    checks.add_error('photon_balance', settled.photon_balance['error'], _BALANCE)
    # the light leaves half a pass after its mean creation: the centre of sample k answers to the time of k samples
    stepped = waves.run(after, 1e-9, settled.state, noise=False, every=20)
    change = (stepped.left_power + stepped.right_power - power[-1]) / (point.total_power[1] - point.total_power[0])
    reference = lumped.transient(np.full(change.size, after), 20 * waves.time_step, state=lumped.state(bias))
    total = reference.left.power + reference.right.power
    _close(checks, 'current_step', change, (total - total[0]) / (point.total_power[1] - point.total_power[0]),
           _LUMPED_STEP)

    # grating laser with spontaneous emission from just above the threshold density
    coupling, length = 2.0 / 300e-6, 300e-6
    diode = _diode(left_reflectivity=0.0, right_reflectivity=0.0, spontaneous_factor=4e-5, linewidth_enhancement=2.0,
                   compression=1e-23, resonator_loss=quarter_wave_mirror_loss(coupling, length),
                   resonator_left_share=0.5)
    waves = TravellingWaveLaser(diode, 20, Grating(coupling, phase_shifts=((0.5 * length, 0.5 * math.pi),)))
    currents = np.array([2.0, 3.0]) * diode.threshold_current
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # power noise between the halves of a short average
        curve = waves.light_current(currents, 1.5e-9, 1e-9, state=waves.start(1.05 * diode.threshold_density))
    checks.add_relative('grating_slope', np.diff(curve.total_power)[0] / np.diff(currents)[0],
                        sum(LumpedLaser(diode).slope_efficiency), _SLOPE)
    checks.add_error('grating_symmetry', abs(curve.left_power[1] / curve.right_power[1] - 1.0), 0.05)
    run = waves.run(currents[1], 2e-9, waves.start(1.05 * diode.threshold_density), every=4, seed=2)
    late = run.right.envelope[run.right.envelope.size // 2:]
    turned = np.sum(np.angle(late[1:] / late[:-1])) / (2.0 * math.pi * (late.size - 1) * run.right.time_step)
    checks.add_error('grating_frequency', abs(turned) / (coupling * diode.group_velocity / (2.0 * math.pi)), 0.3,
                     value=turned)                            # in the middle of the stopband, unit: its half width

    if not numba_available():
        checks.add('time_loop_forms', True, message='no numba: only the numpy form runs')
        return
    laser = TravellingWaveLaser(_diode(spontaneous_factor=1e-4, compression=1e-23), 10, Grating(1500.0, 200.0),
                                gain_bandwidth=2e12, facet_phases=(0.3, 1.0))
    arguments = dict(current=30e-3, duration=140 * laser.time_step, state=laser.start(3e24, 1e-3), every=7, seed=3,
                     injection=0.01 + 0.02j)
    compiled = laser.run(**arguments)
    twin = _march()
    checks.add('time_loop_compiled', twin.host_kind == 'numba', value=twin.host_kind)
    resolved = twin._host, twin._host_kind
    try:
        twin._host, twin._host_kind = twin.cpu, 'numpy'
        plain = laser.run(**arguments)
    finally:
        twin._host, twin._host_kind = resolved
    _close(checks, 'time_loop_forms', compiled.right.envelope, plain.right.envelope, 1e-10)
    _close(checks, 'time_loop_density', compiled.state.density, plain.state.density, 1e-12)


def check_laser_from_gain_map(checks):
    """Layer stack -> gain map -> diode -> light-current curve of an InGaAs / InP laser (ranges), detailed balance of
    the spontaneous factor."""
    from .. import quantum_well as qw
    from .diode import diode_from_gain_map
    from .lumped import LumpedLaser
    stack = qw.quantum_wells(qw.ingaasp(0.4672, 1.0), 7e-9, qw.indium_phosphide(), outer_thickness=12e-9)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # the estimate of carriers in the barriers may warn
        gains = qw.GainModel(qw.solve_bands(stack), 3.5).gain_map(np.linspace(1.35e-6, 1.65e-6, 60),
                                                                 np.linspace(0.5e24, 4e24, 8))
    cavity = dict(wells=5, confinement=0.05, length=300e-6, width=2e-6, group_index=3.7, internal_loss=1000.0,
                  defect=1e8, auger=5e-41, refractive_index=3.5, right_reflectivity=0.6)
    peak = diode_from_gain_map(gains, **cavity)
    held = diode_from_gain_map(gains, wavelength=peak.wavelength, **cavity)
    for name, diode in (('peak', peak), ('held', held)):
        checks.add(f'{name}_ranges', 1e-3 < diode.threshold_current < 40e-3 and 1e-6 < diode.spontaneous_factor < 1e-3
                   and 1.45e-6 < diode.wavelength < 1.62e-6,
                   value=[diode.threshold_current, diode.spontaneous_factor, diode.wavelength])
    checks.add_relative('threshold_densities', held.threshold_density, peak.threshold_density, 0.15)
    density, current = held.threshold_density, held.threshold_current
    checks.add_relative('threshold_gain', float(held.gain.gain(density)), held.threshold_gain, 1e-9)
    # one mode receives Gamma v_g g n_sp photons per second, n_sp = 1 / (1 - exp((E - dF) / k T))
    detuning = (held.photon_energy / ELEMENTARY_CHARGE - np.interp(density, gains.densities, gains.fermi_separation))
    inversion = -1.0 / math.expm1(detuning * ELEMENTARY_CHARGE / (K_B * 300.0))
    emitted = held.spontaneous_factor * float(held.recombination.radiative_rate(density)) * held.active_volume
    checks.add_relative('spontaneous_factor', emitted,
                        0.05 * held.group_velocity * held.threshold_gain * inversion, 0.02)
    laser = LumpedLaser(held)
    curve = laser.light_current([0.5 * current, 2.0 * current])
    checks.add_relative('light_at_twice_threshold', curve.total_power[1], sum(laser.slope_efficiency) * current, 1e-2)
    checks.add_bound('light_below_threshold', curve.total_power[0] / curve.total_power[1], 1e-2)
