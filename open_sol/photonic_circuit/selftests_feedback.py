"""Self-test checks of lasers that returning light acts on (CPU, no model run): the free laser, its relaxation
oscillation, noise and numbers against open_sol.laser; frequency and power behind an echo against the stationary
Lang-Kobayashi equations, onset of the instability; an echo through driven modulators against the link solver; random
chips, temperature, files and refusals. The SelfTestCases that run them live in model.selftests_analytic."""
import json
import math
from dataclasses import replace

import numpy as np

from ..core.constants import C0
from .selftests import _PATTERN, _circuit, _close

# Tolerances and why (reasoned, not calibrated):
_FREE = 1e-9             # round-off of some 1000 steps
_OSCILLATION = 1e-2      # the weak echo itself moves the oscillation by kappa |rho| / omega_r = 1e-3
_LUMPED = 1e-4           # terms of the order of beta = 1e-9 against a compression of 1e-2
_STEADY = 1e-3           # echo linear within a step and moved to lags 0 and 1: (shift x step)^2 = 1e-4 and less
_POWER = 2e-5            # of the free-running power, for changes of 1e-2
_STATES = 1e-6           # zeros refined to round-off of the optical frequency
_SOLVERS = 3e-2          # rms: the outer half of the band, where the edges of the signal have little, is taken off
_STEP = 2.5e-12
_FAST = {'symbol_rate': 50e9, 'samples_per_symbol': 8, 'noise_repeats': 0}                      # a period of 2.54 ns
_KAPPA = 0.4 / 2e-12     # of the preset laser [1/s]


def _laser(**values):
    return 'laser', {'power': 1e-3, 'returning_light': 'acts', **values}


def _guide(steps, phase):
    """A guide without loss: 2 x steps x _STEP of delay and `phase` [rad] (up to whole turns) there and back."""
    length = steps * _STEP * C0 / 4.2
    turns = round(2.0 * 2.35 * length / 1.55e-6) + phase / (2.0 * math.pi)
    return 'waveguide', {'length': length, 'effective_index': turns * 1.55e-6 / (2.0 * length), 'loss_db_per_m': 0.0}


def _echo(laser, steps, phase, amplitude, analysis='link', **settings):
    return _circuit({'laser': laser, 'guide': _guide(steps, phase), 'end': ('termination', {
        'reflectance': amplitude ** 2})}, ['laser.out guide.in', 'guide.out end.in'], (), analysis, **settings)


def _shift(rate, phase, delay, alpha):
    """The zero of w + rate sqrt(1 + alpha^2) sin(phase + w delay + atan(alpha)) for C < 1 [rad/s]."""
    largest = rate * math.hypot(1.0, alpha)
    low, high = -largest, largest
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle + largest * math.sin(phase + middle * delay + math.atan(alpha)) < 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# ---- the laser by itself ----
def check_circuit_feedback_laser(checks):
    """Without an echo the steady laser of any link; relaxation oscillation after a weak echo; compression, damping and
    linewidth of the numbers against the rate equations of a laser diode; size of the noise."""
    from ..laser.lumped import LumpedLaser
    from ..laser.selftests import _diode
    from . import run
    from .laser_dynamics import LaserDynamics

    line = 50e9 / 127
    results = []
    for light in ({}, {'returning_light': 'acts'}):
        results.append(run(_circuit(
            {'laser': ('laser', {'power': 1e-3, 'frequency_offset': 3.3 * line, **light}), 'pattern': _PATTERN,
             'modulator': ('phase_modulator', {}), 'receiver': ('receiver', {})},
            ['laser.out modulator.in', 'pattern.out modulator.drive', 'modulator.out receiver.in'], laser_run_in=3e-9,
            **_FAST)))
    steady, reacting = results
    _close(checks, 'without_echo', reacting.arriving['receiver.in'], steady.arriving['receiver.in'], _FREE)
    reaction = reacting.lasers['laser'].reaction
    checks.add('same_line', reacting.lasers['laser'].frequency_offset == steady.lasers['laser'].frequency_offset)
    checks.add_error('no_shift', abs(reaction.frequency_shift) / line, _FREE)
    checks.add('settled', reaction.settled is True and steady.lasers['laser'].reaction is None)

    # an echo of -80 dB that begins to act makes the laser ring; samples d apart obey y(2 d) = a y(d) + b y(0) + c
    ringing = run(_echo(_laser(damping_factor=None, carrier_lifetime=1e-9), 20, 1.0, 1e-4, laser_run_in=1e-12, **_FAST))
    power = np.abs(ringing.leaving['laser.out'][:600]) ** 2
    y, d = (power - power.mean()) / np.max(np.abs(power - power.mean())), 10
    a, b, _ = np.linalg.lstsq(np.stack((y[d:-d], y[:-2 * d], np.ones(y.size - 2 * d)), axis=1), y[2 * d:],
                              rcond=None)[0]
    found = np.log(np.roots([1.0, -a, -b]).astype(np.complex128)) / (d * _STEP)
    square = (2.0 * math.pi * 5e9) ** 2
    half = 0.5 * (1e9 + square * 2e-12)
    expected = complex(-half, math.sqrt(square - half ** 2))
    checks.add_error('relaxation_oscillation', abs(found[np.argmax(found.imag)] - expected) / abs(expected),
                     _OSCILLATION)

    diode = _diode(compression=1e-23)
    bias = 3.0 * diode.threshold_current
    signal = LumpedLaser(diode).small_signal(bias)
    recovery = float(diode.recombination.slope(signal.density))
    shot = (float(diode.pump_density(bias)) + float(diode.recombination.rate(signal.density))) / diode.active_volume
    linewidth = replace(signal, diffusion=signal.diffusion - np.diag([shot, 0.0])).linewidth
    frequency = signal.relaxation_frequency
    numbers = LaserDynamics(1e-3, diode.photon_lifetime, 1.0 / recovery, frequency,
                            (signal.damping - recovery) / frequency ** 2, 3.0, 0.4, linewidth)
    saturated = 1e-23 * signal.photon_density
    checks.add_relative('compression', numbers.compression * 1e-3, saturated, _LUMPED)
    checks.add_relative('stimulated_rate', numbers.stimulated, diode.group_velocity * float(
        diode.gain.differential(signal.density)) * signal.photon_density / (1.0 + saturated), _LUMPED)
    checks.add_relative('damping', numbers.damping, signal.damping, 1e-9)
    checks.add_relative('spontaneous_emission', numbers.emission, 2.0 * signal.phase_diffusion * 1e-3, 1e-3)

    # noise: the kicks from second differences of the phase (4 % scatter), power from the linear equations (15 %)
    values = {'linewidth': 1e6}
    noisy = run(_circuit({'laser': _laser(**values), 'end': ('termination', {})}, ['laser.out end.in'],
                         laser_run_in=5e-9, noise_repeats=0))
    light = noisy.leaving['laser.out']
    laser = LaserDynamics(1e-3, 2e-12, 0.5e-9, 5e9, 0.3e-9, 3.0, 0.4, 1e6)
    kicks = np.diff(np.unwrap(np.angle(light)), 2)
    checks.add_relative('noise_of_the_phase', np.var(kicks) / 2.0, laser.emission * _STEP / (2.0 * laser.power), 0.2)
    kept = 1.0 - laser.compressed
    matrix = np.array([[-1.0 / 0.5e-9 - laser.stimulated, -laser.load * laser.loss * kept],
                       [laser.power * kept, -laser.loss * laser.compressed]])
    beating = 2.0 * laser.power * laser.emission
    diffusion = beating * np.array([[laser.load ** 2, -laser.load], [-laser.load, 1.0]])
    one = np.eye(2)
    covariance = np.linalg.solve(np.kron(matrix, one) + np.kron(one, matrix), -diffusion.ravel())
    reaction = noisy.lasers['laser'].reaction
    checks.add_relative('noise_of_the_power', reaction.power_deviation, math.sqrt(covariance[3]) / laser.power, 0.5)
    checks.add('no_verdict_with_noise', reaction.settled is None)


# ---- echoes ----
def check_circuit_feedback_echo(checks):
    """Frequency and power behind an echo against the stationary equations, for a delay of 200 ps, one of 2.6 steps and
    none; two echoes that add to the same one; the estimate of the spectrum."""
    from . import run
    alpha, amplitude = 3.0, 0.6 / (200e-12 * math.hypot(1.0, 3.0) * _KAPPA)                      # C = 0.6 at 200 ps
    laser = _laser(damping_factor=None, carrier_lifetime=0.12e-9)                # damped enough for any phase
    rate, settings = _KAPPA * amplitude, {'laser_run_in': 7e-9, **_FAST}
    stimulated = (2.0 * math.pi * 5e9) ** 2 * 2e-12
    unit = rate * math.hypot(1.0, alpha) / (2.0 * math.pi)

    def compare(name, result, phase, delay):
        shift = _shift(rate, phase, delay, alpha)
        injected = 2.0 * rate * math.cos(phase + shift * delay) * 2e-12                          # over the photon loss
        power = (1.0 + injected / (0.12e-9 * stimulated)) / (1.0 - injected)
        reaction = result.lasers['laser'].reaction
        checks.add_error(f'{name}_frequency', abs(reaction.frequency_shift - shift / (2.0 * math.pi)) / unit, _STEADY)
        checks.add_error(f'{name}_power', abs(reaction.power_ratio - power), _POWER)
        checks.add(f'{name}_settled', reaction.settled is True, value=reaction.difference)
        states = reaction.estimate.states
        checks.add(f'{name}_one_state', len(states) == 1 and states[0].restoring, value=str(states))
        checks.add_error(f'{name}_state', abs(states[0].frequency_shift - shift / (2.0 * math.pi)) / unit, _STATES)
        checks.add_error(f'{name}_state_power', abs(states[0].power / 1e-3 - power), _STATES)
        return reaction

    one = None
    for name, phase in (('pushed_down', 1.0 - math.atan(alpha)), ('pushed_up', 4.0 - math.atan(alpha))):
        one = run(_echo(laser, 40, phase, amplitude, **settings))
        reaction = compare(name, one, phase, 200e-12)
    checks.add_relative('strength', reaction.estimate.strength, 0.6, 1e-4)
    checks.add_relative('delay', reaction.estimate.delay, 200e-12, 1e-4)
    checks.add_relative('level', reaction.estimate.level, 20.0 * math.log10(amplitude), 1e-9)
    checks.add_error('phase', abs(math.remainder(reaction.estimate.phase - phase, 2.0 * math.pi)), 1e-6)

    split = run(_circuit({'laser': laser, 'guide': _guide(40, phase), 'split': ('splitter', {}),
                          'first': ('termination', {'reflectance': (0.5 * amplitude) ** 2}),
                          'second': ('termination', {'reflectance': (1.5 * amplitude) ** 2})},
                         ['laser.out guide.in', 'guide.out split.in', 'split.out1 first.in', 'split.out2 second.in'],
                         **settings))
    _close(checks, 'two_echoes', split.leaving['laser.out'], one.leaving['laser.out'], 1e-8)

    compare('short', run(_echo(laser, 1.3, 1.0, amplitude, **settings)), 1.0, 6.5e-12)
    at_once = _circuit({'laser': laser, 'end': ('termination', {'reflectance': amplitude ** 2})}, ['laser.out end.in'],
                       **settings)
    compare('at_once', run(at_once), 0.0, 0.0)


def check_circuit_feedback_instability(checks):
    """One state that must be undamped above the safe level and is damped below it, at the worst phase and delay; the
    list of states of a strong echo."""
    from . import run
    alpha, delay = 5.0, 100e-12                                                  # half a period of the oscillation
    enhancement, lean = math.hypot(1.0, alpha), math.atan(alpha)
    laser = _laser(damping_factor=None, linewidth_enhancement=alpha)
    damping = 2e9 + (2.0 * math.pi * 5e9) ** 2 * 2e-12
    safe = 0.5 * damping / enhancement
    for name, rate in (('below', safe * 10.0 ** -0.15), ('above', 0.9 / (delay * enhancement))):
        shift = -rate * enhancement * math.sin(2.0 * lean + math.pi)
        result = run(_echo(laser, 20, lean + math.pi - shift * delay, rate / _KAPPA, laser_run_in=7e-9, **_FAST))
        reaction = result.lasers['laser'].reaction
        checks.add(f'{name}_one_state', len(reaction.estimate.states) == 1, value=len(reaction.estimate.states))
        checks.add_bound(f'{name}_power', reaction.power_deviation, 0.05 if name == 'above' else 2e-3,
                         at_least=name == 'above')
        warned = any('does not settle' in issue.message for issue in result.issues)
        checks.add(f'{name}_told', warned == (reaction.settled is False), value=reaction.difference)
    checks.add_relative('safe_level', reaction.estimate.safe_level, 20.0 * math.log10(safe / _KAPPA), 1e-9)

    rate, phase, delay = 0.1 * _KAPPA, 2.0, 300e-12
    result = run(_echo(laser, 60, phase, 0.1, 'spectrum', points=3))
    states = result.lasers['laser'].states
    shifts = np.linspace(-1.0, 1.0, 200_001) * 1.01 * rate * enhancement
    signs = np.signbit(shifts + rate * enhancement * np.sin(phase + shifts * delay + lean))
    crossings = np.flatnonzero(signs[1:] != signs[:-1])
    checks.add('number_of_states', len(states) == crossings.size and crossings.size > 5, value=len(states))
    checks.add_error('places_of_states', np.max(np.abs(
        np.array([state.frequency_shift for state in states]) * 2.0 * math.pi - shifts[crossings]))
        / (shifts[1] - shifts[0]), 1.01)
    checks.add('every_second_restores', [state.restoring for state in states]
               == [index % 2 == 0 for index in range(len(states))])
    checks.add('above_the_onset_is_told', any(issue.path == ('instances', 'laser') and issue.level == 'warning'
                                              for issue in result.issues))


def check_circuit_feedback_modulated(checks):
    """An echo that passes a phase modulator and a ring modulator, joined to each other, twice: the wave the laser was
    given step by step is the one the link solver finds from its light."""
    from . import run
    result = run(_circuit(
        {'laser': _laser(), 'pattern': _PATTERN, 'modulator': ('phase_modulator', {'v_pi': 4.0}),
         'ring': ('ring_modulator', {'resonance_wavelength': 1.5501e-6}), 'guide': _guide(10, 0.5),
         'end': ('termination', {'reflectance': 2e-5})},
        ['laser.out modulator.in', 'modulator.out ring.in', 'ring.out guide.in', 'guide.out end.in',
         'pattern.out modulator.drive', 'pattern.out ring.drive'], laser_run_in=5e-9, noise_repeats=0))
    reaction, arriving = result.lasers['laser'].reaction, result.arriving['laser.out']
    checks.add('settled', reaction.settled is True, value=reaction.difference)
    # closing the phase of the light turns its echo by up to pi x delay / period
    turned = arriving * np.exp(1j * np.angle(np.vdot(arriving, reaction.returned)))
    checks.add_error('both_solvers', np.linalg.norm(reaction.returned - turned) / np.linalg.norm(arriving), _SOLVERS)
    checks.add_bound('echo_carries_data', np.std(np.abs(arriving) ** 2) / np.mean(np.abs(arriving) ** 2), 0.05,
                     at_least=True)
    checks.add_bound('laser_follows', reaction.power_deviation, 1e-5, at_least=True)


# ---- files, random chips, refusals ----
def check_circuit_feedback_use(checks):
    """File and result dicts, power and relaxation frequency at a temperature, random chips against single runs, what is
    refused and where."""
    from ..io.results_io import json_safe
    from . import run, run_variation
    from .document import CircuitSpec
    from .selftests_variation import _vary
    from .validation import CircuitError, check_circuit
    quick = {'symbol_rate': 100e9, 'samples_per_symbol': 4, 'noise_repeats': 0, 'laser_run_in': 2e-9}
    circuit = _circuit({'laser': _laser(reflectance=0.3), 'shift': ('phase_shifter', {}), 'guide': _guide(20, 0.0),
                        'mirror': ('reflector', {'reflectance': 1e-4}), 'receiver': ('receiver', {})},
                       ['laser.out shift.in', 'shift.out guide.in', 'guide.out mirror.in', 'mirror.out receiver.in'],
                       **quick)
    checks.add('round_trip', CircuitSpec.from_dict(json.loads(json.dumps(circuit.to_dict()))).to_dict()
               == circuit.to_dict())
    result = run(circuit)
    checks.add('link_dict', 'reaction' in json_safe(result.to_dict())['lasers'][0])
    spectrum = run(circuit, 'spectrum')
    checks.add('spectrum_dict', json_safe(spectrum.to_dict())['laser_feedback'][0]['name'] == 'laser')
    plain = circuit.copy()
    del plain.instance('laser').parameters['returning_light']
    checks.add('no_new_keys', 'reaction' not in run(plain).to_dict()['lasers'][0]
               and 'laser_feedback' not in run(plain, 'spectrum').to_dict())

    warm = circuit.copy()
    warm.instance('laser').parameters.update(power_per_kelvin=-0.01)
    warm.analysis.common.update(chip_temperature=319.0)
    dynamics = check_circuit(warm).parts['laser'].light.dynamics
    checks.add_relative('warm_power', dynamics.power, 0.81e-3, 1e-9)
    checks.add_relative('warm_relaxation_frequency', dynamics.relaxation_frequency, 4.5e9, 1e-9)

    chips = run_variation(_vary(circuit.copy(), {'shift.phase': {'spread': 1.0}}, {
        'back': ('laser_feedback', 'laser', '', {})}, method='corners', corner_sigma=1.0))
    alone = run(chips.circuit(1)).lasers['laser'].feedback
    checks.add_error('link_runs', abs(chips.report['table']['derived']['back'][1] - alone), 1e-9)
    facets = _circuit({'laser': _laser(reflectance=0.3), 'guide': _guide(20, 0.7), 'mirror': (
        'reflector', {'reflectance': 0.3}), 'receiver': ('receiver', {})},
        ['laser.out guide.in', 'guide.out mirror.in', 'mirror.out receiver.in'], (), 'spectrum', points=21)
    chips = run_variation(_vary(facets, {'laser.reflectance': {'spread': 0.1}}, {
        'passed': ('highest_transmission', 'receiver', 'laser', {})}, method='corners', corner_sigma=1.0))
    error = max(abs(10.0 * math.log10(run(chips.circuit(index)).transmission('receiver', 'laser').max())
                    - chips.report['table']['derived']['passed'][index]) for index in (0, 1, 2))
    checks.add_error('spectrum_runs', error, 1e-8)

    def places(wrong):
        try:
            run(wrong)
        except CircuitError as error:
            return [issue.path for issue in error.issues if issue.level == 'error']
        return []
    checks.add_raises('refused_given_light', lambda: run(circuit, light={'laser': np.ones(508)}))
    damped = circuit.copy()
    damped.instance('laser').parameters.update(damping_factor=5e-11)
    checks.add('refused_damping', places(damped) == [('instances', 'laser')], value=str(places(damped)))
    slow = circuit.copy()
    slow.analysis.link.update(symbol_rate=1e9)
    checks.add('refused_coarse_steps', places(slow) == [('instances', 'laser')], value=str(places(slow)))
    late = places(_echo(_laser(), 610, 0.0, 1e-2, **quick))                       # comes back after 2.4 periods
    checks.add('refused_late_echo', late == [('analysis', 'link', 'pattern_order')], value=str(late))
