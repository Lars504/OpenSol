"""Self-test checks of quantum.counter_propagating (CPU, no model run): closed forms of one pump on a smooth ring
(cooling, heating, sidebands, threshold; sidebands resolved and not), and the operator equations written out here for
light from both sides, a split resonance and waves of two frequencies (occupations, spectra), the balance of the quanta, vacuum, no
flow, refusals. The SelfTestCase that runs them lives in model.selftests_analytic (quantum imports no model)."""
import math

import numpy as np

from ..core.constants import HBAR
from .selftests import _OPTICAL_FREQUENCY, _close, _raises, _small

_TWO_PI = 2.0 * math.pi
_WITH, _AGAINST = ('with', 5.3e6, 1e4, 2e3, 0.3, True), ('against', 5.2e6, 2e4, 1.5e3, 0.3, False)  # RunningWave
_KAPPA, _PORT, _DETUNING = 5e6, 3e6, 1e6      # Hz, the detuning off the symmetric points
_POWER = 1e-9                                 # W: 520 photons, 0.8 x threshold
# Tolerances (relative) and why:
_ROUND_OFF = 1e-9
_SOLVES = 1e-6         # two ways to solve lines of width 1e-4 x frequency; measured 1e-10
_WEAK = 2e-3           # closed forms to first order: G^2 / kappa^2 ~ 1e-4, Gamma / kappa
_LINES = 1e-4          # sum of single lines: they interfere by about their width / their distance (3e-5)
_AREA = 2e-3           # line summed over +-300 widths: 1 / (pi 300) = 1e-3 outside


def _light(kappa=(_PORT, _KAPPA - _PORT), waves=(_WITH, _AGAINST), power=_POWER, detuning=_DETUNING, **both):
    from .counter_propagating import CounterPropagatingLight, RunningWave
    from .gaussian import DecayChannel
    channels = [DecayChannel('port', kappa[0]), DecayChannel('absorption', kappa[1], 'absorption')]
    return CounterPropagatingLight(_OPTICAL_FREQUENCY, channels, [RunningWave(*wave) for wave in waves], 'port', power,
                                   detuning, **both)


def _equations(light):
    """(M, decay, quanta) of d/dt (a_+, a_-, b, b', their daggers) = M (..) + inputs, from [H, .] of the header."""
    b, back = light.waves
    ahead, behind = light.alpha
    turn, rim = light.scatter + light.grating, sum(light.uneven.values())
    own, swap = np.zeros((4, 4), dtype=complex), np.zeros((4, 4), dtype=complex)       # M (a) and M (a^dagger)
    own[0, 0] = own[1, 1] = 1j * light.delta - 0.5 * light.kappa
    own[0, 1], own[1, 0] = -1j * turn, -1j * np.conj(turn)
    for row, wave in ((2, b), (3, back)):
        own[row, row] = -1j * wave.omega - 0.5 * wave.gamma
    own[2, 3] = own[3, 2] = -1j * rim
    own[0, 2], swap[1, 2] = -1j * b.rate_angular * behind, -1j * b.rate_angular * ahead
    swap[0, 3], own[1, 3] = -1j * back.rate_angular * behind, -1j * back.rate_angular * ahead
    swap[2, 1], own[2, 0] = -1j * b.rate_angular * ahead, -1j * b.rate_angular * np.conj(behind)
    own[3, 1], swap[3, 0] = -1j * back.rate_angular * np.conj(ahead), -1j * back.rate_angular * behind
    return (np.block([[own, swap], [swap.conj(), own.conj()]]),
            np.array([light.kappa, light.kappa, b.gamma, back.gamma]),
            np.array([0.0, 0.0, b.n_thermal, back.n_thermal]))


def _own_quanta(light):
    """Quanta of (a_+, a_-, b, b') around the steady state."""
    from scipy.linalg import solve_sylvester
    matrix, decay, quanta = _equations(light)
    noise = np.diag(np.concatenate([decay * (quanta + 1.0), decay * quanta])).astype(complex)
    return np.diag(solve_sylvester(matrix, matrix.conj().T, -noise)).real[4:]


def _own_flux(light, frequency, direction):
    """Photons / s / Hz leaving through the port in direction 0 (forward) or 1 at laser + frequency [Hz]."""
    matrix, decay, quanta = _equations(light)
    row = np.linalg.solve((-1j * _TWO_PI * frequency * np.eye(8) - matrix).T, np.eye(8)[direction])
    weights = light.kappa_port * np.abs(row) ** 2 * np.concatenate([decay, decay])
    return float(weights @ np.concatenate([quanta, quanta + 1.0]))


def check_quantum_counter_propagating(add):
    """Every check of the module docstring."""
    _check_equations(add)
    _check_one_pump(add)
    _check_balance(add)
    _check_uneven(add)
    _check_refusals(add)


def _check_equations(add):
    from .counter_propagating import DIRECTIONS
    frequencies = np.array([-5.3e6, -5.2e6, -5.2997e6, 5.2e6, 5.3e6, 1e6])
    for name, both in (('one_pump', {}), ('two_pumps', {'backward_power': 0.4 * _POWER}),
                       ('split', {'splitting': 4e6}), ('uneven', {'uneven': [('with', 'against', 2e4)]})):
        light = _light(**both)
        own = _own_quanta(light)
        _close(add, f'{name}_quanta', [light.wave_numbers(wave.name)['occupation'] for wave in light.waves], own[2:],
               _SOLVES)
        _close(add, f'{name}_turned_share', light.turned_share, own[:2].sum() / sum(light.photon_numbers), _SOLVES)
        _close(add, f'{name}_lines_sum', sum(line['rate'] for wave in light.waves
                                               for line in light.sidebands(wave.name)),
               light.kappa_port * light.turned_share * sum(light.photon_numbers), _LINES)
        for index, direction in enumerate(DIRECTIONS):
            flux = light.output_flux(frequencies, direction)
            expected = np.array([_own_flux(light, frequency, index) for frequency in frequencies])
            error = np.abs(flux - expected).max() / light.output_flux(frequencies, 'backward').max()
            _small(add, f'{name}_{direction}_flux', error, _SOLVES)
        _small(add, f'{name}_commutators', max(light.system.commutator_residual(),
                                               light.model.output_commutator_error(frequencies)), _ROUND_OFF)
        factor = light.threshold_factor()
        for step, stable in ((0.999, True), (1.001, False)):
            nearly = _light(**{'power': _POWER * factor * step,
                               **{key: value * factor * step if key == 'backward_power' else value
                                  for key, value in both.items()}})
            add(f'{name}_threshold_{step}', nearly.stable == stable, factor=factor)
    near, far = (1.0 / complex(0.5 * _KAPPA, -distance) for distance in (0.0, 40e6))       # from the two peaks
    _close(add, 'split_peak_photons', _light(splitting=40e6, detuning=20e6, power=1e-15).photon_numbers,
           _light(detuning=0.0, power=1e-15).photon_numbers[0]
           * np.abs(0.125 * _KAPPA * 2.0 * np.array([near + far, near - far])) ** 2, _SOLVES)


def _check_one_pump(add):
    """Closed forms of the header: kappa / Omega = 100 and 0.1."""
    for name, kappa, detuning, rate in (('broad', 530e6, -200e6, 4e4), ('narrow_red', 0.53e6, -5.2e6, 100.0),
                                        ('narrow_blue', 0.53e6, 5.3e6, 100.0)):
        waves = [(*wave[:3], rate, *wave[4:]) for wave in (_WITH, _AGAINST)]
        channels = (0.6 * kappa, 0.4 * kappa)
        probe = _light(channels, waves, 1e-12, detuning)
        strongest = max(abs(probe.rate_damping(wave.name)) / wave.gamma for wave in probe.waves)
        light = _light(channels, waves, 0.5e-12 / strongest, detuning)
        photons, width, delta = light.photon_numbers[0], light.kappa, light.delta
        for wave, sign in zip(light.waves, (-1.0, 1.0)):
            numbers = light.wave_numbers(wave.name)
            strength = photons * wave.rate_angular ** 2 * width / (width ** 2 / 4.0
                                                                   + (delta + sign * wave.omega) ** 2)
            _close(add, f'{name}_{wave.name}_damping', _TWO_PI * numbers['optical_damping'], sign * strength,
                   _WEAK)
            quanta = (wave.gamma * wave.n_thermal + (strength if sign < 0.0 else 0.0)) / (wave.gamma + sign * strength)
            _close(add, f'{name}_{wave.name}_quanta', numbers['occupation'], quanta, _WEAK)
            line, = light.sidebands(wave.name)
            add(f'{name}_{wave.name}_side',
                (line['direction'], line['side']) == ('backward', 'red' if sign < 0.0 else 'blue'))
            _close(add, f'{name}_{wave.name}_height', line['height'],
                   4.0 * line['rate'] / (_TWO_PI * line['linewidth']), _WEAK)
        if name == 'narrow_red':              # at that power the light and the cooled wave b' mix strongly
            continue
        b, port = light.waves[0], light.kappa_port
        laser = HBAR * (light.omega_optical + delta)
        threshold = (laser * b.gamma * (width ** 2 / 4.0 + (delta - b.omega) ** 2) * (width ** 2 / 4.0 + delta ** 2)
                     / (b.rate_angular ** 2 * width * port))
        _close(add, f'{name}_threshold', light.powers[0] * light.threshold_factor(), threshold, _WEAK)


def _check_balance(add):
    """Quanta are neither lost nor invented; vacuum gives no light; without a flow the two waves are alike."""
    alone = _light(waves=[(*_WITH[:4], 0.0, True)])                      # every photon turned around makes one quantum
    quanta = alone.wave_numbers('with')['occupation']
    _close(add, 'one_quantum_per_red_photon', alone.kappa * alone.turned_share * sum(alone.photon_numbers),
           alone.waves[0].gamma * quanta, _ROUND_OFF)
    line, = alone.sidebands('with')
    offsets = 0.5 * line['linewidth'] * np.sinh(np.linspace(-math.asinh(600.0), math.asinh(600.0), 2001))
    flux = alone.output_flux(-(line['distance'] + offsets), 'backward')
    _close(add, 'spectrum_area', np.trapezoid(flux, offsets), line['rate'], _AREA)
    for wave, detuning, power in ((_WITH, 5.3e6, 1e-9), (_AGAINST, -5.2e6, 5e-6)):    # 4 g^2 n / kappa^2 = 7e-5, 0.2
        strong = _light(waves=[wave], detuning=detuning, power=power)
        numbers, (line,) = strong.wave_numbers(wave[0]), strong.sidebands(wave[0])
        quanta = strong.waves[0].gamma * abs(numbers['occupation'] - numbers['thermal_occupation'])
        _close(add, f'photons_are_quanta_{wave[0]}', line['rate'], strong.kappa_port / strong.kappa * quanta,
               _ROUND_OFF)
    cooled = _light(waves=[(*_AGAINST[:4], 0.0, False)])
    _small(add, 'ground_state_stays', abs(cooled.wave_numbers('against')['occupation']), _ROUND_OFF)
    _small(add, 'vacuum_gives_no_light', np.abs(cooled.output_flux([-5.2e6, 5.2e6], 'backward')).max(), _ROUND_OFF)
    _small(add, 'smooth_ring_forward_light', np.abs(_light().output_flux([-5.3e6, 5.2e6], 'forward')).max(), _ROUND_OFF)
    faint = _light(power=1e-18)
    _close(add, 'no_light_thermal', [faint.wave_numbers(wave.name)['occupation'] for wave in faint.waves],
           [wave.n_thermal for wave in faint.waves], 1e-7)
    still = _light(waves=[_WITH, ('against', *_WITH[1:5], False)], detuning=0.0, power=1e-10)
    damping = [still.wave_numbers(wave.name)['optical_damping'] for wave in still.waves]
    _close(add, 'no_flow_opposite_damping', damping[0], -damping[1], _WEAK)
    distances = [still.sidebands(wave.name)[0]['distance'] for wave in still.waves]
    _close(add, 'no_flow_opposite_springs', distances[0] + distances[1], 2.0 * _WITH[1], _ROUND_OFF)
    heights = still.output_flux([-distances[0], distances[1]], 'backward')
    widths = [still.wave_numbers(wave.name)['linewidth'] for wave in still.waves]
    n = still.waves[0].n_thermal
    _close(add, 'no_flow_height_ratio', heights[0] / heights[1], (n + 1.0) / n * (widths[1] / widths[0]) ** 2, _WEAK)


def _check_uneven(add):
    """Pair coupled by an uneven rim: the two normal modes, half and half without a flow but for the light at the two
    distances; the area of each line, against the stronger one of its wave; no coupling."""
    apart = _WITH[1] - _AGAINST[1]
    split, still = 5e4, ('against', *_WITH[1:5], False)
    for name, waves in (('flow', (_WITH, _AGAINST)), ('standing', (_WITH, still))):
        light = _light(waves=waves, power=1e-15, uneven=[('with', 'against', split)])
        middle, step = 0.5 * (waves[0][1] + waves[1][1]), 0.5 * math.hypot(waves[0][1] - waves[1][1], split)
        found = light.lines('with')
        _close(add, f'uneven_{name}_modes', [frequency - middle for frequency, _ in found], [-step, step], _SOLVES)
        _close(add, f'uneven_{name}_width', sum(width for _, width in found),
               sum(wave.gamma for wave in light.waves) / _TWO_PI, _SOLVES)
    slow, fast = light.sidebands('with')
    seen = [line['rate'] * (0.25 * _KAPPA ** 2 + (_DETUNING - line['distance']) ** 2) for line in (slow, fast)]
    _close(add, 'uneven_standing_half_each', seen[0], seen[1], _WEAK)
    light = _light(uneven=[('with', 'against', 0.5 * apart)])
    lines = [line for wave in light.waves for line in light.sidebands(wave.name)]
    for line in lines:
        offsets = 0.5 * line['linewidth'] * np.sinh(np.linspace(-math.asinh(300.0), math.asinh(300.0), 2001))
        flux = light.output_flux((line['distance'] + offsets) * (-1.0 if line['side'] == 'red' else 1.0), 'backward')
        strongest = max(other['rate'] for other in lines if other['side'] == line['side'])
        _small(add, f"uneven_area_{line['side']}_{line['distance']:.0f}",
               abs(np.trapezoid(flux, offsets) - line['rate']) / strongest, 2.0 * _AREA)
    plain, nearly = _light(), _light(uneven=[('with', 'against', 1e-3)])
    _close(add, 'even_limit', [nearly.wave_numbers(wave.name)['occupation'] for wave in plain.waves],
           [plain.wave_numbers(wave.name)['occupation'] for wave in plain.waves], _SOLVES)


def _check_refusals(add):
    _raises(add, 'uneven_on_a_split_resonance', lambda: _light(splitting=1e6, uneven=[('with', 'against', 1e3)]))
    _raises(add, 'uneven_far', lambda: _light(uneven=[('with', 'against', 1e6)]))
    _raises(add, 'two_pumps_on_a_split_resonance', lambda: _light(backward_power=1e-9, splitting=1e6))
    _raises(add, 'no_power', lambda: _light(power=0.0))
    _raises(add, 'unknown_direction', lambda: _light().output_flux([1e6], 'sideways'))
    from .gaussian import UnstableSystemError
    loud = _light(power=10.0 * _POWER)
    add('above_threshold', not loud.stable and math.isnan(loud.wave_numbers('with')['occupation']))
    _raises(add, 'above_threshold_spectrum', lambda: loud.output_flux([1e6], 'backward'), UnstableSystemError)
    _raises(add, 'grating_beyond_every_state', lambda: _light(power=1e3 * _POWER, backward_power=1e3 * _POWER,
                                                              waves=[(*_WITH[:3], 2e5, *_WITH[4:])]))
