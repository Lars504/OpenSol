"""Self-test of model.resonance_window without a run: sine shapes of a string as the resonances of two sweep values."""
import math
from types import SimpleNamespace

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_FREQUENCY, _Q = 1e3, 200.0


def _shape(number, count, other=0, mix=0.0):
    """Sine number `number` on `count` nodes, its share `mix` replaced by the sine `other`."""
    x = np.linspace(0.0, 1.0, count)
    values = math.sqrt(1.0 - mix) * np.sin(number * math.pi * x) + math.sqrt(mix) * np.sin(other * math.pi * x)
    return x[:, None], values[:, None], np.full(count, 1.0 / count)


def _check(_):
    from .definition_helpers import study_frequencies
    from .resonance_window import (HERTZ, LINEWIDTHS, RESONANCE_SOURCE, ResponseCheck, detuned_range, judge_lines,
                                   open_window, range_param, window_params)
    checks, session = SubChecks(), SimpleNamespace(followed_modes={})
    events, settings = [], {param.name: param.default for param in (range_param('x'), *window_params(6))}
    settings.update(n_frequencies=20, log_spacing=False, frequencies=[], window_mode=2)

    def window(numbers, frequencies, count, q_factor=_Q, session=session, mix=(0, 0.0), **values):
        events.clear()
        resonances = [SimpleNamespace(frequency=frequency, q_factor=q_factor) for frequency in frequencies]
        return open_window(session, {**settings, **values}, 'string', SimpleNamespace(resonances=resonances, info={}),
                           [_shape(number, count, *mix) for number in numbers], events.append,
                           lambda number: (q_factor, RESONANCE_SOURCE))

    def warned(text):
        return any(event.level == 'warning' and text in event.message for event in events)

    first = window((1, 2, 3), (_FREQUENCY, 2.0 * _FREQUENCY, 3.0 * _FREQUENCY), 201)
    checks.add_relative('centre', 0.5 * (first.frequency_start + first.frequency_stop), 2.0 * _FREQUENCY, 1e-12)
    checks.add_relative('width', first.frequency_stop - first.frequency_start, 10.0 * 2.0 * _FREQUENCY / _Q, 1e-12)
    checks.add('first_run_is_quiet', not any(event.level == 'warning' for event in events))
    # the resonances 2 and 3 have changed places, on other nodes
    crossed = window((1, 3, 2), (_FREQUENCY, 2.0 * _FREQUENCY, 2.2 * _FREQUENCY), 157)
    checks.add('followed_by_shape', crossed.record['mode'] == 3 and crossed.record['shape_share'] > 0.99
               and warned('is now resonance 3'), crossed.record['shape_share'])
    pair = window((1, 3, 2), (_FREQUENCY, 2.0 * _FREQUENCY, 2.0001 * _FREQUENCY), 157)
    checks.add('pair', pair.record['others'] == [2] and len(pair.pair) == 2, pair.record['others'])
    mixed = window((1, 3, 2), (_FREQUENCY, 2.0 * _FREQUENCY, 2.2 * _FREQUENCY), 157, mix=(5, 0.3))
    checks.add('mixing_is_told', 0.65 < mixed.record['shape_share'] < 0.75 and warned('may be mixing'),
               mixed.record['shape_share'])
    checks.add_raises('lost_mode', lambda: window((1, 3, 4), (1e3, 2e3, 3e3), 157))
    checks.add_raises('too_few', lambda: window((1,), (1e3,), 157, session=SimpleNamespace(followed_modes={})))
    checks.add_raises('no_loss', lambda: window((1, 2), (1e3, 2e3), 201, q_factor=math.inf,
                                                session=SimpleNamespace(followed_modes={}), window_unit=LINEWIDTHS))
    hertz = {'session': SimpleNamespace(followed_modes={}), 'window_unit': HERTZ, 'q_factor': math.inf}
    checks.add_raises('zero_hertz', lambda: window((1, 2), (1e3, 2e3), 201, window_width=4e3, **hertz))
    typed = window((1, 2), (1e3, 2e3), 201, window_width=100.0, **hertz)
    frequencies = study_frequencies(typed.values({**settings, 'window_width': 100.0}))
    checks.add('hertz', (frequencies[0], frequencies[-1], len(frequencies)) == (1950.0, 2050.0, 20), frequencies)

    def detuned(frequencies, detunings, target, q_factor=_Q):
        events.clear()
        resonances = [SimpleNamespace(frequency=frequency, q_factor=q_factor) for frequency in frequencies]
        return detuned_range(SimpleNamespace(followed_modes={}), {**settings, 'window_mode': 1}, 'string',
                             SimpleNamespace(resonances=resonances, info={'target_frequency': target}),
                             [_shape(1, 51), _shape(2, 51)], events.append,
                             lambda number: (q_factor, RESONANCE_SOURCE), detunings).record
    record = detuned((1e3, 1.02e3), (-1.0, 5.0), 990.0)
    checks.add('detuned', abs(record['frequency_start'] - 995.0) + abs(record['frequency_stop'] - 1025.0) < 1e-9
               and record['others'] == [2] and warned('several vibrations'), record)
    checks.add('split_pair_has_one_frequency', detuned((1e3, 1.0001e3), (2.0, 2.0), 1.00005e3)['mode'] == 1)
    checks.add_raises('unclear_which', lambda: detuned((1e3, 1.02e3), (2.0, 2.0), 1.0102e3))
    checks.add_raises('detuning_without_loss', lambda: detuned((1e3, 1.02e3), (2.0, 2.0), 990.0, math.inf))
    # a driven line with its peak inside, then outside, and a drive that does not move the mode
    points, shape, _ = typed.shape
    for name, amplitude, text in (('inside', lambda f: 1.0 / (f - 2000.0 + 2j), ''),
                                  ('outside', lambda f: 1.0 / (f - 2100.0 + 2j), 'last frequency'),
                                  ('not_driven', None, 'hardly moves')):
        events.clear()
        field = {}
        check = ResponseCheck(typed, SimpleNamespace(response_shape=lambda: field['values']), events.append)
        for frequency in frequencies:
            field['values'] = (np.sin(math.pi * points) + 0j if amplitude is None else amplitude(frequency) * shape)
            check.sample(frequency)
        check.finish()
        checks.add(f'peak_{name}', warned(text) if text else not events, [event.message for event in events])
    for name, line, text in (('inside', (2010.0, 5.0), ''), ('outside', (2060.0, 5.0), 'outside'),
                             ('wide', (2010.0, 300.0), 'wider')):
        events.clear()
        judge_lines(typed, [line], events.append)
        checks.add(f'line_{name}', warned(text) if text else not events, [event.message for event in events])
    return checks.result()


RESONANCE_WINDOW_SELFTEST_CASES = (
    SelfTestCase(
        name='resonance_window_identity',
        label='Frequency window around a resonance: range, identity in a sweep, refusals',
        description='No run: sine shapes of a string on two node sets as the resonances of two sweep values. The '
                    'window is centred on f0 and n f0 / Q wide (1e-12); two modes that changed places are told apart '
                    'by their shape, with a warning; a pair at one frequency counts together; a shape with 30 % of '
                    'another mode warns; a lost mode, too few modes, linewidths without a loss and a window down to 0'
                    ' Hz are refused; a driven peak or line outside the window, one wider than it and a mode that the'
                    ' drive does not move are told, a peak inside is not. Detunings of nonlinear_vibration: f0 + n f0 '
                    '/ Q, refused without a loss or when two resonances lie equally far from the target. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=no_runs,
        check=_check),
)
