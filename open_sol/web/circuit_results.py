"""Results of a photonic circuit for the browser: the numbers as texts, and one plot at a time on request.

A data link holds millions of samples (2^15 symbols x 16 samples, times every port), so a plot is thinned here: of each
short stretch of a curve its smallest and its largest value stay, which keeps every peak at any zoom. The page asks
again for the part it zooms into (`window`), the rest of the curve then comes coarser."""
import math
import re

import numpy as np

from ..app_state.form_text import format_quantity
from ..app_state.results_plots import SERIES_COLORS
from ..core.constants import C0

STRETCHES, STRETCHES_OUTSIDE = 2000, 200       # of a curve; two points each
MOST_CURVES = 64
LEAST_POWER = 1e-15                            # -150 dB: less is rounding, not light
LEAST_ERROR_RATE = 1e-30                       # lowest value of the plot over the sampling time
FIRST_SYMBOLS = 40                             # of a signal, shown at first
NONE = 'none'


# ---- texts ----
def power_text(power) -> str:
    """'-3.2 dBm' of a power in W."""
    return NONE if power < 1e-18 else f'{10.0 * math.log10(power / 1e-3):.1f} dBm'


def _ratio_text(ratio) -> str:
    if ratio == math.inf:                          # no light at all in the lowest level
        return 'unlimited'
    return NONE if not ratio >= LEAST_POWER else f'{10.0 * math.log10(ratio):.2f} dB'


def error_rate_text(log10_rate) -> str:
    """'3.1e-12' of its logarithm, also below the smallest float."""
    if log10_rate > -300.0:
        return f'{10.0 ** log10_rate:.2g}'
    return f'10^{log10_rate:.0f}'


def _row(label, value, tip='') -> dict:
    return {'label': label, 'value': value, 'tip': tip}


def _receiver_rows(report) -> list:
    rows = []
    if report.estimate is not None:
        rows.append(_row('Bit error rate', error_rate_text(report.estimate.log10_ber),
                         'Calculated from the received signal and its noise, at the best sampling time and '
                         'thresholds.'))
        rows.append(_row('Quality factor', f'{float(np.min(report.estimate.levels.q_factors)):.3g}',
                         'Distance of two neighbouring levels over the sum of their spreads. 6 gives a bit error rate '
                         'near 1e-9, 7 near 1e-12. With four levels: the smallest of the three.'))
        if report.estimate.levels.inverted:
            rows.append(_row('Eye', 'inverted', 'A higher symbol gives less light. The receiver setting '
                                                "'Sign of the eye' says whether this counts as good."))
    if report.count is not None:
        count = report.count
        rows.append(_row('Counted errors', f'{count.errors} in {count.bits} bits',
                         f'From the repeats with random noise. The rate lies between {count.lower:.2g} and '
                         f'{count.upper:.2g} with 95 % confidence.'))
    rows.append(_row('Mean light', power_text(float(np.mean(report.power))), 'Light that arrives, averaged.'))
    if report.optical is not None:
        rows.append(_row('Extinction ratio', _ratio_text(report.optical.extinction_ratio),
                         'Highest over lowest level of the light.'))
        rows.append(_row('Modulation amplitude', format_quantity(report.optical.modulation_amplitude, 'W', 3),
                         'Highest minus lowest level of the light.'))
    if report.pattern:
        rows.append(_row('Compared with', report.pattern, 'The bit pattern the errors are counted against.'))
    return rows


def _laser_rows(report) -> list:
    reaction = report.reaction
    rows = [_row('Light sent out', power_text(report.emitted_power)),
            _row('Light that comes back', power_text(report.returned_power),
                 'Reflected light that reaches the laser again. '
                 + ('It leaves this laser steady; set the laser to react to it to see its effect.' if reaction is None
                    else 'It acts on this laser.'))]
    if report.returned_power >= 1e-18:
        rows.append(_row('Back over sent', f'{report.feedback:.1f} dB',
                         'Lasers without isolator often become noisy above about -40 dB.'))
    if report.frequency_offset:
        rows.append(_row('Frequency offset', format_quantity(report.frequency_offset, 'Hz', 6),
                         'As calculated: rounded to the repetition rate of the pattern.'))
    if reaction is not None:
        rows += [_row('Frequency shift', format_quantity(reaction.frequency_shift, 'Hz', 4),
                      'How far the returning light moves the laser from its own frequency, on average.'),
                 _row('Power change', f'{100.0 * (reaction.power_ratio - 1.0):+.3g} %',
                      'Mean light sent out, against the laser without returning light.'),
                 _row('Power fluctuation', f'{100.0 * reaction.power_deviation:.3g} %',
                      'Spread of the light sent out around its mean, caused by the returning light and by noise.')]
        if reaction.settled is not None:
            rows.append(_row('Laser', 'steady' if reaction.settled else 'not steady',
                             'Not steady: the light differs from one repeat of the pattern to the next. The laser is '
                             'unstable, or needs a longer run-in.'))
    return rows


def _feedback_rows(estimate) -> list:
    rows = [_row('Back over sent', NONE if estimate.level == -math.inf else f'{estimate.level:.1f} dB',
                 'Reflected light that reaches the laser again, all modulators at rest.'),
            _row('Always stable below', f'{estimate.safe_level:.1f} dB',
                 'Below this the laser stays steady for any length of the path to the reflection.')]
    if estimate.critical_level is not None:
        rows.append(_row('Unstable above about', f'{estimate.critical_level:.1f} dB', 'An estimate, for a long path.'))
    return rows


# ---- what a result holds ----
def summary(result) -> dict:
    """{'groups': [{'title', 'rows'}], 'views': [{'key', 'label', 'group'}], 'ports': [name] of a spectrum, 'powers':
    [{'first', 'second', 'forward', 'backward', 'tip'}] of a data link}."""
    if result.analysis == 'spectrum':
        groups = [{'title': name, 'rows': _feedback_rows(estimate)} for name, estimate in result.lasers.items()]
        return {'groups': groups, 'views': [{'key': 'spectrum', 'label': 'Spectrum', 'group': ''}],
                'ports': list(result.sparameters.ports), 'powers': []}
    groups, views = [], []
    for name, report in result.receivers.items():
        groups.append({'title': name, 'rows': _receiver_rows(report)})
        offered = (('eye', 'Eye diagram', report.eye), ('signal', 'Received signal', report.signal),
                   ('light', 'Received light', report.power),
                   ('timing', 'Error rate over sampling time', report.estimate))
        views += [{'key': f'{kind}/{name}', 'label': label, 'group': name} for kind, label, data in offered
                  if data is not None]
    groups += [{'title': name, 'rows': _laser_rows(report)} for name, report in result.lasers.items()]
    for name, port in result.external.items():
        mean = power_text(_mean_power(result.leaving[port]))
        groups.append({'title': name, 'rows': [_row('Light that leaves', mean)]})
        views.append({'key': f'port/{name}', 'label': 'Light that leaves', 'group': name})
    views += [{'key': f'drive/{name}', 'label': 'Drive voltage', 'group': name} for name in result.drives]
    powers = []
    for _, first, second in result.connections:
        forward, backward = (power_text(_mean_power(result.leaving[port])) for port in (first, second))
        powers.append({'first': first, 'second': second, 'forward': forward, 'backward': backward,
                       'tip': f'Mean light\nfrom {first} to {second}: {forward}\nfrom {second} to {first}: {backward}'})
    return {'groups': groups, 'views': views, 'ports': [], 'powers': powers}


def _mean_power(wave) -> float:
    return float(np.vdot(wave, wave).real / wave.size)


# ---- plots ----
def plot(result, key, source='', output='', window=None) -> dict:
    """One plot of a view key of summary: {'image': {...}} for an eye diagram, else {'xlabel', 'xunit', 'ylabel',
    'yunit', 'ylog', 'series': [{'name', 'label', 'color', 'x', 'y'}], 'thinned', 'start': x range shown at first or
    None, 'table': {'columns', 'rows'} or None}; both with 'note', 'stem' (a file name). source, output: ports of a
    spectrum, '' for all; window: (lowest, highest) x shown now, None for the whole curve."""
    if window is not None:
        if (not isinstance(window, (list, tuple)) or len(window) != 2
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in window)):
            raise ValueError(f'window must be two numbers, got {window!r}')
    kind, _, name = str(key).partition('/')
    view = {'spectrum': _spectrum, 'eye': _eye, 'signal': _signal, 'light': _light, 'timing': _timing, 'port': _port,
            'drive': _drive}.get(kind)
    if view is None or (kind == 'spectrum') != (result.analysis == 'spectrum'):
        raise ValueError(f'this result has no plot {key!r}')
    reply = _spectrum(result, source, output, window) if kind == 'spectrum' else view(result, name, window)
    stem = '_'.join(part for part in (kind, name, source, output) if part)
    return {'note': '', 'table': None, 'start': None, 'image': None, 'ylog': False, 'thinned': False, **reply,
            'stem': re.sub(r'\W+', '_', stem)}


def _found(items, name, what):
    if name not in items:
        raise ValueError(f'this result has no {what} {name!r}')
    return items[name]


def thin(values, first, last, stretches) -> np.ndarray:
    """Ascending indices of values[first:last] that keep the smallest and the largest value of each of at most
    `stretches` equal stretches, and both ends."""
    count = last - first
    if count <= 2 * stretches:
        return np.arange(first, last)
    size = -(-count // stretches)
    whole = count // size
    block = values[first:first + whole * size].reshape(whole, size)
    starts = first + size * np.arange(whole)
    picked = [starts + np.argmin(block, axis=1), starts + np.argmax(block, axis=1), [first, last - 1]]
    rest = first + whole * size
    if rest < last:
        picked.append([rest + int(np.argmin(values[rest:last])), rest + int(np.argmax(values[rest:last]))])
    return np.unique(np.concatenate(picked)).astype(np.int64)


def _shown(x, values, window) -> np.ndarray:
    """Indices to send of a curve over ascending x: fine inside the window, coarse outside, so that the page still
    knows the whole range."""
    if window is None:
        return thin(values, 0, x.size, STRETCHES)
    first = max(int(np.searchsorted(x, min(window))) - 1, 0)
    last = min(int(np.searchsorted(x, max(window), side='right')) + 1, x.size)
    if last <= first:
        return thin(values, 0, x.size, STRETCHES)
    return np.concatenate([thin(values, 0, first, STRETCHES_OUTSIDE), thin(values, first, last, STRETCHES),
                           thin(values, last, x.size, STRETCHES_OUTSIDE)])


def _spectrum(result, source, output, window) -> dict:
    sp = result.sparameters
    ports = list(sp.ports)
    for name in (source, output):
        if name and name not in ports:
            raise ValueError(f'this result has no port {name!r}')
    sources, outputs = [source] if source else ports, [output] if output else ports
    if len(sources) * len(outputs) > MOST_CURVES:
        raise ValueError(f'That would be {len(sources) * len(outputs)} curves. Choose one port on either side.')
    x = C0 / sp.frequency[::-1] * 1e9                                       # ascending wavelength [nm]
    series, rows, dark, thinned = [], [], [], False
    for entry in sources:
        for leaving in outputs:
            power = result.transmission(leaving, entry)[::-1]
            label = f'{entry} to {leaving}' if entry != leaving else f'{entry}, reflected'
            highest, lowest = int(np.argmax(power)), int(np.argmin(power))
            if power[highest] < LEAST_POWER:
                dark.append(label)
                continue
            index = _shown(x, power, window)
            thinned = thinned or index.size < x.size
            shown = power[index]
            decibel = np.full(shown.shape, np.nan)
            np.log10(shown, out=decibel, where=shown >= LEAST_POWER)
            series.append({'name': f'{entry}|{leaving}', 'label': label, 'x': x[index], 'y': 10.0 * decibel,
                           'color': SERIES_COLORS[len(series) % len(SERIES_COLORS)]})
            rows.append([label, _ratio_text(power[highest]), f'{x[highest]:.4f} nm', _ratio_text(power[lowest]),
                         f'{x[lowest]:.4f} nm'])
    return {'xlabel': 'Wavelength (nm)', 'xunit': '', 'ylabel': 'Transmitted power (dB)', 'yunit': '', 'series': series,
            'thinned': thinned, 'note': f"No light: {', '.join(dark)}." if dark else '',
            'table': {'columns': ['From, to', 'Highest', 'at', 'Lowest', 'at'], 'rows': rows}}


def _over_time(result, values, label, unit, window) -> dict:
    """A signal over the whole pattern, its first symbols shown at first."""
    x = result.time
    period = result.samples_per_symbol * result.time_step
    start = [0.0, FIRST_SYMBOLS * period] if x.size > FIRST_SYMBOLS * result.samples_per_symbol else None
    index = _shown(x, values, window if window is not None else start)
    return {'xlabel': 'Time', 'xunit': 's', 'ylabel': label, 'yunit': unit, 'start': start,
            'thinned': index.size < x.size,
            'series': [{'name': 'signal', 'label': '', 'x': x[index], 'y': np.asarray(values[index], np.float64),
                        'color': SERIES_COLORS[0]}],
            'note': f'One pattern of {x.size // result.samples_per_symbol} symbols, {format_quantity(period, "s", 4)} '
                    'each. Double-click the plot to see all of it.' if start else ''}


def _signal(result, name, window) -> dict:
    return _over_time(result, _found(result.receivers, name, 'receiver').signal, 'Received current', 'A', window)


def _light(result, name, window) -> dict:
    return _over_time(result, _found(result.receivers, name, 'receiver').power, 'Received light', 'W', window)


def _port(result, name, window) -> dict:
    wave = result.leaving[_found(result.external, name, 'external port')]
    return _over_time(result, np.abs(wave) ** 2, 'Light that leaves', 'W', window)


def _drive(result, name, window) -> dict:
    return _over_time(result, np.asarray(_found(result.drives, name, 'bit pattern')[1]), 'Drive voltage', 'V', window)


def _timing(result, name, _window) -> dict:
    estimate = _found(result.receivers, name, 'receiver').estimate
    if estimate is None:
        raise ValueError(f'{name} has no error rate')
    rate = np.asarray(estimate.phase_log10_ber, dtype=np.float64)
    usable = np.where(rate <= 0.0, np.clip(rate, math.log10(LEAST_ERROR_RATE), 0.0), np.nan)      # inf: a closed eye
    return {'xlabel': 'Sampling time in the symbol (symbols)', 'xunit': '', 'ylabel': 'Bit error rate', 'yunit': '',
            'ylog': True, 'series': [{'name': 'rate', 'label': '', 'x': np.arange(rate.size) / rate.size,
                                      'y': 10.0 ** usable, 'color': SERIES_COLORS[0]}],
            'note': f'Best at {estimate.levels.phase / rate.size:.3g} symbols. A wide low part leaves room for timing '
                    f'errors. Rates below {LEAST_ERROR_RATE:.0e} are drawn there; gaps are times without open eye.'}


def _eye(result, name, _window) -> dict:
    """The eye as an image: index (time, current), 0 empty, else 1 .. 255 by the square root of the count."""
    report = _found(result.receivers, name, 'receiver')
    if report.eye is None:
        raise ValueError(f'{name} has no eye diagram')
    eye = report.eye
    level = np.sqrt(eye.histogram / max(int(eye.histogram.max()), 1))
    levels = report.estimate.levels if report.estimate is not None else None
    half = 0.5 * float(eye.times[1] - eye.times[0])
    return {'image': {'data': np.ceil(255.0 * level).astype(np.uint8), 'x': [float(eye.times[0]) - half,
                                                                           float(eye.times[-1]) + half],
                      'y': [float(eye.edges[0]), float(eye.edges[-1])],
                      'thresholds': [] if levels is None else [float(value) for value in levels.thresholds],
                      'xlabel': 'Time from the sampling point (symbols)', 'ylabel': 'Received current', 'yunit': 'A'},
            'note': 'All symbols of the pattern drawn over each other. Dashed: decision thresholds and sampling time.'}
