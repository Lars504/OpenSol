"""Sensor figures of merit offered by every physics type (registry shared features): 'noise_equivalent_input' (a
responsivity and named noise spectra -> noise-equivalent input versus frequency, detection limit) and 'allan_deviation'
of its averaged readings. Numerics in core.sensor_noise."""
# Both only read what a run already has: derived curves (any one-sided spectral density or |response| of a feature
# result versus frequency, scaled and combined by the curve's expression) and derived values. Nothing is applied to the
# solver, so the physics that carries them is only their place in the model tree.
# A curve or value they read must not read one of them again (_SensorReads refuses it), so no evaluation is circular.
import math

import numpy as np

from ..core.model_check import model_check_of
from ..core.sensor_noise import SensorNoise, Table
from .analytic import derived_curve_result, is_curve_source, split_curve_input, split_key
from .expressions import ExpressionError, referenced_names
from .schema import MESH_KINDS, FeatureType, Issue, Param, feature_path, resolve_values

NOISE_FEATURE = 'noise_equivalent_input'
ALLAN_FEATURE = 'allan_deviation'
SENSOR_FEATURES = (NOISE_FEATURE, ALLAN_FEATURE)
_LEVELS = {'white_level': 0, 'flicker_level': -1, 'random_walk_level': -2}   # Param -> exponent of f
_DEFAULT_POINTS = 201

_RESPONSIVITY_PARAMS = (
    Param('responsivity_source', 'choice', 'number', label='Responsivity from',
          choices=('number', 'derived_value', 'derived_curve'),
          choice_labels=(('number', 'Number'), ('derived_value', 'Derived value'),
                         ('derived_curve', 'Curve versus frequency')),
          tip='Where the responsivity comes from: how much the output of the sensor changes per unit of the quantity '
              'it measures.\n\nTake a curve when the sensor answers fast changes less than slow ones.',
          help='Source of R = d output / d input; only its magnitude is used.'),
    Param('responsivity', 'float', 1.0, label='Responsivity', visible_if=(('responsivity_source', ('number',)),),
          tip='Change of the output per unit of the measured quantity, for slow changes. The sign does not matter.',
          help='R(0) [output_unit / input_unit], not 0. 1 for noise that is already given at the input.'),
    Param('responsivity_value', 'ref', None, label='Responsivity value', ref_kind='derived_value', optional=True,
          visible_if=(('responsivity_source', ('derived_value',)),),
          tip='The derived value that holds the responsivity, for example the output slope from two bias points.',
          help='Derived value giving R(0) [output_unit / input_unit]. It must not read a sensor result, nor may the '
               'derived values its expression names.'),
    Param('responsivity_curve', 'ref', None, label='Responsivity curve', ref_kind='derived_curve', optional=True,
          visible_if=(('responsivity_source', ('derived_curve',)),),
          tip='The derived curve that holds the size of the responsivity at each frequency, for example from a '
              'small-signal result.',
          help='Derived curve |R(f)| >= 0 versus frequency in Hz, e.g. sqrt(re^2 + im^2) of a small-signal result. A '
               'point at 0 Hz gives R(0).'),
    Param('cutoff_frequency', 'float', None, label='Cutoff frequency', unit='Hz', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('responsivity_source', ('number', 'derived_value')),),
          tip='Frequency above which the sensor no longer follows its input fully: there its answer has dropped to 71 '
              '% of the value for slow changes.\n\nLeave empty for a sensor that is fast enough to follow everything.',
          help='Single pole f_c: |R(f)| = |R(0)| / sqrt(1 + (f / f_c)^2) (time constant 1 / (2 pi f_c)); empty = '
               'flat.'),
)
_UNIT_PARAMS = (
    Param('input_unit', 'str', '', label='Unit of the input',
          tip='Unit of the measured quantity, for example W, K or m. It labels the results.',
          help='Text used in the units of the results (input_unit/sqrt(Hz)) and, with output_unit, to check the unit '
               'of the responsivity curve.'),
    Param('output_unit', 'str', '', label='Unit of the output',
          tip='Unit of the signal the noise spectra belong to, for example A or V.\n\nWhen it is given, the unit of '
              'every noise curve is compared with it.',
          help="With it set, the unit of every noise curve must read '<output_unit>^2/Hz' (amplitude curves "
               "'<output_unit>/sqrt(Hz)'); an error otherwise, a warning for a curve without a unit. '' = no check."),
)
_NOISE_PARAMS = (
    Param('noise_curves', 'names', (), label='Noise power curves', ref_kind='derived_curve',
          tip='Derived curves that hold noise power per hertz of the output versus frequency. Give each noise source '
              'once; they are added.',
          help='Derived curves of one-sided power densities S(f) [output_unit^2/Hz] versus frequency in Hz (variance = '
               'integral over f > 0), linear, not in dB, each independent of the others (added in power). A two-sided '
               'density is doubled, a density per width (A^2/(Hz m)) multiplied by the width in the expression of the '
               'curve. Between points: power law.'),
    Param('noise_amplitude_curves', 'names', (), label='Noise amplitude curves', ref_kind='derived_curve',
          tip='Derived curves that hold the noise amplitude of the output versus frequency, per square root of hertz. '
              'They are squared before they are added.',
          help='Derived curves of one-sided amplitude densities sqrt(S) [output_unit/sqrt(Hz)] versus frequency in Hz; '
               'squared, then added.'),
    Param('white_level', 'float', 0.0, label='White noise power', min=0.0,
          tip='Noise power per hertz that is the same at every frequency, for example that of a resistor or an '
              'amplifier.',
          help='S0 [output_unit^2/Hz], one-sided: 4 k_B T R of a resistor voltage, 2 q I of shot noise.'),
    Param('white_amplitude', 'float', 0.0, label='White noise amplitude', min=0.0,
          tip='The same as an amplitude, as data sheets of amplifiers give it (per square root of hertz). It is '
              'squared and added.',
          help='Amplitude density [output_unit/sqrt(Hz)], squared and added to white_level.'),
    Param('flicker_level', 'float', 0.0, label='1/f noise level', min=0.0,
          tip='Noise power per hertz at 1 Hz of the part that grows as 1 / frequency toward slow changes.',
          help='h [output_unit^2] of S = h / f, for every frequency.'),
    Param('random_walk_level', 'float', 0.0, label='Random walk level', min=0.0,
          tip='Noise power per hertz at 1 Hz of a slow random drift: the part that grows as 1 / frequency squared.',
          help='h [output_unit^2 Hz] of S = h / f^2, for every frequency.'),
    Param('input_white_level', 'float', 0.0, label='White noise power at the input', min=0.0,
          tip='Random fluctuations of the measured quantity itself, for example of the light power or of the heat that '
              'leaves a thermal sensor. The sensor answers them as it answers the signal.',
          help='S [input_unit^2/Hz], one-sided, multiplied by |R(f)|^2: 4 k_B T^2 G of the heat flow through a thermal '
               'conductance G, 2 h nu P of a coherent light power P.'),
)
_OUTSIDE_PARAM = Param(
    'max_outside_fraction', 'float', 0.01, label='Largest unknown share', min=0.0, max=1.0,
    tip='Averaging mixes noise of all frequencies, also of those the noise curves do not cover. There the curves are '
        'continued on a guess. A value of which more than this share rests on the guess is refused.',
    help='A tabulated spectrum is continued by the power law of its end interval; a variance of which more than this '
         'fraction comes from there is refused. The levels hold at every frequency and count as known.')

_NOISE_PARAMS_OF_FEATURE = (
    *_RESPONSIVITY_PARAMS, *_UNIT_PARAMS, *_NOISE_PARAMS,
    Param('frequency_min', 'float', None, label='Lowest frequency shown', unit='Hz', min=0.0, min_exclusive=True,
          optional=True, tip='Lowest frequency of the result curve. Leave empty to use the range of the noise curves; '
                             'without any curve it is needed.',
          help='Empty = the lowest frequency every curve holds.'),
    Param('frequency_max', 'float', None, label='Highest frequency shown', unit='Hz', min=0.0, min_exclusive=True,
          optional=True, tip='Highest frequency of the result curve. Leave empty to use the range of the noise curves; '
                             'without any curve it is needed.',
          help='Empty = the highest frequency every curve holds.'),
    Param('measurement', 'choice', 'none', label='Detection limit for', choices=('none', 'bandwidth', 'averaging'),
          choice_labels=(('none', 'Not computed'), ('bandwidth', 'A frequency band'),
                         ('averaging', 'Averaged readings')),
          tip='How the sensor is read, which decides how much of the noise counts.\n\n'
              '- A frequency band: the signal varies within this band, for example around the frequency of a chopper.\n'
              '- Averaged readings: a constant quantity is read and averaged for a given time.',
          help="'bandwidth': sigma^2 = int over band_min .. band_max of S / |R(f)|^2 df. 'averaging': readings output "
               '/ R(0) averaged over averaging_time T: sigma^2 = int from band_min of S sin^2(pi f T) / (pi f T)^2 df '
               '/ R(0)^2 (white noise: S / (2 T) / R(0)^2). Extra scalars detection_limit = sigma_multiple x sigma and '
               'noise_rms = sigma [input_unit].'),
    Param('band_min', 'float', 0.0, label='Lowest counted frequency', unit='Hz', min=0.0,
          visible_if=(('measurement', ('bandwidth', 'averaging')),),
          tip='Noise slower than this is left out, because the zero of the sensor is taken again at least this often. '
              'Noise that grows toward slow changes needs a value above 0.',
          help='0 = from 0 Hz, which 1/f and random-walk noise do not allow (the integral diverges).'),
    Param('band_max', 'float', None, label='Highest counted frequency', unit='Hz', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('measurement', ('bandwidth',)),),
          tip='Highest frequency the measurement lets through.',
          help='Needed for a band. A signal modulated at f_m and detected with the noise bandwidth B: the band f_m - '
               'B/2 .. f_m + B/2 (input as rms value).'),
    Param('averaging_time', 'float', None, label='Averaging time', unit='s', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('measurement', ('averaging',)),),
          tip='Time over which each reading is averaged.', help='T of the averaging, needed for averaged readings.'),
    Param('sigma_multiple', 'float', 3.0, label='Standard deviations', min=0.0, min_exclusive=True,
          visible_if=(('measurement', ('bandwidth', 'averaging')),),
          tip='The detection limit is this many standard deviations of the noise. 3 is the usual choice.',
          help='k of detection_limit = k sigma.'),
    _OUTSIDE_PARAM,
)
_ALLAN_PARAMS = (
    Param('sensor', 'ref', None, label='Sensor', ref_kind='feature', optional=True,
          tip="The 'Noise-equivalent input' entry whose responsivity and noise are used.",
          help="'physics.feature' key of a noise_equivalent_input feature; needed."),
    Param('time_min', 'float', 1e-3, label='Shortest averaging time', unit='s', min=0.0, min_exclusive=True,
          tip='Shortest averaging time of the curve.', help='> 0.'),
    Param('time_max', 'float', 1e3, label='Longest averaging time', unit='s', min=0.0, min_exclusive=True,
          tip='Longest averaging time of the curve.', help='> time_min.'),
    Param('points', 'int', 121, label='Number of times', min=3, max=2000,
          tip='Number of averaging times between the shortest and the longest.', help='Logarithmically spaced.'),
    _OUTSIDE_PARAM,
)


# ---- what the features read ----
class _SensorReads:
    """Derived curves and derived values of the run as inputs of a sensor feature; each feature result is fetched
    once."""

    def __init__(self, session):
        self._session, self._fetched = session, {}

    def fetch(self, key):
        """Result of 'physics.feature'; ValueError for a sensor feature (it would read itself)."""
        if key not in self._fetched:
            physics, feature = split_key(key)
            if self._session.spec.physics_by_name(physics).feature(feature).type in SENSOR_FEATURES:
                raise ValueError(f"'{key}' is itself a sensor result: read the results it is built from")
            self._fetched[key] = self._session.feature_result(physics, feature)
        return self._fetched[key]

    def curve(self, name):
        """(frequencies [Hz], values) of a derived curve over frequency, its points without a value left out."""
        curve = self._session.spec.derived_curve(name)
        result = derived_curve_result(curve, self.fetch, self._session.parameters)
        if result['x_unit'] != 'Hz':
            raise ValueError(f"derived curve '{name}' runs over {result['x_label'] or 'x'} [{result['x_unit']}], not "
                             'over frequency in Hz')
        self._check_copied_unit(curve)
        values = result['series'][name]
        finite = np.isfinite(values)
        return result['x'][finite], values[finite]

    def _check_copied_unit(self, curve):
        """ValueError when a curve that only copies a series (its expression is one alias) claims another unit."""
        reference = curve.inputs.get(curve.expression.strip()) if isinstance(curve.expression, str) else None
        if reference is None or not curve.unit:
            return
        key, sample = split_curve_input(reference)
        unit = (self.fetch(key).get('series_units') or {}).get(sample, '')
        if unit and _plain_unit(unit) != _plain_unit(curve.unit):
            raise ValueError(f"derived curve '{curve.name}' copies {reference} [{unit}] but states the unit "
                             f"'{curve.unit}': scale it in the expression (a density per width times the width)")

    def value(self, name):
        """Number of a derived value (and of the earlier ones its expression names)."""
        numbers = {}
        for derived in needed_derived_values(self._session.spec, name):
            numbers[derived.name] = self._session.derived_value(derived, self.fetch, numbers)
        return numbers[name]


def needed_derived_values(spec, name):
    """The derived value `name` and the earlier ones it reads, directly or not, in list order."""
    wanted, needed = {name}, []
    index = next(index for index, derived in enumerate(spec.derived_values) if derived.name == name)
    for derived in reversed(spec.derived_values[:index + 1]):
        if derived.name in wanted:
            needed.append(derived)
            try:
                wanted |= set(referenced_names(derived.expression))
            except ExpressionError:   # reported by the evaluation
                continue
    return needed[::-1]


def sensor_noise(session, feature_spec) -> SensorNoise:
    """The SensorNoise of a noise_equivalent_input feature on the live session (values at its current parameters)."""
    values = resolve_values(_NOISE_PARAMS_OF_FEATURE, feature_spec.params, session.parameters)
    reads = _SensorReads(session)
    response, response_static, responsivity = None, None, 1.0
    if values['responsivity_source'] == 'derived_curve':
        name = values['responsivity_curve']
        frequencies, magnitude = reads.curve(name)
        if frequencies.size and frequencies[0] == 0.0:
            response_static = float(magnitude[0])
            frequencies, magnitude = frequencies[1:], magnitude[1:]
            if not response_static > 0.0:
                raise ValueError(f"responsivity curve '{name}' is {response_static:.6g} at 0 Hz, it must be > 0")
        response = Table(frequencies, magnitude, f"responsivity curve '{name}'")
    elif values['responsivity_source'] == 'derived_value':
        responsivity = abs(reads.value(values['responsivity_value']))
    else:
        responsivity = abs(values['responsivity'])
    tables = {name: Table(*reads.curve(name), f"noise curve '{name}'") for name in values['noise_curves']}
    for name in values['noise_amplitude_curves']:
        frequencies, amplitude = reads.curve(name)
        if np.any(amplitude < 0.0):
            raise ValueError(f"noise amplitude curve '{name}' has negative values")
        tables[name] = Table(frequencies, amplitude ** 2, f"noise amplitude curve '{name}'")
    levels = {exponent: values[param] for param, exponent in _LEVELS.items()}
    levels[0] += values['white_amplitude'] ** 2
    return SensorNoise(responsivity, None if response is not None else values['cutoff_frequency'], response,
                       response_static, levels, values['input_white_level'], tables)


# ---- results ----
def _noise_result(session, _solver, _runtime, feature_spec, _options):
    values = resolve_values(_NOISE_PARAMS_OF_FEATURE, feature_spec.params, session.parameters)
    noise = sensor_noise(session, feature_spec)
    known = noise.band()
    lowest = values['frequency_min'] if values['frequency_min'] is not None else known[0]
    highest = values['frequency_max'] if values['frequency_max'] is not None else known[1]
    if not lowest < highest:
        raise ValueError(f'frequency_min ({lowest:.6g} Hz) must be below frequency_max ({highest:.6g} Hz)')
    if known is None:
        frequencies = np.geomspace(lowest, highest, _DEFAULT_POINTS)
    else:
        if lowest < known[0] * (1.0 - 1e-9) or highest > known[1] * (1.0 + 1e-9):
            raise ValueError(f'the shown range {lowest:.6g} to {highest:.6g} Hz leaves the range {known[0]:.6g} to '
                             f'{known[1]:.6g} Hz that every curve covers')
        tables = list(noise.tables.values()) + ([] if noise.response is None else [noise.response])
        frequencies = np.unique(np.concatenate([[lowest, highest]] + [table.frequencies for table in tables]))
        frequencies = frequencies[(frequencies >= lowest) & (frequencies <= highest)]
    magnitude = noise.magnitude(frequencies)
    terms = noise.output_densities(frequencies)
    total = sum(terms.values())
    with np.errstate(divide='ignore', invalid='ignore'):
        series = {'noise_equivalent_input': np.sqrt(total) / magnitude}
        if len(terms) > 1:   # share of each term, in the same unit (they add in power)
            series.update({f'from_{name}': np.sqrt(density) / magnitude for name, density in terms.items()})
    unit = f"{_grouped(values['input_unit'])}/sqrt(Hz)" if values['input_unit'] else '1/sqrt(Hz)'
    result = {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz',
              'y_label': 'Noise-equivalent input', 'series': series, 'series_units': {name: unit for name in series},
              'log_x': True, 'log_y': True, 'output_noise_density': total, 'responsivity': magnitude,
              'input_unit': values['input_unit'], 'output_unit': values['output_unit']}
    if values['measurement'] == 'none':
        return result
    if values['measurement'] == 'bandwidth':
        variance = noise.band_variance(values['band_min'], values['band_max'])
    else:
        variances, outside = noise.reading_variance(values['averaging_time'], 'average', values['band_min'])
        variance = float(variances[0])
        _refuse_outside(outside[0], values['max_outside_fraction'], known,
                        f"the variance of readings averaged for {values['averaging_time']:.6g} s")
        result['outside_fraction'] = float(outside[0])
    sigma = math.sqrt(variance)
    result.update(noise_rms=sigma, detection_limit=values['sigma_multiple'] * sigma,
                  sigma_multiple=values['sigma_multiple'])
    return result


def _refuse_outside(share, limit, known, what):
    if share > limit:
        raise ValueError(f'{share:.3g} of {what} comes from frequencies outside {known[0]:.6g} to {known[1]:.6g} Hz, '
                         f'where the curves are only continued by a power law (max_outside_fraction = {limit:g}): '
                         'solve the spectra over a wider range or accept a larger share')


def _allan_result(session, _solver, _runtime, feature_spec, _options):
    values = resolve_values(_ALLAN_PARAMS, feature_spec.params, session.parameters)
    physics, feature = split_key(values['sensor'])
    sensor_spec = session.spec.physics_by_name(physics).feature(feature)
    noise = sensor_noise(session, sensor_spec)
    if not values['time_min'] < values['time_max']:
        raise ValueError('time_min must be below time_max')
    times = np.geomspace(values['time_min'], values['time_max'], values['points'])
    variance, outside = noise.reading_variance(times, 'allan')
    refused = outside > values['max_outside_fraction']
    if refused.all():
        _refuse_outside(float(outside.min()), values['max_outside_fraction'], noise.band(),
                        'the variance at the best averaging time')
    deviation = np.where(refused, math.nan, np.sqrt(variance))
    if refused.any():
        kept = times[~refused]
        model_check_of(session.domain).warn(
            f"sensor '{values['sensor']}': the Allan deviation is given only for averaging times {kept[0]:.3g} to "
            f'{kept[-1]:.3g} s',
            f"at the other {int(refused.sum())} of {times.size} times more than {values['max_outside_fraction']:g} of "
            'the variance would come from frequencies the noise curves do not cover',
            key=('allan', physics, feature_spec.name))
    smallest, best_time, inside = noise.allan_minimum(times, deviation)
    unit = str(sensor_spec.params.get('input_unit') or '')
    return {'kind': 'xy', 'x': times, 'x_label': 'Averaging time', 'x_unit': 's', 'y_label': 'Allan deviation',
            'series': {'allan_deviation': deviation}, 'series_units': {'allan_deviation': unit}, 'log_x': True,
            'log_y': True, 'outside_fraction': outside, 'minimum_deviation': smallest, 'minimum_time': best_time,
            'minimum_inside': float(inside), 'refused_times': float(refused.sum())}


# ---- validation ----
def _grouped(unit):
    """unit in brackets when it is a product or quotient."""
    return f'({unit})' if any(sign in unit for sign in ' /*') else unit


def _plain_unit(unit):
    """Unit text for comparison: no spaces or brackets."""
    return ''.join(character for character in unit.replace('**', '^') if character not in ' ()')


def _unit_issues(path, spec, name, expected, output_unit):
    curve = next((curve for curve in spec.derived_curves if curve.name == name), None)
    if curve is None or not output_unit:   # an unknown name is reported at the parameter
        return []
    if not curve.unit:
        return [Issue('warning', path, f"derived curve '{name}' has no unit: it is taken as {expected}")]
    if _plain_unit(curve.unit) != _plain_unit(expected):
        return [Issue('error', path, f"derived curve '{name}' has the unit '{curve.unit}', the sensor needs "
                                     f"'{expected}': convert it in the expression of the curve and set its unit "
                                     '(a density per width times the width, 10^(x / 10) of dB), or correct the units '
                                     'of the sensor')]
    return []


def _sensor_sources(spec, curves, value):
    """Texts of the derived curves / derived value that read a sensor feature themselves."""
    sensors = {f'{physics.name}.{feature.name}' for physics in spec.physics for feature in physics.features
               if feature.type in SENSOR_FEATURES}
    by_name = {curve.name: curve for curve in spec.derived_curves}

    def reads_sensor(name):
        curve = by_name.get(name)
        inputs = curve.inputs.values() if curve is not None and isinstance(curve.inputs, dict) else ()
        return any(isinstance(text, str) and text.partition(':')[0] in sensors for text in inputs)

    found = [f"derived curve '{name}'" for name in curves if reads_sensor(name)]
    if value is not None and any(derived.name == value for derived in spec.derived_values):
        found += [f"derived value '{derived.name}'" for derived in needed_derived_values(spec, value)
                  if derived.source is not None and (reads_sensor(derived.source) if is_curve_source(derived.source)
                                                     else derived.source in sensors)]
    return found


def _validate_noise(vctx, physics_spec, feature_spec, values):
    path, spec = feature_path(physics_spec, feature_spec), vctx.spec
    issues = []

    def error(message):
        issues.append(Issue('error', path, message))

    curves = list(values['noise_curves']) + list(values['noise_amplitude_curves'])
    if len(set(curves)) != len(curves):
        error('noise_curves / noise_amplitude_curves: a curve is named twice, its noise would count twice')
    source, value = values['responsivity_source'], None
    if source == 'number' and values['responsivity'] == 0.0:
        error('responsivity must not be 0')
    if source == 'derived_value':
        value = values['responsivity_value']
        if value is None:
            error("responsivity_value: name the derived value (responsivity_source 'derived_value')")
    response_curve = values['responsivity_curve'] if source == 'derived_curve' else None
    if source == 'derived_curve' and response_curve is None:
        error("responsivity_curve: name the derived curve (responsivity_source 'derived_curve')")
    for text in _sensor_sources(spec, curves + ([response_curve] if response_curve else []), value):
        error(f'{text} reads a sensor result, so the sensor would depend on itself')
    levels = [values[name] for name in (*_LEVELS, 'white_amplitude', 'input_white_level')]
    if not curves and not any(levels):
        error('no noise: name a noise curve or give a level above 0')
    output_unit, input_unit = values['output_unit'], values['input_unit']
    for name in values['noise_curves']:
        issues += _unit_issues(path, spec, name, f'{_grouped(output_unit)}^2/Hz', output_unit)
    for name in values['noise_amplitude_curves']:
        issues += _unit_issues(path, spec, name, f'{_grouped(output_unit)}/sqrt(Hz)', output_unit)
    if response_curve and input_unit:
        issues += _unit_issues(path, spec, response_curve, f'{output_unit}/{_grouped(input_unit)}', output_unit)
    low, high = values['frequency_min'], values['frequency_max']
    if not curves and response_curve is None and (low is None or high is None):
        error('frequency_min and frequency_max are needed: no curve gives the range of the result')
    if low is not None and high is not None and not low < high:
        error('frequency_min must be below frequency_max')
    measurement, diverges = values['measurement'], values['flicker_level'] > 0.0 or values['random_walk_level'] > 0.0
    if measurement == 'bandwidth' and (values['band_max'] is None or not values['band_min'] < values['band_max']):
        error("band_max is needed and must be above band_min (measurement 'bandwidth')")
    if measurement == 'averaging' and values['averaging_time'] is None:
        error("averaging_time is needed (measurement 'averaging')")
    if measurement != 'none' and values['band_min'] == 0.0:
        if diverges:
            error('band_min: 1/f and random-walk noise integrated from 0 Hz diverge; give the lowest frequency that '
                  'counts, 1 / the time since the last calibration or zeroing')
        elif measurement == 'bandwidth' and (curves or response_curve):
            error('band_min must be above 0: the curves are not known down to 0 Hz')
    return issues


def _validate_allan(vctx, physics_spec, feature_spec, values):
    path, sensor = feature_path(physics_spec, feature_spec), values['sensor']
    issues = []
    if sensor is None:
        issues.append(Issue('error', path, f"sensor: name a feature of type '{NOISE_FEATURE}'"))
    else:
        for physics in vctx.spec.physics:
            for feature in physics.features:
                if f'{physics.name}.{feature.name}' == sensor and not (feature.type == NOISE_FEATURE
                                                                       and feature.enabled):
                    issues.append(Issue('error', path, f"sensor: '{sensor}' must be an enabled feature of type "
                                                       f"'{NOISE_FEATURE}', it is of type '{feature.type}'"
                                                       + ('' if feature.enabled else ' and disabled')))
    if not values['time_min'] < values['time_max']:
        issues.append(Issue('error', path, 'time_min must be below time_max'))
    return issues


# ---- registration ----
NOISE_EQUIVALENT_INPUT = FeatureType(
    NOISE_FEATURE, 'Noise-equivalent input', 'monitor', None, params=_NOISE_PARAMS_OF_FEATURE, result_kind='xy',
    grids=MESH_KINDS,
    description='Figure of merit of a sensor, computed from the results of the run and offered by every physics type '
                '(it is not tied to the physics that holds it): responsivity R(f), independent noise terms, all '
                "one-sided densities per Hz, added in power. Result 'xy' versus frequency [Hz]: noise_equivalent_input "
                '= sqrt(S_out) / |R(f)| [input_unit/sqrt(Hz)] (the noise-equivalent power for an input in W) and '
                'from_<term> per noise term when there are several (white, flicker, random_walk, input_white, curve '
                'names). Extra samples for derived values and curves: output_noise_density [output_unit^2/Hz], '
                'responsivity [output_unit/input_unit]; extra numbers with a measurement: detection_limit, noise_rms '
                '[input_unit], outside_fraction (averaging). Noise spectra come from derived curves, so any density '
                'versus frequency of any physics can be used.',
    summary='Smallest signal a sensor can see: combines its response with its noise, frequency by frequency, and gives '
            'the detection limit of a measurement.',
    result=_noise_result, validate=_validate_noise)
ALLAN_DEVIATION = FeatureType(
    ALLAN_FEATURE, 'Allan deviation', 'monitor', None, params=_ALLAN_PARAMS, result_kind='xy', grids=MESH_KINDS,
    description='Allan deviation of the readings output / R(0) of a noise_equivalent_input feature versus averaging '
                'time tau, by the exact transfer function sigma^2 = int 2 S(f) sin^4(pi f tau) / (pi f tau)^2 df: '
                "white S / (2 tau), flicker 2 ln2 h, random walk (2 pi^2 / 3) h tau. Result 'xy' versus time [s]: "
                'allan_deviation [input_unit], NaN (with a warning) at times where more than max_outside_fraction of '
                'the variance would come from outside the noise curves; extra samples outside_fraction; extra numbers '
                'minimum_deviation, minimum_time [s], minimum_inside (1 = a true minimum, 0 = at the end of the known '
                'range), refused_times.',
    summary='How the scatter of averaged readings falls and rises again with the averaging time; shows how long '
            'averaging still helps.',
    result=_allan_result, validate=_validate_allan)


def register(registry):
    """Offer both features in every registered physics type; their self-test."""
    for feature_type in (NOISE_EQUIVALENT_INPUT, ALLAN_DEVIATION):
        registry.register_shared_feature(feature_type)
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    from .selftests_sensor import SENSOR_SELFTEST_CASES
    return SENSOR_SELFTEST_CASES
