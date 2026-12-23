"""Self-test of the sensor figures of merit (core.sensor_noise, model.definition_sensor): the transfer-function
integrals of tabulated and shaped noise against closed forms, the refusals and references of both features. No run."""
import math

import numpy as np

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (DerivedCurveSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec,
                   PhysicsSpec, SolverDefaultsSpec)

_TIMES = np.geomspace(1e-3, 1e2, 26)     # s
_TABLE = np.geomspace(1e-6, 1e8, 57)     # Hz, 4 points per decade: a power law needs no more
# piecewise linear quadrature of S on 256 points per decade: 6e-5 relative at most for 1/f^2 in the variance, about a
# tenth of it for the flat and 1/f spectra; the tails outside the table are below 1e-5
_TOLERANCE = 1e-4


def _low_pass_allan(density, time_constant, times):
    """Allan variance of white noise (one-sided density) behind a single pole of time constant t0: with x = T / t0
    density / (4 t0) (2 x - 3 + 4 exp(-x) - exp(-2 x)) / x^2."""
    x = times / time_constant
    return density / (4.0 * time_constant) * (2.0 * x - 3.0 + 4.0 * np.exp(-x) - np.exp(-2.0 * x)) / x ** 2


def _low_pass_mean(density, time_constant, times):
    """Variance of the mean over T of the same noise: density / (2 t0) (x - 1 + exp(-x)) / x^2."""
    x = times / time_constant
    return density / (2.0 * time_constant) * (x - 1.0 + np.exp(-x)) / x ** 2


def _worst(values, expected):
    return float(np.max(np.abs(np.asarray(values) / np.asarray(expected) - 1.0)))


def _check_integrals(checks):
    from ..core.sensor_noise import SensorNoise, Table
    responsivity, time_constant = 2.5, 0.05
    closed = {0: 0.5 * 3.0 / _TIMES, -1: np.full(_TIMES.shape, 2.0 * math.log(2.0) * 3.0),
              -2: 2.0 * math.pi ** 2 / 3.0 * 3.0 * _TIMES}
    for exponent, expected in closed.items():
        expected = expected / responsivity ** 2
        table = SensorNoise(responsivity, tables={'s': Table(_TABLE, 3.0 * _TABLE ** float(exponent))})
        variance, outside = table.reading_variance(_TIMES, 'allan')
        checks.add_error(f'allan_table_f{exponent}', _worst(variance, expected), _TOLERANCE)
        checks.add_bound(f'allan_table_f{exponent}_outside', outside.max(), 1e-3)
        level = SensorNoise(responsivity, levels={exponent: 3.0}).reading_variance(_TIMES, 'allan')[0]
        checks.add_error(f'allan_level_f{exponent}', _worst(level, expected), 1e-12)
    white = SensorNoise(responsivity, tables={'s': Table(_TABLE, np.full(_TABLE.shape, 3.0))})
    checks.add_error('average_table_white', _worst(white.reading_variance(_TIMES, 'average')[0],
                                                   0.5 * 3.0 / _TIMES / responsivity ** 2), _TOLERANCE)
    # noise at the input passes the single pole, so readings / R(0) see it low-passed (R(0) cancels)
    shaped = SensorNoise(responsivity, cutoff_frequency=1.0 / (2.0 * math.pi * time_constant), input_white=0.7)
    checks.add_error('allan_input_white_single_pole',
                     _worst(shaped.reading_variance(_TIMES, 'allan')[0], _low_pass_allan(0.7, time_constant, _TIMES)),
                     _TOLERANCE)
    checks.add_error('average_input_white_single_pole',
                     _worst(shaped.reading_variance(_TIMES, 'average')[0],
                            _low_pass_mean(0.7, time_constant, _TIMES)), _TOLERANCE)
    # a lowest counted frequency far above 1 / T leaves the mean of sin^2: h / (2 pi^2 T^2) int f^-3 df (oscillating
    # remainder of order 1 / (2 pi f T)^2)
    flicker = SensorNoise(1.0, levels={-1: 1.0})
    low, long_time = 30.0, 100.0
    checks.add_error('average_flicker_above_band_min',
                     _worst(flicker.reading_variance(long_time, 'average', low)[0],
                            1.0 / (4.0 * (math.pi * long_time * low) ** 2)), 1e-3)
    # rectangular band with the response divided out: (S0 + h / f) (1 + (f / fc)^2) / R^2
    f1, f2, fc = 2.0, 90.0, 20.0
    band = SensorNoise(responsivity, cutoff_frequency=fc, levels={0: 3.0, -1: 5.0})
    checks.add_relative('band_variance', band.band_variance(f1, f2),
                        (3.0 * (f2 - f1 + (f2 ** 3 - f1 ** 3) / (3.0 * fc ** 2))
                         + 5.0 * (math.log(f2 / f1) + (f2 ** 2 - f1 ** 2) / (2.0 * fc ** 2))) / responsivity ** 2,
                        _TOLERANCE)
    checks.add_relative('band_variance_from_zero', SensorNoise(1.0, levels={0: 3.0}).band_variance(0.0, f2), 3.0 * f2,
                        1e-9)
    # white + random walk: the minimum sits at T = sqrt(3 S0 / (4 pi^2 h)), sigma^2 = S0 / T there
    drift = SensorNoise(1.0, levels={0: 3.0, -2: 0.01})
    best = math.sqrt(3.0 * 3.0 / (4.0 * math.pi ** 2 * 0.01))
    smallest, time, inside = drift.allan_minimum(_TIMES, np.sqrt(drift.reading_variance(_TIMES, 'allan')[0]))
    checks.add_relative('minimum_deviation', smallest, math.sqrt(3.0 / best), 1e-4)
    checks.add_relative('minimum_time', time, best, 1e-2)
    checks.add('minimum_inside', inside)
    # a table that ends inside the weighted range says how much it does not know, and nothing diverges silently
    short = SensorNoise(1.0, tables={'s': Table([1.0, 10.0], [1.0, 1.0])})
    checks.add_bound('short_table_outside', short.reading_variance(1e2, 'allan')[1][0], 0.5, at_least=True)
    checks.add_raises('average_flicker_from_zero', lambda: flicker.reading_variance(1.0, 'average'))
    checks.add_raises('band_flicker_from_zero', lambda: flicker.band_variance(0.0, 1.0))
    checks.add_raises('band_outside_table', lambda: short.band_variance(0.5, 5.0))
    checks.add_raises('steep_drift', lambda: SensorNoise(1.0, tables={'s': Table(_TABLE, _TABLE ** -3.0)}
                                                         ).reading_variance(1.0, 'allan'))
    checks.add_raises('no_noise_term', lambda: SensorNoise(1.0))
    checks.add_raises('decibels', lambda: Table([1.0, 2.0], [-120.0, -121.0]))


def _sensor_model():
    """1D heat slab with a noise spectrum read through a derived curve by a sensor and its Allan deviation (not run)."""
    return ModelSpec(
        title='Self-test: sensor references', domain=DomainSpec(size_x=1e-5, size_y=None),
        materials=[MaterialSpec('solid', properties={'k': 1.0, 'rho': 1e3, 'cp': 1e3}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'T0': 300.0}, features=[
            FeatureSpec('sink', 'temperature', ['x_lo', 'x_hi'], {'temperature': 300.0}),
            FeatureSpec('probe', 'temperature_probe', [], {}),
            FeatureSpec('sensor', 'noise_equivalent_input', [], {
                'responsivity_source': 'derived_value', 'responsivity_value': 'slope', 'output_unit': 'V',
                'noise_curves': ['spectrum'], 'frequency_min': 1.0, 'frequency_max': 10.0}),
            FeatureSpec('allan', 'allan_deviation', [], {'sensor': 'heat.sensor'})])],
        mesh=MeshSpec(mode='uniform', dx=1e-6), solver_defaults=SolverDefaultsSpec(backend='cpu'),
        derived_values=[DerivedValueSpec('slope', '2.0', [], 'expression')],
        derived_curves=[DerivedCurveSpec('spectrum', 's', {'s': 'heat.probe:values'}, unit='V^2/Hz')])


def _check_references(checks):
    from ..app_state.document import results_inputs
    from .schema import get_registry
    from .validate import validate
    registry = get_registry()

    def messages(change=None):
        """Error and warning texts at the two sensor features (the probe has no point: errors elsewhere)."""
        model = _sensor_model()
        if change is not None:
            change(model)
        return [issue.message for issue in validate(model, registry)
                if issue.level != 'info' and issue.path[-1] in ('sensor', 'allan')]

    def sensor_params(model):
        return model.physics[0].feature('sensor').params

    checks.add('valid', not messages(), messages())
    refusals = {
        'unit_per_width': (lambda model: setattr(model.derived_curves[0], 'unit', 'V^2/(Hz m)'), 'the sensor needs'),
        'unknown_curve': (lambda model: sensor_params(model).update(noise_curves=['nope']), 'unknown derived curve'),
        'reads_itself': (lambda model: model.derived_curves[0].inputs.update(s='heat.sensor:noise_equivalent_input'),
                         'depend on itself'),
        'value_reads_itself': (lambda model: (setattr(model.derived_values[0], 'source', 'heat.sensor'),
                                              setattr(model.derived_values[0], 'operation', 'min')),
                               'depend on itself'),
        'no_noise': (lambda model: sensor_params(model).update(noise_curves=[]), 'no noise'),
        'flicker_from_zero': (lambda model: sensor_params(model).update(
            measurement='averaging', averaging_time=1.0, flicker_level=1.0), 'diverge'),
        'allan_of_a_probe': (lambda model: model.physics[0].feature('allan').params.update(sensor='heat.probe'),
                             'must be an enabled feature')}
    for name, (change, text) in refusals.items():
        found = messages(change)
        checks.add(name, any(text in message for message in found), found)
    renamed = _sensor_model()
    renamed.rename_derived_value('slope', 'gain')
    renamed.rename_derived_curve('spectrum', 'psd')
    renamed.physics[0].feature('sensor').name = 'meter'
    renamed.rename_result_key('heat.sensor', 'heat.meter')
    renamed.rename_physics('heat', 'body', registry)
    params = renamed.physics[0].feature('meter').params
    checks.add('renames_follow', (params['responsivity_value'], params['noise_curves'],
                                  renamed.physics[0].feature('allan').params['sensor'])
               == ('gain', ['psd'], 'body.meter'), str(params))
    # the results of a run depend on the curves and values a sensor reads, on no other post-processing
    base = results_inputs(_sensor_model().to_dict())
    for name, change, expected in (
            ('curve_edit_outdates', lambda model: setattr(model.derived_curves[0], 'expression', '2*s'), False),
            ('value_edit_outdates', lambda model: setattr(model.derived_values[0], 'expression', '3.0'), False),
            ('other_value_kept', lambda model: model.derived_values.append(
                DerivedValueSpec('best', 'noise_equivalent_input', [], 'min', source='heat.sensor')), True)):
        model = _sensor_model()
        change(model)
        checks.add(name, (results_inputs(model.to_dict()) == base) is expected)


def _check_sensor(_results):
    checks = SubChecks()
    _check_integrals(checks)
    _check_references(checks)
    return checks.result()


SENSOR_SELFTEST_CASES = (
    SelfTestCase(
        'sensor_noise_figures', 'Sensor noise: averaged readings, Allan deviation, detection band',
        'No run (CPU, numbers only). core.sensor_noise: Allan variance of tabulated white, 1/f and 1/f^2 spectra '
        'against S0 / (2 T), 2 ln2 h and (2 pi^2 / 3) h T; variance of the mean of white noise S0 / (2 T); white noise '
        'at the input behind a single pole (Allan and mean) against the closed forms of a relaxation process; the band '
        'integral with the response divided out; the minimum of white noise + random walk; the share of a variance '
        'from outside a table and the refusals (diverging integrals, bands outside a table, decibels). Features '
        'noise_equivalent_input / allan_deviation on an unrun model: unit, reference and self-reference errors, '
        'renames and what outdates results. Tolerance 1e-4: S is interpolated linearly on 256 points per decade.',
        specs=dict, check=_check_sensor),
)
