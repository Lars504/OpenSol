"""Self-tests of the Jiles-Atherton hysteresis of magnetic_fields_transient_3d: a non-conducting hysteretic layer in a
uniform applied sine field (the selftests_transient3d slab layout on coarser cubes: the uniform field is exact on any
mesh), linear (state per element, backward Euler) and quadratic (state per rule point, BDF2) edge elements. H_x =
H0 sin(2 pi f t) is uniform (tangential continuity, no current), so the centre B_x per step must be the scalar inverse
JA model solved for that H (hysteresis.JilesAtherton on the same B sequence, its sub-increments included); the
hysteresis_energy of the second period (derived_series at the period ends) the loop area int H dB x the layer volume;
the energy bookkeeping closes after either period. Registered by definition_transient3d."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import GeometrySpec, MaterialSpec
from .selftests_3d import _box
from .selftests_transient3d import _SLAB_RANGE, _scalar_value, _series, _slab_features, _spec

# Jiles-Atherton set of a soft steel (alpha Ms / 3 = 853 A/m < a)
_JA = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
_JA_CELL, _JA_SIZE = 1e-3, (2e-3, 2e-3, 8e-3)   # m: 2 x 2 x 8 Kuhn cubes, the layer at _SLAB_RANGE along z
_JA_FIELD, _JA_FREQUENCY = 3e3, 50.0       # A/m amplitude, Hz
# backward Euler / BDF2 steps (no conductor: a magnetostatic sequence); a multiple of 4 puts a step on each field peak
_JA_STEPS_PER_PERIOD = 20
_JA_PERIODS = 2
_JA_RUNS = {'linear': 'backward_euler', 'quadratic': 'bdf2'}
_JA_FLUX_TOLERANCE = 1e-5                  # probe B (float32) against the scalar model solved to 1e-13 T
_JA_LOOP_TOLERANCE = 1e-5                  # second-period hysteresis_energy against loop area x volume
_JA_BALANCE_TOLERANCE = 1e-6               # |energy_balance_error| / hysteresis_energy (Newton to 1e-10)
_JA_SOLVE_TOLERANCE = 1e-13                # T: the scalar reference's Newton on H(B) = H(t)
# The JA gauge is divided by the initial JA mu_r (~2170): the round-off of the quadratic step operator (eps x the
# solver's _gauge_condition) is ~1.4e-3 here; near 1 Newton stalls. The gauge currents in the air beside the layer
# shift its H by ~4e-3 A/m per tesla: ~2.5e-6 of max |B| where the loop is steepest; the energy balance carries the
# gauge work exactly.
_JA_GAUGE = 1e-7
_HYSTERESIS_VALUE, _BALANCE_VALUE = 'W_hyst', 'balance_error'


def _ja_spec(order):
    """The slab layout with a non-conducting hysteretic layer in H_x = H0 sin(2 pi f t) on z_lo / z_hi, a snapshot
    (derived_series point) per period."""
    features = _slab_features('sine', _JA_FREQUENCY, 'B_x')
    features[2].params['H_x'] = _JA_FIELD
    centre = {'x': 0.5 * _JA_SIZE[0], 'y': 0.5 * _JA_SIZE[1], 'z': 0.5 * sum(_SLAB_RANGE)}
    geometry = [_box('slab', (0.0, 0.0, _SLAB_RANGE[0]), (_JA_SIZE[0], _JA_SIZE[1], _SLAB_RANGE[1])),
                GeometrySpec('centre_point', 'point', centre)]
    step = 1.0 / (_JA_FREQUENCY * _JA_STEPS_PER_PERIOD)
    spec = _spec(f'3D transient hysteresis: Jiles-Atherton layer in a uniform sine field ({order})', _JA_SIZE, features,
                 _JA_CELL, [MaterialSpec('steel', properties=dict(_JA), selection=['slab'])], geometry,
                 {'time_step': step, 'time_scheme': _JA_RUNS[order], 'discretization': order,
                  'nonlinear_tolerance': 1e-10, 'gauge_regularization': _JA_GAUGE},
                 step * _JA_STEPS_PER_PERIOD * _JA_PERIODS,
                 derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                                 _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])
    spec.study.settings['output_interval'] = step * _JA_STEPS_PER_PERIOD
    return spec


def _ja_runs():
    return {order: _ja_spec(order) for order in _JA_RUNS}


def _values_after_periods(results, name, frequency, n_periods) -> list:
    """Derived value `name` after 1 .. n_periods whole periods (derived_series; its point at t = 0 left out);
    ValueError when the points are not the period ends."""
    series = results.summary()['derived_series']
    periods = np.asarray(series['x'], dtype=np.float64) * frequency
    if periods.size != n_periods + 1 or np.abs(periods - np.arange(periods.size)).max() > 1e-6:
        raise ValueError(f'self-test: derived_series at {periods.tolist()} periods, expected one point per period from '
                         f'0 to {n_periods}')
    return [float(value) for value in series['series'][name][1:]]


def _reference_loop(times) -> tuple:
    """(B, H) per step of the scalar inverse JA model (one row, x component) driven by H(t) = H0 sin(2 pi f t): per
    step Newton on B with the model's own slope (safeguarded by bisection on the bracket), then accept."""
    from ...core.constants import MU0
    from .hysteresis import JilesAtherton
    model = JilesAtherton(*([value] for value in _JA.values()), label='reference Jiles-Atherton')
    flux, field = [], []
    for time in times:
        target = _JA_FIELD * math.sin(2.0 * math.pi * _JA_FREQUENCY * time)
        low, high = -MU0 * (abs(target) + 2.0 * _JA['ja_ms']), MU0 * (abs(target) + 2.0 * _JA['ja_ms'])
        value = float(model.state.B[0, 0])
        for _ in range(200):
            H, slope, trial = model.evaluate(np.array([[value, 0.0]]))
            residual = float(H[0, 0]) - target
            if residual > 0.0:
                high = value
            else:
                low = value
            guess = value - residual / max(float(slope[0, 0]), 1e-300)
            step = guess if low < guess < high else 0.5 * (low + high)
            if abs(step - value) <= _JA_SOLVE_TOLERANCE:
                value = step
                break
            value = step
        else:
            raise RuntimeError('the scalar Jiles-Atherton reference did not converge')
        H, _, trial = model.evaluate(np.array([[value, 0.0]]))
        model.accept(trial)
        flux.append(value)
        field.append(float(H[0, 0]))
    return np.asarray(flux), np.asarray(field)


def _check_ja(results_by_name):
    """Per order: the probe B_x against the scalar reference (max error / max |B|); hysteresis_energy after two periods -
    after one against the reference loop area (trapezoids over the second period) x the layer volume;
    |energy_balance_error| / hysteresis_energy after either period."""
    volume = _JA_SIZE[0] * _JA_SIZE[1] * (_SLAB_RANGE[1] - _SLAB_RANGE[0])
    checks = SubChecks()
    reference_times, reference_loop = None, None   # both orders take the same steps: the scalar model is solved once
    for order in _JA_RUNS:
        results = results_by_name[order]
        times, values = _series(results, 'centre_B')
        if reference_times is None or not np.array_equal(times, reference_times):
            reference_times, reference_loop = times, _reference_loop(times)
        flux, field = reference_loop
        error = float(np.abs(values - flux).max()) / float(np.abs(flux).max())
        checks.add_error(f'{order}_loop_flux', error, _JA_FLUX_TOLERANCE, samples=int(times.size))
        step = 1.0 / (_JA_FREQUENCY * _JA_STEPS_PER_PERIOD)
        second = times >= (_JA_STEPS_PER_PERIOD - 0.5) * step   # the second period's samples, from the end of the first
        area = float(np.sum(0.5 * (field[second][1:] + field[second][:-1]) * np.diff(flux[second])))
        work, balances = (_values_after_periods(results, name, _JA_FREQUENCY, _JA_PERIODS)
                          for name in (_HYSTERESIS_VALUE, _BALANCE_VALUE))
        checks.add_relative(f'{order}_loop_loss', work[1] - work[0], area * volume, _JA_LOOP_TOLERANCE)
        for period in range(_JA_PERIODS):
            checks.add_error(f'{order}_{period + 1}_balance', abs(balances[period]) / abs(work[period]),
                             _JA_BALANCE_TOLERANCE)
    return checks.result()


TRANSIENT_3D_HYSTERESIS_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_hysteresis_loop',
        label='Magnetic fields transient 3D: Jiles-Atherton loop of a layer in a uniform sine field',
        description=('The magnetic_transient_3d_saturation layout on Kuhn cubes of '
                     f'{_JA_CELL * 1e3:g} mm with a non-conducting Jiles-Atherton layer ({_JA}) '
                     f'in H_x = {_JA_FIELD:g} sin(2 pi {_JA_FREQUENCY:g} t) A/m on z_lo / z_hi, '
                     f'{_JA_PERIODS} periods of {_JA_STEPS_PER_PERIOD} steps, Newton tolerance 1e-10, gauge '
                     f'{_JA_GAUGE:g}; linear elements with backward Euler (state per element) and quadratic with BDF2 '
                     '(state per rule point). Centre B_x per step against the scalar inverse JA model '
                     f'solved for H(t) ({_JA_FLUX_TOLERANCE:g} of max |B|), the second-period hysteresis_energy '
                     f'against the loop area int H dB x volume ({_JA_LOOP_TOLERANCE:g}), |energy_balance_error| / '
                     f'hysteresis_energy after either period ({_JA_BALANCE_TOLERANCE:g}).'),
        specs=_ja_runs, check=_check_ja),
)
