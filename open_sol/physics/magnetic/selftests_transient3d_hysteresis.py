"""Self-tests of the Jiles-Atherton hysteresis of magnetic_fields_transient_3d: a non-conducting hysteretic layer in a
uniform applied sine field (the selftests_transient3d slab layout), linear (state per element, backward Euler) and
quadratic (state per rule point, BDF2) edge elements. H_x = H0 sin(2 pi f t) is uniform (tangential continuity, no
current), so the centre B_x per step must be the scalar inverse JA model solved for that H (hysteresis.JilesAtherton
on the same B sequence, its sub-increments included); the hysteresis_energy of the second period (two runs: one and
two periods) the loop area int H dB x the layer volume; the energy bookkeeping closes. Registered by
definition_transient3d."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import MaterialSpec
from .selftests_transient3d import (_SLAB_CELL, _SLAB_RANGE, _SLAB_SIZE, _derived, _scalar_value, _series,
                                    _slab_features, _slab_geometry, _spec)

# Jiles-Atherton set of a soft steel (alpha Ms / 3 = 853 A/m < a)
_JA = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
_JA_FIELD, _JA_FREQUENCY = 3e3, 50.0       # A/m amplitude, Hz
_JA_STEPS_PER_PERIOD = 40                  # backward Euler / BDF2 steps (no conductor: a magnetostatic sequence)
_JA_RUNS = {'linear': 'backward_euler', 'quadratic': 'bdf2'}
_JA_FLUX_TOLERANCE = 1e-5                  # probe B (float32) against the scalar model solved to 1e-13 T
_JA_LOOP_TOLERANCE = 1e-5                  # second-period hysteresis_energy against loop area x volume
_JA_BALANCE_TOLERANCE = 1e-6               # |energy_balance_error| / hysteresis_energy (Newton to 1e-10)
_JA_SOLVE_TOLERANCE = 1e-13                # T: the scalar reference's Newton on H(B) = H(t)
# The JA gauge is divided by the initial JA mu_r (~2170): at the slab tests' 1e-9 the quadratic step operator's
# condition (solver _gauge_condition) reaches ~1e16, its round-off ~2 x eps, and Newton stalled near 2e-8; here ~1e-2.
# The gauge moves B by ~this relative (<< _JA_FLUX_TOLERANCE); the energy balance carries the gauge work exactly.
_JA_GAUGE = 2e-7
_HYSTERESIS_VALUE, _BALANCE_VALUE = 'W_hyst', 'balance_error'


def _ja_spec(order, periods):
    """The slab layout with a non-conducting hysteretic layer in H_x = H0 sin(2 pi f t) on z_lo / z_hi."""
    features = _slab_features('sine', _JA_FREQUENCY, 'B_x')
    features[2].params['H_x'] = _JA_FIELD
    step = 1.0 / (_JA_FREQUENCY * _JA_STEPS_PER_PERIOD)
    return _spec(f'3D transient hysteresis: Jiles-Atherton layer in a uniform sine field ({order}, {periods} '
                 'period(s))', _SLAB_SIZE, features, _SLAB_CELL,
                 [MaterialSpec('steel', properties=dict(_JA), selection=['slab'])], _slab_geometry(),
                 {'time_step': step, 'time_scheme': _JA_RUNS[order], 'discretization': order,
                  'nonlinear_tolerance': 1e-10, 'gauge_regularization': _JA_GAUGE},
                 step * _JA_STEPS_PER_PERIOD * periods,
                 derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                                 _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])


def _ja_runs():
    return {f'{order}_{periods}': _ja_spec(order, periods) for order in _JA_RUNS for periods in (1, 2)}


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
    """Per order: the two-period probe B_x against the scalar reference (max error / max |B|); hysteresis_energy(2
    periods) - hysteresis_energy(1 period) against the reference loop area (trapezoids over the second period) x the
    layer volume; |energy_balance_error| / hysteresis_energy of both runs."""
    volume = _SLAB_SIZE[0] * _SLAB_SIZE[1] * (_SLAB_RANGE[1] - _SLAB_RANGE[0])
    checks = SubChecks()
    for order in _JA_RUNS:
        long_run, short_run = results_by_name[f'{order}_2'], results_by_name[f'{order}_1']
        times, values = _series(long_run, 'centre_B')
        flux, field = _reference_loop(times)
        error = float(np.abs(values - flux).max()) / float(np.abs(flux).max())
        checks.add_error(f'{order}_loop_flux', error, _JA_FLUX_TOLERANCE, samples=int(times.size))
        step = 1.0 / (_JA_FREQUENCY * _JA_STEPS_PER_PERIOD)
        second = times >= (_JA_STEPS_PER_PERIOD - 0.5) * step   # the second period's samples, from the end of the first
        area = float(np.sum(0.5 * (field[second][1:] + field[second][:-1]) * np.diff(flux[second])))
        loss = _derived(long_run, _HYSTERESIS_VALUE) - _derived(short_run, _HYSTERESIS_VALUE)
        checks.add_relative(f'{order}_loop_loss', loss, area * volume, _JA_LOOP_TOLERANCE)
        for label, results in (('1', short_run), ('2', long_run)):
            balance = abs(_derived(results, _BALANCE_VALUE)) / abs(_derived(results, _HYSTERESIS_VALUE))
            checks.add_error(f'{order}_{label}_balance', balance, _JA_BALANCE_TOLERANCE)
    return checks.result()


TRANSIENT_3D_HYSTERESIS_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_hysteresis_loop',
        label='Magnetic fields transient 3D: Jiles-Atherton loop of a layer in a uniform sine field',
        description=(f'The magnetic_transient_3d_saturation layout with a non-conducting Jiles-Atherton layer ({_JA}) '
                     f'in H_x = {_JA_FIELD:g} sin(2 pi {_JA_FREQUENCY:g} t) A/m on z_lo / z_hi, '
                     f'{_JA_STEPS_PER_PERIOD} steps per period, Newton tolerance 1e-10, gauge {_JA_GAUGE:g}; linear '
                     'elements with backward Euler (state per element) and quadratic with BDF2 (state per rule '
                     'point), runs of one and two periods. Centre B_x per step against the scalar inverse JA model '
                     f'solved for H(t) ({_JA_FLUX_TOLERANCE:g} of max |B|), the second-period hysteresis_energy '
                     f'against the loop area int H dB x volume ({_JA_LOOP_TOLERANCE:g}), |energy_balance_error| / '
                     f'hysteresis_energy ({_JA_BALANCE_TOLERANCE:g}).'),
        specs=_ja_runs, check=_check_ja, heavy=True),
)
