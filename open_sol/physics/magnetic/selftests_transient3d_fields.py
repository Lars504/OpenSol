"""Self-tests of the magnetic_fields_transient_3d drives and analyses (builtin Kuhn tetrahedra): the harmonic analysis
of the copper slab in a sine field against the 1D skin-effect phasor; an external_field on a conducting cube against
magnetic_fields_ac_3d on the same mesh, with the energy balance closing over the held faces' boundary work; the vector
Jiles-Atherton model against the scalar one along a fixed direction (CPU, no run); a rotating external field (two
external_field features in quadrature) on a Jiles-Atherton cube with the vector model (energy balance, positive
rotational loss). The numba twin of the vector model has its own CPU case. Specs built fresh; registered by
definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import (NUMBA_MISSING_DETAILS, SubChecks, host_twin_difference, last_value,
                                       numba_twin_result)
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_3d import _box
from .selftests_ac_fem3d import _ac_spec
from .selftests_transient3d import (_QUIET_GAUGE, _SLAB_CELL, _SLAB_FIELD, _SLAB_RANGE, _SLAB_SIGMA, _SLAB_SIZE,
                                    _derived, _scalar_value, _slab_features, _slab_geometry, _spec)
from .selftests_transient3d_hysteresis import _JA, _values_after_periods

_MAGNETIC = 'magnetic'
_HARMONICS = 'harmonics'


def _harmonic_feature(field='B_x', n_harmonics=3):
    return FeatureSpec(_HARMONICS, 'harmonic_analysis', [],
                       {'period': 0.0, 'n_harmonics': n_harmonics, 'n_periods': 1, 'field': field, 'field_order': 1})


def _phase_error(measured, expected) -> float:
    """|measured - expected| [deg] wrapped to [0, 180]."""
    return abs((float(measured) - float(expected) + 180.0) % 360.0 - 180.0)


# ---- magnetic_transient_3d_harmonic_slab ----
_HARMONIC_FREQUENCY = 1e3          # Hz (skin depth 2.09 mm in the 4 mm copper slab)
_HARMONIC_STEPS = 50               # BDF2 steps per period
_HARMONIC_PERIODS = 5              # ramp over the first; transient tau = 118 us decays long before the last window
_HARMONIC_AMPLITUDE_TOLERANCE = 1e-2   # at omega dt = 0.126: BDF2 2e-3, the samples joined linearly 1.3e-3
_HARMONIC_PHASE_TOLERANCE = 1.0        # deg
_HARMONIC_ORDER_TOLERANCE = 1e-3       # orders 2, 3 and |dc| / fundamental: a linear model in a pure sine
_STEADY_VALUE, _STEADY_TIME_VALUE = 'steady', 'steady_time'


def _harmonic_slab_spec():
    features = _slab_features('sine', _HARMONIC_FREQUENCY, 'B_x')
    features[2].params['ramp_time'] = 1.0 / _HARMONIC_FREQUENCY
    features.append(_harmonic_feature())
    step = 1.0 / (_HARMONIC_FREQUENCY * _HARMONIC_STEPS)
    return _spec('3D transient harmonic analysis: copper slab in a ramped sine field', _SLAB_SIZE, features,
                 _SLAB_CELL, [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])],
                 _slab_geometry(), {'time_step': step, 'time_scheme': 'bdf2', 'discretization': 'quadratic'},
                 _HARMONIC_PERIODS / _HARMONIC_FREQUENCY,
                 derived_values=[_scalar_value(_STEADY_VALUE, f'{_HARMONICS}_steady'),
                                 _scalar_value(_STEADY_TIME_VALUE, f'{_HARMONICS}_steady_time')])


def _slab_centre_phasor():
    """B_x at the slab centre for H_x = H0 sin(omega t) on its faces: mu0 H0 / cosh(k d / 2), k = (1 + j) / delta (the
    1D diffusion equation; the air layers carry H0 unchanged): (amplitude [T], phase [deg] in the sine convention)."""
    omega = 2.0 * math.pi * _HARMONIC_FREQUENCY
    depth = math.sqrt(2.0 / (omega * MU0 * _SLAB_SIGMA))
    thickness = _SLAB_RANGE[1] - _SLAB_RANGE[0]
    phasor = MU0 * _SLAB_FIELD / np.cosh((1.0 + 1.0j) * thickness / (2.0 * depth))
    return float(abs(phasor)), float(np.degrees(np.angle(phasor)))


def _check_harmonic_slab(results_by_name):
    """Order-1 amplitude and phase of the centre probe against the 1D phasor; orders 2, 3 and the mean against the
    fundamental; the steady state reached by the last window."""
    results = results_by_name['run']
    table = results.result(_MAGNETIC, _HARMONICS)
    amplitudes, phases = table['series']['centre_B_amplitude'], table['series']['centre_B_phase']
    amplitude, phase = _slab_centre_phasor()
    checks = SubChecks()
    checks.add_relative('amplitude', amplitudes[1], amplitude, _HARMONIC_AMPLITUDE_TOLERANCE)
    checks.add_error('phase_deg', _phase_error(phases[1], phase), _HARMONIC_PHASE_TOLERANCE, measured=phases[1],
                     expected=phase)
    checks.add_error('higher_orders', max(amplitudes[2:]) / amplitudes[1], _HARMONIC_ORDER_TOLERANCE)
    checks.add_error('mean', abs(table['dc']['centre_B']) / amplitudes[1], _HARMONIC_ORDER_TOLERANCE)
    checks.add_bound('steady', _derived(results, _STEADY_VALUE), 1.0, at_least=True)
    checks.add_bound('steady_time', _derived(results, _STEADY_TIME_VALUE),
                     _HARMONIC_PERIODS / _HARMONIC_FREQUENCY * (1.0 + 1e-9))
    return checks.result(period=table['period'], t_end=table['t_end'])


# ---- magnetic_transient_3d_external_field_cube ----
_CUBE_WINDOW = 3e-3                # m: the window cube
_CUBE_CELL = 5e-4                  # m: 6 Kuhn cubes per side (both solvers on one mesh: its error cancels)
_CUBE_RANGE = (1e-3, 2e-3)         # m: the copper cube (2 cells per side), centred
_CUBE_SIGMA = 5.8e7                # S/m
_CUBE_FIELD = 1e-3                 # T, B_z
_CUBE_FREQUENCY = 5e3              # Hz: skin depth 0.93 mm against the 1 mm cube
_CUBE_STEPS, _CUBE_PERIODS = 50, 3   # the cube's eddy currents decay in ~3 us: steady after the first (ramp) period
_CUBE_TOLERANCE = 1e-2             # transient steady state vs AC on one mesh (omega dt = 0.126: ~1.5e-3)
_BALANCE_TOLERANCE = 1e-8          # |energy_balance_error| / input_energy: linear, direct solves (round-off)
_INPUT_VALUE, _BALANCE_VALUE = 'W_in', 'balance_error'


def _cube_geometry():
    centre = 0.5 * sum(_CUBE_RANGE)
    return [_box('cube', (_CUBE_RANGE[0],) * 3, (_CUBE_RANGE[1],) * 3),
            GeometrySpec('centre_point', 'point', {'x': centre, 'y': centre, 'z': centre})]


def _cube_materials():
    return [MaterialSpec('copper', properties={'sigma_dc': _CUBE_SIGMA}, selection=['cube'])]


def _cube_runs():
    """'transient': B_z(t) = B0 cos(omega t) (sine at 90 deg) ramped over one period, BDF2, probe B_z at the cube centre
    and the harmonic analysis (its last period); 'ac': magnetic_fields_ac_3d with the same external_field (phase 0 = the
    cosine), probe |B| there."""
    field = {'B_x': 0.0, 'B_y': 0.0, 'B_z': _CUBE_FIELD}
    step = 1.0 / (_CUBE_FREQUENCY * _CUBE_STEPS)
    transient = _spec('3D transient external field on a copper cube', (_CUBE_WINDOW,) * 3,
                      [FeatureSpec('applied', 'external_field', ['all'],
                                   {**field, 'waveform': 'sine', 'frequency': _CUBE_FREQUENCY, 'phase': 90.0,
                                    'ramp_time': 1.0 / _CUBE_FREQUENCY}),
                       FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_z'}),
                       _harmonic_feature('B_z', 2)],
                      _CUBE_CELL, _cube_materials(), _cube_geometry(),
                      {'time_step': step, 'time_scheme': 'bdf2', 'discretization': 'quadratic'},
                      _CUBE_PERIODS / _CUBE_FREQUENCY,
                      derived_values=[_scalar_value(_INPUT_VALUE, 'input_energy'),
                                      _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])
    ac = _ac_spec('3D AC external field on a copper cube', (_CUBE_WINDOW,) * 3,
                  [FeatureSpec('applied', 'external_field', ['all'], field),
                   FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_abs'})],
                  _CUBE_CELL, materials=_cube_materials(), geometry=_cube_geometry(),
                  settings={'frequency': _CUBE_FREQUENCY, 'discretization': 'quadratic'})
    return {'transient': transient, 'ac': ac}


def _check_cube(results_by_name):
    """The order-1 amplitude of the transient centre B_z against the AC |B| there; the energy balance."""
    transient = results_by_name['transient']
    table = transient.result(_MAGNETIC, _HARMONICS)
    amplitude = table['series']['centre_B_amplitude'][1]
    checks = SubChecks()
    checks.add_relative('centre_amplitude', amplitude, last_value(results_by_name['ac'], _MAGNETIC, 'centre_B'),
                        _CUBE_TOLERANCE)
    supplied = _derived(transient, _INPUT_VALUE)
    checks.add_error('energy_balance', abs(_derived(transient, _BALANCE_VALUE)) / abs(supplied), _BALANCE_TOLERANCE,
                     input_energy=supplied)
    return checks.result(phase_deg=table['series']['centre_B_phase'][1])


# ---- magnetic_transient_3d_vector_ja_uniaxial (CPU) ----
_VECTOR_TOLERANCE = 1e-9           # the same arithmetic up to a 3 x 3 solve per sub-increment
_VECTOR_TANGENT_TOLERANCE = 1e-6   # the tangent's columns across the path are central differences (~1e-7 off)
_VECTOR_CYCLES, _VECTOR_SAMPLES = 1.25, 126   # first magnetisation, then two reversals to a higher peak
_VECTOR_DIRECTIONS = {'axis_x': (1.0, 0.0, 0.0), 'oblique': (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0)}   # unit vectors, a row each


def _check_vector_uniaxial(_):
    """VectorJilesAtherton driven along a fixed unit direction u (a row per _VECTOR_DIRECTIONS) against JilesAtherton
    driven by b = B . u along x: H = H_scalar u and the tangent T u = slope u at every step of a path with reversals (B
    = 1.2 sin(2 pi s) (1 + 0.3 s) T, s in [0, _VECTOR_CYCLES])."""
    from .hysteresis import JilesAtherton
    from .vector_hysteresis import VectorJilesAtherton
    path = np.linspace(0.0, _VECTOR_CYCLES, _VECTOR_SAMPLES)
    flux = 1.2 * np.sin(2.0 * math.pi * path) * (1.0 + 0.3 * path)
    directions = np.array(list(_VECTOR_DIRECTIONS.values()))
    scalar = JilesAtherton(*([value] for value in _JA.values()), label='scalar reference')
    vector = VectorJilesAtherton(*([value] * len(directions) for value in _JA.values()), label='vector model',
                                 components=3)
    field_errors, tangent_errors, scale = [], [], 0.0   # errors: (directions,) per step
    for value in flux[1:]:
        field, slope, trial = scalar.evaluate(np.array([[value, 0.0]]))
        scalar.accept(trial)
        vector_field, tangent, vector_trial = vector.evaluate(value * directions)
        vector.accept(vector_trial)
        scale = max(scale, abs(float(field[0, 0])))
        field_errors.append(np.abs(vector_field - field[0, 0] * directions).max(axis=1))
        along = np.einsum('rij,rj->ri', tangent, directions)
        tangent_errors.append(np.abs(along - slope[0, 0] * directions).max(axis=1) / abs(float(slope[0, 0])))
    checks = SubChecks()
    for row, name in enumerate(_VECTOR_DIRECTIONS):
        checks.add_error(f'{name}_field', float(np.max(field_errors, axis=0)[row]) / scale, _VECTOR_TOLERANCE)
        checks.add_error(f'{name}_tangent', float(np.max(tangent_errors, axis=0)[row]), _VECTOR_TANGENT_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_vector_ja_numba (CPU) ----
_TWIN_TOLERANCE = 1e-9             # round-off of M (~Ms) over up to ~500 unsaturated sub-increments
_TWIN_ROWS = 64                    # random paths per leg; half of the rows rest in the 'half at rest' leg
_TWIN_FLUX, _TWIN_SATURATED_FLUX = 1.0, 3.0   # T, largest |B| of the unsaturated and saturated legs (mu0 Ms = 2 T)
# in saturation a full sub-increment closes the gap Man - Mirr dB / (mu0 k) ~ 8 times: round-off grows ~7 x per active
# one, so there the twins are compared over paths of 1 to 3 sub-increments
_TWIN_SHORT_LEGS, _TWIN_SHORT_FLUX = 8, 8e-3  # legs, largest T moved in one
_TWIN_SPEED_ROWS, _TWIN_SPEED_FLUX = 4224, 0.05   # rows (384 elements x 11 rule points), T moved
_TWIN_SPEED_CALLS = (1, 20)        # numpy, numba


def _random_flux(rng, rows, components, amplitude):
    """(rows, components) vectors of uniform random direction and magnitude uniform in [0.5, 1] x amplitude [T]."""
    vectors = rng.standard_normal((rows, components))
    return vectors / np.linalg.norm(vectors, axis=1)[:, None] * rng.uniform(0.5, 1.0, (rows, 1)) * amplitude


def _random_vector_model(rng, rows, components):
    """VectorJilesAtherton of `rows` rows with the _JA parameters each scaled by 0.95 - 1.05 per row (keeps alpha Ms /
    3 < a)."""
    from .vector_hysteresis import VectorJilesAtherton
    return VectorJilesAtherton(*(value * rng.uniform(0.95, 1.05, rows) for value in _JA.values()),
                               label='vector twin model', components=components)


def _limited_rows(arguments) -> int:
    """Rows whose first sub-increment of _integrate_host `arguments` has its part across the path limited to closing
    (an unsymmetric dMirr / dBe)."""
    from .vector_hysteresis import _slopes
    *parameters, largest_increment, _start, distance, direction, H, M, Mirr, _last_slope = arguments
    increment = direction * np.minimum(distance[:, None], largest_increment)
    irreversible = _slopes(*parameters, H, M, Mirr, direction, increment)[1]
    asymmetry = np.abs(irreversible - np.swapaxes(irreversible, 1, 2)).max(axis=(1, 2))
    return int(np.count_nonzero(asymmetry > 1e-6 * np.abs(irreversible).max(axis=(1, 2))))


def _nudged(twin):
    """The sub-increment twin started from Mirr changed by a few units of round-off."""
    def run(*arguments):
        arguments[-2][...] *= 1.0 + 4.0 * np.finfo(np.float64).eps
        twin(*arguments)
    return run


def _check_vector_numba(_):
    """numba vs numpy vector sub-increment loop leg by leg along random paths, 2 and 3 components; raises when no row
    reaches the limiter of the part across the path. Details, not judged: a long saturated leg (3 components) of numba
    against numpy beside numpy against numpy from a start nudged by round-off (the law's own sensitivity)."""
    from ...core.kernels import numba_available
    from . import vector_hysteresis
    if not numba_available():
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _TWIN_TOLERANCE,
                'details': dict(NUMBA_MISSING_DETAILS)}
    import numba
    twins = (vector_hysteresis._integrate_host, vector_hysteresis._integrate_numba(numba))
    rng = np.random.default_rng(20261215)
    comparisons, limited, saturated_path = {}, {}, {}

    def leg_arguments(model, flux):
        """The arguments of the path to `flux`, which becomes the model's state."""
        arguments, _passes = model._path_arguments(model._parameters(None), model.state, flux)
        model.accept(model.evaluate(flux, tangent=False)[2])
        return arguments

    for components in (2, 3):
        model = _random_vector_model(rng, _TWIN_ROWS, components)
        first, turned = (_random_flux(rng, _TWIN_ROWS, components, _TWIN_FLUX) for _ in range(2))
        resting = np.where(np.arange(_TWIN_ROWS)[:, None] % 2 == 0, first, turned)
        for leg, flux in (('first magnetisation', first), ('half at rest', resting), ('turn', turned),
                          ('reversal', -turned)):
            comparisons[f'{components} components, {leg}'] = (*twins, leg_arguments(model, flux))
        arguments = leg_arguments(model, _random_flux(rng, _TWIN_ROWS, components, _TWIN_SATURATED_FLUX))
        if components == 3:
            saturated_path = {
                'numba_vs_numpy': host_twin_difference(*twins, arguments),
                'numpy_vs_nudged_numpy': host_twin_difference(twins[0], _nudged(twins[0]), arguments)}
        limited[components] = 0
        for number in range(_TWIN_SHORT_LEGS):
            arguments = leg_arguments(model, model.state.B + _random_flux(rng, _TWIN_ROWS, components,
                                                                          _TWIN_SHORT_FLUX))
            comparisons[f'{components} components, saturated step {number + 1}'] = (*twins, arguments)
            limited[components] += _limited_rows(arguments)
    if not all(limited.values()):
        raise ValueError(f'vector Jiles-Atherton twin self-test: limited rows {limited} (components: rows), expected '
                         'some in both')
    model = _random_vector_model(rng, _TWIN_SPEED_ROWS, 3)
    arguments, passes = model._path_arguments(model._parameters(None), model.state,
                                              _random_flux(rng, _TWIN_SPEED_ROWS, 3, _TWIN_SPEED_FLUX))
    result = numba_twin_result(comparisons, {'3 components': (*twins, arguments, *_TWIN_SPEED_CALLS)}, _TWIN_TOLERANCE,
                               numba)
    result['details'].update(limited_rows={str(key): value for key, value in limited.items()},
                             long_saturated_path=saturated_path, speed_rows=_TWIN_SPEED_ROWS,
                             speed_sub_increments=passes)
    return result


# ---- magnetic_transient_3d_rotating_vector_ja ----
_ROTATING_WINDOW, _ROTATING_CELL = 2e-3, 5e-4     # m: 4 Kuhn cubes per side (energy identities: exact on any mesh)
_ROTATING_RANGE = (0.5e-3, 1.5e-3)                # m: the Jiles-Atherton cube (2 cells per side)
_ROTATING_FIELD, _ROTATING_FREQUENCY = 0.2, 50.0  # T applied (H0 = 1.6e5 A/m; ~1e3 A/m inside the cube), Hz
_ROTATING_STEPS = 40                 # per period (9 deg each: the vector model's first turn takes 9 Newton passes)
_ROTATING_RUNS = {'vector': (40, 20), 'component': (10, 10)}   # run (= hysteresis_model) -> (steps, steps per snapshot)
# a cuDSS factorisation costs ~5 ms at any small size (SuperLU here ~0.3 ms): the shorter run covers its
# refactorisation per Newton iteration
_ROTATING_BACKENDS = {'vector': 'cpu', 'component': 'gpu'}
_ROTATING_NEWTON_TOLERANCE = 1e-8
_ROTATING_BALANCE_TOLERANCE = 1e-6   # |energy_balance_error| / hysteresis_energy
_ROTATING_LOSS_FRACTION = 1e-3       # the second half turn's hysteresis work >= this x the first's (rotational loss)
_HYSTERESIS_VALUE = 'W_hyst'


def _rotating_spec(model, n_steps, steps_per_snapshot):
    """A non-conducting Jiles-Atherton cube in B = B0 (cos, sin, 0)(omega t): two external_field features in quadrature,
    linear elements, backward Euler, hysteresis_model `model` on its _ROTATING_BACKENDS, a snapshot = a derived_series
    point; one refactorisation per Newton iteration (cpu: SuperLU, gpu: cuDSS)."""
    common = {'waveform': 'sine', 'frequency': _ROTATING_FREQUENCY}
    step = 1.0 / (_ROTATING_FREQUENCY * _ROTATING_STEPS)
    spec = _spec(f'3D transient rotating field on a Jiles-Atherton cube ({model}, {n_steps} steps)',
                 (_ROTATING_WINDOW,) * 3,
                 [FeatureSpec('rotating_x', 'external_field', ['all'],
                              {'B_x': _ROTATING_FIELD, 'B_y': 0.0, 'B_z': 0.0, **common, 'phase': 90.0}),
                  FeatureSpec('rotating_y', 'external_field', ['all'],
                              {'B_x': 0.0, 'B_y': _ROTATING_FIELD, 'B_z': 0.0, **common, 'phase': 0.0})],
                 _ROTATING_CELL, [MaterialSpec('steel', properties=dict(_JA), selection=['cube'])],
                 [_box('cube', (_ROTATING_RANGE[0],) * 3, (_ROTATING_RANGE[1],) * 3)],
                 {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                  'hysteresis_model': model, 'nonlinear_tolerance': _ROTATING_NEWTON_TOLERANCE,
                  'gauge_regularization': _QUIET_GAUGE},
                 step * n_steps, backend=_ROTATING_BACKENDS[model],
                 derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                                 _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])
    spec.study.settings['output_interval'] = step * steps_per_snapshot
    return spec


def _rotating_runs():
    return {model: _rotating_spec(model, *steps) for model, steps in _ROTATING_RUNS.items()}


def _check_rotating(results_by_name):
    """|energy_balance_error| / hysteresis_energy per run; the vector model's hysteresis work over the second half turn
    positive (>= _ROTATING_LOSS_FRACTION of the first's)."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        balance = abs(_derived(results, _BALANCE_VALUE)) / abs(_derived(results, _HYSTERESIS_VALUE))
        checks.add_error(f'{run}_balance', balance, _ROTATING_BALANCE_TOLERANCE)
    first, total = _values_after_periods(results_by_name['vector'], _HYSTERESIS_VALUE, 2.0 * _ROTATING_FREQUENCY, 2)
    second = total - first
    checks.add_bound('vector_rotational_loss', second, _ROTATING_LOSS_FRACTION * abs(first), at_least=True)
    return checks.result(first_half_turn=first, second_half_turn=second)


TRANSIENT_3D_FIELD_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_harmonic_slab',
        label='Magnetic fields transient 3D: harmonic analysis of a slab in a sine field',
        description=(f'The magnetic_transient_3d_slab_step slab (copper, 4 mm) in H_x = {_SLAB_FIELD:g} sin(2 pi '
                     f'{_HARMONIC_FREQUENCY:g} t) A/m ramped over one period, quadratic, BDF2 with '
                     f'{_HARMONIC_STEPS} steps per period, {_HARMONIC_PERIODS} periods, a harmonic_analysis (period '
                     '0: the drive\'s, 3 orders): the order-1 amplitude and phase of the centre B_x probe against the '
                     '1D phasor mu0 H0 / cosh((1 + j) d / (2 delta)) (sine convention; '
                     f'{_HARMONIC_AMPLITUDE_TOLERANCE:g} relative, {_HARMONIC_PHASE_TOLERANCE:g} deg), orders 2 and 3 '
                     f'and the mean below {_HARMONIC_ORDER_TOLERANCE:g} of the fundamental, harmonics_steady = 1 by '
                     'the end of the run.'),
        specs=lambda: {'run': _harmonic_slab_spec()}, check=_check_harmonic_slab),
    SelfTestCase(
        name='magnetic_transient_3d_external_field_cube',
        label='Magnetic fields transient 3D: conducting cube in an external sine field against the AC solver',
        description=(f'A {(_CUBE_RANGE[1] - _CUBE_RANGE[0]) * 1e3:g} mm copper cube centred in a '
                     f'{_CUBE_WINDOW * 1e3:g} mm window of {_CUBE_CELL * 1e3:g} mm Kuhn cubes, external_field B_z = '
                     f'{_CUBE_FIELD:g} cos(2 pi {_CUBE_FREQUENCY:g} t) T (sine at 90 deg, ramped over one period) held '
                     f'on the insulation faces, quadratic, BDF2 with {_CUBE_STEPS} steps per period, {_CUBE_PERIODS} '
                     'periods: the order-1 amplitude of the centre B_z (harmonic_analysis) against the |B| phasor of '
                     f'magnetic_fields_ac_3d with the same external_field on the same mesh ({_CUBE_TOLERANCE:g}); '
                     f'|energy_balance_error| / input_energy <= {_BALANCE_TOLERANCE:g} (the held faces\' boundary work '
                     'in the input).'),
        specs=_cube_runs, check=_check_cube),
    SelfTestCase(
        name='magnetic_transient_3d_vector_ja_uniaxial',
        label='Magnetic fields transient 3D: vector Jiles-Atherton along a fixed direction',
        description=('CPU, no run: vector_hysteresis.VectorJilesAtherton driven along x and along (1, 2, 2) / 3 '
                     f'against hysteresis.JilesAtherton driven by B . u ({_JA}), {_VECTOR_SAMPLES - 1} steps of B = '
                     f'1.2 sin(2 pi s) (1 + 0.3 s) T, s to {_VECTOR_CYCLES:g} (first magnetisation, two reversals): H = '
                     'H_scalar u and the tangent T u '
                     f'= slope u, tolerances {_VECTOR_TOLERANCE:g} on H (relative to max |H|) and '
                     f'{_VECTOR_TANGENT_TOLERANCE:g} on the tangent (relative to the slope; its columns across the '
                     'path are central differences).'),
        specs=lambda: {}, check=_check_vector_uniaxial),
    SelfTestCase(
        name='magnetic_transient_3d_vector_ja_numba',
        label='Magnetic fields transient 3D: numba vs numpy vector Jiles-Atherton sub-increments (CPU)',
        description=(f'The numba twin of the vector_hysteresis sub-increment loop against its numpy twin: {_TWIN_ROWS} '
                     f'rows ({_JA}, each scaled by 0.95 - 1.05) with 2 and 3 components along random paths up to '
                     f'{_TWIN_FLUX:g} T (first magnetisation, half of the rows at rest, a turn, a reversal), then '
                     f'{_TWIN_SHORT_LEGS} random steps of at most {_TWIN_SHORT_FLUX:g} T from saturated states (up to '
                     f'{_TWIN_SATURATED_FLUX:g} T), where the part of Man - Mirr across the path is limited: H, M, '
                     'Mirr and the last dM / dB of every leg from the same start state; measured = error = the worst '
                     f'max |numba - numpy| relative to the peak of each output, tolerance {_TWIN_TOLERANCE:g}. Details: '
                     'one long saturated path (round-off grows along it in either twin: numpy from a nudged start '
                     f'beside numba; not judged), ms per call of both at {_TWIN_SPEED_ROWS} rows. Without numba '
                     'nothing is compared (error 0).'),
        specs=lambda: {}, check=_check_vector_numba, max_wall_time=600.0, backends=('cpu',)),
    SelfTestCase(
        name='magnetic_transient_3d_rotating_vector_ja',
        label='Magnetic fields transient 3D: Jiles-Atherton cube in a rotating field',
        description=(f'A non-conducting Jiles-Atherton cube ({_JA}) of '
                     f'{(_ROTATING_RANGE[1] - _ROTATING_RANGE[0]) * 1e3:g} mm in a {_ROTATING_WINDOW * 1e3:g} mm window '
                     f'of {_ROTATING_CELL * 1e3:g} mm Kuhn cubes, B = {_ROTATING_FIELD:g} (cos, sin, 0)(2 pi '
                     f'{_ROTATING_FREQUENCY:g} t) T from two external_field features in quadrature, linear elements, '
                     f'backward Euler with {_ROTATING_STEPS} steps per period, Newton tolerance '
                     f'{_ROTATING_NEWTON_TOLERANCE:g}: |energy_balance_error| / hysteresis_energy <= '
                     f'{_ROTATING_BALANCE_TOLERANCE:g} (vector model {_ROTATING_RUNS["vector"][0]} steps on the '
                     f'{_ROTATING_BACKENDS["vector"]}, component model {_ROTATING_RUNS["component"][0]} on the '
                     f'{_ROTATING_BACKENDS["component"]} with cuDSS: boundary work with hysteretic reactions) and the '
                     'vector model\'s hysteresis work over the second half turn (the rotational loss) >= '
                     f'{_ROTATING_LOSS_FRACTION:g} of the first half turn\'s.'),
        specs=_rotating_runs, check=_check_rotating),
)
