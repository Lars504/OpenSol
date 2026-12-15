"""Self-tests of the magnetic_fields_transient_3d drives and analyses (builtin Kuhn tetrahedra): the harmonic analysis
of the copper slab in a sine field against the 1D skin-effect phasor; an external_field on a conducting cube against
magnetic_fields_ac_3d on the same mesh, with the energy balance closing over the held faces' boundary work; the vector
Jiles-Atherton model against the scalar one along a fixed direction (CPU, no run); a rotating external field (two
external_field features in quadrature) on a Jiles-Atherton cube with the vector model (energy balance, positive
rotational loss). Specs built fresh; registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_3d import _box
from .selftests_ac_fem3d import _ac_spec
from .selftests_transient3d import (_QUIET_GAUGE, _SLAB_CELL, _SLAB_FIELD, _SLAB_RANGE, _SLAB_SIGMA, _SLAB_SIZE,
                                    _derived, _scalar_value, _slab_features, _slab_geometry, _spec)
from .selftests_transient3d_hysteresis import _JA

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
_HARMONIC_STEPS = 100              # BDF2 steps per period
_HARMONIC_PERIODS = 6              # ramp over the first; transient tau = 118 us decays long before the last window
_HARMONIC_AMPLITUDE_TOLERANCE = 1e-2   # quadratic edges at 0.25 mm and BDF2 at omega dt = 0.063 (~1e-3 each)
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
_CUBE_CELL = 3.75e-4               # m: 8 Kuhn cubes per side
_CUBE_RANGE = (1.125e-3, 1.875e-3)   # m: the copper cube (2 cells per side), centred
_CUBE_SIGMA = 5.8e7                # S/m
_CUBE_FIELD = 1e-3                 # T, B_z
_CUBE_FREQUENCY = 5e3              # Hz: skin depth 0.93 mm against the 0.75 mm cube
_CUBE_STEPS, _CUBE_PERIODS = 100, 5
_CUBE_TOLERANCE = 1e-2             # transient steady state vs AC on one mesh (BDF2 at omega dt = 0.063)
_BALANCE_TOLERANCE = 1e-8          # |energy_balance_error| / input_energy: linear, direct solves (round-off)
_INPUT_VALUE, _BALANCE_VALUE = 'W_in', 'balance_error'


def _cube_geometry():
    centre = 0.5 * sum(_CUBE_RANGE)
    return [_box('cube', (_CUBE_RANGE[0],) * 3, (_CUBE_RANGE[1],) * 3),
            GeometrySpec('centre_point', 'point', {'x': centre, 'y': centre, 'z': centre})]


def _cube_materials():
    return [MaterialSpec('copper', properties={'sigma_dc': _CUBE_SIGMA}, selection=['cube'])]


def _cube_runs():
    """'transient': B_z(t) = B0 cos(omega t) (sine at 90 deg) ramped over one period, 5 periods of BDF2, probe B_z at the
    cube centre and the harmonic analysis; 'ac': magnetic_fields_ac_3d with the same external_field (phase 0 = the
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
_VECTOR_SAMPLES = 251


def _check_vector_uniaxial(_):
    """VectorJilesAtherton driven along a fixed unit direction u (x, and an oblique one) against JilesAtherton driven by
    b = B . u along x: H = H_scalar u and the tangent T u = slope u at every step of a path with reversals and minor
    loops (B = 1.2 sin(2 pi s) (1 + 0.3 s) T, s in [0, 2.5])."""
    from .hysteresis import JilesAtherton
    from .vector_hysteresis import VectorJilesAtherton
    parameters = [[value] for value in _JA.values()]
    path = np.linspace(0.0, 2.5, _VECTOR_SAMPLES)
    flux = 1.2 * np.sin(2.0 * math.pi * path) * (1.0 + 0.3 * path)
    checks = SubChecks()
    for name, direction in (('axis_x', np.array([1.0, 0.0, 0.0])), ('oblique', np.array([1.0, 2.0, 2.0]) / 3.0)):
        scalar = JilesAtherton(*parameters, label='scalar reference')
        vector = VectorJilesAtherton(*parameters, label='vector model', components=3)
        field_errors, tangent_errors, scale = [], [], 0.0
        for value in flux[1:]:
            field, slope, trial = scalar.evaluate(np.array([[value, 0.0]]))
            scalar.accept(trial)
            vector_field, tangent, vector_trial = vector.evaluate((value * direction)[None, :])
            vector.accept(vector_trial)
            scale = max(scale, abs(float(field[0, 0])))
            field_errors.append(float(np.abs(vector_field[0] - field[0, 0] * direction).max()))
            tangent_errors.append(float(np.abs(tangent[0] @ direction - slope[0, 0] * direction).max())
                                  / abs(float(slope[0, 0])))
        checks.add_error(f'{name}_field', max(field_errors) / scale, _VECTOR_TOLERANCE)
        checks.add_error(f'{name}_tangent', max(tangent_errors), _VECTOR_TANGENT_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_rotating_vector_ja ----
_ROTATING_WINDOW, _ROTATING_CELL = 2e-3, 2.5e-4   # m
_ROTATING_RANGE = (0.5e-3, 1.5e-3)                # m: the Jiles-Atherton cube
_ROTATING_FIELD, _ROTATING_FREQUENCY = 0.2, 50.0  # T applied (H0 = 1.6e5 A/m; ~1e3 A/m inside the cube), Hz
_ROTATING_STEPS = 40
_ROTATING_BALANCE_TOLERANCE = 1e-6   # |energy_balance_error| / hysteresis_energy (Newton to 1e-10)
_ROTATING_LOSS_FRACTION = 1e-3       # the second period's hysteresis work >= this x the first's (a rotational loss)
_HYSTERESIS_VALUE = 'W_hyst'


def _rotating_spec(model, periods):
    """A non-conducting Jiles-Atherton cube in B = B0 (cos, sin, 0)(omega t): two external_field features in quadrature,
    linear elements, backward Euler, hysteresis_model `model`."""
    common = {'waveform': 'sine', 'frequency': _ROTATING_FREQUENCY}
    step = 1.0 / (_ROTATING_FREQUENCY * _ROTATING_STEPS)
    return _spec(f'3D transient rotating field on a Jiles-Atherton cube ({model}, {periods} period(s))',
                 (_ROTATING_WINDOW,) * 3,
                 [FeatureSpec('rotating_x', 'external_field', ['all'],
                              {'B_x': _ROTATING_FIELD, 'B_y': 0.0, 'B_z': 0.0, **common, 'phase': 90.0}),
                  FeatureSpec('rotating_y', 'external_field', ['all'],
                              {'B_x': 0.0, 'B_y': _ROTATING_FIELD, 'B_z': 0.0, **common, 'phase': 0.0})],
                 _ROTATING_CELL, [MaterialSpec('steel', properties=dict(_JA), selection=['cube'])],
                 [_box('cube', (_ROTATING_RANGE[0],) * 3, (_ROTATING_RANGE[1],) * 3)],
                 {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                  'hysteresis_model': model, 'nonlinear_tolerance': 1e-10, 'gauge_regularization': _QUIET_GAUGE},
                 step * _ROTATING_STEPS * periods,
                 derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                                 _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])


def _rotating_runs():
    return {'vector_1': _rotating_spec('vector', 1), 'vector_2': _rotating_spec('vector', 2),
            'component_2': _rotating_spec('component', 2)}


def _check_rotating(results_by_name):
    """|energy_balance_error| / hysteresis_energy per run; the vector model's second-period hysteresis work positive
    (>= _ROTATING_LOSS_FRACTION of the first period's)."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        balance = abs(_derived(results, _BALANCE_VALUE)) / abs(_derived(results, _HYSTERESIS_VALUE))
        checks.add_error(f'{run}_balance', balance, _ROTATING_BALANCE_TOLERANCE)
    first = _derived(results_by_name['vector_1'], _HYSTERESIS_VALUE)
    second = _derived(results_by_name['vector_2'], _HYSTERESIS_VALUE) - first
    checks.add_bound('vector_rotational_loss', second, _ROTATING_LOSS_FRACTION * abs(first), at_least=True)
    return checks.result(first_period=first, second_period=second)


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
        specs=lambda: {'run': _harmonic_slab_spec()}, check=_check_harmonic_slab, heavy=True),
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
        specs=_cube_runs, check=_check_cube, heavy=True),
    SelfTestCase(
        name='magnetic_transient_3d_vector_ja_uniaxial',
        label='Magnetic fields transient 3D: vector Jiles-Atherton along a fixed direction',
        description=('CPU, no run: vector_hysteresis.VectorJilesAtherton driven along x and along (1, 2, 2) / 3 '
                     f'against hysteresis.JilesAtherton driven by B . u ({_JA}), {_VECTOR_SAMPLES - 1} steps of B = '
                     '1.2 sin(2 pi s) (1 + 0.3 s) T with reversals and minor loops: H = H_scalar u and the tangent T u '
                     f'= slope u, tolerances {_VECTOR_TOLERANCE:g} on H (relative to max |H|) and '
                     f'{_VECTOR_TANGENT_TOLERANCE:g} on the tangent (relative to the slope; its columns across the '
                     'path are central differences).'),
        specs=lambda: {}, check=_check_vector_uniaxial),
    SelfTestCase(
        name='magnetic_transient_3d_rotating_vector_ja',
        label='Magnetic fields transient 3D: Jiles-Atherton cube in a rotating field',
        description=(f'A non-conducting Jiles-Atherton cube ({_JA}) of {(_ROTATING_RANGE[1] - _ROTATING_RANGE[0]) * 1e3:g}'
                     f' mm in a {_ROTATING_WINDOW * 1e3:g} mm window, B = {_ROTATING_FIELD:g} (cos, sin, 0)(2 pi '
                     f'{_ROTATING_FREQUENCY:g} t) T from two external_field features in quadrature, linear elements, '
                     f'backward Euler with {_ROTATING_STEPS} steps per period, Newton tolerance 1e-10: '
                     f'|energy_balance_error| / hysteresis_energy <= {_ROTATING_BALANCE_TOLERANCE:g} (vector model 1 '
                     'and 2 periods, component model 2 periods: boundary work with hysteretic reactions) and the '
                     'vector model\'s second-period hysteresis work (the rotational loss) >= '
                     f'{_ROTATING_LOSS_FRACTION:g} of the first period\'s.'),
        specs=_rotating_runs, check=_check_rotating, heavy=True),
)
