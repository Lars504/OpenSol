"""Self-tests of thermoviscous_acoustics (the full linearised Navier-Stokes, continuity and energy solve): narrow ducts
against the low-reduced-frequency closed forms (slits: Stinson F = tan(k h / 2) / (k h / 2); tube: F = 2 J1(k a) / (k a
J0(k a))), the mid-gap temperature of the narrow slit, the Stokes layer over an oscillating wall, and the narrow slit
against pressure_acoustics' narrow_region. Closed forms coded here independently of fem/thermoviscous.py and
physics/acoustics/thermoviscous.py."""
import cmath
import math

import numpy as np

from ...core.constants import AXISYMMETRIC, GEOMETRY_SETTING, TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import max_relative_error, normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'thermoviscous_acoustics'   # = definition_thermoviscous.TYPE_NAME (selftests never import it)
PHYSICS = 'thermoviscous_acoustics'
_NARROW_TYPE = 'pressure_acoustics'     # the narrow_region comparison (= definition_harmonic.TYPE_NAME)
_RHO, _C = 1.2, 343.0
_MU, _KAPPA, _CP, _GAMMA, _T0 = 1.814e-5, 0.0257, 1005.0, 1.4, 293.15
_FLUID = {'dynamic_viscosity': _MU, 'thermal_conductivity': _KAPPA, 'heat_capacity': _CP,
          'heat_capacity_ratio': _GAMMA, 'equilibrium_temperature': _T0, 'bulk_viscosity': 0.0}
_P0 = 1.0               # Pa on the x_lo (tube: y_lo) port
_DUCT_FREQUENCY = 20e3  # Hz: delta_v = 15.5 um, delta_t = 18.4 um
_PROBE_FRACTIONS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # x / L; the first is the reference of the ratios
_DUCT_TOLERANCE = 2e-3          # ratios p(x) / p(0.4 L), relative to the largest expected ratio
_TEMPERATURE_TOLERANCE = 5e-3   # mid-gap T relative to its closed form
# runs: (kind, gap h or radius a [m], length L [m], element size [m])
_NARROW = ('slit', 50e-6, 2e-3, 12.5e-6)
_WIDE = ('slit', 0.3e-3, 3e-3, 60e-6)
_WIDE_STRIP, _WIDE_STRIP_DX, _WIDE_MAX_RATIO, _WIDE_H_MIN = 60e-6, 15e-6, 1.3, 5e-6
_TUBE = ('tube', 50e-6, 2e-3, 12.5e-6)
# Stokes layer: H x W window, y_lo moving at U0 along x, y_hi wall, x faces pressure 0
_STOKES_FREQUENCY = 1e3   # Hz: delta_v = 69.4 um
_STOKES_SIZE = (0.1e-3, 0.4e-3)
_STOKES_DX = 12.5e-6
_STOKES_VELOCITY = 1e-3   # m/s
_STOKES_DEPTHS = (0.5, 1.0, 2.0, 3.0)   # x delta_v from the moving wall
_STOKES_VELOCITY_TOLERANCE = 1e-3       # x U0 (complex error)
_STOKES_PRESSURE_TOLERANCE = 1e-6       # x rho c U0


def _omega(frequency):
    return 2.0 * math.pi * frequency


def _field_function(kind, k, size):
    """F of the low-reduced-frequency duct: slit of gap size, tube of radius size."""
    from scipy.special import jv
    z = k * size
    if kind == 'slit':
        return cmath.tan(0.5 * z) / (0.5 * z)
    return complex(2.0 * jv(1, z) / (z * jv(0, z)))


def _wavenumber(kind, size, frequency):
    """k = omega sqrt(rho_eff / K_eff), k_v = sqrt(-j omega rho / mu), k_t = sqrt(-j omega rho c_p / kappa)."""
    omega = _omega(frequency)
    k_v = cmath.sqrt(-1j * omega * _RHO / _MU)
    k_t = cmath.sqrt(-1j * omega * _RHO * _CP / _KAPPA)
    rho_eff = _RHO / (1.0 - _field_function(kind, k_v, size))
    modulus = _RHO * _C * _C / (1.0 + (_GAMMA - 1.0) * _field_function(kind, k_t, size))
    return omega * cmath.sqrt(rho_eff / modulus)


def _expected_ratios(kind, size, length):
    """cos(k (L - x)) / cos(k (L - 0.4 L)) at the probe fractions (hard end at L)."""
    k = _wavenumber(kind, size, _DUCT_FREQUENCY)
    positions = length * np.array(_PROBE_FRACTIONS)
    return np.cos(k * (length - positions)) / np.cos(k * (length - positions[0]))


def _mid_gap_temperature_ratio(size):
    """T / p at the slit centre: sqrt((gamma - 1) T0 / c_p) / (rho c) (1 - 1 / cos(k_t h / 2)) (isothermal walls)."""
    k_t = cmath.sqrt(-1j * _omega(_DUCT_FREQUENCY) * _RHO * _CP / _KAPPA)
    return math.sqrt((_GAMMA - 1.0) * _T0 / _CP) / (_RHO * _C) * (1.0 - 1.0 / cmath.cos(0.5 * k_t * size))


def _probes(points):
    """(point geometry, frequency_probe features) of (x, y) tuples."""
    geometry = [GeometrySpec(f'p{index}', 'point', {'x': float(x), 'y': float(y)}) for index, (x, y) in
                enumerate(points)]
    features = [FeatureSpec(f'probe{index}', 'frequency_probe', [f'p{index}']) for index in range(len(points))]
    return geometry, features


def _probe_values(results, physics, count, component='p'):
    """Complex probe values probe0 .. probe<count - 1> of the (single) frequency."""
    values = []
    for index in range(count):
        series = results.result(physics, f'probe{index}')['series']
        values.append(complex(series[f'{component}_re'][0], series[f'{component}_im'][0]))
    return np.array(values)


def _air():
    return [MaterialSpec('air', properties={'rho': _RHO, 'sound_speed': _C}, selection=['all'])]


def _study(frequency, physics):
    return StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [frequency]},
                     stored_fields=[f'{physics}.p_abs'])


def _duct_spec(run, duct, axisymmetric=False):
    """Port p0 on the entry face, symmetry (a hard end) on the far face, no-slip isothermal walls; probes on the
    centreline (tube: at r = a / 4)."""
    kind, size, length, element = duct
    fractions = np.array(_PROBE_FRACTIONS)
    if axisymmetric:   # r = x in [0, a], the tube along y
        domain = DomainSpec(size_x=size, size_y=length)
        points = [(0.25 * size, fraction * length) for fraction in fractions]
        entry, far, walls = 'y_lo', 'y_hi', ['x_hi']
    else:
        domain = DomainSpec(size_x=length, size_y=size)
        points = [(fraction * length, 0.5 * size) for fraction in fractions]
        entry, far, walls = 'x_lo', 'x_hi', ['y_lo', 'y_hi']
    geometry, probes = _probes(points)
    mesh = MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=element)
    if duct is _WIDE:   # refinement strips along both walls
        geometry += [GeometrySpec('strip_lo', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': length, 'y1': _WIDE_STRIP}),
                     GeometrySpec('strip_hi', 'rectangle', {'x0': 0.0, 'y0': size - _WIDE_STRIP, 'x1': length,
                                                            'y1': size})]
        mesh = MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='nonuniform', dx=element, max_ratio=_WIDE_MAX_RATIO,
                        h_min=_WIDE_H_MIN, refinements=[RefinementSpec('strip_lo', _WIDE_STRIP_DX),
                                                        RefinementSpec('strip_hi', _WIDE_STRIP_DX)])
    features = [FeatureSpec('port', 'pressure', [entry], {'pressure': _P0}),
                FeatureSpec('end', 'symmetry', [far]),
                FeatureSpec('walls', 'wall', walls, {'thermal': 'isothermal'})] + probes
    settings = dict(_FLUID, **({GEOMETRY_SETTING: AXISYMMETRIC} if axisymmetric else {}))
    return ModelSpec(
        title=f'Self-test: thermoviscous_acoustics duct ({run})', domain=domain, geometry=geometry,
        materials=_air(), physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=_study(_DUCT_FREQUENCY, PHYSICS))


def _narrow_region_spec():
    """pressure_acoustics narrow_region slit of the narrow run: held p0 on x_lo, x_hi sound hard (the default)."""
    _, size, length, element = _NARROW
    geometry, probes = _probes([(fraction * length, 0.5 * size) for fraction in _PROBE_FRACTIONS])
    features = [FeatureSpec('drive', 'prescribed_pressure', ['x_lo'], {'pressure': _P0}),
                FeatureSpec('loss', 'narrow_region', ['all'],
                            {'duct_shape': 'slit', 'gap': size, 'dynamic_viscosity': _MU,
                             'thermal_conductivity': _KAPPA, 'heat_capacity': _CP, 'heat_capacity_ratio': _GAMMA})]
    return ModelSpec(
        title='Self-test: thermoviscous_acoustics narrow slit, pressure_acoustics narrow_region reference',
        domain=DomainSpec(size_x=length, size_y=size), geometry=geometry, materials=_air(),
        physics=[PhysicsSpec(_NARROW_TYPE, _NARROW_TYPE, settings={'discretization': 'quadratic'},
                             features=features + probes)],
        meshes=[MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=_study(_DUCT_FREQUENCY, _NARROW_TYPE))


def _duct_specs():
    return {'narrow': _duct_spec('narrow', _NARROW), 'wide': _duct_spec('wide', _WIDE),
            'tube': _duct_spec('tube', _TUBE, axisymmetric=True), 'narrow_region': _narrow_region_spec()}


def _ratios(values):
    return values / values[0]


def _duct_check(results_by_name):
    """Every item of the runs present (a variant repeats a subset: SelfTestVariant.runs)."""
    errors, tolerances, details = {}, {}, {}
    count = len(_PROBE_FRACTIONS)
    for run, duct in (('narrow', _NARROW), ('wide', _WIDE), ('tube', _TUBE)):
        if run not in results_by_name:
            continue
        kind, size, length, _ = duct
        expected = _expected_ratios(kind, size, length)
        measured = _ratios(_probe_values(results_by_name[run], PHYSICS, count))
        errors[run] = max_relative_error(measured, expected)
        tolerances[run] = _DUCT_TOLERANCE
        details[run] = {'k': [_wavenumber(kind, size, _DUCT_FREQUENCY).real,
                              _wavenumber(kind, size, _DUCT_FREQUENCY).imag],
                        'measured_abs': np.abs(measured).tolist(), 'expected_abs': np.abs(expected).tolist()}
    if 'narrow' not in results_by_name:
        return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details,
                                 errors=errors, tolerances=tolerances)
    narrow = results_by_name['narrow']
    pressure = _probe_values(narrow, PHYSICS, count)
    temperature = _probe_values(narrow, PHYSICS, count, component='T')
    expected_temperature = _mid_gap_temperature_ratio(_NARROW[1]) * pressure
    errors['narrow_temperature'] = max_relative_error(temperature, expected_temperature)
    tolerances['narrow_temperature'] = _TEMPERATURE_TOLERANCE
    details['narrow_temperature'] = {'measured_abs': np.abs(temperature).tolist(),
                                     'expected_abs': np.abs(expected_temperature).tolist()}
    if 'narrow_region' in results_by_name:
        reference = _ratios(_probe_values(results_by_name['narrow_region'], _NARROW_TYPE, count))
        measured = _ratios(pressure)
        errors['narrow_region'] = max_relative_error(measured, reference)
        tolerances['narrow_region'] = _DUCT_TOLERANCE
        details['narrow_region'] = {'measured_abs': np.abs(measured).tolist(),
                                    'reference_abs': np.abs(reference).tolist()}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


def _stokes_delta():
    return math.sqrt(2.0 * _MU / (_omega(_STOKES_FREQUENCY) * _RHO))


def _stokes_specs():
    width, height = _STOKES_SIZE
    delta = _stokes_delta()
    geometry, probes = _probes([(0.5 * width, depth * delta) for depth in _STOKES_DEPTHS])
    features = [FeatureSpec('sides', 'pressure', ['x_lo', 'x_hi'], {'pressure': 0.0}),
                FeatureSpec('drive', 'velocity', ['y_lo'], {'v_x': _STOKES_VELOCITY, 'v_y': 0.0}),
                FeatureSpec('lid', 'wall', ['y_hi'])] + probes
    return {'stokes': ModelSpec(
        title='Self-test: thermoviscous_acoustics Stokes layer', domain=DomainSpec(size_x=width, size_y=height),
        geometry=geometry, materials=_air(),
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=dict(_FLUID), features=features)],
        meshes=[MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=_STOKES_DX)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=_study(_STOKES_FREQUENCY, PHYSICS))}


def _stokes_check(results_by_name):
    results = results_by_name['stokes']
    delta = _stokes_delta()
    height = _STOKES_SIZE[1]
    q = (1.0 + 1j) / delta
    depths = np.array(_STOKES_DEPTHS) * delta
    expected = _STOKES_VELOCITY * np.sinh(q * (height - depths)) / np.sinh(q * height)
    count = len(_STOKES_DEPTHS)
    measured = _probe_values(results, PHYSICS, count, component='v_x')
    pressure = _probe_values(results, PHYSICS, count)
    errors = {'velocity': max_relative_error(measured, expected, scale=_STOKES_VELOCITY),
              'pressure': float(np.max(np.abs(pressure))) / (_RHO * _C * _STOKES_VELOCITY)}
    tolerances = {'velocity': _STOKES_VELOCITY_TOLERANCE, 'pressure': _STOKES_PRESSURE_TOLERANCE}
    details = {'delta_v': delta, 'measured_abs': np.abs(measured).tolist(), 'expected_abs': np.abs(expected).tolist(),
               'pressure_abs': np.abs(pressure).tolist()}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


_DUCT_DESCRIPTION = (
    f'frequency_response at {_DUCT_FREQUENCY:g} Hz of air (rho {_RHO:g}, c {_C:g}, mu {_MU:g}, kappa {_KAPPA:g}, c_p '
    f'{_CP:g}, gamma {_GAMMA:g}, T0 {_T0:g} K, mu_B 0) in ducts with a pressure port p0 = {_P0:g} Pa on the entry, a '
    'symmetry plane (hard end) at L and no-slip isothermal walls: the centreline ratios p(x) / p(0.4 L) at x / L = 0.5 '
    '.. 0.9 against cos(k (L - x)) / cos(0.6 k L), k = omega sqrt(rho_eff / K_eff), rho_eff = rho / (1 - F(k_v)), '
    'K_eff = rho c^2 / (1 + (gamma - 1) F(k_t)), k_v = sqrt(-j omega rho / mu), k_t = sqrt(-j omega rho c_p / '
    f'kappa), within {_DUCT_TOLERANCE:g}. Runs: narrow slit h {_NARROW[1]:g} m, L {_NARROW[2]:g} m, P2 at '
    f'{_NARROW[3]:g} m (also the mid-gap T against p sqrt((gamma - 1) T0 / c_p) / (rho c) (1 - 1 / cos(k_t h / 2)) '
    f'within {_TEMPERATURE_TOLERANCE:g}); wide slit h {_WIDE[1]:g} m, L {_WIDE[2]:g} m, {_WIDE[3]:g} m elements with '
    f'{_WIDE_STRIP:g} m strips on both walls refined to {_WIDE_STRIP_DX:g} m (max_ratio {_WIDE_MAX_RATIO:g}, h_min '
    f'{_WIDE_H_MIN:g} m); axisymmetric tube a {_TUBE[1]:g} m, L {_TUBE[2]:g} m along y (wall x_hi, F = 2 J1(k a) / '
    '(k a J0(k a)), probes at r = a / 4); the narrow slit against pressure_acoustics narrow_region (held p0, hard end) '
    f'within {_DUCT_TOLERANCE:g}. F of a slit: tan(k h / 2) / (k h / 2). A gpu variant repeats the narrow slit. '
    'measured = error = the worst item in tolerance units, tolerance 1.')
_STOKES_DESCRIPTION = (
    f'frequency_response at {_STOKES_FREQUENCY:g} Hz of air (as the duct case) in a {_STOKES_SIZE[0]:g} x '
    f'{_STOKES_SIZE[1]:g} m window (P2 at {_STOKES_DX:g} m): y_lo moves along x at U0 = {_STOKES_VELOCITY:g} m/s, y_hi '
    'is a no-slip isothermal wall, x_lo / x_hi are pressure ports at 0 (traction free, v_y held 0): v_x = U0 sinh(q (H '
    '- y)) / sinh(q H), q = (1 + j) / delta_v, delta_v = sqrt(2 mu / (omega rho)), at y = (0.5, 1, 2, 3) delta_v '
    f'within {_STOKES_VELOCITY_TOLERANCE:g} U0 (complex), and |p| <= {_STOKES_PRESSURE_TOLERANCE:g} rho c U0 there. '
    'measured = error = the worst item in tolerance units, tolerance 1.')

THERMOVISCOUS_FULL_SELFTEST_CASES = (
    SelfTestCase(
        name='thermoviscous_acoustics_ducts',
        label='Thermoviscous acoustics: narrow slits and tube vs low-reduced-frequency closed forms',
        description=_DUCT_DESCRIPTION, specs=_duct_specs, check=_duct_check,
        variants=(SelfTestVariant('gpu', tolerance=1.0, backend='gpu', runs=('narrow', 'narrow_region')),)),
    SelfTestCase(
        name='thermoviscous_acoustics_stokes_layer',
        label='Thermoviscous acoustics: Stokes layer over an oscillating wall',
        description=_STOKES_DESCRIPTION, specs=_stokes_specs, check=_stokes_check),
)
