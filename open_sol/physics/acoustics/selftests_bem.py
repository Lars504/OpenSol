"""Self-tests of pressure_acoustics_bem against the circular-cylinder closed forms (exp(+j omega t), outgoing
H^(2)): a pulsating cylinder p = j rho c v H0(k r) / H1(k a), and a plane wave e^(-j k x) scattered by a sound-hard and
a sound-soft cylinder (the Bessel series), both at the first interior Dirichlet eigenfrequency (k a = j_0,1),
where the conventional equation alone fails and Burton-Miller must not; scipy inside the reference functions."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import max_relative_error, normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, RefinementSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'pressure_acoustics_bem'   # = definition_bem.TYPE_NAME (selftests never import definitions)
PHYSICS = 'pressure_acoustics_bem'
_RHO, _C = 1.2, 343.0
_WINDOW = 1.0                # m, square window (display only)
_CENTRE = (0.5, 0.5)
_RADIUS = 0.1                # m
_ELEMENT = 0.01              # m, inside the cylinder: ~107 outline edges
_WINDOW_ELEMENT = 0.1        # m, away from it (the boundary elements only read the outline)
_PANELS_PER_EDGE = 4         # ~430 panels
_VELOCITY = 1e-3             # m/s, pulsating run
_J01 = 2.404825557695773     # first zero of J0: an interior Dirichlet eigenvalue k a
_FREQUENCIES = {'pulsating': (1000.0,),
                'hard': (500.0, _J01 * _C / (2.0 * math.pi * _RADIUS)),
                'soft': (_J01 * _C / (2.0 * math.pi * _RADIUS),)}
_PROBES = tuple((radius, angle) for radius in (0.2, 0.3) for angle in (0.0, 90.0, 180.0, 225.0))
_TOLERANCE = 1e-2            # of max |p| of the closed form at the probes
_SERIES_TERMS = 40
_GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu', runs=('hard',)),)


def _probe_points():
    return [(_CENTRE[0] + radius * math.cos(math.radians(angle)), _CENTRE[1] + radius * math.sin(math.radians(angle)))
            for radius, angle in _PROBES]


def _spec(run):
    geometry = [GeometrySpec('cylinder', 'circle', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'r': _RADIUS})]
    features = []
    if run == 'pulsating':
        features.append(FeatureSpec('body', 'vibrating_body', ['cylinder'], {'normal_velocity': _VELOCITY}))
    else:
        features += [FeatureSpec('body', 'sound_hard_body' if run == 'hard' else 'sound_soft_body', ['cylinder']),
                     FeatureSpec('wave', 'incident_plane_wave', [], {'amplitude': 1.0, 'angle': 0.0})]
    for index, (x, y) in enumerate(_probe_points()):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y}))
        features.append(FeatureSpec(f'probe{index}', 'frequency_probe', [f'p{index}']))
    settings = {'density': _RHO, 'sound_speed': _C, 'panels_per_edge': _PANELS_PER_EDGE, 'field_output': False}
    return ModelSpec(
        title=f'Self-test: boundary elements, {run} cylinder', domain=DomainSpec(size_x=_WINDOW, size_y=_WINDOW),
        geometry=geometry, physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_WINDOW_ELEMENT,
                         refinements=[RefinementSpec('cylinder', _ELEMENT)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(_FREQUENCIES[run])}))


def _specs():
    return {run: _spec(run) for run in _FREQUENCIES}


def _expected(run, frequency):
    """Closed-form total pressure at the probes."""
    from scipy.special import h2vp, hankel2, jv, jvp
    k = 2.0 * math.pi * frequency / _C
    radii = np.array([radius for radius, _ in _PROBES])
    angles = np.radians([angle for _, angle in _PROBES])
    if run == 'pulsating':
        return 1j * _RHO * _C * _VELOCITY * hankel2(0, k * radii) / hankel2(1, k * _RADIUS)
    total = np.zeros(radii.size, dtype=np.complex128)
    for n in range(_SERIES_TERMS):
        weight = (1.0 if n == 0 else 2.0) * (-1j) ** n
        ratio = (jvp(n, k * _RADIUS) / h2vp(n, k * _RADIUS) if run == 'hard'
                 else jv(n, k * _RADIUS) / hankel2(n, k * _RADIUS))
        total += weight * (jv(n, k * radii) - ratio * hankel2(n, k * radii)) * np.cos(n * angles)
    # the incident phase is referenced to the model origin (exp(-j k x), x absolute), the series to the cylinder centre
    return total * np.exp(-1j * k * _CENTRE[0])


def _probe_values(results, frequency_index):
    values = []
    for index in range(len(_PROBES)):
        series = results.result(PHYSICS, f'probe{index}')['series']
        values.append(complex(series['p_re'][frequency_index], series['p_im'][frequency_index]))
    return np.array(values)


def _check(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        for index, frequency in enumerate(_FREQUENCIES[run]):
            expected = _expected(run, frequency)
            measured = _probe_values(results, index)
            item = f'{run} {frequency:.6g} Hz'
            errors[item] = max_relative_error(measured, expected)
            tolerances[item] = _TOLERANCE
            details[item] = {'k_a': 2.0 * math.pi * frequency * _RADIUS / _C,
                             'measured_abs': np.abs(measured).tolist(), 'expected_abs': np.abs(expected).tolist()}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


_DESCRIPTION = (
    f'frequency_response of pressure_acoustics_bem in air (rho {_RHO:g}, c {_C:g}) around a cylinder of radius '
    f'{_RADIUS:g} m (mesh {_ELEMENT:g} m inside it, {_PANELS_PER_EDGE} panels per outline edge, Burton-Miller): pulsating '
    f'(vibrating_body v_n = {_VELOCITY:g} m/s) against p = j rho c v H0^(2)(k r) / H1^(2)(k a); a unit plane wave '
    f"e^(-j k x) (phase from the model origin, the cylinder centred at x = {_CENTRE[0]:g} m) scattered by a sound-hard and a sound-soft cylinder against the Bessel series sum eps_n (-j)^n [J_n(k "
    "r) - J_n'(k a) / H_n'(k a) H_n(k r)] cos(n theta) (soft: J_n(k a) / H_n(k a)), both at k a = "
    f'j_0,1 (an interior Dirichlet eigenvalue: the plain equation fails there), the hard one at 500 Hz too; probes at '
    f'r = 0.2, 0.3 m, theta = 0, 90, 180, 225 deg within {_TOLERANCE:g} of max |p|. A gpu variant repeats the hard '
    'cylinder. measured = error = the worst item in tolerance units, tolerance 1.')

BEM_SELFTEST_CASES = (
    SelfTestCase(name='pressure_acoustics_bem_cylinder',
                 label='Pressure acoustics BEM: pulsating and scattering cylinders vs closed forms (Burton-Miller)',
                 description=_DESCRIPTION, specs=_specs, check=_check, variants=_GPU_VARIANTS),
)
