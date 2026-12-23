"""Self-tests of the beam type (definition_beam registers them), each against a closed form: cantilever statics (tip
force P L^3 / (3 E I), uniform load q L^4 / (8 E I), Timoshenko shear P L / (kappa G A), reactions, moment and shear
at a probe), cantilever natural frequencies (beta_n L)^2 sqrt(E I / (rho A L^4)), the Euler buckling loads n^2 pi^2
E I / L^2 of a pinned column, and a simply supported beam under a suddenly applied sine load (single-mode response
with the Newmark period elongation; generalised-alpha against the same within its small numerical damping)."""
import math

import numpy as np

from ...model.schema import (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_PHYSICS = 'beam'
_TYPE = 'beam'   # = definition_beam.BEAM_TYPE_NAME (selftests import no definition)
_LENGTH = 1.0
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (200e9, 0.3, 7850.0))   # the float32 MaterialGrid
_WIDTH, _DEPTH = 0.02, 0.05
_AREA, _INERTIA = _WIDTH * _DEPTH, _WIDTH * _DEPTH ** 3 / 12.0
_SECTION = {'area': _AREA, 'second_moment': _INERTIA}


def _mesh_length(cells) -> float:
    """Meshed line length: a 1D window stores float32 cell widths."""
    return cells * float32_value(_LENGTH / cells)


def _spec(title, cells, settings, features, study, points=()):
    """One beam on a uniform 1D line of _LENGTH, steel, cpu backend; points: {name: x}."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_LENGTH, size_y=None),
        geometry=[GeometrySpec(name, 'point', {'x': x, 'y': 0.0}) for name, x in points],
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     'rho': _RHO}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings={**_SECTION, **settings}, features=list(features))],
        meshes=[MeshSpec(mode='uniform', dx=_LENGTH / cells)], solver_defaults=cpu_defaults(), study=study)


def _probes(point, components):
    return [FeatureSpec(f'{name}_{point}', 'beam_probe', [point], {'component': name}) for name in components]


def _last(results, name) -> float:
    return float(np.asarray(results.result(_PHYSICS, name)['values'], dtype=np.float64)[-1])


# ---- beam_cantilever_static: clamped at x_lo (20 cells). 'tip': Euler-Bernoulli, tip force F_y = -P: u_y = -P L^3 /
# (3 E I), rotation -P L^2 / (2 E I), root reactions F_y = P, M_z = P L, M(L/2) = -P L / 2, V = P. 'uniform': q_y = -q
# on every cell: u_y = -q L^4 / (8 E I), rotation -q L^3 / (6 E I), u_y(L/3) = -q x^2 (6 L^2 - 4 L x + x^2) / (24 E I)
# off the nodes (the in-cell bubble), M(L/2) = -q L^2 / 8. 'timoshenko': a deep section (depth 0.2 m), tip force:
# P L^3 / (3 E I) + P L / (kappa G A). The elements are exact for these loads: the error is round-off and the float32
# probe samples.
_STATIC_CELLS = 20
_FORCE = 1e3
_LOAD = 2e3
_DEEP = 0.2
_STATIC_TOLERANCE = 1e-6


def _static_specs():
    stationary = StudySpec(type=STATIONARY_STUDY)
    fixed = FeatureSpec('root', 'fixed', ['x_lo'])
    mid, third = ('mid', 0.5 * _LENGTH), ('third', _LENGTH / 3.0)
    tip = _spec('beam cantilever, tip force (Euler-Bernoulli)', _STATIC_CELLS, {},
                [fixed, FeatureSpec('tip', 'end_load', ['x_hi'], {'F_x': 0.0, 'F_y': -_FORCE, 'M_z': 0.0}),
                 *_probes('mid', ('bending_moment', 'shear_force'))], stationary, points=[mid])
    uniform = _spec('beam cantilever, uniform load (Euler-Bernoulli)', _STATIC_CELLS, {},
                    [fixed, FeatureSpec('tip', 'end_load', ['x_hi'], {'F_x': 0.0, 'F_y': 0.0, 'M_z': 0.0}),
                     FeatureSpec('weight', 'distributed_load', ['all'], {'q_x': 0.0, 'q_y': -_LOAD, 'time_factor': 1.0}),
                     *_probes('mid', ('bending_moment',)), *_probes('third', ('u_y',))], stationary,
                    points=[mid, third])
    deep = {'area': _WIDTH * _DEEP, 'second_moment': _WIDTH * _DEEP ** 3 / 12.0, 'theory': 'timoshenko'}
    timoshenko = _spec('beam cantilever, tip force (Timoshenko)', _STATIC_CELLS, deep,
                       [fixed, FeatureSpec('tip', 'end_load', ['x_hi'], {'F_x': 0.0, 'F_y': -_FORCE, 'M_z': 0.0})],
                       stationary)
    return {'tip': tip, 'uniform': uniform, 'timoshenko': timoshenko}


def _check_static(results_by_name):
    length = _mesh_length(_STATIC_CELLS)
    bend = _YOUNGS * _INERTIA
    errors, details = {}, {}

    def relative(name, measured, expected):
        errors[name] = abs(measured / expected - 1.0)
        details[name] = (measured, expected)

    tip = results_by_name['tip']
    end = tip.result(_PHYSICS, 'tip')
    root = tip.result(_PHYSICS, 'root')
    relative('tip u_y', end['u_y'], -_FORCE * length ** 3 / (3.0 * bend))
    relative('tip rotation', end['rotation'], -_FORCE * length ** 2 / (2.0 * bend))
    relative('root F_y', root['F_y'], _FORCE)
    relative('root M_z', root['M_z'], _FORCE * length)
    relative('tip M(L/2)', _last(tip, 'bending_moment_mid'), -_FORCE * (length - 0.5 * _LENGTH))
    relative('tip V', _last(tip, 'shear_force_mid'), _FORCE)
    uniform = results_by_name['uniform']
    end = uniform.result(_PHYSICS, 'tip')
    relative('uniform u_y', end['u_y'], -_LOAD * length ** 4 / (8.0 * bend))
    relative('uniform rotation', end['rotation'], -_LOAD * length ** 3 / (6.0 * bend))
    x = _LENGTH / 3.0
    relative('uniform u_y(L/3)', _last(uniform, 'u_y_third'),
             -_LOAD * x * x * (6.0 * length ** 2 - 4.0 * length * x + x * x) / (24.0 * bend))
    relative('uniform M(L/2)', _last(uniform, 'bending_moment_mid'), -_LOAD * (length - 0.5 * _LENGTH) ** 2 / 2.0)
    area, inertia = _WIDTH * _DEEP, _WIDTH * _DEEP ** 3 / 12.0
    shear = 5.0 / 6.0 * area * _YOUNGS / (2.0 * (1.0 + _POISSON))
    end = results_by_name['timoshenko'].result(_PHYSICS, 'tip')
    relative('timoshenko u_y', end['u_y'], -_FORCE * (length ** 3 / (3.0 * _YOUNGS * inertia) + length / shear))
    return scaled_worst_result(errors, {name: _STATIC_TOLERANCE for name in errors}, values=details)


# ---- beam_cantilever_modes: clamped-free, 40 cells, the first three bending modes against (beta_n L)^2 sqrt(E I /
# (rho A L^4)) / (2 pi) (the first axial mode, c / (4 L) ~ 1.3 kHz, lies above the third bending mode ~ 0.7 kHz).
# Hermite elements with the consistent mass converge as h^4: ~1e-7 for mode 3.
_MODE_CELLS = 40
_BETA_L = (1.8751040687119611, 4.6940911329739303, 7.8547574382376126)
_MODE_TOLERANCE = 1e-5


_SHAPE_TOLERANCE = 1e-4      # mode_shapes: axis displacement / tip displacement
_VOLUME_TOLERANCE = 1e-6     # mode_shapes: volume inside the drawn surface


def surface_volume(shapes) -> float:
    """Volume [m^3] a mode_shapes surface encloses: > 0 only for a closed one whose triangles all face outward."""
    a, b, c = np.moveaxis(shapes['nodes'][shapes['triangles']], 1, 0)
    return float(np.einsum('ij,ij->', a, np.cross(b, c)) / 6.0)


def tube_axis(shapes, mode) -> tuple:
    """(points, displacement), each (n, 3), of the member axes of a tube mode_shapes result: the mean of the four
    corners of every drawn cross-section."""
    return tuple(np.asarray(values, dtype=np.float64).reshape(-1, 4, 3).mean(axis=1)
                 for values in (shapes['nodes'], shapes['displacement_re'][mode]))


def cantilever_shape(beta_l, s) -> np.ndarray:
    """Bending mode of a clamped-free beam at s = x / L, 1 at the tip."""
    ratio = (math.cosh(beta_l) + math.cos(beta_l)) / (math.sinh(beta_l) + math.sin(beta_l))

    def shape(z):
        return np.cosh(z) - np.cos(z) - ratio * (np.sinh(z) - np.sin(z))
    return shape(beta_l * np.asarray(s)) / shape(beta_l)


def _modes_specs():
    return {'modes': _spec('beam cantilever natural frequencies', _MODE_CELLS, {},
                           [FeatureSpec('root', 'fixed', ['x_lo']), FeatureSpec('modes', 'resonance_table'),
                            FeatureSpec('shapes', 'mode_shapes')],
                           StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': len(_BETA_L)}))}


def _check_modes(results_by_name):
    length = _mesh_length(_MODE_CELLS)
    scale = math.sqrt(_YOUNGS * _INERTIA / (_RHO * _AREA)) / (2.0 * math.pi * length ** 2)
    expected = [beta ** 2 * scale for beta in _BETA_L]
    rows = results_by_name['modes'].result(_PHYSICS, 'modes')['rows']
    if len(rows) < len(expected):
        raise ValueError(f'expected {len(expected)} modes in the table, got {len(rows)}')
    measured = sorted(float(row[1]) for row in rows)[:len(expected)]
    errors = {f'f_{n}': abs(value / reference - 1.0)
              for n, (value, reference) in enumerate(zip(measured, expected), start=1)}
    tolerances = {name: _MODE_TOLERANCE for name in errors}
    shapes = results_by_name['modes'].result(_PHYSICS, 'shapes')
    order = np.argsort(shapes['frequency'])
    for n, beta_l in enumerate(_BETA_L, start=1):
        points, motion = tube_axis(shapes, order[n - 1])
        exact = cantilever_shape(beta_l, points[:, 0] / length)
        errors[f'shape_{n}'] = float(np.abs(motion[:, 1] * np.sign(motion[-1, 1]) - exact).max())
        tolerances[f'shape_{n}'] = _SHAPE_TOLERANCE
    errors['drawn volume'] = abs(surface_volume(shapes) / (_AREA * length) - 1.0)
    tolerances['drawn volume'] = _VOLUME_TOLERANCE
    return scaled_worst_result(errors, tolerances, frequency_expected=expected, frequency_measured=measured)


# ---- beam_euler_buckling: pinned at x_lo, roller at x_hi, compressed by F_x = -P at x_hi (40 cells): load factors
# n^2 pi^2 E I / (L^2 P) of modes 1 and 2 (Hermite + consistent geometric stiffness: h^4 convergence, ~1e-6 for mode 2).
_BUCKLING_CELLS = 40
_BUCKLING_TOLERANCE = 1e-5


def _buckling_specs():
    return {'column': _spec('beam pinned column Euler buckling', _BUCKLING_CELLS, {},
                            [FeatureSpec('base', 'pinned', ['x_lo']), FeatureSpec('top', 'roller', ['x_hi']),
                             FeatureSpec('push', 'end_load', ['x_hi'], {'F_x': -_FORCE, 'F_y': 0.0, 'M_z': 0.0}),
                             FeatureSpec('loads', 'buckling_table')],
                            StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 2}))}


def _check_buckling(results_by_name):
    length = _mesh_length(_BUCKLING_CELLS)
    euler = math.pi ** 2 * _YOUNGS * _INERTIA / (length ** 2 * _FORCE)
    rows = results_by_name['column'].result(_PHYSICS, 'loads')['rows']
    if len(rows) < 2:
        raise ValueError(f'expected 2 buckling modes, got {len(rows)}')
    measured = [float(row[1]) for row in rows[:2]]
    expected = [euler, 4.0 * euler]
    errors = {f'lambda_{n}': abs(value / reference - 1.0)
              for n, (value, reference) in enumerate(zip(measured, expected), start=1)}
    return scaled_worst_result(errors, {name: _BUCKLING_TOLERANCE for name in errors}, load_factor_expected=expected,
                               load_factor_measured=measured)


# ---- beam_newmark_sine_load: simply supported (pinned x_lo, roller x_hi), 40 cells, q_y = q0 sin(pi x / L) applied at
# t = 0 (sampled at the cell centres), Newmark average acceleration, dt = 2^-12 s (~T_1 / 36, binary-exact so the run
# takes exactly _STEPS steps) for 72 steps (~2 T_1). The load excites mode 1
# (higher modes O(h^4)): w(L/2, t) = w_s (1 - cos(omega~ t)), omega~ = (2 / dt) atan(omega_1 dt / 2) (the trapezoidal
# rule's period elongation, exact for a mode started at rest), w_s = q_1 L^4 / (pi^4 E I) with q_1 the sine
# coefficient of the piecewise-constant cell load. generalized_alpha (rho_infinity 0.8): the same within its small
# numerical damping and period error (1e-2 of w_s).
_DYNAMIC_CELLS = 40
_PRESSURE = 1e3
_TIME_STEP = 2.0 ** -12
_STEPS = 72
_NEWMARK_TOLERANCE = 2e-4
_ALPHA_TOLERANCE = 1e-2


def _first_omega() -> float:
    return (math.pi / _LENGTH) ** 2 * math.sqrt(_YOUNGS * _INERTIA / (_RHO * _AREA))


def _dynamic_specs():
    specs = {}
    for name in ('newmark', 'generalized_alpha'):
        settings = {'time_integration': name, 'time_step': _TIME_STEP, 'rho_infinity': 0.8}
        specs[name] = _spec(f'beam sine load step response ({name})', _DYNAMIC_CELLS, settings,
                            [FeatureSpec('base', 'pinned', ['x_lo']), FeatureSpec('top', 'roller', ['x_hi']),
                             FeatureSpec('load', 'distributed_load', ['all'],
                                         {'q_x': 0.0, 'q_y': f'{_PRESSURE!r}*sin(pi*x/{_LENGTH!r})',
                                          'time_factor': 1.0}),
                             *_probes('mid', ('u_y',))],
                            StudySpec(type=TIME_DEPENDENT_STUDY,
                                      settings={'duration': _STEPS * _TIME_STEP}),
                            points=[('mid', 0.5 * _LENGTH)])
    return specs


def _static_amplitude() -> float:
    """Midspan static deflection of the first sine component of the cell-centre-sampled load."""
    length = _mesh_length(_DYNAMIC_CELLS)
    edges = np.linspace(0.0, length, _DYNAMIC_CELLS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    loads = _PRESSURE * np.sin(math.pi * centres / _LENGTH)
    integrals = length / math.pi * (np.cos(math.pi * edges[:-1] / length) - np.cos(math.pi * edges[1:] / length))
    coefficient = 2.0 / length * float(loads @ integrals)
    return coefficient * length ** 4 / (math.pi ** 4 * _YOUNGS * _INERTIA)


def _check_dynamic(results_by_name):
    dt = _TIME_STEP
    omega = (2.0 / dt) * math.atan(_first_omega() * dt / 2.0)
    amplitude = _static_amplitude()
    errors, tolerances, details = {}, {}, {}
    for name, tolerance in (('newmark', _NEWMARK_TOLERANCE), ('generalized_alpha', _ALPHA_TOLERANCE)):
        series = results_by_name[name].result(_PHYSICS, 'u_y_mid')
        times = np.asarray(series['t'], dtype=np.float64)
        values = np.asarray(series['values'], dtype=np.float64)
        if times.size != _STEPS:
            errors[f'{name} samples'], tolerances[f'{name} samples'] = math.inf, 1.0
            continue
        expected = amplitude * (1.0 - np.cos(omega * times))
        errors[name] = float(np.abs(values - expected).max()) / abs(amplitude)
        tolerances[name] = tolerance
        details[name] = {'t': times.tolist(), 'measured': values.tolist(), 'expected': expected.tolist()}
    return scaled_worst_result(errors, tolerances, static_amplitude=amplitude, **details)


BEAM_CASES = (
    SelfTestCase(
        name='beam_cantilever_static',
        label='Beam: cantilever tip force, uniform load and Timoshenko shear deflection',
        description=('A clamped steel cantilever (1 m, 20 cells): tip deflection and rotation under a tip force '
                     '(P L^3 / 3 E I) and a uniform load (q L^4 / 8 E I), root reactions, bending moment and shear at '
                     'a probe, the in-cell deflection at L / 3, and a deep Timoshenko section (+ P L / kappa G A), '
                     f'within {_STATIC_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_static_specs, check=_check_static),
    SelfTestCase(
        name='beam_cantilever_modes',
        label='Beam: cantilever natural frequencies',
        description=('A clamped-free steel beam (40 Hermite cells): the first three bending frequencies against '
                     f'(beta_n L)^2 sqrt(E I / (rho A L^4)) / (2 pi), within {_MODE_TOLERANCE:g}, and the mode_shapes '
                     f'surface: its axis against the exact mode shapes, within {_SHAPE_TOLERANCE:g} of the tip '
                     'displacement, and its enclosed volume A L. measured = error in tolerance units, tolerance 1.'),
        specs=_modes_specs, check=_check_modes),
    SelfTestCase(
        name='beam_euler_buckling',
        label='Beam: Euler buckling of a pinned column',
        description=('A pinned-roller steel column under an end compression (40 cells, linear_buckling): load '
                     f'factors of modes 1 and 2 against n^2 pi^2 E I / (L^2 P), within {_BUCKLING_TOLERANCE:g}. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_buckling_specs, check=_check_buckling),
    SelfTestCase(
        name='beam_newmark_sine_load',
        label='Beam: simply supported beam under a suddenly applied sine load (Newmark, generalized-alpha)',
        description=('A simply supported steel beam (40 cells) under q0 sin(pi x / L) from t = 0, dt ~ T_1 / 36 over '
                     'about two periods: the midspan deflection against w_s (1 - cos(omega~ t)) with the Newmark period '
                     f'elongation (within {_NEWMARK_TOLERANCE:g} of w_s; generalized-alpha {_ALPHA_TOLERANCE:g}). '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_dynamic_specs, check=_check_dynamic),
)
