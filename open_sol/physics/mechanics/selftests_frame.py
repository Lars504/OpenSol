"""Self-tests of the frame type (definition_frame registers them), each against a closed form: the sway of a fixed-base
portal frame (slope-deflection), a 3D cantilever under torsion, biaxial bending and tension (T L / G J, P L^3 / 3 E I,
P L / E A, reactions), a statically determinate truss (method of joints), a two-span continuous beam on an interior
support loaded through a member group (3 q L / 8, 5 q L / 4), the natural frequencies of an inclined space cantilever
(bending in both planes, torsion) and the Euler buckling loads of a pinned column."""
import math

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_beam import cantilever_shape, surface_volume, tube_axis

_PHYSICS = 'frame'
_TYPE = 'frame'   # = definition_frame.FRAME_TYPE_NAME (selftests import no definition)
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (200e9, 0.3, 7850.0))   # the float32 MaterialGrid
_SHEAR = _YOUNGS / (2.0 * (1.0 + _POISSON))


def _spec(title, size, dx, geometry, features, study, settings=None):
    """A frame on a uniform tensor mesh of a 2D (size (x, y)) or 3D (size (x, y, z)) Cartesian domain, steel
    everywhere, cpu backend."""
    domain = DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2] if len(size) == 3 else None)
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     'rho': _RHO}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=dict(settings or {}), features=list(features))],
        meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(), study=study)


def _point(name, x, y, z=None):
    values = {'x': x, 'y': y} if z is None else {'x': x, 'y': y, 'z': z}
    return GeometrySpec(name, 'point', values)


def _line(name, x0, y0, x1, y1, z=None):
    values = {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}
    if z is not None:
        values['z'] = z
    return GeometrySpec(name, 'line', values)


def _last(results, name) -> float:
    return float(np.asarray(results.result(_PHYSICS, name)['values'], dtype=np.float64)[-1])


def _relative(errors, details, name, measured, expected):
    errors[name] = abs(measured / expected - 1.0)
    details[name] = (measured, expected)


# ---- frame_portal_sway: fixed bases A (0.5, 0.25), D (4.5, 0.25), columns h = 4 m (I_c), girder L_b = 4 m (I_b), a
# horizontal force H at the top corner B. Slope-deflection with i = E I / L and rigid members axially (A = 100 m^2: the
# axial strains change the sway by ~1e-7): sway Delta = H h^2 (2 i_c + 3 i_b) / (12 i_c (i_c + 6 i_b)), corner rotation
# theta = 3 i_c psi / (2 i_c + 3 i_b) clockwise (psi = Delta / h), base moments 2 i_c (3 psi - theta) counterclockwise
# on the frame, base shears -H / 2 each. Nodal loads are exact on the elements: round-off and the float32 probes.
_PORTAL_X0, _PORTAL_X1, _PORTAL_Y0, _PORTAL_Y1 = 0.5, 4.5, 0.25, 4.25
_COLUMN_INERTIA, _GIRDER_INERTIA = 2e-5, 3e-5
_RIGID_AREA = 100.0
_SWAY_FORCE = 1e4
_PORTAL_TOLERANCE = 1e-6


def _portal_specs():
    x0, x1, y0, y1 = _PORTAL_X0, _PORTAL_X1, _PORTAL_Y0, _PORTAL_Y1
    geometry = [_line('col_left', x0, y0, x0, y1), _line('girder', x0, y1, x1, y1), _line('col_right', x1, y1, x1, y0),
                _point('A', x0, y0), _point('B', x0, y1), _point('D', x1, y0)]
    features = [
        FeatureSpec('columns', 'member', ['col_left', 'col_right'],
                    {'area': _RIGID_AREA, 'second_moment_z': _COLUMN_INERTIA, 'n_elements': 4}),
        FeatureSpec('beam', 'member', ['girder'],
                    {'area': _RIGID_AREA, 'second_moment_z': _GIRDER_INERTIA, 'n_elements': 4}),
        FeatureSpec('base_left', 'fixed', ['A']), FeatureSpec('base_right', 'fixed', ['D']),
        FeatureSpec('push', 'nodal_load', ['B'], {'F_x': _SWAY_FORCE}),
        FeatureSpec('sway', 'frame_probe', ['B'], {'component': 'u_x'}),
        FeatureSpec('corner_rotation', 'frame_probe', ['B'], {'component': 'rotation_z'})]
    return {'portal': _spec('frame portal sway', (5.0, 4.5), 0.25, geometry, features,
                            StudySpec(type=STATIONARY_STUDY))}


def _check_portal(results_by_name):
    height, span = _PORTAL_Y1 - _PORTAL_Y0, _PORTAL_X1 - _PORTAL_X0
    i_c, i_b = _YOUNGS * _COLUMN_INERTIA / height, _YOUNGS * _GIRDER_INERTIA / span
    sway = _SWAY_FORCE * height ** 2 * (2.0 * i_c + 3.0 * i_b) / (12.0 * i_c * (i_c + 6.0 * i_b))
    psi = sway / height
    theta = 3.0 * i_c * psi / (2.0 * i_c + 3.0 * i_b)
    base_moment = 2.0 * i_c * (3.0 * psi - theta)
    results = results_by_name['portal']
    errors, details = {}, {}
    _relative(errors, details, 'sway u_x(B)', _last(results, 'sway'), sway)
    _relative(errors, details, 'rotation_z(B)', _last(results, 'corner_rotation'), -theta)
    for name in ('base_left', 'base_right'):
        support = results.result(_PHYSICS, name)
        _relative(errors, details, f'{name} M_z', support['M_z'], base_moment)
        _relative(errors, details, f'{name} F_x', support['F_x'], -0.5 * _SWAY_FORCE)
    return scaled_worst_result(errors, {name: _PORTAL_TOLERANCE for name in errors}, values=details)


# ---- frame_cantilever_3d: a member_table cantilever along x from (0.1, 0.2, 0.2) (fixed) to (1.1, 0.2, 0.2), local y
# = global y (reference (0, 1, 0)), I_y != I_z; tip load F_x, F_y, F_z and torque M_x: u_x = F_x L / E A, u_y = F_y
# L^3 / (3 E I_z), u_z = F_z L^3 / (3 E I_y), twist T L / (G J), theta_z = F_y L^2 / (2 E I_z), theta_y = -F_z L^2 /
# (2 E I_y); root reactions -F, M = (-T, L F_z, -L F_y). Read from the frame_shape table (float64).
_ROOT, _TIP = (0.1, 0.2, 0.2), (1.1, 0.2, 0.2)
_CANTILEVER = {'area': 2e-3, 'second_moment_y': 4e-7, 'second_moment_z': 9e-7, 'torsion_constant': 5e-7}
_TIP_LOAD = {'F_x': 2e4, 'F_y': 1e3, 'F_z': -1.5e3, 'M_x': 300.0}
_CANTILEVER_TOLERANCE = 1e-6


def _cantilever_specs():
    geometry = [_point('root', *_ROOT), _point('tip', *_TIP)]
    features = [
        FeatureSpec('bar', 'member_table', [], {'members': [[*_ROOT, *_TIP]], **_CANTILEVER, 'reference_x': 0.0,
                                                'reference_y': 1.0, 'reference_z': 0.0, 'n_elements': 4}),
        FeatureSpec('clamp', 'fixed', ['root']),
        FeatureSpec('load', 'nodal_load', ['tip'], dict(_TIP_LOAD)),
        FeatureSpec('shape', 'frame_shape')]
    return {'cantilever': _spec('frame 3D cantilever torsion and biaxial bending', (1.2, 0.4, 0.4), 0.1, geometry,
                                features, StudySpec(type=STATIONARY_STUDY))}


def _check_cantilever(results_by_name):
    length = _TIP[0] - _ROOT[0]
    results = results_by_name['cantilever']
    rows = np.asarray([row[1:] for row in results.result(_PHYSICS, 'shape')['rows']], dtype=np.float64)
    tip = rows[int(np.argmin(np.linalg.norm(rows[:, :3] - np.asarray(_TIP), axis=1))), 3:]
    force_x, force_y, force_z, torque = (_TIP_LOAD[name] for name in ('F_x', 'F_y', 'F_z', 'M_x'))
    bend_y, bend_z = _YOUNGS * _CANTILEVER['second_moment_y'], _YOUNGS * _CANTILEVER['second_moment_z']
    expected = {'u_x': force_x * length / (_YOUNGS * _CANTILEVER['area']),
                'u_y': force_y * length ** 3 / (3.0 * bend_z), 'u_z': force_z * length ** 3 / (3.0 * bend_y),
                'rotation_x': torque * length / (_SHEAR * _CANTILEVER['torsion_constant']),
                'rotation_y': -force_z * length ** 2 / (2.0 * bend_y),
                'rotation_z': force_y * length ** 2 / (2.0 * bend_z)}
    errors, details = {}, {}
    for index, (name, value) in enumerate(expected.items()):
        _relative(errors, details, f'tip {name}', float(tip[index]), value)
    clamp = results.result(_PHYSICS, 'clamp')
    reactions = {'F_x': -force_x, 'F_y': -force_y, 'F_z': -force_z, 'M_x': -torque, 'M_y': length * force_z,
                 'M_z': -length * force_y}
    for name, value in reactions.items():
        _relative(errors, details, f'root {name}', clamp[name], value)
    return scaled_worst_result(errors, {name: _CANTILEVER_TOLERANCE for name in errors}, values=details)


# ---- frame_truss_joints: a triangle truss A (pinned), B (roller, held along y) 2a apart, apex C at height h, load (Q,
# -P) at C. Method of joints (l = sqrt(a^2 + h^2), tension > 0): N_BC = (-P l / h - Q l / a) / 2, N_AC = (-P l / h + Q
# l / a) / 2, N_AB = -N_BC a / l; reactions R_Ax = -Q, R_By = (a P + h Q) / (2 a), R_Ay = P - R_By. One element per
# bar, exact: round-off only.
_TRUSS_ORIGIN = (0.5, 0.5)
_HALF_SPAN, _RISE = 1.5, 2.0
_TRUSS_P, _TRUSS_Q = 4e4, 1e4
_TRUSS_TOLERANCE = 1e-9


def _truss_specs():
    (x0, y0), a, h = _TRUSS_ORIGIN, _HALF_SPAN, _RISE
    geometry = [_point('A', x0, y0), _point('B', x0 + 2.0 * a, y0), _point('C', x0 + a, y0 + h),
                _line('AB', x0, y0, x0 + 2.0 * a, y0), _line('AC', x0, y0, x0 + a, y0 + h),
                _line('BC', x0 + 2.0 * a, y0, x0 + a, y0 + h)]
    features = [
        FeatureSpec('bars', 'member', ['AB', 'AC', 'BC'], {'kind': 'truss', 'area': 1e-3}),
        FeatureSpec('hinge', 'pinned', ['A']), FeatureSpec('slide', 'roller', ['B'], {'normal': 'y'}),
        FeatureSpec('load', 'nodal_load', ['C'], {'F_x': _TRUSS_Q, 'F_y': -_TRUSS_P}),
        FeatureSpec('forces', 'member_forces')]
    return {'truss': _spec('frame truss method of joints', (4.5, 3.0), 0.25, geometry, features,
                           StudySpec(type=STATIONARY_STUDY))}


def _check_truss(results_by_name):
    a, h, force_p, force_q = _HALF_SPAN, _RISE, _TRUSS_P, _TRUSS_Q
    length = math.hypot(a, h)
    n_bc = 0.5 * (-force_p * length / h - force_q * length / a)
    n_ac = 0.5 * (-force_p * length / h + force_q * length / a)
    expected = {'AB': -n_bc * a / length, 'AC': n_ac, 'BC': n_bc}
    results = results_by_name['truss']
    rows = results.result(_PHYSICS, 'forces')['rows']
    errors, details = {}, {}
    for name, value in expected.items():
        for end in ('start', 'end'):
            measured = [float(row[4]) for row in rows if row[0] == name and row[2] == end]
            if len(measured) != 1:
                raise ValueError(f"expected one {end} row of bar '{name}' in member_forces, got {len(measured)}")
            _relative(errors, details, f'N_{name} ({end})', measured[0], value)
    r_by = (a * force_p + h * force_q) / (2.0 * a)
    hinge, slide = results.result(_PHYSICS, 'hinge'), results.result(_PHYSICS, 'slide')
    _relative(errors, details, 'R_Ax', hinge['F_x'], -force_q)
    _relative(errors, details, 'R_Ay', hinge['F_y'], force_p - r_by)
    _relative(errors, details, 'R_By', slide['F_y'], r_by)
    return scaled_worst_result(errors, {name: _TRUSS_TOLERANCE for name in errors}, values=details)


# ---- frame_continuous_beam: one drawn member over three supports (pinned A, rollers M and E, M an interior point that
# splits it into two spans L), a uniform member load -q on the member group 'deck' (member_features, empty selection):
# reactions 3 q L / 8, 5 q L / 4, 3 q L / 8 (consistent loads: exact).
_DECK_X0, _DECK_Y, _SPAN = 0.5, 1.0, 4.0
_DECK_LOAD = 3e3
_DECK_TOLERANCE = 1e-9


def _continuous_specs():
    x0, y, span = _DECK_X0, _DECK_Y, _SPAN
    geometry = [_line('deck_line', x0, y, x0 + 2.0 * span, y), _point('A', x0, y), _point('M', x0 + span, y),
                _point('E', x0 + 2.0 * span, y)]
    features = [
        FeatureSpec('deck', 'member', ['deck_line'], {'n_elements': 4}),
        FeatureSpec('left', 'pinned', ['A']), FeatureSpec('middle', 'roller', ['M'], {'normal': 'y'}),
        FeatureSpec('right', 'roller', ['E'], {'normal': 'y'}),
        FeatureSpec('weight', 'member_load', [], {'q_x': 0.0, 'q_y': -_DECK_LOAD, 'member_features': ['deck']})]
    return {'deck': _spec('frame two-span continuous beam', (9.0, 2.0), 0.25, geometry, features,
                          StudySpec(type=STATIONARY_STUDY))}


def _check_continuous(results_by_name):
    results = results_by_name['deck']
    total = _DECK_LOAD * _SPAN
    errors, details = {}, {}
    for name, value in (('left', 3.0 / 8.0 * total), ('middle', 5.0 / 4.0 * total), ('right', 3.0 / 8.0 * total)):
        _relative(errors, details, f'{name} F_y', results.result(_PHYSICS, name)['F_y'], value)
    return scaled_worst_result(errors, {name: _DECK_TOLERANCE for name in errors}, values=details)


# ---- frame_modes_3d: a cantilever drawn as a line along (0.6, 0.8) at z = 0.5 (L = 1, 40 elements, fixed root,
# rotary inertia off), default reference (0, 0, 1): local y = global z (I_z bends it vertically), local z in the plane
# (I_y). The five lowest frequencies against the union of the Euler-Bernoulli bending frequencies (beta_n L)^2 sqrt(E I
# / (rho A)) / (2 pi L^2) of both planes (Hermite, consistent mass: h^4, ~1e-8) and the torsion frequencies of the
# linear elements with consistent mass, exact for the discrete chain: omega^2 = 6 c^2 / h^2 (1 - cos k h) / (2 + cos k
# h), k = (2 n - 1) pi / (2 L), c^2 = G J / (rho (I_y + I_z)). Axial modes lie above 1 kHz.
_MODE_START, _MODE_END, _MODE_Z = (0.2, 0.2), (0.8, 1.0), 0.5
_MODE_SECTION = {'area': 1e-3, 'second_moment_y': 3.333e-8, 'second_moment_z': 2.083e-7, 'torsion_constant': 1e-9}
_MODE_ELEMENTS = 40
_MODE_COUNT = 5
_SHAPE_TOLERANCE = 1e-4      # mode_shapes: axis displacement / tip displacement
_VOLUME_TOLERANCE = 1e-6     # mode_shapes: volume inside the drawn surface
_BETA_L = (1.8751040687119611, 4.6940911329739303, 7.8547574382376126)
_MODE_TOLERANCE = 1e-5


def _modes_specs():
    geometry = [_line('arm', *_MODE_START, *_MODE_END, z=_MODE_Z), _point('root', *_MODE_START, _MODE_Z)]
    features = [FeatureSpec('arm_member', 'member', ['arm'], {**_MODE_SECTION, 'n_elements': _MODE_ELEMENTS}),
                FeatureSpec('clamp', 'fixed', ['root']), FeatureSpec('modes', 'resonance_table'),
                FeatureSpec('shapes', 'mode_shapes')]
    return {'modes': _spec('frame inclined space cantilever natural frequencies', (1.2, 1.2, 1.0), 0.1, geometry,
                           features, StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _MODE_COUNT}),
                           settings={'rotary_inertia': False})}


def _check_modes(results_by_name):
    length = math.hypot(_MODE_END[0] - _MODE_START[0], _MODE_END[1] - _MODE_START[1])
    area = _MODE_SECTION['area']
    expected = []
    for inertia in (_MODE_SECTION['second_moment_y'], _MODE_SECTION['second_moment_z']):
        scale = math.sqrt(_YOUNGS * inertia / (_RHO * area)) / (2.0 * math.pi * length ** 2)
        expected += [beta ** 2 * scale for beta in _BETA_L]
    polar = _MODE_SECTION['second_moment_y'] + _MODE_SECTION['second_moment_z']
    speed_squared = _SHEAR * _MODE_SECTION['torsion_constant'] / (_RHO * polar)
    h = length / _MODE_ELEMENTS
    for n in range(1, 4):
        kh = (2 * n - 1) * math.pi / (2.0 * length) * h
        omega_squared = 6.0 * speed_squared / h ** 2 * (1.0 - math.cos(kh)) / (2.0 + math.cos(kh))
        expected.append(math.sqrt(omega_squared) / (2.0 * math.pi))
    expected = sorted(expected)[:_MODE_COUNT]
    rows = results_by_name['modes'].result(_PHYSICS, 'modes')['rows']
    if len(rows) < _MODE_COUNT:
        raise ValueError(f'expected {_MODE_COUNT} modes in the table, got {len(rows)}')
    measured = sorted(float(row[1]) for row in rows)[:_MODE_COUNT]
    errors = {f'f_{n}': abs(value / reference - 1.0)
              for n, (value, reference) in enumerate(zip(measured, expected), start=1)}
    tolerances = {name: _MODE_TOLERANCE for name in errors}
    shapes = results_by_name['modes'].result(_PHYSICS, 'shapes')   # mode 1: bending in the weak plane
    points, motion = tube_axis(shapes, int(np.argmin(shapes['frequency'])))
    s = np.linalg.norm(points - points[0], axis=1) / length
    errors['shape_1'] = float(np.abs(np.linalg.norm(motion, axis=1) - cantilever_shape(_BETA_L[0], s)).max())
    errors['drawn volume'] = abs(surface_volume(shapes) / (area * length) - 1.0)
    tolerances.update({'shape_1': _SHAPE_TOLERANCE, 'drawn volume': _VOLUME_TOLERANCE})
    return scaled_worst_result(errors, tolerances, frequency_expected=expected, frequency_measured=measured)


# ---- frame_euler_column: a vertical drawn member (4 m, 40 elements), pinned base, roller (held along x) at the top,
# F_y = -P at the top: load factors n^2 pi^2 E I / (L^2 P) of modes 1 and 2 (Hermite + consistent geometric stiffness).
_COLUMN_X, _COLUMN_Y0, _COLUMN_Y1 = 0.5, 0.25, 4.25
_COLUMN_SECTION = {'area': 1e-3, 'second_moment_z': 2e-7}
_COLUMN_ELEMENTS = 40
_COLUMN_FORCE = 1e3
_BUCKLING_TOLERANCE = 1e-5


def _buckling_specs():
    x, y0, y1 = _COLUMN_X, _COLUMN_Y0, _COLUMN_Y1
    geometry = [_line('column', x, y0, x, y1), _point('base', x, y0), _point('top', x, y1)]
    features = [FeatureSpec('column_member', 'member', ['column'],
                            {**_COLUMN_SECTION, 'n_elements': _COLUMN_ELEMENTS}),
                FeatureSpec('hinge', 'pinned', ['base']), FeatureSpec('guide', 'roller', ['top'], {'normal': 'x'}),
                FeatureSpec('push', 'nodal_load', ['top'], {'F_y': -_COLUMN_FORCE}),
                FeatureSpec('loads', 'buckling_table')]
    return {'column': _spec('frame pinned column Euler buckling', (1.0, 4.5), 0.25, geometry, features,
                            StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 2}))}


def _check_buckling(results_by_name):
    length = _COLUMN_Y1 - _COLUMN_Y0
    euler = math.pi ** 2 * _YOUNGS * _COLUMN_SECTION['second_moment_z'] / (length ** 2 * _COLUMN_FORCE)
    rows = results_by_name['column'].result(_PHYSICS, 'loads')['rows']
    if len(rows) < 2:
        raise ValueError(f'expected 2 buckling modes, got {len(rows)}')
    measured = [float(row[1]) for row in rows[:2]]
    expected = [euler, 4.0 * euler]
    errors = {f'lambda_{n}': abs(value / reference - 1.0)
              for n, (value, reference) in enumerate(zip(measured, expected), start=1)}
    return scaled_worst_result(errors, {name: _BUCKLING_TOLERANCE for name in errors}, load_factor_expected=expected,
                               load_factor_measured=measured)


FRAME_CASES = (
    SelfTestCase(
        name='frame_portal_sway',
        label='Frame: sway of a fixed-base portal frame (slope-deflection)',
        description=('A steel portal frame (fixed bases, columns and girder with different I, axially rigid) under a '
                     'horizontal corner force: sway, corner rotation, base moments and shears against the '
                     f'slope-deflection solution, within {_PORTAL_TOLERANCE:g}. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_portal_specs, check=_check_portal),
    SelfTestCase(
        name='frame_cantilever_3d',
        label='Frame: 3D cantilever under torsion, biaxial bending and tension',
        description=('A space-frame cantilever (I_y != I_z) with a tip force (F_x, F_y, F_z) and torque: tip '
                     'displacements and rotations against F L / E A, P L^3 / 3 E I, P L^2 / 2 E I and T L / G J, and '
                     f'the root reactions, within {_CANTILEVER_TOLERANCE:g}. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_cantilever_specs, check=_check_cantilever),
    SelfTestCase(
        name='frame_truss_joints',
        label='Frame: triangle truss against the method of joints',
        description=('A three-bar truss (pinned and roller supports, an inclined apex load): bar forces at both ends '
                     f'and the reactions against the method of joints, within {_TRUSS_TOLERANCE:g}. measured = error '
                     'in tolerance units, tolerance 1.'),
        specs=_truss_specs, check=_check_truss),
    SelfTestCase(
        name='frame_continuous_beam',
        label='Frame: two-span continuous beam on an interior support',
        description=('One member over three supports (the middle one an interior point) under a uniform member load '
                     'given by member group: reactions 3 q L / 8, 5 q L / 4, 3 q L / 8, within '
                     f'{_DECK_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_continuous_specs, check=_check_continuous),
    SelfTestCase(
        name='frame_modes_3d',
        label='Frame: natural frequencies of an inclined space cantilever',
        description=('A steel cantilever along an inclined line of a 3D model (40 elements, rotary inertia off): the '
                     'five lowest frequencies against the bending frequencies of both planes and the discrete torsion '
                     f'frequencies, within {_MODE_TOLERANCE:g}; the mode_shapes surface: mode 1 against the exact '
                     f'cantilever shape, within {_SHAPE_TOLERANCE:g} of the tip displacement, and its enclosed volume '
                     'A L. measured = error in tolerance units, tolerance 1.'),
        specs=_modes_specs, check=_check_modes),
    SelfTestCase(
        name='frame_euler_column',
        label='Frame: Euler buckling of a pinned column',
        description=('A pinned-roller steel column drawn as a vertical member, compressed by a top force '
                     '(linear_buckling): load factors of modes 1 and 2 against n^2 pi^2 E I / (L^2 P), within '
                     f'{_BUCKLING_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_buckling_specs, check=_check_buckling),
)
