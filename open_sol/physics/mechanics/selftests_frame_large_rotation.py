"""Self-tests of large rotations of frames (definition_frame registers them): cantilevers rolled up by an end moment and
by a temperature gradient, the elastica under a tip force, a shallow two-bar truss below and beyond its limit point, a
column beyond buckling, the 45 degree bend in space, and the tangent against differences of the internal forces."""
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_YOUNGS, _ALPHA = float32_value(200e9), float32_value(1.2e-5)   # the float32 MaterialGrid
_LENGTH = 1.0
_AREA, _INERTIA = 1e-3, 1e-9                    # slender: the elastica's stretch P / (E A) is 1e-5
_RIGIDITY = _YOUNGS * _INERTIA
_SECTION = {'area': _AREA, 'second_moment_y': 3e-9, 'second_moment_z': _INERTIA, 'torsion_constant': 2e-9}


def _spec(title, domain, dx, features, geometry, settings=None, material=None):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties=material or {
            'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.25, 'alpha': _ALPHA}, selection=['all'])],
        physics=[PhysicsSpec('frame', 'frame', settings={'large_rotation': True, **(settings or {})}, features=[
            *features, FeatureSpec('forces', 'member_forces'), FeatureSpec('shape', 'frame_shape')])],
        meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY))


def _point(name, position):
    return GeometrySpec(name, 'point', dict(zip('xyz', position)))


def _cantilever(title, features, n_elements, settings=None):
    """Plane cantilever of length 1 along x, clamped at 'root'."""
    root, tip = (0.25, 0.5), (0.25 + _LENGTH, 0.5)
    return _spec(title, DomainSpec(size_x=1.5, size_y=1.0), 0.25, [
        FeatureSpec('member', 'member', ['line'], {**_SECTION, 'n_elements': n_elements}),
        FeatureSpec('root', 'fixed', ['root']), *features], [_point('root', root), _point('tip', tip), GeometrySpec(
            'line', 'line', {'x0': root[0], 'y0': root[1], 'x1': tip[0], 'y1': tip[1]})], settings)


def _node(results, position) -> np.ndarray:
    """(6,) displacement of the node at an undeformed position."""
    shape = results.result('frame', 'shape')
    nodes = np.asarray(shape['nodes'])
    target = np.zeros(3)
    target[:len(position)] = position
    return np.asarray(shape['displacement'])[int(np.argmin(np.linalg.norm(nodes - target, axis=1)))]


# ---- frame_large_rotation_plane
# 'roll': the end moment 2 pi E I / L closes the cantilever to a circle: tip on the root, turned by 2 pi, M constant.
# 'warm': temperature change with a gradient: stress-free, an arc of the length L (1 + alpha dT) turned by phi = -alpha
#   g L = -1.2 rad at its end. newton_tolerance counts against all loads, here the axial force E A alpha dT that hides
#   the bending: 1e-10.
# 'elastica': tip force P across, P L^2 / (E I) = 10: with p = sqrt((1 + sin theta) / 2), theta the slope of the tip,
#   sin phi_1 = 1 / (p sqrt 2): sqrt(10) = K(p) - F(phi_1, p), deflection / L = 1 - 2 (E(p) - E(phi_1, p)) / sqrt(10),
#   tip abscissa / L = 2 p cos phi_1 / sqrt(10) (the axis unstretched: P / (E A) = 1e-5 of the length at most).
# 'weight': a uniform load of q L^3 / (E I) = 8 across: root force -q L, root moment that of the load on the deformed
#   axis: per element of length h, q h (x_1 + x_2) / 2 less the bow h^2 / 12 (t_1 - t_2) sin(slope) q between its ends.
# 'toggle': two bars of length l_0 from supports 2 a apart to an apex h_0 above them, truss bars and beside them beams
#   of four elements pinned at every end: lowered by w at the force P = 2 E A (l_0 - l) h / (l_0 l), h = h_0 - w, l^2 =
#   a^2 + h^2. In the check: 1.2 x the largest P is refused at the limit point, a straight column under 1.2 N_cr as
#   unstable.
_ROLL_ELEMENTS, _FINE_ELEMENTS = 16, 32
_GRADIENT = 1e5                                  # K/m: alpha g L = 1.2
_ELASTICA, _WEIGHT = 10.0, 8.0
_HALF_SPAN, _RISE, _LOWERED = 1.0, 0.1, 0.03     # m


def _toggle_force(lowered) -> float:
    height = _RISE - lowered
    rest, length = math.hypot(_HALF_SPAN, _RISE), math.hypot(_HALF_SPAN, height)
    return 2.0 * _YOUNGS * _AREA * (rest - length) / rest * height / length


def _toggle_spec(force):
    features, geometry = [], []
    for kind, base, options in (('truss', 0.25, {}), ('beam', 0.75, {
            'second_moment_z': 1e-6, 'release_start': 'pinned', 'release_end': 'pinned', 'n_elements': 4})):
        points = {f'{kind}_{name}': (0.25 + x, base + y) for name, x, y in (
            ('a', 0.0, 0.0), ('b', 2.0 * _HALF_SPAN, 0.0), ('top', _HALF_SPAN, _RISE))}
        a, b, top = points.values()
        geometry += [_point(name, position) for name, position in points.items()]
        geometry += [GeometrySpec(f'{kind}_{side}', 'line', {'x0': foot[0], 'y0': foot[1], 'x1': top[0], 'y1': top[1]})
                     for side, foot in (('left', a), ('right', b))]
        features += [FeatureSpec(f'{kind}_bars', 'member', [f'{kind}_left', f'{kind}_right'],
                                 {**_SECTION, 'kind': kind, **options}),
                     FeatureSpec(f'{kind}_feet', 'pinned', [f'{kind}_a', f'{kind}_b']),
                     FeatureSpec(f'{kind}_push', 'nodal_load', [f'{kind}_top'], {'F_y': -force})]
    return _spec('shallow two-bar trusses', DomainSpec(size_x=2.5, size_y=1.25), 0.25, features, geometry)


def _plane_specs():
    roll = _cantilever('cantilever rolled to a circle', [FeatureSpec(
        'moment', 'nodal_load', ['tip'], {'M_z': 2.0 * math.pi * _RIGIDITY / _LENGTH})], _ROLL_ELEMENTS,
        {'load_steps': 8})
    warm = _cantilever('cantilever curled by a temperature gradient', [FeatureSpec('hot', 'thermal_load', [], {
        'temperature_change': 100.0, 'temperature_gradient_y': _GRADIENT})], _ROLL_ELEMENTS,
        {'newton_tolerance': 1e-10})
    elastica = _cantilever('elastica under a tip force', [FeatureSpec(
        'push', 'nodal_load', ['tip'], {'F_y': _ELASTICA * _RIGIDITY / _LENGTH ** 2})], _FINE_ELEMENTS)
    weight = _cantilever('largely bent cantilever under a uniform load', [FeatureSpec(
        'weight', 'member_load', params={'q_y': -_WEIGHT * _RIGIDITY / _LENGTH ** 3})], _ROLL_ELEMENTS)
    return {'roll': roll, 'warm': warm, 'elastica': elastica, 'weight': weight,
            'toggle': _toggle_spec(_toggle_force(_LOWERED))}


def _refusal(spec) -> str:
    """The message of the static solve of a built model ('' when it goes through)."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        session.runner.physics['frame'].step(0.0, math.inf)
    except ValueError as exc:
        return str(exc)
    finally:
        session.close()
    return ''


def _elastica() -> tuple:
    """(tip abscissa, deflection) / L and slope of the tip."""
    from scipy.optimize import brentq
    from scipy.special import ellipe, ellipeinc, ellipk, ellipkinc
    root = math.sqrt(_ELASTICA)

    def first(p):
        return math.asin(1.0 / (p * math.sqrt(2.0)))
    p = brentq(lambda p: ellipk(p * p) - ellipkinc(first(p), p * p) - root, math.sqrt(0.5) * (1 + 1e-12), 1 - 1e-12,
               xtol=1e-15)
    return (2.0 * p * math.cos(first(p)) / root,
            1.0 - 2.0 * (ellipe(p * p) - ellipeinc(first(p), p * p)) / root, math.asin(2.0 * p * p - 1.0))


def _check_plane(results_by_name):
    errors, details, tolerances = {}, {}, {}

    def compare(name, measured, expected, tolerance, scale=None):
        errors[name] = abs(measured - expected) / abs(expected if scale is None else scale)
        details[name], tolerances[name] = (float(measured), float(expected)), tolerance

    tip = (0.25 + _LENGTH, 0.5)
    moved = _node(results_by_name['roll'], tip)
    compare('roll u_x', moved[0], -_LENGTH, 1e-5)
    compare('roll u_y', moved[1], 0.0, 1e-5, _LENGTH)
    compare('roll rotation', moved[5], 2.0 * math.pi, 1e-5)
    compare('roll root moment', results_by_name['roll'].result('frame', 'root')['M_z'],
            -2.0 * math.pi * _RIGIDITY / _LENGTH, 1e-5)
    forces = results_by_name['roll'].result('frame', 'forces')
    column = forces['columns'].index('bending_moment_z')
    worst = max((row[column] for row in forces['rows']), key=lambda value: abs(value - 2.0 * math.pi * _RIGIDITY))
    compare('roll M', worst, 2.0 * math.pi * _RIGIDITY / _LENGTH, 1e-5)

    moved = _node(results_by_name['warm'], tip)
    phi, length = -_ALPHA * _GRADIENT * _LENGTH, _LENGTH * (1.0 + _ALPHA * 100.0)
    compare('warm u_x', moved[0], length * math.sin(phi) / phi - _LENGTH, 1e-5)
    compare('warm u_y', moved[1], length * (1.0 - math.cos(phi)) / phi, 1e-5)
    compare('warm rotation', moved[5], phi, 1e-5)

    moved = _node(results_by_name['elastica'], tip)
    abscissa, deflection, slope = _elastica()
    compare('elastica u_x', moved[0], (abscissa - 1.0) * _LENGTH, 5e-5)
    compare('elastica u_y', moved[1], deflection * _LENGTH, 5e-5)
    compare('elastica slope', moved[5], slope, 5e-5)

    weight = results_by_name['weight']
    shape, root = weight.result('frame', 'shape'), weight.result('frame', 'root')
    places = np.asarray(shape['nodes']) + np.asarray(shape['displacement'])[:, :3]
    segments, h, q = np.asarray(shape['segments']), _LENGTH / _ROLL_ELEMENTS, -_WEIGHT * _RIGIDITY / _LENGTH ** 3
    start, end = places[segments[:, 0]], places[segments[:, 1]]
    slopes = np.arctan2(end[:, 1] - start[:, 1], end[:, 0] - start[:, 0])
    angles = np.asarray(shape['displacement'])[segments, 5]
    lever = h * (0.5 * (start[:, 0] + end[:, 0]) - 0.25) - np.sin(slopes) * h * h / 12.0 * (angles[:, 0] - angles[:, 1])
    compare('weight root force', root['F_y'], -q * _LENGTH, 1e-5)
    compare('weight root moment', root['M_z'], -q * float(lever.sum()), 1e-5)

    toggle = results_by_name['toggle']
    for kind, base in (('truss', 0.25), ('beam', 0.75)):
        moved = _node(toggle, (0.25 + _HALF_SPAN, base + _RISE))
        compare(f'toggle {kind} u_y', moved[1], -_LOWERED, 1e-5)
    largest = max(_toggle_force(_RISE * k / 1000.0) for k in range(1000))
    column = _cantilever('column beyond buckling', [FeatureSpec('push', 'nodal_load', ['tip'], {
        'F_x': -1.2 * math.pi ** 2 * _RIGIDITY / (4.0 * _LENGTH ** 2)})], 4)
    for name, spec, text in (('limit point refused', _toggle_spec(1.2 * largest), 'limit point'),
                             ('buckled column refused', column, 'equilibrium is unstable (1 motion')):
        details[name] = _refusal(spec)
        errors[name], tolerances[name] = (0.0 if text in details[name] else math.inf), 1e-5
    return scaled_worst_result(errors, tolerances, values=details)


# ---- frame_large_rotation_space
# 'bend': K. J. Bathe, S. Bolourchi, Int. J. Numer. Methods Eng. 14 (1979) 961: a cantilever bent to a 45 degree arc of
#   radius 100 in the x-y plane (unit square section, E = 1e7, nu = 0), force 600 along z at its end, here eight
#   straight elements. Tip published there: (15.9, 47.2, 53.4); J. C. Simo, L. Vu-Quoc, Comput. Methods Appl. Mech.
#   Eng. 58 (1986) 79, with G J = E I: (15.79, 47.23, 53.37), the reference here (published results scatter by about
#   1 %).
# 'oblique': the elastica's force on a cantilever along (2, 1, 2) / 3, across it along its local y: the tip moves in
#   that plane as in frame_large_rotation_plane, turned about local z.
# Tangent, in the check: a clamped member, a rigidly joined one and a truss bar with springs, in space and in the plane
#   (there with a pinned end), under member and thermal loads: central differences of the internal forces along every
#   unknown, at a state turned by 1.3 rad and further distorted. The plane one is symmetric (its loads have a
#   potential).
_RADIUS, _BEND_FORCE = 100.0, 600.0
_BEND_TIP = (15.79, 47.23, 53.37)
_AXES = np.array([[2.0, 1.0, 2.0], [-1.0, -2.0, 2.0], [2.0, -2.0, -1.0]]) / 3.0   # e1, e2, e3 of 'oblique'
_ORIGIN = np.array([0.1, 0.2, 0.1])


def _space_specs():
    angles = np.linspace(0.0, 0.25 * math.pi, 9)
    arc = [(_RADIUS * (1.0 - math.cos(angle)), _RADIUS * math.sin(angle), 0.0) for angle in angles]
    bend = _spec('45 degree bend', DomainSpec(40.0, 80.0, size_z=20.0), 10.0, [
        FeatureSpec('arc', 'member_table', params={
            'members': [[*a, *b] for a, b in zip(arc[:-1], arc[1:])], 'area': 1.0, 'second_moment_y': 1.0 / 12.0,
            'second_moment_z': 1.0 / 12.0, 'torsion_constant': 1.0 / 6.0}),
        FeatureSpec('root', 'fixed', ['root']),
        FeatureSpec('lift', 'nodal_load', ['tip'], {'F_z': _BEND_FORCE})],
        [_point('root', arc[0]), _point('tip', arc[-1])], {'load_steps': 4},
        {'youngs_modulus': 1e7, 'poisson_ratio': 0.0})
    tip = _ORIGIN + _LENGTH * _AXES[0]
    force = _ELASTICA * _RIGIDITY / _LENGTH ** 2 * _AXES[1]
    oblique = _spec('oblique elastica', DomainSpec(1.0, 1.0, size_z=1.0), 0.25, [
        FeatureSpec('member', 'member_table', params={
            **_SECTION, 'members': [[*_ORIGIN, *tip]], 'n_elements': _FINE_ELEMENTS,
            **{f'reference_{name}': value for name, value in zip('xyz', _AXES[1])}}),
        FeatureSpec('root', 'fixed', ['root']),
        FeatureSpec('push', 'nodal_load', ['tip'], dict(zip(('F_x', 'F_y', 'F_z'), force.tolist())))],
        [_point('root', _ORIGIN.tolist()), _point('tip', tip.tolist())])
    return {'bend': bend, 'oblique': oblique}


def _joined_spec(space):
    """The frame of the tangent check."""
    places = {'a': (0.1, 0.1, 0.1), 'b': (0.8, 0.3, 0.5), 'c': (0.6, 0.9, 0.7), 'd': (0.1, 0.7, 0.3)}
    if not space:
        places = {name: (*place[:2], 0.0) for name, place in places.items()}
    common = {**_SECTION, 'second_moment_z': 4e-7, 'second_moment_y': 3e-7, 'torsion_constant': 2e-7, 'area': 1e-4}
    springs = {'k_x': 3e5, 'k_y': 2e5, 'k_rotation_z': 6e4}
    loads = {'q_x': 2e4, 'q_y': -5e4}
    if space:
        springs, loads = {**springs, 'k_rotation_x': 9e4, 'k_rotation_y': 2e4}, {**loads, 'q_z': 3e4}
    return _spec('joined members', DomainSpec(1.0, 1.0, size_z=1.0) if space else DomainSpec(1.0, 1.0), 0.25, [
        FeatureSpec('post', 'member_table', params={**common, 'members': [[*places['a'], *places['b']]],
                                                    'n_elements': 2}),
        FeatureSpec('beam', 'member_table', params={**common, 'members': [[*places['b'], *places['c']]],
                                                    'release_start': 'rigid' if space else 'pinned'}),
        FeatureSpec('bar', 'member_table', params={**common, 'members': [[*places['d'], *places['c']]],
                                                   'kind': 'truss'}),
        FeatureSpec('clamp', 'fixed', ['a']), FeatureSpec('foot', 'pinned', ['d']),
        FeatureSpec('spring', 'spring_support', ['c'], springs), FeatureSpec('push', 'member_load', params=loads),
        FeatureSpec('stop', 'stop', ['c'], {'gap': 0.05, 'stiffness': 4e5, 'direction_x': -1.0, 'direction_y': -0.5,
                                            'smoothing_travel': 2.0}),
        FeatureSpec('link', 'force_travel_spring', ['d', 'b'], {
            'between': 'nodes', 'curve': [[-3.0, -4e5], [0.0, 0.0], [0.4, 2e5], [3.0, 3e5]]}),
        FeatureSpec('hot', 'thermal_load', params={'temperature_change': 300.0, 'temperature_gradient_y': 2e4})],
        [_point(name, place if space else place[:2]) for name, place in places.items()])


def _tangent_errors(space) -> tuple:
    """(largest error of the scaled tangent columns against differences, largest scaled asymmetry) over the scaled
    tangent's largest entry."""
    from ...model.builder import build
    session = build(_joined_spec(space), log=lambda level, message: None)
    try:
        frame = session.runner.physics['frame']
        solver, loads = frame._large, frame._external(0.0)[1]
        spin = np.array([0.6, -0.9, 0.7]) if space else np.array([0.0, 0.0, 1.3])
        from .frame_large_rotation import rotation_matrix
        rng = np.random.default_rng(3)
        turned = frame.node_xyz @ rotation_matrix(spin).T - frame.node_xyz
        rigid = np.concatenate([turned, np.broadcast_to(spin, turned.shape)], axis=1)[:, list(frame.components)]
        u = np.concatenate([rigid.reshape(-1), np.full(solver.n_dofs - frame.n_dofs, spin[2])])
        kick = 0.03 * rng.standard_normal(solver.n_dofs)
        kick[:frame.n_dofs].reshape(-1, frame.per_node)[:, 3 if space else 2:] *= 5.0
        u = solver._moved(u, kick)
        solver.scale = np.where(solver.scale > 0.0, solver.scale, 1.0)
        tangent = solver.scale[:, None] * solver.tangent(u, loads).toarray() * solver.scale
        numeric = np.empty_like(tangent)
        for column in range(solver.n_dofs):
            step = np.zeros(solver.n_dofs)
            step[column] = 1e-5
            sides = [solver.internal_forces(solver._moved(u, sign * step), loads) for sign in (1.0, -1.0)]
            numeric[:, column] = solver.scale * (sides[0] - sides[1]) / 2e-5 * solver.scale[column]
        size = float(np.abs(tangent).max())
        return float(np.abs(tangent - numeric).max()) / size, float(np.abs(tangent - tangent.T).max()) / size
    finally:
        session.close()


def _check_space(results_by_name):
    errors, details, tolerances = {}, {}, {}
    arc_end = (_RADIUS * (1.0 - math.sqrt(0.5)), _RADIUS * math.sqrt(0.5), 0.0)
    place = np.array(arc_end) + _node(results_by_name['bend'], arc_end)[:3]
    for name, value, expected in zip('xyz', place, _BEND_TIP):
        errors[f'bend tip {name}'] = abs(value - expected) / _RADIUS
        details[f'bend tip {name}'], tolerances[f'bend tip {name}'] = (float(value), expected), 5e-3
    moved = _node(results_by_name['oblique'], _ORIGIN + _LENGTH * _AXES[0])
    abscissa, deflection, slope = _elastica()
    expected = np.concatenate([(abscissa - 1.0) * _LENGTH * _AXES[0] + deflection * _LENGTH * _AXES[1],
                               slope * _AXES[2]])
    for name, part in (('displacement', slice(0, 3)), ('rotation', slice(3, 6))):
        errors[f'oblique {name}'] = float(np.linalg.norm(moved[part] - expected[part]) / np.linalg.norm(expected[part]))
        details[f'oblique {name}'] = (moved[part].tolist(), expected[part].tolist())
        tolerances[f'oblique {name}'] = 5e-5
    for name, space in (('space', True), ('plane', False)):
        errors[f'{name} tangent'], asymmetry = _tangent_errors(space)
        tolerances[f'{name} tangent'] = 1e-7
        details[f'{name} asymmetry'] = asymmetry
    errors['plane asymmetry'], tolerances['plane asymmetry'] = details['plane asymmetry'], 1e-12
    return scaled_worst_result(errors, tolerances, values=details)


FRAME_LARGE_ROTATION_CASES = (
    SelfTestCase(
        name='frame_large_rotation_plane',
        label='Frame: large rotations in the plane',
        description=('A cantilever rolled to a full circle by an end moment and curled by a temperature gradient, the '
                     'elastica (elliptic integrals), the root moment of a uniform load on the bent axis, a shallow '
                     'two-bar truss (truss bars and pinned beams) with its refusal beyond the limit point, and the '
                     'refusal of a straight column beyond buckling. measured = error in tolerance units, tolerance '
                     '1.'),
        specs=_plane_specs, check=_check_plane),
    SelfTestCase(
        name='frame_large_rotation_space',
        label='Frame: large rotations in space',
        description=('The 45 degree bend (tip position of Simo and Vu-Quoc 1986 within 0.5 % of the radius), the '
                     'elastica on an oblique cantilever, and the tangent of a joined frame with a stop and a '
                     'force-travel spring against central differences in space and in the plane. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_space_specs, check=_check_space),
)
