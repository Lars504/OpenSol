"""Self-tests of rigid connectors (definition.py, definition3d.py register them): a bar with a rigid end under force and
moment against beam theory, the reactions of the same motion prescribed, a mass on the end under acceleration and in
vibration; a free rigid body with an added mass driven at one frequency against Newton and Euler; the refusals."""
import copy
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, max_relative_error, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS, _TIP = 'structure', 'tip'
_UM = 1e-6
_LENGTH, _DEPTH, _HEIGHT = 4.0 * _UM, 1.0 * _UM, 2.0 * _UM     # bar along x; 2D: height along y, thickness _DEPTH
_YOUNGS, _DENSITY = 100e9, 2000.0
_EXACT_TOLERANCE = 1e-6      # discrete solutions that are exact: float32 material values, round-off of the solves


def _connector(selection=('x_hi',), **params):
    return FeatureSpec(_TIP, 'rigid_connector', list(selection), params)


def _bar(three_d, features, study=None, held=True, **settings):
    """The bar (nu = 0, P2) with its x_lo end fixed."""
    size = ({'size_x': _LENGTH, 'size_y': _DEPTH, 'size_z': _HEIGHT} if three_d
            else {'size_x': _LENGTH, 'size_y': _HEIGHT})
    base = {'discretization': 'quadratic'}
    if not three_d:
        base.update(out_of_plane='plane_stress', thickness=_DEPTH)
    support = [FeatureSpec('root', 'fixed', ['x_lo'])] if held else []
    corners = {'x0': 0.0, 'x1': _LENGTH, 'y0': 0.0, 'y1': _DEPTH if three_d else _HEIGHT}
    if three_d:
        corners.update(z0=0.0, z1=_HEIGHT)
    return ModelSpec(
        title='Self-test: bar with a rigid end', domain=DomainSpec(**size),
        geometry=[GeometrySpec('bar', 'box' if three_d else 'rectangle', corners)],
        materials=[MaterialSpec('bar_material', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0,
                                                            'rho': _DENSITY}, selection=['bar'])],
        physics=[PhysicsSpec(_PHYSICS, 'solid_mechanics_3d' if three_d else 'solid_mechanics',
                             settings={**base, **settings}, features=support + features)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=_UM,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


# ---- rigid_connector_bar, _bar_3d: with nu = 0 tension and bending of a clamped bar keep plane sections and a uniform
# moment, u_x linear, deflection quadratic along the bar: exact in P2, rigid end included
_OFFSET = 0.75 * _UM           # reference point above the middle of the end face (along y; 3D: z)
_FORCE, _MOMENT, _SIDE_MOMENT = 2e-3, 3e-9, 1e-9       # [N], [N m]; the second moment 3D only
_ACCELERATION, _MASS = 1e6, 5e-13                      # [m/s^2], [kg]


def _loads(three_d):
    return ({'force_x': _FORCE, 'moment_y': _MOMENT, 'moment_z': _SIDE_MOMENT} if three_d
            else {'force_x': _FORCE, 'moment_z': _MOMENT})


def _bar_motion(three_d):
    """{motion name: value} of the reference point under _loads (beam theory)."""
    youngs, area = float32_value(_YOUNGS), _DEPTH * _HEIGHT
    stretch = _FORCE * _LENGTH / (youngs * area)
    inertia = _DEPTH * _HEIGHT ** 3 / 12.0
    if not three_d:   # u_x = -rotation_z (y - middle): the force at the offset turns the end the other way
        turn = (_MOMENT - _FORCE * _OFFSET) * _LENGTH / (youngs * inertia)
        return {'u_x': stretch - turn * _OFFSET, 'u_y': 0.5 * turn * _LENGTH, 'rotation_z': turn}
    turn = (_MOMENT + _FORCE * _OFFSET) * _LENGTH / (youngs * inertia)      # u_x = rotation_y (z - middle)
    side = _SIDE_MOMENT * _LENGTH / (youngs * _HEIGHT * _DEPTH ** 3 / 12.0)
    return {'u_x': stretch + turn * _OFFSET, 'u_y': 0.5 * side * _LENGTH, 'u_z': -0.5 * turn * _LENGTH,
            'rotation_x': 0.0, 'rotation_y': turn, 'rotation_z': side}


def _bar_specs(three_d):
    from .rigid_connector import motion_names
    dimensions = 3 if three_d else 2
    reference = {f"reference_{'z' if three_d else 'y'}": 0.5 * _HEIGHT + _OFFSET}
    guided = {name: 0.0 for name in motion_names(dimensions) if name != 'u_x'}
    modes = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    return {
        'loaded': _bar(three_d, [_connector(**reference, **_loads(three_d))]),
        'prescribed': _bar(three_d, [_connector(**reference, **_bar_motion(three_d))]),
        'accelerated': _bar(three_d, [_connector(mass=_MASS, **guided), FeatureSpec('push', 'acceleration_load', [], {
            'a_x': _ACCELERATION, 'a_y': 0.0, **({'a_z': 0.0} if three_d else {})})]),
        'vibrating': _bar(three_d, [_connector(mass=_MASS, **guided), FeatureSpec('modes', 'resonance_table')],
                          study=modes)}


def _scaled(values, expected, dimensions, length):
    """Largest error of displacements (forces) and rotations (moments) at one scale: rotations x (moments /) length."""
    weights = np.array([1.0] * dimensions + [length] * (len(expected) - dimensions))
    return max_relative_error(np.array(values) * weights, np.array(expected) * weights)


def _check_bar(three_d):
    from .rigid_connector import load_names, motion_names
    dimensions = 3 if three_d else 2

    def check(results_by_name):
        checks = SubChecks()
        motion, loads = _bar_motion(three_d), _loads(three_d)
        names, forces = motion_names(dimensions), load_names(dimensions)
        table = results_by_name['loaded'].result(_PHYSICS, _TIP)
        checks.add_error('motion under force and moment', _scaled(
            [table[f'connector_{name}'] for name in names], [motion[name] for name in names], dimensions, _LENGTH),
            _EXACT_TOLERANCE)
        table = results_by_name['prescribed'].result(_PHYSICS, _TIP)
        checks.add_error('reactions of the prescribed motion', _scaled(
            [table[f'reaction_{name}'] for name in forces], [loads.get(name, 0.0) for name in forces], dimensions,
            1.0 / _LENGTH), _EXACT_TOLERANCE)
        # a mass on a bar: tension m a at the end plus the bar's own, then the vibration beta tan(beta) = bar / mass
        youngs, bar = float32_value(_YOUNGS), float32_value(_DENSITY) * _LENGTH * _DEPTH * _HEIGHT
        stiffness = youngs * _DEPTH * _HEIGHT / _LENGTH
        table = results_by_name['accelerated'].result(_PHYSICS, _TIP)
        checks.add_relative('mass under acceleration', table['connector_u_x'],
                            -(_MASS + 0.5 * bar) * _ACCELERATION / stiffness, _EXACT_TOLERANCE)
        beta = math.sqrt(bar / _MASS)
        for _ in range(60):
            beta = math.sqrt(bar / _MASS * beta / math.tan(beta))
        expected = beta * math.sqrt(stiffness / bar) / (2.0 * math.pi)
        checks.add_relative('mass on the bar: frequency', results_by_name['vibrating'].result(
            _PHYSICS, 'modes')['rows'][0][1], expected, _EXACT_TOLERANCE)
        shown = results_by_name['vibrating'].result(_PHYSICS, _TIP)
        checks.add_relative('shown mode moves the end by 1 m', abs(shown['connector_u_x']), 1.0, _EXACT_TOLERANCE)
        return checks.result()
    return check


# ---- rigid_connector_free_body: the whole bar in one connector is a rigid body: -w^2 M z = F with the 6 x 6 mass of
# the block and the added body about the reference point
_FREQUENCY = 1e7
_REFERENCE = np.array([1.0, 0.2, 1.7]) * _UM
_CENTRE, _INERTIA = np.array([3.0, 1.5, -1.0]) * _UM, np.array([2.0, 3.0, 4.0]) * 1e-26
_BODY_LOADS = {'force_x': 1e-3, 'force_y': -2e-3, 'force_z': 5e-4, 'moment_x': 1e-9, 'moment_y': 2e-9,
               'moment_z': -3e-9}
_DRIVE = 1e-9


def _body_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_FREQUENCY]})
    body = {'part': 'body', 'mass': 1e-14, **{f'reference_{axis}': value for axis, value in zip('xyz', _REFERENCE)},
            **{f'mass_centre_{axis}': value for axis, value in zip('xyz', _CENTRE)},
            **{f'inertia_{axis}': value for axis, value in zip('xyz', _INERTIA)}, **_BODY_LOADS}
    driven = {**body, 'u_z': _DRIVE, 'force_z': 0.0}
    return {name: _bar(True, [_connector(['bar'], **params)], study=study, held=False)
            for name, params in (('free', body), ('driven', driven))}


def _rigid_mass(mass, centre, inertia):
    """(6, 6) mass of a body about _REFERENCE: principal moments `inertia` about its centre."""
    x, y, z = centre - _REFERENCE
    arm = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])       # arm @ v = r x v
    return np.block([[mass * np.eye(3), -mass * arm], [mass * arm, np.diag(inertia) - mass * arm @ arm]])


def _check_body(results_by_name):
    from .rigid_connector import load_names, motion_names
    checks = SubChecks()
    names, forces = motion_names(3), load_names(3)
    sides = np.array([_LENGTH, _DEPTH, _HEIGHT])
    block = float32_value(_DENSITY) * float(np.prod(sides))
    moments = block / 12.0 * (np.sum(sides ** 2) - sides ** 2)
    impedance = -(2.0 * math.pi * _FREQUENCY) ** 2 * (_rigid_mass(block, 0.5 * sides, moments)
                                                      + _rigid_mass(1e-14, _CENTRE, _INERTIA))
    loads = np.array([_BODY_LOADS[name] for name in forces])

    def row(name):
        table = results_by_name[name].result(_PHYSICS, _TIP)
        values = dict(zip(table['columns'], table['rows'][0]))
        return np.array([values[f'{motion}_re'] + 1j * values[f'{motion}_im'] for motion in names]), values
    checks.add_error('free body: motion', _scaled(row('free')[0], np.linalg.solve(impedance, loads), 3, _LENGTH),
                     _EXACT_TOLERANCE)
    free = np.arange(6) != 2
    expected = np.zeros(6)
    expected[2] = _DRIVE
    expected[free] = np.linalg.solve(impedance[np.ix_(free, free)], loads[free] - impedance[free, 2] * _DRIVE)
    motion, values = row('driven')
    checks.add_error('driven body: motion', _scaled(motion, expected, 3, _LENGTH), _EXACT_TOLERANCE)
    checks.add_relative('driven body: reaction', values['reaction_force_z_re'], float(impedance[2] @ expected),
                        _EXACT_TOLERANCE)
    return checks.result()


# ---- rigid_connector_rules: validation and the placement on the nodes
def _rules():
    """{name: (spec, words of the expected error or None)}."""
    base = _bar(False, [_connector(moment_z=_MOMENT)])

    def changed(*features, study=None, params=None, **settings):
        spec = copy.deepcopy(base)
        spec.physics[0].features += features
        spec.physics[0].settings.update(settings)
        if params is not None:
            spec.physics[0].features[1].params.update(params)
        if study is not None:
            spec.study = study
        return spec
    alone = changed(params={'moment_z': 0.0, 'u_x': 0.0, 'u_y': 0.0, 'rotation_z': 1e-4})
    del alone.physics[0].features[0]
    loose = changed()
    del loose.physics[0].features[0]
    return {
        'the model itself': (changed(), None),
        'held by the connector alone': (alone, None),
        'held by nothing': (loose, 'needs supports'),
        'moment on a prescribed rotation': (changed(params={'rotation_z': 0.0}), 'moment_z acts on the prescribed'),
        'support on the same face': (changed(FeatureSpec('hold', 'fixed', ['x_hi'])), 'holds or moves too'),
        'second connector there': (changed(FeatureSpec('other', 'rigid_connector', ['x_hi'], {'u_x': 0.0})),
                                   'holds or moves too'),
        'stress_stiffening': (changed(stress_stiffening=True), 'not available with stress_stiffening'),
        'axisymmetric': (changed(geometry='axisymmetric', out_of_plane='plane_strain'),
                         'an axisymmetric geometry'),
        'dynamics': (changed(study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 1e-6}),
                             time_integration='newmark'), 'time_integration newmark'),
        'modal sweep': (changed(study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={
            'frequencies': [1e6], 'sweep_method': 'modal'})), "sweep_method 'modal'")}


def _check_rules(_):
    from .rigid_connector import RigidConnector, attach_connectors
    from ...model.validate import validate
    checks = SubChecks()
    for name, (spec, phrase) in _rules().items():
        found = [issue.message for issue in validate(spec) if issue.level == 'error']
        if phrase is None:
            checks.add(name, not found, found=found[:2])
        else:
            checks.add(name, any(phrase in message for message in found), found=found[:2])
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    numbers, free = np.arange(5), np.zeros((5, 3), dtype=bool)

    def attach(*node_sets, held=free):
        attach_connectors([RigidConnector(f'part {index}', nodes, 3) for index, nodes in enumerate(node_sets)],
                          numbers, points, held, 'solid')
    held = free.copy()
    held[3, 1] = True
    checks.add_raises('nodes on one line', lambda: attach([0, 1, 2]))
    checks.add_raises('a node of a support', lambda: attach([0, 1, 3], held=held))
    checks.add_raises('a node of another connector', lambda: attach([0, 1, 3], [0, 2, 4]))
    attach([0, 1, 3])
    checks.add('three nodes off a line', True)
    return checks.result()


_BAR_TEXT = ('A clamped bar (nu = 0, P2) with a rigid end: displacement and rotation of an eccentric reference point '
             'under force and moment against beam theory, the same motion prescribed gives those loads as reactions; a '
             'mass on the guided end: stretch under acceleration, lowest frequency from beta tan(beta) = bar / mass.')

RIGID_CONNECTOR_CASES_2D = (
    SelfTestCase(name='rigid_connector_bar', label='Rigid connector: bar with a rigid end',
                 description=f'{_BAR_TEXT} Plane stress with a thickness.', specs=lambda: _bar_specs(False),
                 check=_check_bar(False), max_wall_time=60.0),
    SelfTestCase(name='rigid_connector_rules', label='Rigid connector: refusals',
                 description='Validation of overlaps, loads on prescribed components, missing supports, settings and '
                             'studies; nodes on one line, of a support or of two connectors at the build.',
                 specs=no_runs, check=_check_rules, max_wall_time=60.0),
)
RIGID_CONNECTOR_CASES_3D = (
    SelfTestCase(name='rigid_connector_bar_3d', label='Rigid connector in 3D: bar with a rigid end',
                 description=_BAR_TEXT, specs=lambda: _bar_specs(True), check=_check_bar(True), max_wall_time=60.0),
    SelfTestCase(name='rigid_connector_free_body', label='Rigid connector: free rigid body with an added mass',
                 description=('A free block as one rigid body with an eccentric added mass and moments of inertia, '
                              'driven at one frequency by force and moment, and with one displacement prescribed: '
                              'motion and reaction against the rigid-body equations.'),
                 specs=_body_specs, check=_check_body, max_wall_time=60.0),
)
