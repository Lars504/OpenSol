"""Self-tests of shells of several pieces (shell_patches.py, shell_ribs.py; definition_shell registers them): joined
strips, a bracket, a T-section, a closed box, cylindrical pieces, and the refusals."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_beam import surface_volume

_PHYSICS, _SHELL = 'structure', 'shell'
_YOUNGS, _RHO = float32_value(70e9), 2700.0     # nu = 0 wherever beam theory is the reference
_KAPPA = 5.0 / 6.0
_DOFS = ('u_x', 'u_y', 'u_z', 'theta_x', 'theta_y', 'theta_z')
_ROUND = 1e-9                # same discrete system, or an exactly represented state
# a rotation in space without a preferred axis (rows of a proper orthogonal matrix, columns = images of X, Y, Z)
_TURN = np.array([[2.0, -1.0, 2.0], [2.0, 2.0, -1.0], [-1.0, 2.0, 2.0]]) / 3.0


def _sides(name, x0, x1, y0, y1) -> list:
    """Line objects <name>_left, _right, _bottom, _top along the sides of a drawn rectangle."""
    ends = {'left': (x0, y0, x0, y1), 'right': (x1, y0, x1, y1), 'bottom': (x0, y0, x1, y0), 'top': (x0, y1, x1, y1)}
    return [GeometrySpec(f'{name}_{side}', 'line', dict(zip(('x0', 'y0', 'x1', 'y1'), values)))
            for side, values in ends.items()]


def _spec(title, pieces, cell, features, *, settings=None, geometry=(), poisson=0.0, study=None):
    """A shell of drawn rectangles {name: (x0, x1, y0, y1)}, everything between them without material."""
    size_x, size_y = (max(box[index] for box in pieces.values()) for index in (1, 3))
    drawn = [GeometrySpec(name, 'rectangle', dict(zip(('x0', 'x1', 'y0', 'y1'), box))) for name, box in pieces.items()]
    sides = [line for name, box in pieces.items() for line in _sides(name, *box)]
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[*drawn, *sides, *geometry],
        materials=[MaterialSpec('metal', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': poisson, 'rho': _RHO},
                                selection=list(pieces))],
        physics=[PhysicsSpec(_PHYSICS, _SHELL, settings={'shear_correction': _KAPPA, **(settings or {})},
                             features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _patch(piece, drawn, position, x_axis, y_axis, **params):
    numbers = {f'{name}_{axis}': float(value) for name, vector in
               (('position', position), ('x_axis', x_axis), ('y_axis', y_axis)) for axis, value in zip('xyz', vector)}
    return FeatureSpec(f'place_{piece}', 'patch', [piece], {'drawn_x': drawn[0], 'drawn_y': drawn[1], **numbers,
                                                            **params})


def _clamp(*lines):
    return FeatureSpec('clamp', 'line_constraint', list(lines), dict.fromkeys(_DOFS, True))


def _line_load(name, line, force):
    return FeatureSpec(name, 'line_load', [line], {f'f_{axis}': float(value) for axis, value in zip('xyz', force)})


def _solved(spec):
    """The solver after a static solve on the cpu; the session is closed."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        solver = session.sim.physics[_PHYSICS]
        solver.step(0.0, math.inf)
        return solver
    finally:
        session.close()


def _nodes_on(solver, line):
    mesh = solver.domain.mesh
    return np.unique(mesh.edges[solver.domain.edge_tag(line)])


def _mean(solver, line) -> np.ndarray:
    """Mean of the six dofs over the nodes of a line."""
    return solver._shown.reshape(-1, 6)[_nodes_on(solver, line)].mean(axis=0)


def _balance(solver, line, force) -> float:
    """Largest |sum of forces|, |sum of moments about the origin| of the support reactions and a uniform line load on
    `line` over |F| x the size."""
    reaction = solver._reaction.reshape(-1, 6)
    total = reaction[:, :3].sum(axis=0)
    moment = (reaction[:, 3:] + np.cross(solver._xyz, reaction[:, :3])).sum(axis=0)
    mesh = solver.domain.mesh
    ends = solver._xyz[mesh.edges[solver.domain.edge_tag(line)]]
    loads = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)[:, None] * np.asarray(force, dtype=float)
    total += loads.sum(axis=0)
    moment += np.cross(ends.mean(axis=1), loads).sum(axis=0)
    size = np.linalg.norm(np.ptp(solver._xyz[solver._corners.ravel()], axis=0))
    return float(max(np.abs(total).max(), np.abs(moment).max() / size) / np.linalg.norm(loads.sum(axis=0)))


def _refused(spec) -> str:
    """Message of the refusal of a build or static solve ('' when it runs)."""
    from ...model.study import BuildFailed, RunControl, StudyFailed, run_study
    messages = []

    def emit(event):
        if isinstance(event, (BuildFailed, StudyFailed)):
            messages.append(event.message)
    session = run_study(spec, emit, RunControl(live_results=False, keep_solutions=False))
    if session is not None:
        session.close()
    return messages[0] if messages else ''


# ---- shell_joint_strip: a cantilever strip of two halves drawn apart and joined, against beam theory (N L / (E h) is
# exact, the bending within the 10 elements' error), and the same drawing turned as a whole in space, which must give
# the same system: deflection, modes, buckling, error indicator, frequency response and large deflection. Then a joint
# whose nodes do not match.
_LENGTH, _WIDTH, _THIN = 1.0, 0.2, 0.01
_TIP = np.array([-1e4, 0.0, -50.0])      # N/m
_HALVES = {'a': (0.0, 0.5, 0.0, _WIDTH), 'b': (0.6, 1.1, 0.0, _WIDTH)}


def _strip(turn=None, *, cell=0.1, geometry=(), settings=None, tip=_TIP, extra=(), study=None, idle_web=False):
    turn = np.eye(3) if turn is None else turn
    features = [_patch('a', (0.0, 0.0), np.zeros(3), turn[:, 0], turn[:, 1]),
                _patch('b', (0.6, 0.0), 0.5 * turn[:, 0], turn[:, 0], turn[:, 1]),
                FeatureSpec('weld', 'joint', ['a_right', 'b_left']), _clamp('a_left'),
                _line_load('tip', 'b_right', turn @ tip), *extra]
    pieces = dict(_HALVES)
    if idle_web:
        pieces['c'] = (1.2, 1.5, 0.0, _WIDTH)
        features[2] = FeatureSpec('weld', 'joint', ['a_right', 'b_left', 'c_left'])
        features.append(_patch('c', (1.2, 0.0), 0.5 * turn[:, 0], turn[:, 2], turn[:, 1]))
    return _spec('joined strip', pieces, cell, features, settings={'thickness': _THIN, **(settings or {})},
                 geometry=geometry, study=study)


def _check_strip(_results):
    checks = SubChecks()
    flexural, shear = _YOUNGS * _THIN ** 3 / 12.0, _KAPPA * 0.5 * _YOUNGS * _THIN
    flat, turned = _solved(_strip()), _solved(_strip(_TURN))
    checks.add('the nodes match', flat._ties is None and
               flat._seam_nodes.size == _nodes_on(flat, 'b_left').size, int(flat._seam_nodes.size))
    tip = _mean(flat, 'b_right')
    checks.add_relative('axial', tip[0], _TIP[0] * _LENGTH / (_YOUNGS * _THIN), 1e-6)
    checks.add_relative('bending', tip[2], _TIP[2] * (_LENGTH ** 3 / (3.0 * flexural) + _LENGTH / shear), 1e-2)
    moved = np.concatenate([_TURN @ tip[:3], _TURN @ tip[3:]])
    checks.add_error('turned: tip', np.abs(_mean(turned, 'b_right') - moved).max() / np.abs(moved).max(), _ROUND)
    checks.add_error('balance', _balance(turned, 'b_right', _TURN @ _TIP), _ROUND)
    checks.add_error('turned: error indicator',
                     abs(turned.error_indicator().sum() / flat.error_indicator().sum() - 1.0), 1e-6)
    centres = turned.domain.mesh.points[turned._corners].mean(axis=1)
    along = np.stack([centres[:, 0] - 0.1 * (centres[:, 0] > 0.55), centres[:, 1], 0.0 * centres[:, 0]])
    shown = np.stack([turned._element_output(f'position_{axis}')[turned.elements] for axis in 'xyz'])
    checks.add_error('position fields', np.abs(shown - _TURN @ along).max(), _ROUND)
    modes = [[mode.frequency for mode in solver.solve_eigenfrequencies(3).resonances] for solver in (flat, turned)]
    checks.add_error('turned: modes', np.abs(np.divide(*modes) - 1.0).max(), 1e-7)
    euler = 1.8751040687 ** 2 * math.sqrt(flexural / (_RHO * _THIN)) / (2.0 * math.pi * _LENGTH ** 2)
    checks.add_relative('first mode', modes[0][0], euler, 2e-2)
    factors = [solver.solve_buckling(1).modes[0].load_factor for solver in (flat, turned)]
    checks.add_relative('turned: buckling', factors[1], factors[0], 1e-7)
    checks.add_relative('buckling', factors[0], math.pi ** 2 * flexural / (4.0 * _LENGTH ** 2 * -_TIP[0]), 1e-2)
    large = {'large_deflection': True, 'newton_tolerance': 1e-10}
    tips = [_mean(_solved(_strip(turn, settings=large, tip=40.0 * _TIP * [-1.0, 1.0, 1.0])), 'b_right')[:3]
            for turn in (np.eye(3), _TURN)]
    checks.add_error('turned: large deflection', np.abs(tips[1] - _TURN @ tips[0]).max() / np.abs(tips[0]).max(), 1e-7)
    checks.add_bound('large deflection: stiffer', tips[0][2] / (40.0 * tip[2]), 0.9)
    # nodes at 0.06 and 0.13 of one line, 0, 0.1, 0.2 of the other: neither set holds the other
    points = [GeometrySpec(f'node_{index}', 'point', {'x': 0.6, 'y': y}) for index, y in enumerate((0.06, 0.13))]
    loose = _solved(_strip(_TURN, geometry=points))
    checks.add('hanging nodes', loose._ties is not None and loose._ties.nodes.size >= 2,
               0 if loose._ties is None else int(loose._ties.nodes.size))
    checks.add_error('hanging: balance', _balance(loose, 'b_right', _TURN @ _TIP), _ROUND)
    checks.add_error('hanging: tip', np.abs(_mean(loose, 'b_right')[:3] - moved[:3]).max() / np.abs(moved[:3]).max(),
                     1e-2)
    checks.add('hanging: error indicator', np.isfinite(loose.error_indicator().sum()), None)
    checks.add_relative('hanging: first mode', loose.solve_eigenfrequencies(1).resonances[0].frequency, modes[0][0],
                        1e-2)
    checks.add_relative('hanging: buckling', loose.solve_buckling(1).modes[0].load_factor, factors[0], 1e-2)
    return checks.result()


# ---- shell_joint_sections: a bracket (corner), a T-section (three edges on one line) and a closed box against beam
# theory.
_ARM, _POST, _FORCE = 0.6, 0.4, 100.0     # m, m, N/m


def _bracket(cell=0.1):
    """A post along Z from the clamp, an arm along X at its top; drawn y is the width along -Y / +Y."""
    pieces = {'post': (0.0, _POST, 0.0, _WIDTH), 'arm': (0.5, 0.5 + _ARM, 0.0, _WIDTH)}
    return _spec('bracket', pieces, cell, [
        _patch('post', (0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        _patch('arm', (0.5, 0.0), (0.0, 0.0, _POST), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        FeatureSpec('corner', 'joint', ['post_right', 'arm_left']), _clamp('post_left'),
        _line_load('tip', 'arm_right', (0.0, 0.0, -_FORCE))], settings={'thickness': _THIN})


_DEPTH, _BEAM, _WALL = 0.1, 0.5, 0.005


def _tee(cell=0.0125, points=()):
    """Flange in the X-Y plane, web below its centre line, length along Y."""
    pieces = {'flange': (0.0, _DEPTH, 0.0, _BEAM), 'web': (0.125, 0.125 + _DEPTH, 0.0, _BEAM)}
    centre = GeometrySpec('centre', 'line', {'x0': 0.5 * _DEPTH, 'y0': 0.0, 'x1': 0.5 * _DEPTH, 'y1': _BEAM})
    return _spec('T-section', pieces, cell, [
        _patch('web', (0.125, 0.0), (0.5 * _DEPTH, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        FeatureSpec('weld', 'joint', ['centre', 'web_left']), _clamp('flange_bottom', 'web_bottom'),
        _line_load('tip', 'web_top', (0.0, 0.0, -1e3))], settings={'thickness': _WALL},
        geometry=[centre, *(GeometrySpec(f'node_{index}', 'point', {'x': 0.125, 'y': y})
                            for index, y in enumerate(points))])


def _tee_flexibility() -> float:
    """Tip deflection per force of the thin-walled T: L^3 / (3 E I) + L / G x integral of (S / I)^2 / t."""
    area = _DEPTH * _WALL
    centre = 0.25 * _DEPTH                       # centroid below the flange
    second = 2.0 * area * centre ** 2 + _WALL * _DEPTH ** 3 / 12.0 + _DEPTH * _WALL ** 3 / 12.0
    s, step = np.linspace(0.0, _DEPTH, 2001, retstep=True)      # web from its free edge
    web = _WALL * (s * (_DEPTH - centre) - 0.5 * s * s)
    flange = _WALL * centre * np.linspace(0.0, 0.5 * _DEPTH, 2001)
    squares = [float(np.sum(values[1:] ** 2 + values[:-1] ** 2)) * 0.5 for values in (web, flange)]
    shear = (step * squares[0] + 2.0 * 0.5 * step * squares[1]) / (second ** 2 * _WALL)
    return _BEAM ** 3 / (3.0 * _YOUNGS * second) + shear * _BEAM / (0.5 * _YOUNGS)


_BOX, _FLOW = 0.2, 100.0     # side [m], shear flow [N/m]: 1 % of the shear buckling load of a wall


def _box(settings=None):
    """A square tube along Y drawn as one strip of four walls: three folds and one joint."""
    pieces = {f'wall_{index}': (index * _BOX, (index + 1) * _BOX, 0.0, 0.6) for index in range(4)}
    corners = [(0.0, 0.0), (_BOX, 0.0), (_BOX, _BOX), (0.0, _BOX)]
    along = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    features = [_clamp(*(f'{name}_bottom' for name in pieces)), FeatureSpec('seam', 'joint', ['wall_0_left',
                                                                                              'wall_3_right'])]
    for index, name in enumerate(pieces):
        (x, z), (d_x, d_z) = corners[index], along[index]
        features += [_patch(name, (index * _BOX, 0.0), (x, 0.0, z), (d_x, 0.0, d_z), (0.0, 1.0, 0.0)),
                     _line_load(f'flow_{index}', f'{name}_top', (_FLOW * d_x, 0.0, _FLOW * d_z))]
    return _spec('closed box', pieces, 0.05, features, settings={'thickness': 1e-3, **(settings or {})})


def _check_sections(_results):
    checks = SubChecks()
    flexural, shear = _YOUNGS * _THIN ** 3 / 12.0, _KAPPA * 0.5 * _YOUNGS * _THIN
    bracket = _solved(_bracket())
    tip = _mean(bracket, 'arm_right')
    down = _FORCE * (_ARM ** 3 / (3.0 * flexural) + _ARM ** 2 * _POST / flexural + _ARM / shear
                     + _POST / (_YOUNGS * _THIN))
    checks.add_relative('bracket: tip', tip[2], -down, 1e-2)
    checks.add_relative('bracket: sway', tip[0], _FORCE * _ARM * _POST ** 2 / (2.0 * flexural), 2e-3)
    checks.add_error('bracket: balance', _balance(bracket, 'arm_right', (0.0, 0.0, -_FORCE)), _ROUND)
    expected = -1e3 * _DEPTH * _tee_flexibility()
    for name, points in (('T-section', ()), ('T-section, other nodes', (0.013, 0.205, 0.333, 0.401))):
        tee = _solved(_tee(points=points))
        hanging = 0 if tee._ties is None else int(tee._ties.nodes.size)
        checks.add(f'{name}: hanging nodes', hanging > 50 if points else hanging < 5, hanging)
        checks.add_relative(f'{name}: tip', _mean(tee, 'web_top')[2], expected, 3e-2)
        checks.add_error(f'{name}: balance', _balance(tee, 'web_top', (0.0, 0.0, -1e3)), _ROUND)
        checks.add_relative(f'{name}: drawn volume', surface_volume(vars(tee.mode_surface())),
                            2.0 * _DEPTH * _BEAM * _WALL, _ROUND)
    # tension along X through a joint of three edges: a flat strip with an idle web (nu = 0) is strained uniformly, so
    # the indicator vanishes though three facets share every edge of the joint
    pulled = _solved(_strip(tip=np.array([1e5, 0.0, 0.0]), idle_web=True))
    checks.add('three edges on one line', pulled._ties is None and pulled._seam_nodes.size
               == 2 * _nodes_on(pulled, 'b_left').size, int(pulled._seam_nodes.size))
    scale = (1e5 ** 2 / (_YOUNGS * _THIN)) * 0.1 * _WIDTH          # of the joint's edges without one of the strips
    checks.add_error('three edges: error indicator of uniform tension', pulled.error_indicator().sum() / scale, 1e-12)
    twist = _FLOW * 0.6 / (0.5 * _YOUNGS * 1e-3) / (0.5 * _BOX)      # u_t / (a / 2) = T L / (G J) of Bredt
    for name, settings in (('box', None), ('box, large deflection', {'large_deflection': True})):
        box = _solved(_box(settings))
        checks.add_relative(f'{name}: Bredt', _mean(box, 'wall_0_top')[4], -twist, 5e-3,
                            joined=bool(box._ties is None))
    return checks.result()


# ---- shell_joint_surfaces: a cylinder patch in the place of the physics' own cylinder (the same discrete system), a
# pressurised half tube of two quarter pieces between symmetry planes against p R^2 / (E h), and the refusals.
_RADIUS = 0.3
# points on the second half's joined edge, so that it has more nodes than the other half's and they hang
_HANGING_POINTS = tuple(GeometrySpec(name, 'point', {'x': 0.6, 'y': y})
                        for name, y in (('node', 0.03), ('node_2', 0.07), ('node_3', 0.11), ('node_4', 0.17)))


def _sector(as_patch):
    settings = {'thickness': _THIN, 'radius': _RADIUS, 'surface': 'flat' if as_patch else 'cylinder'}
    features = [FeatureSpec('ends', 'symmetry', ['y_lo']), _clamp('sheet_right'),
                FeatureSpec('gas', 'pressure', ['sheet'], {'pressure': '1e4*(1 + y)'})]
    if as_patch:
        features.append(_patch('sheet', (0.0, 0.0), (0.0, 0.0, _RADIUS), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                               surface='cylinder', radius=_RADIUS))
    return _spec('cylinder sector', {'sheet': (0.0, 0.4, 0.0, 0.3)}, 0.1, features, settings=settings, poisson=0.3)


def _half_tube():
    """Quarter arcs drawn apart: the crown joint at (0, y, R), symmetry on Z = 0 as line constraints; the second one
    bends the other way round, so its normal points inward and its pressure is negative. (Flat facets on an uneven mesh
    are wavy: largest error of an element 9 %, 1.3 %, 0.2 % at 12, 24, 48 elements per quarter, not at the joint.)"""
    arc = 0.5 * math.pi * _RADIUS
    pieces = {'one': (0.0, arc, 0.0, 0.1), 'two': (arc + 0.1, 2.0 * arc + 0.1, 0.0, 0.1)}
    return _spec('half tube', pieces, arc / 24.0, [
        _patch('one', (0.0, 0.0), (0.0, 0.0, _RADIUS), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), surface='cylinder',
               radius=_RADIUS),
        _patch('two', (arc + 0.1, 0.0), (0.0, 0.0, _RADIUS), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), surface='cylinder',
               radius=-_RADIUS),
        FeatureSpec('crown', 'joint', ['one_left', 'two_left']), FeatureSpec('sides', 'symmetry', ['y_lo']),
        FeatureSpec('feet', 'line_constraint', ['one_right', 'two_right'], {'u_z': True, 'theta_x': True,
                                                                            'theta_y': True}),
        FeatureSpec('middle', 'line_constraint', ['one_left'], {'u_x': True, 'theta_y': True}),
        FeatureSpec('gas_one', 'pressure', ['one'], {'pressure': 1e5}),
        FeatureSpec('gas_two', 'pressure', ['two'], {'pressure': -1e5})], settings={'thickness': _THIN})


def _tube_on_plate():
    """A tube along Z (its seam a joint) welded to a circle drawn in a clamped plate, pulled down at its top."""
    turn, radius = 0.2 * math.pi, 0.1
    pieces = {'plate': (0.0, 0.4, 0.0, 0.4), 'tube': (0.5, 0.5 + turn, 0.0, 0.2)}
    circle = GeometrySpec('ring', 'circle', {'cx': 0.2, 'cy': 0.2, 'r': radius})
    return _spec('tube on a plate', pieces, turn / 23.5, [
        _patch('tube', (0.5, 0.0), (0.2 + radius, 0.2, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), surface='cylinder',
               radius=radius),
        FeatureSpec('foot', 'joint', ['tube_bottom'], {'outlines': ['ring']}),
        FeatureSpec('seam', 'joint', ['tube_left', 'tube_right']),
        _clamp('plate_left', 'plate_right', 'plate_bottom', 'plate_top'),
        _line_load('pull', 'tube_top', (0.0, 0.0, -1e3))], settings={'thickness': _THIN}, geometry=[circle])


def _refusal_specs() -> dict:
    """{case: (spec, text its message must contain)}."""
    def changed(spec, **replacements):
        features = [replacements.get(feature.name, feature) for feature in spec.physics[0].features]
        spec.physics[0].features = [feature for feature in features if feature is not None]
        return spec
    up, along = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
    touching = _spec('touching', {'a': (0.0, 0.5, 0.0, 0.2), 'b': (0.5, 1.0, 0.0, 0.2)}, 0.1, [
        _patch('b', (0.5, 0.0), (0.7, 0.0, 0.0), up, along), _clamp('a_left')])
    third = {'a': (0.0, 0.5, 0.0, _WIDTH), 'b': (0.6, 1.1, 0.0, _WIDTH), 'c': (1.2, 1.7, 0.0, _WIDTH)}
    chain = _spec('chain', third, 0.1, [
        _patch('b', (0.6, 0.0), (0.5, 0.0, 0.0), up, along), _patch('c', (1.2, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, -1.0),
                                                                    along),
        FeatureSpec('one', 'joint', ['a_right', 'b_left']), FeatureSpec('two', 'joint', ['a_right', 'c_left']),
        _clamp('a_left')], geometry=[*_HANGING_POINTS, GeometrySpec('other', 'point', {'x': 1.2, 'y': 0.13})])
    return {
        'gap': (changed(_strip(), place_b=_patch('b', (0.6, 0.0), (0.51, 0.0, 0.0), up, along)), '0.01 m away'),
        'touching pieces apart': (touching, 'touch in the drawing'),
        'chain': (chain, 'into one joint'),
        'large deflection with hanging nodes': (_strip(geometry=_HANGING_POINTS, settings={'large_deflection': True}),
                                                'which large_deflection needs'),
        'skew directions': (changed(_strip(), place_b=_patch('b', (0.6, 0.0), (0.5, 0.0, 0.0), up, (0.0, 1.0, 0.5))),
                            'perpendicular'),
        'support on the following line only': (changed(_strip(geometry=_HANGING_POINTS), clamp=_clamp('b_left')),
                                               'nodes do not match'),
        'no joint': (changed(_strip(), weld=None), 'rigid')}


def _driven_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [1e-3]})
    return {'driven': _strip(geometry=_HANGING_POINTS, extra=[FeatureSpec('u', 'frequency_probe', ['node'])],
                             study=study)}


def _check_validation(checks):
    """Messages without a mesh: a joint of one line, both magnetic couplings into a placed piece; the estimates of a
    joined shell with a rib."""
    from ...coupling.selftests_magnetic_structures import _shell_spec
    from ...model.meshing import estimate_memory
    from ...model.schema import get_registry
    from ...model.validate import validate
    lone = _strip()
    next(feature for feature in lone.physics[0].features if feature.name == 'weld').selection = ['a_right']
    magnetic = _shell_spec()
    magnetic.physics_by_name('structure').features.append(FeatureSpec('lift', 'patch', ['all'], {'position_z': 0.1}))
    for name, spec, text, count in (('joint of one line', lone, 'at least two lines', 1),
                                    ('magnetic forces', magnetic, 'pieces placed in space', 2)):
        errors = [issue.message for issue in validate(spec) if issue.level == 'error']
        checks.add(f'validation: {name}', sum(text in message for message in errors) == count, errors)
    ribbed = _strip(extra=[FeatureSpec('edge', 'rib', ['a_top'])])
    labels = [label for label, _ in estimate_memory(ribbed, {}, get_registry()).host_items]
    checks.add('memory estimate', all(any(text in label for label in labels) for text in ('rib elements', 'joints,')),
               labels)


def _check_surfaces(results_by_name):
    checks = SubChecks()
    own, patch = _solved(_sector(False)), _solved(_sector(True))
    checks.add_error('cylinder patch as the cylinder surface',
                     np.abs(own._shown - patch._shown).max() / np.abs(own._shown).max(), _ROUND)
    checks.add_error('its normal displacement', np.abs(own._element_output('u_normal')
                                                       - patch._element_output('u_normal')).max()
                     / np.abs(own._element_output('u_normal')).max(), _ROUND)
    tube = _solved(_half_tube())
    growth = 1e5 * _RADIUS ** 2 / (_YOUNGS * _THIN)
    normal = tube._element_output('u_normal')[tube.elements]
    first = tube.structure.element_patch[tube.elements] == 0
    outward = np.where(first, normal, -normal) / growth
    checks.add_error('half tube: radial growth', np.abs(outward - 1.0).max(), 2e-2, mean=float(outward.mean()))
    foot = _solved(_tube_on_plate())
    ties = foot._ties        # nodes of the arc beside the chords of the coarser circle, by up to L^2 / (8 R)
    checks.add('tube on a plate: nodes off the chords', ties is not None
               and 1e-4 < np.linalg.norm(ties.offsets, axis=1).max() < 2e-3, foot.finalize_notes)
    moved = np.array([1.0, 2.0, 3.0, 0.3, -0.2, 0.5])      # a rigid motion of all dof-owning nodes
    nodal = np.concatenate([moved[:3] + np.cross(moved[3:], foot._xyz), np.broadcast_to(moved[3:], foot._xyz.shape)], 1)
    checks.add_error('tube on a plate: rigid motion', np.abs(foot.structure.ties.matrix @ nodal.ravel()
                                                             - nodal.ravel()).max(), 1e-12)
    checks.add_error('tube on a plate: balance', _balance(foot, 'tube_top', (0.0, 0.0, -1e3)), _ROUND)
    for name, (spec, text) in _refusal_specs().items():
        message = _refused(spec)
        checks.add(f'refused: {name}', text in message, message=message)
    # the balance of a driven strip far below its first mode is the static one; the probe sits on a hanging node
    _check_validation(checks)
    static = _solved(_strip(geometry=_HANGING_POINTS))
    node = int(static.domain.mesh.point_tags['node'])
    checks.add('the probe node hangs', node in static._ties.nodes)
    checks.add_relative('driven at 1 mHz', results_by_name['driven'].result(_PHYSICS, 'u')['series']['u_z_re'][0],
                        static._shown[6 * node + 2], 1e-6)
    return checks.result()


# ---- shell_rib_beam: a narrow strip with a flat bar standing on its centre line, a composite beam: I = b h^3 / 12 +
# w H^3 / 12 + A_1 A_2 / (A_1 + A_2) e^2. The centre line may only bend in the X-Z plane.
_STRIP, _BAR = (1.0, 0.05, 0.01), (0.005, 0.02)     # length, width, thickness; width, height [m]
_LOSS = float32_value(0.02)


def _ribbed(force, *, rib=None, settings=None, study=None, extra=(), loss=0.0):
    length, width, thickness = _STRIP
    spine = GeometrySpec('spine', 'line', {'x0': 0.0, 'y0': 0.5 * width, 'x1': length, 'y1': 0.5 * width})
    middle = GeometrySpec('end', 'point', {'x': length, 'y': 0.5 * width})
    spec = _spec('strip with a rib', {'sheet': (0.0, length, 0.0, width)}, 0.5 * width, [
        FeatureSpec('bar', 'rib', ['spine'], {'width': _BAR[0], 'height': _BAR[1], **(rib or {})}),
        _clamp('sheet_left'), FeatureSpec('guide', 'line_constraint', ['spine'], {'u_y': True, 'theta_x': True,
                                                                                  'theta_z': True}),
        _line_load('tip', 'sheet_right', np.asarray(force) / width), *extra],
        settings={'thickness': thickness, **(settings or {})}, geometry=[spine, middle], study=study)
    if loss:
        spec.materials[0].properties['mechanical_loss_factor'] = loss
    return spec


def _driven_rib_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [1e-3]})
    return {'driven': _ribbed((0.0, 0.0, -1.0), loss=_LOSS, study=study,
                              extra=[FeatureSpec('u', 'frequency_probe', ['end'])])}


def _check_rib_beam(results_by_name):
    checks = SubChecks()
    length, width, thickness = _STRIP
    sheet, bar = width * thickness, _BAR[0] * _BAR[1]
    arm = 0.5 * (thickness + _BAR[1])
    second = (width * thickness ** 3 + _BAR[0] * _BAR[1] ** 3) / 12.0 + sheet * bar / (sheet + bar) * arm ** 2
    centroid = bar / (sheet + bar) * arm                    # above the middle of the sheet
    bending = _YOUNGS * second
    bent = _solved(_ribbed((0.0, 0.0, -10.0)))
    tip = _mean(bent, 'sheet_right')
    checks.add_relative('tip force', tip[2], -10.0 * length ** 3 / (3.0 * bending), 1e-2)
    drawn = bent.mode_surface()                             # the body of mode_shapes: sheet and bar
    checks.add_relative('drawn volume', surface_volume(vars(drawn)), length * (sheet + bar), _ROUND)
    turn = np.array([0.3, -0.2, 0.5])
    rigid = np.concatenate([np.cross(turn, bent._xyz), np.broadcast_to(turn, bent._xyz.shape)], axis=1)
    checks.add_error('drawn body: rigid rotation', np.abs(drawn.displacement(rigid.ravel())
                                                          - np.cross(turn, drawn.nodes)).max(), _ROUND)
    rib = bent.ribs[0]
    rows = np.array(bent.rib_rows(rib))
    checks.add_error('distance along the line', np.abs(rows[:, 2] - rows[:, 3]).max(), 1e-12)
    curvature = -10.0 * (length - rows[:, 3]) / bending     # d^2 w / dx^2, negative: compression below
    away = (rows[:, 3] > 0.1) & (rows[:, 3] < 0.8)
    middle = rows[:, 2].reshape(-1, 2).mean(axis=1).repeat(2)
    axial = 10.0 * (length - middle) / bending * _YOUNGS * bar * (arm - centroid)
    checks.add_error('axial force', np.abs(rows[away, 6] / axial[away] - 1.0).max(), 1e-2)
    top = -_YOUNGS * curvature * (arm + 0.5 * _BAR[1] - centroid)
    checks.add_error('stress at the top', np.abs(rows[away, 12] / top[away] - 1.0).max(), 2e-2)
    checks.add_error('balance', _balance(bent, 'sheet_right', (0.0, 0.0, -10.0 / width)), _ROUND)
    checks.add('error indicator', 0.0 < bent.error_indicator().sum() < math.inf, float(bent.error_indicator().sum()))
    pushed = _solved(_ribbed((-100.0, 0.0, 0.0)))           # through the middle of the sheet: a constant moment
    tip = _mean(pushed, 'sheet_right')
    checks.add_relative('eccentric push: lift', abs(tip[2]), 100.0 * centroid * length ** 2 / (2.0 * bending), 1e-2)
    checks.add_relative('eccentric push: shortening', -tip[0],
                        100.0 * length * (1.0 / (_YOUNGS * (sheet + bar)) + centroid ** 2 / bending), 1e-2)
    checks.add_relative('buckling', pushed.solve_buckling(1).modes[0].load_factor,
                        math.pi ** 2 * bending / (4.0 * length ** 2 * 100.0), 1e-2)
    checks.add_relative('first mode', pushed.solve_eigenfrequencies(1).resonances[0].frequency,
                        1.8751040687 ** 2 / (2.0 * math.pi * length ** 2)
                        * math.sqrt(bending / (_RHO * (sheet + bar))), 1e-2)
    # the same bar by its section properties and own constants, below the sheet: the mirror image
    from .shell_ribs import rectangle_torsion_constant
    profile = {'shape': 'properties', 'area': bar, 'second_moment': _BAR[0] * _BAR[1] ** 3 / 12.0,
               'second_moment_lateral': _BAR[1] * _BAR[0] ** 3 / 12.0,
               'torsion_constant': rectangle_torsion_constant(*_BAR), 'side': 'below', 'rib_material': 'own',
               'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO}
    mirrored = _solved(_ribbed((-100.0, 0.0, 0.0), rib=profile))
    checks.add_error('bar below by its properties', np.abs(_mean(mirrored, 'sheet_right') * [1, 1, -1, -1, -1, 1]
                                                           - tip).max() / np.abs(tip).max(), _ROUND)
    series = results_by_name['driven'].result(_PHYSICS, 'u')['series']
    checks.add_relative('loss of sheet and rib', -series['u_z_im'][0] / series['u_z_re'][0], _LOSS, 1e-6)
    # a rib over a joint with hanging nodes, turned in space
    stiffener = FeatureSpec('edge', 'rib', ['a_top', 'b_top'], {'width': 0.01, 'height': 0.03})
    tips = [_mean(_solved(_strip(turn, geometry=_HANGING_POINTS, extra=[stiffener])), 'b_right')
            for turn in (np.eye(3), _TURN)]
    moved = np.concatenate([_TURN @ tips[0][:3], _TURN @ tips[0][3:]])
    checks.add_error('turned in space', np.abs(tips[1] - moved).max() / np.abs(moved).max(), _ROUND)
    message = _refused(_ribbed((0.0, 0.0, -10.0), settings={'large_deflection': True}))
    checks.add('refused: large deflection', 'large_deflection has no ribs' in message, message=message)
    message = _refused(_strip(extra=[FeatureSpec('off', 'rib', ['beside'])], geometry=[
        GeometrySpec('beside', 'line', {'x0': 0.55, 'y0': 0.0, 'x1': 0.55, 'y1': _WIDTH})]))
    checks.add('refused: a line off the shell', 'leaves the shell' in message, message=message)
    return checks.result()


SHELL_STRUCTURE_CASES = (
    SelfTestCase(
        name='shell_joint_strip',
        label='Shell pieces: joined strip against beam theory, turned in space, with nodes that do not match',
        description='A cantilever strip of two halves drawn apart and welded: axial shift (1e-6), bending, first mode '
                    'and buckling load of beam theory (1 to 2 %); turned as a whole in space the same tip, modes, '
                    'buckling factor, error indicator and large deflection (round-off); with a joint of nodes that do '
                    'not match the same within 1 % and exact balance of forces and moments.',
        specs=no_runs, check=_check_strip),
    SelfTestCase(
        name='shell_joint_sections',
        label='Shell pieces: bracket, T-section and closed box against beam theory',
        description='Tip deflection and sway of a bracket of two plates (frame formula), of a cantilever T of flange '
                    'and web (parallel-axis second moment and shear flow; matching and other nodes) with the balance '
                    'of forces and moments, and the twist of a square tube folded from one strip (Bredt), also with '
                    'large_deflection; the volume of the T that mode_shapes draws.',
        specs=no_runs, check=_check_sections),
    SelfTestCase(
        name='shell_joint_surfaces',
        label='Shell pieces: cylindrical patches, refusals, driven response',
        description="A cylinder patch equals the physics' own cylinder (round-off); two quarter arcs with opposite "
                    'normals under gas pressure grow by p R^2 / (E h); gaps, pieces that touch in the drawing only, '
                    'chains of interpolated nodes, skew directions, missing joints and supports on following nodes are '
                    'refused; the response at 1 mHz of a hanging node is the static one.',
        specs=_driven_specs, check=_check_surfaces),
    SelfTestCase(
        name='shell_rib_beam',
        label='Shell with a rib: composite beam in bending, compression, buckling and vibration',
        description='A narrow strip with a flat bar on its centre line against the composite section: tip force, axial '
                    'force and stress of the bar, eccentric compression, buckling load and first mode (1 %, stress 2 '
                    '%); the bar below the sheet given by its section properties is the mirror image; the loss factor '
                    'of sheet and bar; a rib across a joint with nodes that do not match, turned in space; '
                    'large_deflection and lines off the shell are refused; the drawn body of mode_shapes has the '
                    'volume of sheet and bar and turns rigidly with them.',
        specs=_driven_rib_specs, check=_check_rib_beam),
)
