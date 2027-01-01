"""Self-tests of the stability check of large deflections and of the load path beyond limit points (definition_shell
registers them): the arc-length core on a two-bar truss behind a spring (closed form: limit loads, snap-back, branch
point); the same truss as a frame and a shallow shell strip through the load_path study; a thin straight strip in
compression, accepted below and refused beyond its buckling load."""
import copy
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import LOAD_PATH_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'structure'
_YOUNGS, _RHO = (float32_value(value) for value in (70e9, 2700.0))


def _shell_spec(title, size, cells, thickness, features, study, settings=None, points=None):
    """A drawn sheet `size` (x, y) of a material without lateral contraction (one strip is a beam of the same EI)."""
    points = {'tip': (size[0], 0.5 * size[1])} if points is None else points
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec(name, 'point', {'x': x, 'y': y}) for name, (x, y) in points.items()],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'shell', settings={'thickness': thickness, 'large_deflection': True,
                                                          **(settings or {})}, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=size[0] / cells)],
        solver_defaults=cpu_defaults(), study=study)


# ---- arc_length_two_bar: two bars of half span b, height H, length L = sqrt(b^2 + H^2) and stiffness E A in Green
# strain, joined at an apex that moves down by w and sideways by v; the load P = lambda acts through a spring k on the
# apex, its end moves by d. For v = 0: P = (E A / L^3) w (H - w) (2 H - w), so the limit loads are +- (2 / (3 sqrt 3))
# E A (H / L)^3 at H - w = +- H / sqrt 3, and d = w + P / k turns back (snap-back) for k < E A H^2 / L^3, the largest
# downward slope of P. The sideways stiffness 2 (E A / L^3) (b^2 + ((H - w)^2 - H^2) / 2) reaches zero before the limit
# point when H^2 > 3 b^2: there the path crosses a branch point. Unknowns (v, w, d), E A = L^3, so lambda has that unit.
class _DensePath:
    """Methods of arc_length.PathProblem on plain vectors (the class itself needs no base)."""

    @staticmethod
    def measure(force):
        return float(np.linalg.norm(force))

    @staticmethod
    def advance(state, increment):
        return state + increment

    @staticmethod
    def difference(state, other):
        return other - state


class _TwoBar(_DensePath):
    """The truss."""
    weight = np.array([1.0, 1.0, 1.0])

    def __init__(self, half_span, height, spring, dead=0.0):
        self.b, self.height, self.spring, self.dead = half_span, height, spring, dead
        self.state = None

    def equilibrium(self, u, load_factor):
        self.state = v, w, d = u
        rise = self.height - w
        rest = self.b ** 2 + self.height ** 2
        strains = [((self.b + side * v) ** 2 + rise ** 2 - rest) / 2.0 for side in (1.0, -1.0)]
        pull = self.spring * (d - w)
        internal = np.array([(self.b + v) * strains[0] - (self.b - v) * strains[1], -rise * sum(strains) - pull, pull])
        return (np.array([0.0, 0.0, load_factor + self.dead]) - internal, np.array([0.0, 0.0, 1.0]),
                float(np.abs(internal).max()))

    def factorize(self):
        v, w, _ = self.state
        rise, tangent = self.height - w, np.zeros((3, 3))
        for side in (1.0, -1.0):
            reach = side * self.b + v
            strain = (reach ** 2 + rise ** 2 - self.b ** 2 - self.height ** 2) / 2.0
            along = np.array([reach, -rise, 0.0])
            tangent += np.outer(along, along) + strain * np.diag([1.0, 1.0, 0.0])
        tangent[1:, 1:] += self.spring * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return _DenseFactor(tangent)


class _Series(_DensePath):
    """Parts in series under one force lambda = a_i (u^3 - 4.5 u^2 + 6 u) of the travel u of each: the part i has its
    limit points at u = 1 (2.5 a_i) and u = 2 (2 a_i). With rising a_i the one path from the unloaded state passes them
    part by part, 2.5 a_1, 2 a_1, 2.5 a_2, ...; nearly equal parts have closed curves of equilibria close beside it."""

    def __init__(self, strengths):
        self.strengths = np.asarray(strengths)
        self.weight = np.full(self.strengths.size, 1.0 / self.strengths.size)
        self.state = None

    def equilibrium(self, u, load_factor):
        self.state = u
        internal = self.strengths * ((u - 4.5) * u + 6.0) * u
        return load_factor - internal, np.ones_like(u), float(np.abs(internal).max())

    def factorize(self):
        return _DenseFactor(np.diag(self.strengths * ((3.0 * self.state - 9.0) * self.state + 6.0)))


class _Ring(_DensePath):
    """A closed curve of equilibria: the unit circle u_0^2 + u_1^2 = 1, lambda = u_1."""
    weight = np.ones(2)

    def equilibrium(self, u, load_factor):
        self.state = u
        return np.array([1.0 - u @ u, load_factor - u[1]]), np.array([0.0, 1.0]), 1.0

    def factorize(self):
        return _DenseFactor(np.array([[2.0 * self.state[0], 2.0 * self.state[1]], [0.0, 1.0]]))


class _DenseFactor:
    def __init__(self, matrix):
        self.matrix = matrix

    def solve(self, rhs):
        return np.linalg.solve(self.matrix, rhs)

    def negative(self):
        return int(np.count_nonzero(np.linalg.eigvalsh(self.matrix) < 0.0))


_CORE_TOLERANCE = 1e-9


def _check_two_bar(results_by_name):
    from .arc_length import LIMIT_TOLERANCE, PathOptions, follow_path
    checks = SubChecks()
    height, limit = 0.5, 2.0 / (3.0 * math.sqrt(3.0)) * 0.5 ** 3
    options = PathOptions(load_max=2.0 * limit, load_min=-2.0 * limit, first_load_step=0.05 * limit,
                          largest_load_step=0.2 * limit, max_points=300, tolerance=1e-12)
    for name, spring, dead in (('soft spring', 0.5 * height ** 2, 0.0), ('stiff spring', 4.0 * height ** 2, 0.0),
                               ('dead load', 4.0 * height ** 2, 0.3 * limit)):
        problem = _TwoBar(1.0, height, spring, dead)
        start = np.zeros(3)
        for _ in range(30 if dead else 0):   # the state of the dead load alone
            residual = problem.equilibrium(start, 0.0)[0]
            start = start + problem.factorize().solve(residual)
        path = follow_path(problem, start, options)
        w = np.array([point.state[1] for point in path.points])
        d = np.array([point.state[2] for point in path.points])
        factors = np.array([point.load_factor for point in path.points])
        load = w * (height - w) * (2.0 * height - w)
        checks.add_error(f'{name}: limit loads', max(abs(found.load_factor + dead - sign * limit) / limit
                                                     for found, sign in zip(path.limits, (1.0, -1.0))),
                         LIMIT_TOLERANCE)
        checks.add(f'{name}: two limit points', [found.maximum for found in path.limits] == [True, False])
        checks.add_error(f'{name}: points on the curve', float(np.abs(factors + dead - load).max()) / limit,
                         _CORE_TOLERANCE)
        checks.add_error(f'{name}: spring', float(np.abs(d - w - load / spring).max()) / height, _CORE_TOLERANCE)
        checks.add(f'{name}: ends on the largest load', path.complete and factors[-1] == options.load_max)
        checks.add(f'{name}: snap-back', bool(np.any(np.diff(d) < 0.0)) == (spring < height ** 2))
        unstable = np.abs(height - w) < height / math.sqrt(3.0) * (1.0 - 1e-6)
        counts = np.array([point.negative for point in path.points])
        regular = np.array([not point.kind.startswith('limit') for point in path.points])
        checks.add(f'{name}: unstable motions', bool(np.all((counts == unstable)[regular])))
        checks.add(f'{name}: no branch point', not path.warnings, path.warnings)
    height, narrow = 0.5, 0.2
    limit = 2.0 / (3.0 * math.sqrt(3.0)) * height ** 3
    path = follow_path(_TwoBar(narrow, height, 4.0 * height ** 2), np.zeros(3),
                       PathOptions(load_max=2.0 * limit, load_min=-2.0 * limit, first_load_step=0.05 * limit,
                                   largest_load_step=0.1 * limit, max_points=300))
    rise = math.sqrt(height ** 2 - 2.0 * narrow ** 2)
    branch = (height - rise) * rise * (height + rise)
    counts = [point.negative for point in path.points]
    first = next(index for index, count in enumerate(counts) if count)
    checks.add('branch point bracketed', path.points[first - 1].load_factor < branch < path.points[first].load_factor,
               (path.points[first - 1].load_factor, branch, path.points[first].load_factor))
    checks.add('branch points reported', sum('branch' in text for text in path.warnings) == 2, len(path.warnings))
    strengths = (1.0, 1.001, 1.002)
    path = follow_path(_Series(strengths), np.zeros(3),
                       PathOptions(load_max=4.0, load_min=-1.0, first_load_step=0.05, largest_load_step=0.2,
                                   max_points=300, tolerance=1e-10))
    found, expected = [limit.load_factor for limit in path.limits], [c * a for a in strengths for c in (2.5, 2.0)]
    checks.add('nearly equal parts: the limit points of its own branch',
               len(found) == 6 and np.allclose(found, expected, rtol=2.0 * LIMIT_TOLERANCE, atol=0.0), found)
    checks.add('nearly equal parts: to the end', path.points[-1].load_factor == 4.0 and not path.warnings, path.ended)
    path = follow_path(_Ring(), np.array([1.0, 0.0]),
                       PathOptions(load_max=2.0, load_min=-2.0, first_load_step=0.1, largest_load_step=0.2,
                                   max_points=200, tolerance=1e-12))
    checks.add('closed curve: ends at its start', path.returned_to == 0 and len(path.limits) == 2, path.ended)
    checks.add_error('closed curve: the same state', float(np.abs(path.points[-1].state - (1.0, 0.0)).max()),
                     _CORE_TOLERANCE)
    return checks.result()


# ---- load_path_truss: the two bars above as truss members of a plane frame (small strains: the frame measures the
# elongation against the first length). The equilibrium at an apex height y: P = 2 E A (1 - l / L) y / l, l = sqrt(b^2 +
# y^2): the points of the path lie on it, the limit loads are its extrema (dP/dy = 0: l^3 = L b^2), and the two
# supports carry the load. A constant part c of the load shifts the curve.
_TRUSS_SPAN, _TRUSS_HEIGHT = 1.0, 0.1
_TRUSS_AREA = 1e-4
_TRUSS_LENGTH = math.hypot(_TRUSS_SPAN, _TRUSS_HEIGHT)
_TRUSS_TOLERANCE = 2e-6
_TRUSS_CONSTANT = 0.25          # share of the constant load / the limit load
_TRUSS_STOP = {'gap': 0.22, 'stiffness': 5e5, 'smoothing_travel': 0.01}   # 'moved': behind the second flat shape


def _truss_load(height):
    length = np.sqrt(_TRUSS_SPAN ** 2 + height ** 2)
    return 2.0 * _YOUNGS * _TRUSS_AREA * (1.0 - length / _TRUSS_LENGTH) * height / length


def _stop_force(travel):
    beyond, width = travel - _TRUSS_STOP['gap'], _TRUSS_STOP['smoothing_travel']
    return _TRUSS_STOP['stiffness'] * np.where(beyond < width, np.maximum(beyond, 0.0) ** 2 / (2.0 * width),
                                               beyond - 0.5 * width)


_TRUSS_LIMIT = float(_truss_load(math.sqrt((_TRUSS_LENGTH * _TRUSS_SPAN ** 2) ** (2.0 / 3.0) - _TRUSS_SPAN ** 2)))


def _path_study(**settings):
    return StudySpec(type=LOAD_PATH_STUDY, settings=settings)


def _truss_specs():
    """'truss': pushed by a force; 'moved': by a support that moves through the snap and on against a stop."""
    base = 0.05
    points = {'left': (0.0, base + _TRUSS_HEIGHT), 'right': (2.0 * _TRUSS_SPAN, base + _TRUSS_HEIGHT),
              'apex': (_TRUSS_SPAN, base + 2.0 * _TRUSS_HEIGHT)}
    members = [[*points['left'], 0.0, *points['apex'], 0.0], [*points['apex'], 0.0, *points['right'], 0.0]]
    features = [FeatureSpec('bars', 'member_table', params={'members': members, 'kind': 'truss', 'area': _TRUSS_AREA}),
                FeatureSpec('feet', 'pinned', ['left', 'right']),
                FeatureSpec('weight', 'nodal_load', ['apex'], {'F_y': -_TRUSS_CONSTANT * _TRUSS_LIMIT,
                                                               'constant_load': True}),
                FeatureSpec('push', 'nodal_load', ['apex'], {'F_y': -_TRUSS_LIMIT}),
                FeatureSpec('u', 'frame_probe', ['apex'], {'component': 'u_y'}),
                FeatureSpec('path', 'equilibrium_path', params={'stop_probe': 'structure.u', 'stop_value': 0.25}),
                FeatureSpec('cycle', 'load_cycle', params={'probe': 'structure.u'})]
    truss = ModelSpec(
        title='Self-test: two-bar truss', domain=DomainSpec(size_x=2.0 * _TRUSS_SPAN, size_y=0.4),
        geometry=[GeometrySpec(name, 'point', {'x': x, 'y': y}) for name, (x, y) in points.items()],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'frame', settings={'large_rotation': True, 'newton_tolerance': 1e-9},
                             features=features)],
        meshes=[MeshSpec(name='cells', kind='tensor', mode='uniform', dx=0.1)], solver_defaults=cpu_defaults(),
        study=_path_study(load_factor_max=5.0, load_factor_min=-5.0, largest_load_step=0.25))
    moved = copy.deepcopy(truss)
    moved.physics[0].features = [*features[:2], FeatureSpec('press', 'roller', ['apex'], {'displacement': -0.25}),
                                 FeatureSpec('floor', 'stop', ['apex'], dict(_TRUSS_STOP)), features[4],
                                 FeatureSpec('path', 'equilibrium_path')]
    moved.study = _path_study(load_factor_max=1.0, largest_load_step=0.1)
    return {'space': _bent_spec(1.0, _path_study(load_factor_max=3.0, largest_load_step=0.2),
                                FeatureSpec('path', 'equilibrium_path')),
            'space_static': _bent_spec(_BENT_STATIC_FACTOR, StudySpec(type=STATIONARY_STUDY)),
            'truss': truss, 'moved': moved}


# 'space', 'space_static': a shallow bent beam in space, clamped at both ends, whose apex is held sideways (free, it
# swings around without a limit point), pushed down and twisted about x and z: rotations with changing axes, moments
# that make the tangent unsymmetric. No closed form: a
# point before the first limit point is the state of the ordinary static solve at its load, and the feet carry the
# force at every point.
_BENT_LOAD = {'F_y': -2500.0, 'M_x': 50.0, 'M_z': 10.0}   # stretching alone snaps at 0.385 E A (H / L)^3 = 2.7 kN
_BENT_STATIC_FACTOR = 0.01


def _bent_spec(factor, study, *more):
    points = {'left': (0.0, 0.05, 0.5), 'apex': (1.0, 0.15, 0.5), 'right': (2.0, 0.05, 0.5)}
    ends = [*points.values()]
    features = [FeatureSpec('beams', 'member_table', params={
        'members': [[*a, *b] for a, b in zip(ends[:-1], ends[1:])], 'n_elements': 4, 'area': 1e-4,
        'second_moment_y': 1e-7, 'second_moment_z': 5e-9, 'torsion_constant': 5e-8,
        'reference_y': 1.0, 'reference_z': 0.0}),
        FeatureSpec('feet', 'fixed', ['left', 'right']), FeatureSpec('guide', 'roller', ['apex'], {'normal': 'z'}),
        FeatureSpec('push', 'nodal_load', ['apex'], {name: factor * value for name, value in _BENT_LOAD.items()}),
        FeatureSpec('u', 'frame_probe', ['apex'], {'component': 'u_y'}), *more]
    return ModelSpec(
        title='Self-test: bent beam in space', domain=DomainSpec(size_x=2.0, size_y=1.0, size_z=1.0),
        geometry=[GeometrySpec(name, 'point', dict(zip('xyz', place))) for name, place in points.items()],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'frame', settings={'large_rotation': True, 'newton_tolerance': 1e-9},
                             features=features)],
        meshes=[MeshSpec(name='cells', kind='tensor', mode='uniform', dx=0.25)], solver_defaults=cpu_defaults(),
        study=study)


def _columns(results, feature='path'):
    table = results.result(_PHYSICS, feature)
    return table, {name: np.array([row[index] for row in table['rows']], dtype=np.float64)
                   for index, name in enumerate(table['columns'])}


def _check_truss(results_by_name):
    checks = SubChecks()
    results = results_by_name['truss']
    table, columns = _columns(results)
    load = (columns['load_factor'] + _TRUSS_CONSTANT) * _TRUSS_LIMIT
    curve = _truss_load(_TRUSS_HEIGHT + columns['u'])
    checks.add_error('points on the curve', float(np.abs(load - curve).max()) / _TRUSS_LIMIT, _TRUSS_TOLERANCE)
    limits = table['limit_load_factors']
    checks.add_error('limit loads', max(abs(limits[0] + _TRUSS_CONSTANT - 1.0), abs(limits[1] + _TRUSS_CONSTANT + 1.0)),
                     _TRUSS_TOLERANCE)
    checks.add_error('support reactions', float(np.abs(columns['feet_F_y'] - load).max()) / _TRUSS_LIMIT,
                     _TRUSS_TOLERANCE)
    first, last = np.flatnonzero(columns['limit_point'])
    checks.add('unstable between the limits', bool(
        np.all(columns['unstable_motions'][first + 1:last] == 1) and not np.any(columns['unstable_motions'][:first])
        and not np.any(columns['unstable_motions'][last + 1:])), columns['unstable_motions'].tolist())
    checks.add('stopped by the probe', "'u'" in table['ended'] and columns['u'][-1] <= -0.25, table['ended'])
    checks.add('one snapshot per point', len(results.snapshots()) == len(table['rows'])
               and 'load factor' in results.snapshots()[-1][1], results.snapshots()[-1][1])
    cycle = results.result(_PHYSICS, 'cycle')
    heights = np.linspace(-1.3 * _TRUSS_HEIGHT, -_TRUSS_HEIGHT, 3001)
    after = float(np.interp(-_TRUSS_LIMIT, -_truss_load(heights), heights))
    before = math.sqrt((_TRUSS_LENGTH * _TRUSS_SPAN ** 2) ** (2.0 / 3.0) - _TRUSS_SPAN ** 2)
    checks.add_error('peak of the loading', abs(cycle['peak_force'] / _TRUSS_LIMIT - (1.0 - _TRUSS_CONSTANT)), 1e-4)
    checks.add_error('travel of the jump', abs(cycle['jump_travel'] / (before - after) - 1.0), 1e-3)
    _, moved = _columns(results_by_name['moved'])
    stop = _stop_force(-moved['u'])
    checks.add_error('moved support', float(np.abs(moved['press_F_y'] + _truss_load(_TRUSS_HEIGHT + moved['u'])
                                                   + stop).max()) / _TRUSS_LIMIT, _TRUSS_TOLERANCE)
    checks.add_error('stop', float(np.abs(moved['floor_F_along'] - stop).max()) / _TRUSS_LIMIT, _TRUSS_TOLERANCE)
    checks.add('the stop was reached, no unstable state',
               bool(stop[-1] > 0.0 and not np.any(moved['unstable_motions'])), moved['unstable_motions'].tolist())
    _check_bent(checks, results_by_name)
    _check_heated_only(checks, results.spec)
    return checks.result()


def _check_heated_only(checks, spec):
    """By default (load_path_scales loads) a coupled temperature is constant, so it is nothing to raise."""
    from ...model.validate import validate
    spec = copy.deepcopy(spec)
    frame = spec.physics[0]
    frame.features = [feature for feature in frame.features if feature.name != 'push']
    spec.physics.append(PhysicsSpec('heat', 'heat'))
    spec.couplings.append(CouplingSpec('hot', 'heat_beam_thermal_strain', 'heat', _PHYSICS))
    messages = [issue.message for issue in validate(spec) if 'nothing to raise' in issue.message]
    checks.add('refused: only a temperature', len(messages) == 1, messages)


def _check_bent(checks, results_by_name):
    table, columns = _columns(results_by_name['space'])
    solve = results_by_name['space'].session.physics[_PHYSICS].path_solve
    factors, limits = columns['load_factor'], np.flatnonzero(columns['limit_point'])
    checks.add('space: passes two limit points', limits.size == 2 and factors[-1] == 3.0,
               (table['limit_load_factors'], table['ended'], solve.warnings))
    checks.add_error('space: reaction', float(np.abs(columns['feet_F_y'] + factors * _BENT_LOAD['F_y']).max())
                     / abs(_BENT_LOAD['F_y']), _TRUSS_TOLERANCE)
    index = max(int(limits[0]) - 1, 1) if limits.size else 1
    static = results_by_name['space_static'].session.physics[_PHYSICS]
    points, values, constant = static._nodal_loads[0]
    ratio = factors[index] / _BENT_STATIC_FACTOR
    static._nodal_loads[0] = (points, [lambda t, value=value: ratio * value(t) for value in values], constant)
    static._dirty = True
    static.step()
    difference = np.abs(static._u - solve.points[index].state).max() / np.abs(static._u).max()
    checks.add_error('space: load control before the limit', float(difference), _TRUSS_TOLERANCE)


# ---- shell_snap_through: a shallow arch strip z = H sin(k x), k = pi / L, hinged at both ends, under a downward
# pressure p sin(k x). The arch stays a sine of height a (shallow arch, no shear strain; E A, E I per width):
#     p = E I k^4 (H - a) + E A k^4 (H^2 - a^2) a / 4,
# so the limit points lie at a^2 = (H^2 - 4 I / A) / 3. H = thickness: high enough to snap (H > thickness / sqrt 3), too
# low to tip over sideways first (that needs H > 2.345 x 2 sqrt(I / A) = 1.35 thickness). Neglected: (k H)^2 = 1e-3, the
# shear strain (2e-4), and the 16 flat pieces, (k h)^2 / 12 = 3e-3. Exact: a point before the limit is the state of the
# ordinary static solve at its load, and the reactions grow with the load factor alone.
# 'roof', 'roof_frame': two flat strips drawn apart, placed as a shallow roof, clamped at the eaves and joined at the
# ridge (matching nodes), and the same roof as a plane frame: other kinematics, other elements, the same limit loads
# within the error of 8 facets per slope, (0.5 / 8 / 0.5)^2 pi^2 / 12 = 1.3e-2 of the bending part.
_ARCH = (1.0, 0.125)
_ARCH_THICKNESS = 0.01
_ARCH_HEIGHT = _ARCH_THICKNESS
_ARCH_WAVE = math.pi / _ARCH[0]
_ARCH_TOLERANCE = 1e-2
_ARCH_EXACT_TOLERANCE = 1e-6


def _arch_pressure(height):
    bending = _YOUNGS * _ARCH_THICKNESS ** 3 / 12.0
    return _ARCH_WAVE ** 4 * (bending * (_ARCH_HEIGHT - height)
                              + _YOUNGS * _ARCH_THICKNESS * (_ARCH_HEIGHT ** 2 - height ** 2) * height / 4.0)


_ARCH_LIMIT_HEIGHT = math.sqrt((_ARCH_HEIGHT ** 2 - _ARCH_THICKNESS ** 2 / 3.0) / 3.0)
_ARCH_LOAD = 1.5 * _arch_pressure(_ARCH_LIMIT_HEIGHT)


_ROOF = (0.5, 0.02, 0.125)      # half span, rise, width
_ROOF_THICKNESS = 0.01
_ROOF_LOAD = 6e4                # N/m along the ridge: about twice its snap-through load
_ROOF_TOLERANCE = 1.5e-2


def _roof_shell(study, features, load=_ROOF_LOAD, **settings):
    """The roof of two joined patches; features beside its supports and load."""
    span, rise, width = _ROOF
    slope = math.hypot(span, rise)
    pieces, gap = {'left': 0.0, 'right': 1.0}, 1.0
    direction = {'left': (span / slope, rise / slope), 'right': (span / slope, -rise / slope)}
    start = {'left': (0.0, 0.0), 'right': (span, rise)}
    lines = {'eave_left': 0.0, 'ridge_left': slope, 'ridge_right': gap, 'eave_right': gap + slope}
    clamped = dict.fromkeys(('u_x', 'u_y', 'u_z', 'theta_x', 'theta_y', 'theta_z'), True)
    return ModelSpec(
        title='Self-test: roof of two strips', domain=DomainSpec(size_x=gap + slope, size_y=width),
        geometry=[*(GeometrySpec(name, 'rectangle', {'x0': x, 'x1': x + slope, 'y0': 0.0, 'y1': width})
                    for name, x in pieces.items()),
                  *(GeometrySpec(name, 'line', {'x0': x, 'y0': 0.0, 'x1': x, 'y1': width})
                    for name, x in lines.items()),
                  GeometrySpec('ridge', 'point', {'x': slope, 'y': 0.0})],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=list(pieces))],
        physics=[PhysicsSpec(_PHYSICS, 'shell', settings={
            'thickness': _ROOF_THICKNESS, 'large_deflection': True, **settings}, features=[
                *(FeatureSpec(f'place_{name}', 'patch', [name], {
                    'drawn_x': x, 'drawn_y': 0.0, 'position_x': start[name][0], 'position_y': 0.0,
                    'position_z': start[name][1], 'x_axis_x': direction[name][0], 'x_axis_y': 0.0,
                    'x_axis_z': direction[name][1], 'y_axis_x': 0.0, 'y_axis_y': 1.0, 'y_axis_z': 0.0})
                  for name, x in pieces.items()),
                FeatureSpec('weld', 'joint', ['ridge_left', 'ridge_right']),
                FeatureSpec('feet', 'line_constraint', ['eave_left', 'eave_right'], clamped),
                FeatureSpec('push', 'line_load', ['ridge_left'], {'f_x': 0.0, 'f_y': 0.0, 'f_z': -load}), *features])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=slope / 8.0, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study)


def _roof_specs():
    span, rise, width = _ROOF
    study = _path_study(largest_load_step=0.05)
    shell = _roof_shell(study, [FeatureSpec('u', 'shell_probe', ['ridge'], {'component': 'u_z'}),
                                FeatureSpec('path', 'equilibrium_path')])
    ends = [(0.0, 0.1), (span, 0.1 + rise), (2.0 * span, 0.1)]
    frame = ModelSpec(
        title='Self-test: roof as a frame', domain=DomainSpec(size_x=2.0 * span, size_y=0.2),
        geometry=[GeometrySpec(name, 'point', {'x': x, 'y': y}) for name, (x, y) in zip(('a', 'ridge', 'b'), ends)],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'frame', settings={'large_rotation': True}, features=[
            FeatureSpec('beams', 'member_table', params={
                'members': [[*a, 0.0, *b, 0.0] for a, b in zip(ends[:-1], ends[1:])], 'n_elements': 8,
                'area': _ROOF_THICKNESS * width, 'second_moment_z': _ROOF_THICKNESS ** 3 * width / 12.0}),
            FeatureSpec('feet', 'fixed', ['a', 'b']),
            FeatureSpec('push', 'nodal_load', ['ridge'], {'F_y': -_ROOF_LOAD * width}),
            FeatureSpec('u', 'frame_probe', ['ridge'], {'component': 'u_y'}),
            FeatureSpec('path', 'equilibrium_path')])],
        meshes=[MeshSpec(name='cells', kind='tensor', mode='uniform', dx=0.05)], solver_defaults=cpu_defaults(),
        study=study)
    return {'roof': shell, 'roof_frame': frame}


def _check_roof(checks, results_by_name):
    limits = []
    for name in ('roof', 'roof_frame'):
        table, columns = _columns(results_by_name[name])
        limits.append(table['limit_load_factors'])
        checks.add(f'{name}: a maximum and a minimum', len(limits[-1]) == 2 and table['last_load_factor'] == 1.0,
                   (limits[-1], table['ended']))
    solver = results_by_name['roof'].session.physics[_PHYSICS]
    checks.add('roof: matching nodes', solver._ties is None and solver._seam_nodes.size > 0,
               int(solver._seam_nodes.size))
    if len(limits[0]) == len(limits[1]) == 2:
        checks.add_error('roof: limit loads of shell and frame', float(np.abs(np.subtract(*limits)).max())
                         / limits[1][0], _ROOF_TOLERANCE)


def _arch_specs():
    def spec(factor, study, *more):
        wave = f'sin({_ARCH_WAVE!r}*x)'
        features = [FeatureSpec('hinges', 'pinned', ['x_lo', 'x_hi']),
                    FeatureSpec('width', 'constraint', ['y_lo', 'y_hi'],
                                {'u_y': True, 'theta_x': True, 'theta_z': True}),
                    FeatureSpec('push', 'pressure', ['all'], {'pressure': f'{-factor * _ARCH_LOAD!r}*{wave}'}),
                    FeatureSpec('u', 'shell_probe', ['centre'], {'component': 'u_z'}), *more]
        settings = {'surface': 'explicit', 'surface_height': f'{_ARCH_HEIGHT!r}*{wave}', 'newton_tolerance': 1e-9}
        return _shell_spec('shallow arch', _ARCH, 16, _ARCH_THICKNESS, features, study, settings,
                           {'centre': (0.5 * _ARCH[0], 0.0)})
    return {**_roof_specs(), 'path': spec(1.0, _path_study(), FeatureSpec('path', 'equilibrium_path')),
            'static': spec(_ARCH_STATIC_FACTOR, StudySpec(type=STATIONARY_STUDY))}


_ARCH_STATIC_FACTOR = 0.01       # load of the ordinary solve as built; the check raises it to a load of the path


def _check_arch(results_by_name):
    checks = SubChecks()
    table, columns = _columns(results_by_name['path'])
    solve = results_by_name['path'].session.physics[_PHYSICS].path_solve
    limits = np.array(table['limit_load_factors'])
    snaps = [limit.maximum for limit in solve.path.limits] == [True, False]
    checks.add('a maximum, then a minimum', snaps, (limits.tolist(), table['ended'], solve.warnings))
    if not snaps:
        return checks.result()
    exact = [_arch_pressure(sign * _ARCH_LIMIT_HEIGHT) / _ARCH_LOAD for sign in (1.0, -1.0)]
    checks.add_error('limit loads', float(np.abs(limits - exact).max()) / exact[0], _ARCH_TOLERANCE)
    curve = _arch_pressure(_ARCH_HEIGHT + columns['u']) / _ARCH_LOAD
    checks.add_error('points on the curve', float(np.abs(columns['load_factor'] - curve).max()) / exact[0],
                     _ARCH_TOLERANCE)
    first, last = np.flatnonzero(columns['limit_point'])
    counts = columns['unstable_motions']
    checks.add('stable, one unstable motion, stable', bool(
        not np.any(counts[:first]) and np.all(counts[first + 1:last] == 1) and not np.any(counts[last + 1:])),
        counts.tolist())
    checks.add('ends at the full load', table['last_load_factor'] == 1.0 and not solve.warnings, solve.warnings)
    static = results_by_name['static'].session.physics[_PHYSICS]
    index = first - 1
    values, _, constant = static._pressures[0]
    static._pressures[0] = (values, lambda t: columns['load_factor'][index] / _ARCH_STATIC_FACTOR, constant)
    static._dirty = True
    static._static_solve()
    difference = np.abs(static._u - solve.points[index].state).max() / np.abs(static._u).max()
    checks.add_error('load control before the limit', float(difference), _ARCH_EXACT_TOLERANCE)
    total = columns['hinges_F_z'][-1]
    checks.add_error('reactions grow with the load', float(
        np.abs(columns['hinges_F_z'] - total * columns['load_factor']).max()) / total, _ARCH_EXACT_TOLERANCE)
    checks.add_error('total reaction', abs(total / (2.0 / _ARCH_WAVE * _ARCH[1] * _ARCH_LOAD) - 1.0), _ARCH_TOLERANCE)
    _check_roof(checks, results_by_name)
    return checks.result()


# ---- shell_buckled_refused: a strip of length L and thickness h, clamped at x = 0, free at x = L, under a compressive
# force per width N: it buckles at N_cr = pi^2 E h^3 / (48 L^2) (nu = 0). At h / L = 1e-3 the strain there is 2e-7,
# below the Newton tolerance, so the straight state converges in one iteration: the pivot signs of that iteration's
# tangent are those of the unloaded strip. The strip runs at half the critical force, the check raises the force to twice it.
_STRIP = (1.0, 0.25)
_STRIP_THICKNESS = 1e-3
_CRITICAL_FORCE = math.pi ** 2 * _YOUNGS * _STRIP_THICKNESS ** 3 / (48.0 * _STRIP[0] ** 2)


def _buckled_specs():
    features = [FeatureSpec('root', 'fixed', ['x_lo']),
                FeatureSpec('push', 'edge_load', ['x_hi'], {'f_x': -0.5 * _CRITICAL_FORCE, 'f_z': 0.0})]
    return {'strip': _shell_spec('compressed strip', _STRIP, 4, _STRIP_THICKNESS, features,
                                 StudySpec(type=STATIONARY_STUDY))}


def _check_buckled(results_by_name):
    checks = SubChecks()
    solver = results_by_name['strip'].session.physics[_PHYSICS]
    accepted = solver.work_counters()
    checks.add('converged in one iteration', accepted['newton_iterations'] == 1, accepted['newton_iterations'])
    edges = solver._edge_loads[0]
    pushed = [(edges[0], (lambda t: -1.5 * _CRITICAL_FORCE, lambda t: 0.0, lambda t: 0.0), False)]
    solver._edge_loads.extend(pushed)
    solver._dirty = True
    checks.add_raises('refused at twice the buckling load', lambda: solver._static_solve())
    checks.add('still one iteration', solver.work_counters()['newton_iterations'] == accepted['newton_iterations'] + 1)
    return checks.result()


LOAD_PATH_CASES = (
    SelfTestCase(
        name='arc_length_two_bar',
        label='Arc length: two-bar truss behind a spring',
        description=('The arc-length core alone on three unknowns: limit loads +- 2 / (3 sqrt 3) E A (H / L)^3, points '
                     f'on the closed-form curve ({_CORE_TOLERANCE:g}), snap-back behind a soft spring only, a dead '
                     'load, one unstable motion between the limit points, and a reported branch point of a narrow '
                     'truss; three parts in series whose strengths differ by 0.1 % snap one after the other, and a '
                     'closed curve of equilibria ends at its start. error = number of failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_two_bar),
    SelfTestCase(
        name='load_path_truss',
        label='Load path: snap-through of a two-bar truss (frame)',
        description=('A load_path study of a shallow two-bar truss with a constant part of the load: points, limit '
                     f'loads and support reactions against the exact curve ({_TRUSS_TOLERANCE:g}), stability, the stop '
                     'at a probe value, peak force and jump of load_cycle; the same truss moved by a support through '
                     'its snap and against a stop; a bent beam in space against the ordinary static solve before its '
                     'limit point, with its reactions; a coupled temperature alone is nothing to raise by default. '
                     'error = number of failed sub-checks, tolerance 0.'),
        specs=_truss_specs, check=_check_truss),
    SelfTestCase(
        name='shell_snap_through',
        label='Load path: snap-through of a shallow shell strip',
        description=('A load_path study of a hinged sine arch strip under a sine pressure, 16 cells long: limit loads '
                     f'and points against the shallow-arch solution ({_ARCH_TOLERANCE:g}), one unstable motion between '
                     'the limit points, the end exactly at the full load, the state before the maximum equal to the '
                     f'ordinary static solve ({_ARCH_EXACT_TOLERANCE:g}), and the support reactions; a roof of two '
                     f'joined strips against the same frame ({_ROOF_TOLERANCE:g}). error = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=_arch_specs, check=_check_arch),
    SelfTestCase(
        name='shell_buckled_refused',
        label='Shell: a compressed strip beyond its buckling load is refused',
        description=('A clamped-free strip of thickness 1e-3 of its length, 4 cells long, large_deflection: straight '
                     'at half its Euler load pi^2 E h^3 / (48 L^2), refused as unstable at twice it, although Newton '
                     'converges there in one iteration. error = number of failed sub-checks, tolerance 0.'),
        specs=_buckled_specs, check=_check_buckled),
)
