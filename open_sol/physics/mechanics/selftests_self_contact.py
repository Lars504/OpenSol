"""Self-tests of the nonlinear_solid self_contact (self_contact.py; definition_nonlinear_solid registers them): pairs,
force and tangent on a C-shaped body with thin arms, the direction of the pairs in a flattened ring, two blocks pressed
together through one selection, a slot closing in a block against its symmetric half, and a first step whose prediction
throws the faces across each other. CPU."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, RefinementSpec, StudySpec
from .selftests_contact import (_AUGMENTED, _FD_TOLERANCE, _MU, _PATCH, _PATCH_MATERIALS, _STEEL, _SYMMETRY_TOLERANCE,
                                _TANGENT_JITTER, _TANGENT_PRESS, _TANGENT_SLIP, _edges_at, _float32_material,
                                _pair_states, _patch_specs, _spec, _table, _tangent_errors)

# ---- nonlinear_solid_self_contact_pairs (no model run). C body 6 x 1.22 mm: a web 1 mm wide on the left, two arms 0.6
# mm thick (two cells) apart by a slot of 20 um, edges of 0.3 to 0.56 mm, so the default margin (1.1 mm) reaches through
# the arms. The upper arm moved down by 30 um (an overlap of 10 um; its root, the end of the slot,
# stays) with random node offsets of 2 um: the pairs join the
# two faces of the slot alone, one of them the slave; force = that of a contact_pair of the two faces (1e-12), zero sum
# and moment; the tangent with friction as in nonlinear_solid_contact_tangent. Ring (inner radius 1, 24 sides) mapped to
# a flat one: the slaves are all on the same side. A deep overlap and edges inside the body are refused.
_WEB, _LENGTH, _ARM, _SLOT = 1e-3, 6e-3, 0.6e-3, 20e-6
_EXACT = 1e-12
_RING_SIDES = 24


def _c_mesh():
    from ...fem.mesh import build_triangle_mesh
    x = np.concatenate([[0.0, 0.5 * _WEB], np.linspace(_WEB, _LENGTH, 10)])
    y = np.array([0.0, 0.5 * _ARM, _ARM, _ARM + _SLOT, 1.5 * _ARM + _SLOT, 2.0 * _ARM + _SLOT])
    number = np.arange(len(x) * len(y)).reshape(len(x), len(y))
    triangles = []
    for i in range(len(x) - 1):
        for j in range(len(y) - 1):
            if j == 2 and x[i] >= _WEB - 1e-12:   # the slot
                continue
            a, b, c, d = number[i, j], number[i + 1, j], number[i + 1, j + 1], number[i, j + 1]
            triangles += [(a, b, c), (a, c, d)]
    points = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1).reshape(-1, 2)
    return build_triangle_mesh(points, np.array(triangles), window=(0.0, 0.0, _LENGTH, y[-1]))


def _ring_mesh():
    from ...fem.mesh import build_triangle_mesh
    angles = 2.0 * math.pi * np.arange(_RING_SIDES) / _RING_SIDES
    points = np.concatenate([radius * np.column_stack([np.cos(angles), np.sin(angles)]) for radius in (1.0, 1.3)])
    triangles = []
    for a in range(_RING_SIDES):
        b = (a + 1) % _RING_SIDES
        triangles += [(a, a + _RING_SIDES, b + _RING_SIDES), (a, b + _RING_SIDES, b)]
    return build_triangle_mesh(points, np.array(triangles), window=(-1.3, -1.3, 1.3, 1.3))


def _outline(mesh) -> np.ndarray:
    return np.flatnonzero(mesh.edge_elements[:, 1] < 0).astype(np.int64)


def _check_pairs(results_by_name):
    from ...fem.dofs import lagrange_dofs
    from .contact_pair import MortarContactPair
    from .self_contact import SelfContact
    checks = SubChecks()
    mesh = _c_mesh()
    outline = _outline(mesh)
    slot = [_edges_at(mesh, height) for height in (_ARM, _ARM + _SLOT)]
    slot = [edges[mesh.points[mesh.edges[edges].astype(np.int64)][..., 0].min(axis=1) > _WEB - 1e-12] for edges in slot]
    rng = np.random.default_rng(20261224)
    for order in (1, 2):
        dofs = lagrange_dofs(mesh, order)
        n_vector = 2 * dofs.n_dofs
        points = dofs.dof_points()
        upper = (points[:, 1] > _ARM + 0.5 * _SLOT) & (points[:, 0] > _WEB + 1e-12)
        displacement = rng.uniform(-_TANGENT_JITTER, _TANGENT_JITTER, (dofs.n_dofs, 2))
        displacement[upper, 1] -= _TANGENT_PRESS
        displacement[np.abs(points[:, 0] - _WEB) < 1e-12] = 0.0
        committed = displacement.copy()
        committed[upper, 0] -= _TANGENT_SLIP
        displacement = displacement.ravel()
        contact = SelfContact('fold', np.arange(mesh.n_edges), 100.0, 'penalty')
        contact.bind(dofs, dofs, dofs.n_dofs, False, _STEEL[0])
        checks.add(f'P{order}: only the outline takes part', np.array_equal(contact.slave_edges, outline))
        contact.refresh_candidates(displacement)
        # the oriented edges keep the order of slave_edges: every outline edge bounds the solid
        used = [np.unique(contact.slave_edges[index]) for index in (contact.pair_slave, contact.pair_master)]
        checks.add(f'P{order}: pairs across the slot alone', sorted(edges.tolist() for edges in used)
                   == sorted(edges.tolist() for edges in slot), [len(edges) for edges in used])
        pair = MortarContactPair('pair', used[0], used[1], 100.0, 'penalty', search_distance=contact.margin)
        pair.bind(dofs, dofs, dofs.n_dofs, False, _STEEL[0])
        pair.refresh_candidates(displacement)
        force, _, record = contact.evaluate(displacement, 0.0, n_vector)
        checks.add_error(f'P{order}: force of the pair', max_relative_error(
            force, pair.evaluate(displacement, 0.0, n_vector)[0]), _EXACT)
        checks.add(f'P{order}: pressed', bool((record['pressure'] > 0.0).any()))
        nodal, positions = force.reshape(-1, 2), points + displacement.reshape(-1, 2)
        size = np.linalg.norm(nodal, axis=1).sum()
        checks.add_error(f'P{order}: force balance', np.linalg.norm(nodal.sum(axis=0)) / size, _EXACT)
        moment = np.sum(positions[:, 0] * nodal[:, 1] - positions[:, 1] * nodal[:, 0])
        checks.add_error(f'P{order}: moment balance', abs(moment) / (size * _LENGTH), _EXACT)
        rubbing = SelfContact('rubbing', outline, 100.0, _AUGMENTED, friction=_MU)
        rubbing.bind(dofs, dofs, dofs.n_dofs, False, _STEEL[0])
        rubbing.refresh_candidates(displacement)
        rubbing.committed = committed.ravel()
        _pair_states(rubbing, displacement, n_vector)
        errors = _tangent_errors(rubbing, displacement, n_vector, rng)
        checks.add_error(f'P{order}: tangent', errors['fd'], _FD_TOLERANCE)
        checks.add_error(f'P{order}: symmetry', errors['symmetry'], _SYMMETRY_TOLERANCE)
        checks.add(f'P{order}: mixed states', min(errors[name] for name in ('active', 'inactive', 'stick', 'slip')) > 0,
                   errors)
        deep = displacement.reshape(-1, 2).copy()
        deep[upper, 1] -= 0.1 * _ARM
        record = contact.evaluate(deep.ravel(), 0.0, n_vector)[2]
        checks.add_raises(f'P{order}: a deep overlap is refused', lambda: contact.accept(record))
        ring = _ring_mesh()
        dofs = lagrange_dofs(ring, order)
        points = dofs.dof_points()
        inner = _outline(ring)
        inner = inner[np.linalg.norm(ring.points[ring.edges[inner].astype(np.int64)], axis=2).max(axis=1) < 1.1]
        hole = SelfContact('hole', inner, 100.0, 'penalty')
        hole.bind(dofs, dofs, dofs.n_dofs, False, _STEEL[0])
        hole.refresh_candidates((points * np.array([0.3, -0.92])).ravel())
        middle = ring.points[ring.edges[hole.slave_edges].astype(np.int64)].mean(axis=1)[:, 1]
        slaves, masters = middle[np.unique(hole.pair_slave)], middle[np.unique(hole.pair_master)]
        checks.add(f'P{order}: one side of the flat ring is the slave',
                   len(slaves) >= _RING_SIDES // 2 - 2 and slaves.min() * slaves.max() > 0.0
                   and masters.min() * masters.max() > 0.0 and slaves[0] * masters[0] < 0.0,
                   [len(slaves), len(masters)])
    return checks.result()


# ---- nonlinear_solid_self_contact_blocks (builder): the two blocks of nonlinear_solid_contact_patch, both in the
# selection of one self_contact feature, augmented Lagrangian: the same closed form (uniform pressure) within 1e-6.
_PATCH_TOLERANCE = 1e-6


def _block_specs():
    specs = {}
    for name in ('linear_augmented', 'quadratic_augmented'):
        spec = _patch_specs()[name]
        features = spec.physics[0].features
        index = next(i for i, feature in enumerate(features) if feature.type == 'contact_pair')
        params = {key: value for key, value in features[index].params.items() if key != 'master'}
        features[index] = FeatureSpec('interface', 'self_contact', ['upper', 'lower'], params)
        specs[name] = spec
    return specs


def _check_blocks(results_by_name):
    compliance = 0.0
    for youngs, poisson in (_float32_material(material) for material in _PATCH_MATERIALS.values()):
        compliance += _PATCH['height'] * (1.0 + poisson) * (1.0 - 2.0 * poisson) / (youngs * (1.0 - poisson))
    pressure = _PATCH['press'] / compliance
    checks = SubChecks()
    for name, results in results_by_name.items():
        table = _table(results, 'interface')
        checks.add_relative(f'{name}: pressure_max', table['pressure_max'], pressure, _PATCH_TOLERANCE)
        checks.add_relative(f'{name}: F_n', table['F_n'], pressure * _PATCH['width'], _PATCH_TOLERANCE)
        checks.add_relative(f'{name}: contact_length', table['contact_length'], _PATCH['width'], _PATCH_TOLERANCE)
    return checks.result()


# ---- nonlinear_solid_self_contact_hole (builder): the right half (rollers on the symmetry plane) of a linear elastic
# block 8 x 8 mm with a slot 4 x 0.4 mm with round ends in its middle, clamped below and pushed down by 0.7 mm at its
# clamped top: the slot closes from its middle outwards (an elliptic one would close everywhere at once, which costs the
# pair many cut steps). By symmetry the upper quarter behaves the same against a rigid plane at mid-height
# (rollers there beside the slot, half the push, rigid_contact): F_n, contact length and the push force agree up to the
# meshes and the penalty (both penetrate by p / eps ~ 1e-3 edge lengths). P2, five load steps.
_HOLE = {'half': 4e-3, 'a': 2e-3, 'b': 0.2e-3, 'push': 0.7e-3, 'cell': 0.6e-3, 'fine': 0.15e-3}
_HOLE_TOLERANCES = {'F_n': 0.03, 'contact_length': 0.15, 'push': 0.01}   # two meshes; whole nodes count (a priori)


def _hole_spec(full):
    half, push = _HOLE['half'], _HOLE['push']
    height, centre = (2.0 * half, half) if full else (half, 0.0)
    settings = {'material_model': 'linear_elastic', 'discretization': 'quadratic', 'load_steps': 5}
    contact = {'method': 'penalty'}
    if full:
        features = [FeatureSpec('foot', 'fixed', ['y_lo']), FeatureSpec('mirror', 'roller', ['x_lo']),
                    FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': 0.0, 'u_y': -push}),
                    FeatureSpec('hole_faces', 'self_contact', ['hole'], contact)]
    else:
        features = [FeatureSpec('mirrors', 'roller', ['x_lo', 'y_lo']),
                    FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': 0.0, 'u_y': -0.5 * push}),
                    FeatureSpec('hole_faces', 'rigid_contact', ['hole'],
                                {'shape': 'plane', 'point_x': 0.0, 'point_y': 0.0, 'normal_x': 0.0, 'normal_y': 1.0,
                                 **contact})]
    spec = _spec(f"closing hole, {'half' if full else 'quarter'}", (half, height), settings, features,
                 [('plastic', (1e9, 0.3), ['all'])],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_HOLE['cell'],
                          refinements=[RefinementSpec('hole', _HOLE['fine'])]),
                 StudySpec(type=STATIONARY_STUDY),
                 geometry=[GeometrySpec('hole', 'rounded_rectangle', {
                     'x0': -_HOLE['a'], 'x1': _HOLE['a'], 'y0': centre - _HOLE['b'], 'y1': centre + _HOLE['b'],
                     'r': _HOLE['b']})])
    spec.materials.append(MaterialSpec('void', properties={'youngs_modulus': 0.0}, selection=['hole']))
    return spec


def _hole_specs():
    return {'half': _hole_spec(True), 'quarter': _hole_spec(False)}


def _check_hole(results_by_name):
    checks = SubChecks()
    half, quarter = (_table(results_by_name[name], 'hole_faces') for name in ('half', 'quarter'))
    checks.add_relative('F_n', half['F_n'], quarter['F_n'], _HOLE_TOLERANCES['F_n'])
    checks.add_relative('contact_length', half['contact_length'], quarter['contact_length'],
                        _HOLE_TOLERANCES['contact_length'])
    push = [float(results_by_name[name].result('structure', 'push')['F_y']) for name in ('half', 'quarter')]
    checks.add_relative('push force', push[0], push[1], _HOLE_TOLERANCES['push'])
    checks.add_error('tangential resultant', abs(half['F_x']) / half['F_n'], _HOLE_TOLERANCES['F_n'])
    checks.add_bound('overlap', -half['gap_min'], 0.01 * _HOLE['fine'])
    checks.add_bound('half of the slot is closed', half['contact_length'], 0.5 * _HOLE['a'], at_least=True)
    return checks.result(half=half, quarter=quarter)


# ---- nonlinear_solid_thrown_contact (builder): a block that starts at a speed on material at rest, with a stiffness
# damping so strong that the displacement predicted for the first step throws the two faces of a slot across each other:
# there a node has more candidate edges than the search allows. The step starts from the present displacement instead.
def _thrown_specs():
    width = 1.5
    boxes = {'low': (0.0, width, 0.0, 1.0), 'web': (0.0, 0.5, 1.0, 1.25), 'up': (0.0, width, 1.25, 3.0),
             'block': (0.0, width, 2.0, 3.0)}
    features = [FeatureSpec('foot', 'fixed', ['y_lo']),
                FeatureSpec('faces', 'self_contact', ['low', 'web', 'up'], {'search_distance': 1.5}),
                FeatureSpec('start', 'initial_values', ['block'], {'v_y': -0.05})]
    settings = {'material_model': 'neo_hookean', 'discretization': 'linear', 'time_integration': 'generalized_alpha',
                'time_step': 0.1, 'rayleigh_beta': 100.0}
    spec = _spec('a block thrown by damping', (width, 3.0), settings, features, [('soft', (1.0, 0.3), list(boxes))],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.125),
                 StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 0.1, 'n_snapshots': 2}),
                 geometry=[GeometrySpec(name, 'rectangle', {'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1})
                           for name, (x0, x1, y0, y1) in boxes.items()])
    spec.materials[0].properties['rho'] = 1.0
    return {'thrown': spec}


def _check_thrown(results_by_name):
    checks = SubChecks()
    results = results_by_name['thrown']
    checks.add('completed', results.status == 'completed', results.status)
    texts = results.summary()['warnings']
    checks.add('the velocity jump is told', any('initial velocity jumps by 0.05' in text for text in texts), texts)
    return checks.result()


SELF_CONTACT_CASES = (
    SelfTestCase(
        name='nonlinear_solid_self_contact_pairs',
        label='Nonlinear solid self-contact: pairs, force and tangent',
        description=('The outline of a C-shaped body with thin arms against itself, P1 and P2: only the two faces of the '
                     'slot pair, one of them the slave; the force equals that of a contact_pair of the two faces and '
                     f'balances ({_EXACT:g}); tangent with friction against central differences ({_FD_TOLERANCE:g}); a '
                     'flattened ring has its slaves on one side; a deep overlap is refused. error = number of failed '
                     'sub-checks (tolerance 0).'),
        specs=dict, check=_check_pairs),
    SelfTestCase(
        name='nonlinear_solid_self_contact_blocks',
        label='Nonlinear solid self-contact: patch test of two blocks in one selection',
        description=('Two blocks with non-matching meshes pressed together through one self_contact feature, P1 and P2, '
                     f'augmented Lagrangian: uniform pressure, F_n and contact length within {_PATCH_TOLERANCE:g} of '
                     'uniaxial strain. error = number of failed sub-checks (tolerance 0).'),
        specs=_block_specs, check=_check_blocks),
    SelfTestCase(
        name='nonlinear_solid_self_contact_hole',
        label='Nonlinear solid self-contact: a slot that closes',
        description=('A slot with round ends in an elastic block pushed until its middle closes, against the quarter model '
                     'on a rigid symmetry plane: contact force, contact length and push force within '
                     f"{_HOLE_TOLERANCES['F_n']:g}, {_HOLE_TOLERANCES['contact_length']:g} and "
                     f"{_HOLE_TOLERANCES['push']:g}. error = number of failed sub-checks (tolerance 0)."),
        specs=_hole_specs, check=_check_hole),
    SelfTestCase(
        name='nonlinear_solid_thrown_contact',
        label='Nonlinear solid contact: a predicted displacement that throws the faces',
        description=('One step of a block that starts at a speed beside material at rest, with rayleigh_beta: the '
                     'predicted displacement has too many contact candidates, so the step starts from the present one '
                     'and completes; the velocity jump is a warning. error = number of failed sub-checks '
                     '(tolerance 0).'),
        specs=_thrown_specs, check=_check_thrown),
)
