"""Self-tests of the nonlinear_solid contact (contact.py rigid obstacles with friction, contact_pair.py mortar pairs;
definition_nonlinear_solid registers them): the consistent tangent against central differences of the contact force
(CPU, no run), the mortar patch test on non-matching meshes, two-cylinder Hertz, a block pressed and then sheared on a
rigid plane with Coulomb friction (stick, then gross sliding at |F_t| = mu F_n), Cattaneo-Mindlin partial slip of a
cylinder and an axisymmetric rigid sphere on a block (Hertz a^3 = 3 F R / (4 E*))."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, StudySpec)

_PHYSICS = 'structure'
_TYPE = 'nonlinear_solid'   # = definition_nonlinear_solid.NONLINEAR_SOLID_TYPE_NAME (selftests import no definition)
_STEEL = (200e9, 0.3)
_AUGMENTED = 'augmented_lagrangian'


def _spec(title, size, settings, features, materials, mesh, study, geometry=(), derived=()):
    """One nonlinear_solid model, cpu backend; materials [(name, (E, nu), selection)]."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=[MaterialSpec(name, properties={'youngs_modulus': youngs, 'poisson_ratio': poisson},
                                selection=list(selection)) for name, (youngs, poisson), selection in materials],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=dict(settings), features=list(features))],
        meshes=[mesh], solver_defaults=cpu_defaults(), study=study, derived_values=list(derived))


def _rectangle(name, x0, y0, x1, y1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})


def _circle(name, cx, cy, radius):
    return GeometrySpec(name, 'circle', {'cx': cx, 'cy': cy, 'r': radius})


def _table(results, feature) -> dict:
    """{column: float} of a contact feature's table (CONTACT_TABLE_COLUMNS after 'feature')."""
    table = results.result(_PHYSICS, feature)
    return {name: float(table[name]) for name in table['columns'][1:]}


def _plane_modulus(youngs, poisson) -> float:
    return youngs / (1.0 - poisson * poisson)


def _float32_material(material):
    return tuple(float32_value(value) for value in material)


# ---- nonlinear_solid_contact_tangent (CPU, no run): two disconnected rectangular blocks (lower 4 x 1 mm, 1 mm
# cells; upper 3.6 x 1 mm, 0.72 mm cells, 20 um above), P1 and P2, at a deformed state (upper 30 um down, random
# 2 um node jitter). Contacts: a tilted plane and a bore on the lower bottom, a disc on the upper top (augmented,
# friction), a frictionless penalty mortar pair and a frictional augmented one (upper bottom on lower top). The
# multipliers and friction states are set so trial pressures / tractions sit at +-half a 10 um penalty stress: active
# and inactive, stick and slip nodes mixed, none near a switch. K du against -(f(u + du) - f(u - du)) / 2 (mortar
# segment ends frozen: the linearisation keeps them) within 1e-6 of |df|, and K symmetric within 1e-12 of max |K|.
_TANGENT_SIZES = {'lower': ((0.0, 4e-3, 4), (0.0, 1e-3, 2)), 'upper': ((0.2e-3, 3.8e-3, 5), (1.02e-3, 2.02e-3, 2))}
_TANGENT_PRESS = 30e-6      # upper block moved down [m]
_TANGENT_JITTER = 2e-6      # random node displacement [m]
_TANGENT_SLIP = 3e-6        # committed tangential offset [m]
_TANGENT_STATE = 1e-5       # trial pressures / tractions at +-eps x half this [m]
_FD_STEP = 1e-8             # du entries uniform in +-this [m]
_FD_TOLERANCE = 1e-6
_SYMMETRY_TOLERANCE = 1e-12
_MU = 0.3


def _two_block_mesh():
    """Structured triangle mesh of the two blocks of _TANGENT_SIZES (no shared node)."""
    from ...fem.mesh import build_triangle_mesh
    points, triangles, offset = [], [], 0
    for (x0, x1, n_x), (y0, y1, n_y) in _TANGENT_SIZES.values():
        grid_x, grid_y = np.meshgrid(np.linspace(x0, x1, n_x + 1), np.linspace(y0, y1, n_y + 1), indexing='ij')
        points.append(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        for i in range(n_x):
            for j in range(n_y):
                a, b = offset + i * (n_y + 1) + j, offset + (i + 1) * (n_y + 1) + j
                triangles += [(a, b, b + 1), (a, b + 1, a + 1)]
        offset += (n_x + 1) * (n_y + 1)
    top = max(sizes[1][1] for sizes in _TANGENT_SIZES.values())
    return build_triangle_mesh(np.concatenate(points), np.array(triangles), window=(0.0, 0.0, 4e-3, top))


def _edges_at(mesh, y) -> np.ndarray:
    """Mesh edges with both nodes at height y."""
    ends = mesh.points[mesh.edges.astype(np.int64)]
    return np.flatnonzero(np.all(np.abs(ends[..., 1] - y) <= 1e-12, axis=1)).astype(np.int64)


def _signs(count, period) -> np.ndarray:
    """+1, except -1 at every `period`-th entry (from the second)."""
    signs = np.ones(count)
    signs[1::period] = -1.0
    return signs


def _bound_factors(count) -> np.ndarray:
    """Friction bound / |trial traction|: 0.5 (slip) at every third entry, else 2 (stick)."""
    return np.where(np.arange(count) % 3 == 2, 0.5, 2.0)


def _rigid_states(contact, displacement, n_vector) -> None:
    """Multipliers and friction states of a rigid contact putting its trial values at +-eps x _TANGENT_STATE / 2."""
    gap = contact.gap(displacement, 0.0)
    shape, count = gap.shape, gap.size
    half = 0.5 * _TANGENT_STATE
    contact.multipliers = contact.penalty * (gap + half * _signs(count, 3).reshape(shape))
    record = contact.evaluate(displacement, 0.0, n_vector)[2]
    contact.committed_s = record['s'] - _TANGENT_SLIP
    contact.tangential = np.zeros(shape)
    contact.bound_pressure = np.full(shape, 1e300)
    sticking = contact.evaluate(displacement, 0.0, n_vector)[2]['traction']   # = -eps_T slip
    trial = contact.tangential_penalty * half
    contact.tangential = _signs(count, 2).reshape(shape) * trial - sticking
    contact.bound_pressure = _bound_factors(count).reshape(shape) * trial / _MU


def _pair_states(pair, displacement, n_vector) -> None:
    """The same for a mortar pair (augmented): G_A / m_A read back from a large multiplier, then the states."""
    contributing = pair.contributing
    large = 2.0 * float(pair.penalty.max()) * pair.margin
    pair.multipliers = np.full(pair.slave_nodes.size, large)
    pair.tangential = np.zeros(pair.slave_nodes.size)
    pair.bound_pressure = np.full(pair.slave_nodes.size, 1e300)
    record = pair.evaluate(displacement, 0.0, n_vector)[2]
    scaled_gap = np.where(contributing, (large - record['pressure']) / np.where(contributing, pair.penalty, 1.0), 0.0)
    half = 0.5 * _TANGENT_STATE
    count = pair.slave_nodes.size
    pair.multipliers = pair.penalty * (scaled_gap + half * _signs(count, 3))
    trial = pair.tangential_penalty * half
    pair.tangential = _signs(count, 2) * trial - record['traction']
    pair.bound_pressure = _bound_factors(count) * trial / _MU


def _tangent_errors(contact, displacement, n_vector, rng) -> dict:
    """FD and symmetry errors of one contact at a displacement, with the stick / slip / active counts."""
    from ...fem.fixed_pattern import FixedPatternCsr
    force, contact_tangent, record = contact.evaluate(displacement, 0.0, n_vector)
    if hasattr(contact, 'frozen_segments'):
        contact.frozen_segments = contact.last_segments
    pattern = FixedPatternCsr(n_vector, contact.groups)
    data = pattern.zeros()
    for index, (members, blocks) in enumerate(contact_tangent()):
        pattern.add(data, index, blocks, elements=members)
    tangent = pattern.full(data).toarray()
    step = rng.uniform(-_FD_STEP, _FD_STEP, n_vector)
    plus = contact.evaluate(displacement + step, 0.0, n_vector)[0]
    minus = contact.evaluate(displacement - step, 0.0, n_vector)[0]
    difference = -0.5 * (plus - minus)
    scale = max(float(np.linalg.norm(difference)), 1e-300)
    if hasattr(contact, 'frozen_segments'):
        contact.frozen_segments = None
    pressure, stick = record['pressure'], record['stick']
    sliding = (record['traction'] != 0.0) & ~stick
    return {'fd': float(np.linalg.norm(tangent @ step - difference)) / scale,
            'symmetry': float(np.abs(tangent - tangent.T).max()) / max(float(np.abs(tangent).max()), 1e-300),
            'active': int(np.count_nonzero(pressure > 0.0)), 'inactive': int(np.count_nonzero(pressure == 0.0)),
            'stick': int(np.count_nonzero(stick)), 'slip': int(np.count_nonzero(sliding)),
            'force_norm': float(np.linalg.norm(force))}


def _check_tangent(results_by_name):
    from ...fem.dofs import lagrange_dofs
    from .contact import RigidPlaneContact
    from .contact_pair import MortarContactPair
    checks = SubChecks()
    details = {}
    mesh = _two_block_mesh()
    (_, lower_top, _), (upper_bottom, upper_top, _) = (sizes[1] for sizes in _TANGENT_SIZES.values())
    lower_bottom = _TANGENT_SIZES['lower'][1][0]
    youngs = _STEEL[0]
    rng = np.random.default_rng(20261208)
    for order in (1, 2):
        dofs = lagrange_dofs(mesh, order)
        n_vector = 2 * dofs.n_dofs
        points = dofs.dof_points()
        displacement = rng.uniform(-_TANGENT_JITTER, _TANGENT_JITTER, (dofs.n_dofs, 2))
        displacement[points[:, 1] > lower_top + 1e-9, 1] -= _TANGENT_PRESS
        displacement = displacement.ravel()
        committed = displacement.reshape(-1, 2).copy()
        committed[points[:, 1] > lower_top + 1e-9, 0] -= _TANGENT_SLIP
        rigid = {
            'plane': RigidPlaneContact('plane', _edges_at(mesh, lower_bottom), (0.0, 5e-6), (0.2, 1.0),
                                       lambda t: (0.0, 0.0), 100.0, _AUGMENTED, friction=_MU),
            'bore': RigidPlaneContact('bore', _edges_at(mesh, lower_bottom), (2e-3, 6e-3), (0.0, 1.0),
                                      lambda t: (0.0, 0.0), 100.0, _AUGMENTED, friction=_MU, shape='bore',
                                      radius=6e-3),
            'disc': RigidPlaneContact('disc', _edges_at(mesh, upper_top), (2e-3, upper_top + 3e-3), (0.0, 1.0),
                                      lambda t: (0.0, 0.0), 100.0, _AUGMENTED, friction=_MU, shape='disc',
                                      radius=3e-3)}
        pairs = {'pair_frictionless': MortarContactPair('pair_frictionless', _edges_at(mesh, upper_bottom),
                                                        _edges_at(mesh, lower_top), 100.0, 'penalty'),
                 'pair_friction': MortarContactPair('pair_friction', _edges_at(mesh, upper_bottom),
                                                    _edges_at(mesh, lower_top), 100.0, _AUGMENTED, friction=_MU)}
        for name, contact in {**rigid, **pairs}.items():
            contact.bind(dofs, dofs, dofs.n_dofs, False, youngs)
            if name in rigid:
                _rigid_states(contact, displacement, n_vector)
            else:
                contact.refresh_candidates(displacement)
                if contact.friction > 0.0:
                    contact.committed = committed.ravel()
                    _pair_states(contact, displacement, n_vector)
            errors = _tangent_errors(contact, displacement, n_vector, rng)
            label = f'P{order} {name}'
            details[label] = errors
            checks.add_error(f'{label} tangent vs central difference', errors['fd'], _FD_TOLERANCE)
            checks.add_error(f'{label} symmetry', errors['symmetry'], _SYMMETRY_TOLERANCE)
            checks.add(f'{label} active and inactive nodes', errors['active'] > 0 and errors['inactive'] > 0
                       if contact.augmented else errors['active'] > 0)
            if contact.friction > 0.0:
                checks.add(f'{label} stick and slip nodes', errors['stick'] > 0 and errors['slip'] > 0)
    return checks.result(**details)


# ---- nonlinear_solid_contact_patch: two blocks 10 x 5 mm (upper E 200 GPa, lower 70 GPa, nu 0.3) 0.2 mm apart,
# non-matching meshes (upper 1 mm, lower 0.7 mm; both about 0.35 mm along the interface), rollers on x_lo, x_hi, y_lo,
# the top pushed down by the clearance + 10 um (2 load steps), the upper block the slave, search_distance 0.5 mm (the
# default, twice the longest edge of the outlines, only widens the node rows). Uniaxial strain:
# sigma_yy = -d / (H1 / M1 + H2 / M2), M = E (1 - nu) / ((1 + nu)(1 - 2 nu)), in every element of both blocks (max and
# min, float32 fields) and the contact pressure = |sigma_yy| at every slave node (pressure_max, and pressure_max x
# contact_length = F_n: uniform), P1 and P2. Augmented Lagrangian (Newton tolerance 1e-9, rounds to 1e-8): the closed
# form within 1e-6; penalty (penetration p / eps adds compliance): uniform within 1e-6, its level not compared (eps_A
# follows the slave edge lengths, which the mesher leaves uneven by ~1e-4: ~2e-7).
_PATCH = {'width': 10e-3, 'height': 5e-3, 'clearance': 0.2e-3, 'press': 10e-6, 'search': 0.5e-3}
_PATCH_MATERIALS = {'upper': (200e9, 0.3), 'lower': (70e9, 0.3)}
_PATCH_TOLERANCE = 1e-6
_PATCH_RUNS = {f'{order}_{method}': (order, method) for order in ('linear', 'quadratic')
               for method in ('augmented', 'penalty')}


def _patch_specs():
    width, height, clearance = _PATCH['width'], _PATCH['height'], _PATCH['clearance']
    top = 2.0 * height + clearance
    geometry = [_rectangle('lower', 0.0, 0.0, width, height), _rectangle('upper', 0.0, height + clearance, width, top)]
    derived = [DerivedValueSpec(f'syy_{operation}_{body}', f'{_PHYSICS}_stress_yy', [body], operation)
               for body in _PATCH_MATERIALS for operation in ('max', 'min')]
    specs = {}
    for run, (order, method) in _PATCH_RUNS.items():
        features = [FeatureSpec('rollers', 'roller', ['x_lo', 'x_hi', 'y_lo']),
                    FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': None, 'u_y': -(clearance + _PATCH['press'])}),
                    FeatureSpec('interface', 'contact_pair', ['upper'],
                                {'master': ['lower'], 'method': _AUGMENTED if method == 'augmented' else 'penalty',
                                 'penalty_factor': 100.0, 'search_distance': _PATCH['search']})]
        specs[run] = _spec(
            f'mortar contact patch test ({order}, {method})', (width, top),
            {'discretization': order, 'load_steps': 2, 'tolerance': 1e-9, 'contact_tolerance': 1e-8,
             'contact_iterations': 40}, features,
            [(f'{body}_material', material, [body]) for body, material in _PATCH_MATERIALS.items()],
            MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=1e-3,
                     refinements=[RefinementSpec('lower', 0.7e-3)]),
            StudySpec(type=STATIONARY_STUDY), geometry=geometry, derived=derived)
    return specs


def _check_patch(results_by_name):
    height = _PATCH['height']
    compliance = sum(height * (1.0 + poisson) * (1.0 - 2.0 * poisson) / (youngs * (1.0 - poisson))
                     for youngs, poisson in (_float32_material(material) for material in _PATCH_MATERIALS.values()))
    expected = -_PATCH['press'] / compliance
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        augmented = _PATCH_RUNS[run][1] == 'augmented'
        derived = {name: float(value) for name, value in results.summary()['derived'].items()}
        table = _table(results, 'interface')
        level = expected if augmented else derived['syy_max_upper']
        for body in _PATCH_MATERIALS:
            for operation in ('max', 'min'):
                errors[f'{run} sigma_yy {operation} {body}'] = abs(derived[f'syy_{operation}_{body}'] / level - 1.0)
        errors[f'{run} pressure'] = abs(table['pressure_max'] / -level - 1.0)
        errors[f'{run} uniform pressure'] = (abs(table['pressure_max'] * table['contact_length'] / table['F_n'] - 1.0)
                                             if table['F_n'] > 0.0 else math.inf)
        details[run] = {'derived': derived, 'table': table, 'expected_sigma_yy': expected}
    tolerances.update(dict.fromkeys(errors, _PATCH_TOLERANCE))
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_contact_two_cylinders (heavy): two plane-strain steel cylinders R = 10 mm (quarter disks,
# symmetry roller on x_lo, the lower centre plane on y_lo, the upper's on y_hi pushed down 0.3 mm), 0.05 mm apart, a
# mortar pair (augmented, search_distance 0.15 mm: the default from the longest outline edge only widens the node
# rows), P2 h 0.125 mm within 2 mm of the contact (1 mm elsewhere), 6 load steps. Hertz with the measured load
# P = 2 F_n per m: half-width a = sqrt(4 P R* / (pi E*)), R* = R / 2, E* = E / (2 (1 - nu^2)); the pair's contact_length
# (a of the half model) within 5 %, pressure_max = p0 = 2 P / (pi a) within 3 %, and the top reaction balancing the
# pair's F_y (1e-6).
_CYLINDERS = {'radius': 10e-3, 'clearance': 0.05e-3, 'push': 0.3e-3, 'cell': 0.125e-3, 'coarse': 1e-3, 'zone': 2e-3,
              'search': 0.15e-3}
_CYLINDER_TOLERANCES = {'a': 5e-2, 'p0': 3e-2, 'balance': 1e-6}


def _cylinder_specs():
    radius, clearance = _CYLINDERS['radius'], _CYLINDERS['clearance']
    top = 2.0 * radius + clearance
    features = [FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo']),
                FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': None, 'u_y': -_CYLINDERS['push']}),
                FeatureSpec('interface', 'contact_pair', ['upper'],
                            {'master': ['lower'], 'method': _AUGMENTED, 'penalty_factor': 100.0,
                             'search_distance': _CYLINDERS['search']})]
    return {'augmented': _spec(
        'Hertz contact of two cylinders (mortar pair)', (radius, top),
        {'discretization': 'quadratic', 'load_steps': 6, 'tolerance': 1e-9, 'contact_tolerance': 1e-6,
         'contact_iterations': 30}, features, [('steel', _STEEL, ['lower', 'upper'])],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_CYLINDERS['coarse'],
                 refinements=[RefinementSpec('zone', _CYLINDERS['cell'])]),
        StudySpec(type=STATIONARY_STUDY),
        geometry=[_circle('lower', 0.0, 0.0, radius), _circle('upper', 0.0, top, radius),
                  _rectangle('zone', 0.0, radius - _CYLINDERS['zone'], _CYLINDERS['zone'],
                             radius + clearance + _CYLINDERS['zone'])])}


def _check_cylinders(results_by_name):
    youngs, poisson = _float32_material(_STEEL)
    modulus = 0.5 * _plane_modulus(youngs, poisson)
    reduced_radius = 0.5 * _CYLINDERS['radius']
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        table = _table(results, 'interface')
        load = 2.0 * table['F_n']
        half_width = math.sqrt(4.0 * load * reduced_radius / (math.pi * modulus)) if load > 0.0 else math.nan
        peak = 2.0 * load / (math.pi * half_width)
        top = float(results.result(_PHYSICS, 'push')['F_y'])
        errors[f'{run} a'] = abs(table['contact_length'] / half_width - 1.0)
        errors[f'{run} p0'] = abs(table['pressure_max'] / peak - 1.0)
        errors[f'{run} balance'] = abs(top + table['F_y']) / table['F_n'] if table['F_n'] > 0.0 else math.inf
        for item in _CYLINDER_TOLERANCES:
            tolerances[f'{run} {item}'] = _CYLINDER_TOLERANCES[item]
        details[run] = {'table': table, 'a_hertz': half_width, 'p0_hertz': peak, 'top_F_y': top}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_contact_block_sliding (heavy): a 4 x 2 mm steel block (P2, h 0.25 mm) held at its top (u_y = 0, u_x
# = 8 um x max(t - 1, 0)) on a rigid plane rising 5 um x min(t, 1) under it, mu 0.3, augmented Lagrangian, steps of
# 0.125 s. 'stick' (to t = 1.125 s, 1 um shift): |F_t| < 0.9 mu F_n and the centre half of the contact sticking
# (stick_length >= contact_length / 2); 'slide' (to t = 3 s, 16 um: far past the ~4 um slip onset): gross sliding,
# |F_t| = mu F_n within 1e-5 (the rounds' tolerance 1e-8) and no sticking node.
_BLOCK = (4e-3, 2e-3)
_BLOCK_RUNS = {'stick': 1.125, 'slide': 3.0}
_SLIDE_TOLERANCE = 1e-5


def _block_specs():
    specs = {}
    for run, duration in _BLOCK_RUNS.items():
        features = [FeatureSpec('top', 'displacement', ['y_hi'], {'u_x': '8e-6*max(t - 1, 0)', 'u_y': 0.0}),
                    FeatureSpec('floor', 'rigid_contact', ['y_lo'],
                                {'shape': 'plane', 'point_x': 0.0, 'point_y': 0.0, 'normal_x': 0.0, 'normal_y': 1.0,
                                 'motion_y': '5e-6*min(t, 1)', 'method': _AUGMENTED, 'penalty_factor': 100.0,
                                 'friction_coefficient': _MU})]
        specs[run] = _spec(
            f'block pressed and sheared on a rigid plane with friction ({run})', _BLOCK,
            {'discretization': 'quadratic', 'time_step': 0.125, 'tolerance': 1e-10, 'contact_tolerance': 1e-8,
             'contact_iterations': 100}, features, [('steel', _STEEL, ['all'])],
            MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.25e-3),
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))
    return specs


def _check_block(results_by_name):
    checks = SubChecks()
    details = {}
    stick = _table(results_by_name['stick'], 'floor')
    slide = _table(results_by_name['slide'], 'floor')
    for run, table in (('stick', stick), ('slide', slide)):
        details[run] = table
    ratio = abs(stick['F_t']) / (_MU * stick['F_n']) if stick['F_n'] > 0.0 else math.inf
    checks.add_bound('stick |F_t| / (mu F_n)', ratio, 0.9)
    checks.add_bound('stick stick_length / contact_length',
                     stick['stick_length'] / stick['contact_length'] if stick['contact_length'] > 0.0 else 0.0,
                     0.5, at_least=True)
    sliding = abs(slide['F_t']) / (_MU * slide['F_n']) if slide['F_n'] > 0.0 else math.inf
    checks.add_error('slide |F_t| / (mu F_n) - 1', abs(sliding - 1.0), _SLIDE_TOLERANCE)
    checks.add_bound('slide stick_length', slide['stick_length'], 0.0)
    checks.add_bound('slide contact_length', slide['contact_length'], 0.9 * _BLOCK[0], at_least=True)
    return checks.result(**details)


# ---- nonlinear_solid_contact_cattaneo_mindlin (heavy): a plane-strain half cylinder R = 10 mm (nu 0.49: the normal
# and tangential problems nearly uncouple, Dundurs beta ~ 0.01) 0.05 mm above a rigid plane, pressed by 0.15 mm more
# (min(t, 1)) and then shifted sideways 40 um (max(t - 1, 0)) at its flat top, mu 0.3, augmented, P2 refined to 75 um
# at the contact, steps of 0.1 s. Cattaneo-Mindlin: the centred stick zone c / a = sqrt(1 - Q / (mu P)), Q = |F_t|,
# P = F_n: stick_length / contact_length within 8 % (lumped node lengths: about h / c); fails unless 0.2 < Q / (mu P)
# < 0.8 (a partial-slip state).
_MINDLIN = {'radius': 10e-3, 'clearance': 0.05e-3, 'press': 0.15e-3, 'shift': 40e-6, 'cell': 0.075e-3}
_MINDLIN_MATERIAL = (200e9, 0.49)
_MINDLIN_TOLERANCE = 8e-2


def _mindlin_specs():
    radius, clearance = _MINDLIN['radius'], _MINDLIN['clearance']
    press = _MINDLIN['press'] + clearance
    features = [FeatureSpec('push', 'displacement', ['y_hi'],
                            {'u_x': f"{_MINDLIN['shift']!r}*max(t - 1, 0)", 'u_y': f'-{press!r}*min(t, 1)'}),
                FeatureSpec('floor', 'rigid_contact', ['cylinder'],
                            {'shape': 'plane', 'point_x': 0.0, 'point_y': 0.0, 'normal_x': 0.0, 'normal_y': 1.0,
                             'method': _AUGMENTED, 'penalty_factor': 100.0, 'friction_coefficient': _MU})]
    return {'augmented': _spec(
        'Cattaneo-Mindlin partial slip of a cylinder on a rigid plane', (2.0 * radius, radius + clearance),
        {'discretization': 'quadratic', 'time_step': 0.1, 'tolerance': 1e-9, 'contact_tolerance': 1e-6,
         'contact_iterations': 60}, features, [('rubbery_steel', _MINDLIN_MATERIAL, ['cylinder'])],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=0.5e-3,
                 refinements=[RefinementSpec('zone', _MINDLIN['cell'])]),
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 2.0}),
        geometry=[_circle('cylinder', radius, radius + clearance, radius),
                  _rectangle('zone', radius - 2e-3, 0.0, radius + 2e-3, 0.5e-3)])}


def _check_mindlin(results_by_name):
    table = _table(results_by_name['augmented'], 'floor')
    load_ratio = abs(table['F_t']) / (_MU * table['F_n']) if table['F_n'] > 0.0 else math.nan
    expected = math.sqrt(1.0 - load_ratio) if 0.0 <= load_ratio <= 1.0 else math.nan
    measured = table['stick_length'] / table['contact_length'] if table['contact_length'] > 0.0 else math.nan
    errors = {'c / a': abs(measured / expected - 1.0),
              'partial slip': 0.0 if 0.2 < load_ratio < 0.8 else math.inf}
    return scaled_worst_result(errors, {'c / a': _MINDLIN_TOLERANCE, 'partial slip': 1.0}, table=table,
                               load_ratio=load_ratio, expected_c_over_a=expected, measured_c_over_a=measured)


# ---- nonlinear_solid_contact_sphere (heavy): an axisymmetric steel block (r <= 20 mm, 20 mm high, roller on y_lo)
# indented 20 um by a rigid sphere R = 50 mm ('disc' on the axis, touching at t = 0), augmented, P2 refined to 50 um
# under the contact (a ~ 1 mm), 4 load steps. Hertz with the measured load F = F_n (N): a^3 = 3 F R / (4 E*), E* = E /
# (1 - nu^2): contact_length within 5 %; p0 = 3 F / (2 pi a^2): pressure_max within 5 % (the block's finite size and
# the lumped node lengths ~ 2 %).
_SPHERE = {'radius': 50e-3, 'size': 20e-3, 'depth': 20e-6, 'cell': 0.05e-3}
_SPHERE_TOLERANCE = 5e-2


def _sphere_specs():
    size, radius = _SPHERE['size'], _SPHERE['radius']
    features = [FeatureSpec('base', 'roller', ['y_lo']),
                FeatureSpec('sphere', 'rigid_contact', ['y_hi'],
                            {'shape': 'disc', 'point_x': 0.0, 'point_y': size + radius, 'radius': radius,
                             'motion_y': -_SPHERE['depth'], 'method': _AUGMENTED, 'penalty_factor': 100.0})]
    return {'augmented': _spec(
        'axisymmetric rigid sphere on a block (Hertz)', (size, size),
        {'geometry': 'axisymmetric', 'discretization': 'quadratic', 'load_steps': 4, 'tolerance': 1e-9,
         'contact_tolerance': 1e-6, 'contact_iterations': 30}, features, [('steel', _STEEL, ['all'])],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=1e-3,
                 refinements=[RefinementSpec('zone', _SPHERE['cell'])]),
        StudySpec(type=STATIONARY_STUDY), geometry=[_rectangle('zone', 0.0, size - 0.5e-3, 2e-3, size)])}


def _check_sphere(results_by_name):
    youngs, poisson = _float32_material(_STEEL)
    table = _table(results_by_name['augmented'], 'sphere')
    load = table['F_n']
    radius = (3.0 * load * _SPHERE['radius'] / (4.0 * _plane_modulus(youngs, poisson))) ** (1.0 / 3.0) \
        if load > 0.0 else math.nan
    peak = 3.0 * load / (2.0 * math.pi * radius * radius)
    errors = {'a': abs(table['contact_length'] / radius - 1.0), 'p0': abs(table['pressure_max'] / peak - 1.0)}
    return scaled_worst_result(errors, dict.fromkeys(errors, _SPHERE_TOLERANCE), table=table, a_hertz=radius,
                               p0_hertz=peak)


CONTACT_CASES = (
    SelfTestCase(
        name='nonlinear_solid_contact_tangent',
        label='Nonlinear solid contact: consistent tangents of friction, circles and mortar pairs',
        description=('CPU check on two disconnected blocks at a deformed state, P1 and P2: rigid plane, bore and disc '
                     'with Coulomb friction, frictionless and frictional mortar pairs, states set to mix active / '
                     'inactive and stick / slip nodes away from a switch. K du against the central difference of the '
                     f'contact force within {_FD_TOLERANCE:g}, K symmetric within {_SYMMETRY_TOLERANCE:g}. error = '
                     'number of failed sub-checks (tolerance 0).'),
        specs=dict, check=_check_tangent),
    SelfTestCase(
        name='nonlinear_solid_contact_patch',
        label='Nonlinear solid contact: mortar patch test on non-matching meshes',
        description=('Two plane-strain blocks (200 / 70 GPa) 0.2 mm apart on non-matching meshes, pressed 10 um past '
                     'contact: sigma_yy = -d / (H1 / M1 + H2 / M2) in every element and the slave pressure uniform '
                     f'and = |sigma_yy|, P1 / P2, augmented Lagrangian (exact) and penalty (uniform), within '
                     f'{_PATCH_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_patch_specs, check=_check_patch),
    SelfTestCase(
        name='nonlinear_solid_contact_two_cylinders',
        label='Nonlinear solid contact: Hertz contact of two cylinders (mortar pair)',
        description=('Two plane-strain steel quarter disks R = 10 mm pushed together 0.3 mm (0.05 mm clearance, P2 h '
                     '0.125 mm at the contact): contact half-width and peak pressure against Hertz (R* = R / 2, E* = '
                     'E / (2 (1 - nu^2))) for the measured load (5 %, 3 %) and the top reaction balancing the contact '
                     'force. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_cylinder_specs, check=_check_cylinders, heavy=True),
    SelfTestCase(
        name='nonlinear_solid_contact_block_sliding',
        label='Nonlinear solid contact: block pressed and sheared on a rigid plane, stick then gross sliding',
        description=('A steel block pressed 5 um onto a rigid plane, then sheared at its top (mu 0.3, augmented): at '
                     'a 1 um shift |F_t| < 0.9 mu F_n with the centre half sticking; at 16 um gross sliding with '
                     f'|F_t| = mu F_n within {_SLIDE_TOLERANCE:g} and no sticking node. error = number of failed '
                     'sub-checks (tolerance 0).'),
        specs=_block_specs, check=_check_block, heavy=True),
    SelfTestCase(
        name='nonlinear_solid_contact_cattaneo_mindlin',
        label='Nonlinear solid contact: Cattaneo-Mindlin partial slip of a cylinder on a rigid plane',
        description=('A plane-strain half cylinder R = 10 mm (nu 0.49) pressed 0.15 mm onto a rigid plane and then '
                     'shifted 40 um (mu 0.3, augmented, P2 75 um at the contact): stick zone c / a = sqrt(1 - Q / '
                     f'(mu P)) within {_MINDLIN_TOLERANCE:g}, Q / (mu P) required in (0.2, 0.8). measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_mindlin_specs, check=_check_mindlin, heavy=True),
    SelfTestCase(
        name='nonlinear_solid_contact_sphere',
        label='Nonlinear solid contact: axisymmetric rigid sphere on a block (Hertz)',
        description=('A rigid sphere R = 50 mm indenting an axisymmetric steel block 20 um (P2 50 um at the contact): '
                     'a^3 = 3 F R / (4 E*) and p0 = 3 F / (2 pi a^2) for the measured load, within '
                     f'{_SPHERE_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_sphere_specs, check=_check_sphere, heavy=True),
)
