"""Self-tests of the nonlinear_solid_3d contact between bodies and with friction (contact_pair3d.py, contact3d.py;
definition_nonlinear_solid3d registers them): consistent tangent against central differences, force and moment balance
and refusals (no run); the mortar patch test between two non-matching blocks (hand-built mesh); a block pressed, held by
stick and then dragged along an oblique direction, on another body and on a rigid plane; one small model through the
builder. All on a few elements, CPU."""
import math
from types import SimpleNamespace

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, no_runs, scaled_worst_result
from ...model.spec import FeatureSpec, GeometrySpec, StudySpec
from .selftests_nonlinear_solid3d import _spec

_PHYSICS = 'structure'
_AUGMENTED = 'augmented_lagrangian'
_MU = 0.3
_OBLIQUE = np.array([0.8, 0.6, 0.0])   # slip direction: both in-plane components act


def _block_mesh(*blocks):
    """Mesh of separate boxes ((x0, x1, n_x), (y0, y1, n_y), (z0, z1, n_z)), no shared node."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    points, tets, offset = [], [], 0
    for block in blocks:
        part = structured_box_mesh(*(np.linspace(low, high, count + 1) for low, high, count in block))
        points.append(part.points)
        tets.append(part.tets.astype(np.int64) + offset)
        offset += len(part.points)
    return build_tetrahedron_mesh(np.concatenate(points), np.concatenate(tets))


def _faces_at(mesh, axis, value) -> np.ndarray:
    """Outer mesh faces with their three nodes at coordinate `value` of an axis."""
    outer = mesh.face_elements[:, 1] < 0
    on_plane = np.all(np.abs(mesh.points[mesh.faces.astype(np.int64)][..., axis] - value) <= 1e-9 * abs(value) + 1e-15,
                      axis=1)
    return np.flatnonzero(outer & on_plane).astype(np.int64)


# ---- nonlinear_solid_3d_contact_tangent (no model run): a 2 x 2 x 1 cell block under a 3 x 3 x 1 cell block that
# sticks out on one side, 0.1 mm apart, every dof displaced by up to 30 um (P2: bent faces). Multipliers and friction
# bounds put the trial pressures at +-eps x 10 um (every third vertex open) and the friction trials at 0.5 x or 2 x
# their bound (stick / slip), so no state changes within the difference step of 10 nm; the mortar cells are frozen
# (frozen_points), as in the linearisation. K du against the central difference of the contact force (truncation ~ (step
# / 30 um)^2 ~ 1e-7), K = K^T; the forces of the two bodies sum to zero force and moment about the deformed positions.
_TANGENT_BLOCKS = (((0.0, 3e-3, 2), (0.0, 2.2e-3, 2), (0.0, 1e-3, 1)),
                   ((0.3e-3, 3.2e-3, 3), (0.1e-3, 1.9e-3, 3), (1.1e-3, 2e-3, 1)))
_JITTER = 30e-6
_STATE = 10e-6
_SLIP = 30e-6
_STEP = 1e-8
_FD_TOLERANCE = 1e-5
_SYMMETRY_TOLERANCE = 1e-12
_BALANCE_TOLERANCE = 1e-10


def _state_signs(shape) -> np.ndarray:
    signs = np.ones(int(np.prod(shape)))
    signs[1::3] = -1.0
    return signs.reshape(shape)


def _set_friction_bounds(contact, displacement, n_vector) -> None:
    """Friction bounds that leave two of three points sticking (trial half the bound), one slipping (twice it)."""
    contact.bound_pressure = np.full(contact.bound_pressure.shape, 1e300)
    trial = np.linalg.norm(contact.evaluate(displacement, 0.0, n_vector)[2]['traction'], axis=-1)
    factors = np.full(trial.size, 2.0)
    factors[2::3] = 0.5
    contact.bound_pressure = factors.reshape(trial.shape) * trial / contact.friction


def _prepared_plane(contact, displacement, n_vector):
    gap = contact.gap(displacement, 0.0)
    contact.multipliers = contact.penalty * (gap + _STATE * _state_signs(gap.shape))
    contact.committed_s = contact.evaluate(displacement, 0.0, n_vector)[2]['s'] - contact._in_plane(_SLIP * _OBLIQUE)[1]
    _set_friction_bounds(contact, displacement, n_vector)


def _prepared_pair(contact, displacement, n_vector, upper):
    contact.refresh_candidates(displacement)
    gap = contact.evaluate(displacement, 0.0, n_vector)[2]['gap']
    contact.frozen_points = contact.last_points
    contact.multipliers = contact.penalty * (np.where(np.isfinite(gap), gap, 0.0) + _STATE * _state_signs(gap.shape))
    if contact.friction > 0.0:
        contact.committed = displacement.reshape(-1, 3) - _SLIP * _OBLIQUE * upper[:, None]
        _set_friction_bounds(contact, displacement, n_vector)


def _dense_tangent(contact, tangent, n_vector) -> np.ndarray:
    dense = np.zeros((n_vector, n_vector))
    for scalar, (members, blocks) in zip(contact.groups, tangent):
        dofs = (3 * scalar[..., None] + np.arange(3)).reshape(len(scalar), -1)
        dofs = dofs if members is None else dofs[members]
        np.add.at(dense, (dofs[:, :, None], dofs[:, None, :]), blocks)
    return dense


def _check_tangent(results_by_name):
    from ...fem.dofs3d import lagrange_dofs_3d
    from .contact3d import RigidPlaneContact3D
    from .contact_pair3d import MortarContactPair3D
    checks = SubChecks()
    mesh = _block_mesh(*_TANGENT_BLOCKS)
    solid = np.ones(mesh.n_elements, dtype=bool)
    lower_top, upper_bottom = _TANGENT_BLOCKS[0][2][1], _TANGENT_BLOCKS[1][2][0]
    slave, master = _faces_at(mesh, 2, upper_bottom), _faces_at(mesh, 2, lower_top)
    rng = np.random.default_rng(20261223)
    for order in (1, 2):
        full = lagrange_dofs_3d(mesh, order)
        n_vector = 3 * full.n_dofs
        points = np.asarray(full.dof_points(), dtype=np.float64)
        upper = (points[:, 2] > 0.5 * (lower_top + upper_bottom)).astype(np.float64)
        displacement = rng.uniform(-_JITTER, _JITTER, n_vector)
        contacts = {
            'plane': RigidPlaneContact3D('plane', _faces_at(mesh, 2, 0.0), (0.0, 0.0, 0.0), (0.2, 0.1, 1.0),
                                         lambda t: (0.0, 0.0, 0.0), 100.0, _AUGMENTED, friction=_MU),
            'pair': MortarContactPair3D('pair', slave, master, 100.0, _AUGMENTED),
            'pair with friction': MortarContactPair3D('friction', slave, master, 100.0, _AUGMENTED, friction=_MU)}
        for name, contact in contacts.items():
            contact.bind(full, solid, 200e9)
            if name == 'plane':
                _prepared_plane(contact, displacement, n_vector)
            else:
                _prepared_pair(contact, displacement, n_vector, upper)
            force, tangent, record = contact.evaluate(displacement, 0.0, n_vector)
            stiffness = _dense_tangent(contact, tangent(), n_vector)
            direction = rng.uniform(-1.0, 1.0, n_vector)
            difference = (contact.evaluate(displacement - _STEP * direction, 0.0, n_vector)[0]
                          - contact.evaluate(displacement + _STEP * direction, 0.0, n_vector)[0]) / (2.0 * _STEP)
            label = f'P{order} {name}'
            checks.add_error(f'{label}: tangent', np.abs(stiffness @ direction - difference).max()
                             / np.abs(difference).max(), _FD_TOLERANCE)
            checks.add_error(f'{label}: symmetry', np.abs(stiffness - stiffness.T).max() / np.abs(stiffness).max(),
                             _SYMMETRY_TOLERANCE)
            active = record['pressure'] > 0.0
            checks.add(f'{label}: active and open points', active.any() and not active.all())
            if contact.friction > 0.0:
                checks.add(f'{label}: stick and slip points', record['stick'].any() and not record['stick'].all())
            if name != 'plane':
                nodal, positions = force.reshape(-1, 3), points + displacement.reshape(-1, 3)
                sizes = np.linalg.norm(nodal, axis=1)
                checks.add_error(f'{label}: force balance', np.linalg.norm(nodal.sum(axis=0)) / sizes.sum(),
                                 _BALANCE_TOLERANCE)
                checks.add_error(f'{label}: moment balance', np.linalg.norm(np.cross(positions, nodal).sum(axis=0))
                                 / (sizes @ np.linalg.norm(positions, axis=1)), _BALANCE_TOLERANCE)
    full = lagrange_dofs_3d(mesh, 1)
    inner = np.flatnonzero(mesh.face_elements[:, 1] >= 0)[:4]
    side = _faces_at(mesh, 1, _TANGENT_BLOCKS[1][1][0])   # shares the nodes of an edge with the slave faces
    checks.add_raises('self-contact refused', lambda: MortarContactPair3D('pair', slave, slave, 100.0, 'penalty'))
    for name, faces in (('shared nodes refused', side), ('faces inside the solid refused', inner)):
        pair = MortarContactPair3D('pair', slave, faces, 100.0, 'penalty')
        checks.add_raises(name, lambda: pair.bind(full, solid, 200e9))
    return checks.result()


# ---- runs on a hand-built mesh: E = 2^30 Pa and nu exact in the float32 material arrays
_YOUNGS = 2.0 ** 30
_CLEARANCE = 0.05
_PRESS = 1e-3


def _solid(mesh, poisson, **settings):
    from ...fem.domain3d import TetrahedronDomain
    from .nonlinear_solid3d import NonlinearSolid3DPhysics
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = NonlinearSolid3DPhysics(domain, tolerance=1e-9, contact_tolerance=1e-8, **settings)
    domain.materials.assign('youngs_modulus', None, _YOUNGS)
    domain.materials.assign('poisson_ratio', None, poisson)
    return physics


# ---- nonlinear_solid_3d_contact_pair_patch: two unit cubes one above the other, 2 x 2 x 1 and 3 x 3 x 1 cells
# (non-matching triangles), 0.05 apart with contact_offset 0.05 (so they touch as drawn), nu 0.25, rollers on x_lo, y_lo
# and the bottom, the top pushed down by 1e-3, frictionless augmented Lagrangian. Uniaxial stress p = E 1e-3 / 2 with
# the same lateral expansion of both cubes: the pressure at every slave vertex, F_n = p, the gaps, u_z of the two
# contact surfaces and the integral over contact_points() (weights: the area 1; slave and master point the clearance
# apart), P1 and P2, to the round-off of the solves (1e-6 leaves room for the Uzawa tolerance 1e-8).
_PATCH_TOLERANCE = 1e-6


def _check_patch(results_by_name):
    errors = {}
    mesh = _block_mesh(((0.0, 1.0, 2), (0.0, 1.0, 2), (0.0, 1.0, 1)),
                       ((0.0, 1.0, 3), (0.0, 1.0, 3), (1.0 + _CLEARANCE, 2.0 + _CLEARANCE, 1)))
    pressure = 0.5 * _YOUNGS * _PRESS
    for discretization in ('linear', 'quadratic'):
        physics = _solid(mesh, 0.25, discretization=discretization)
        physics.hold_faces(_faces_at(mesh, 0, 0.0), u_x=0.0)
        physics.hold_faces(_faces_at(mesh, 1, 0.0), u_y=0.0)
        physics.hold_faces(_faces_at(mesh, 2, 0.0), u_z=0.0)
        top = physics.hold_faces(_faces_at(mesh, 2, 2.0 + _CLEARANCE), u_z=-_PRESS)
        slave, master = _faces_at(mesh, 2, 1.0 + _CLEARANCE), _faces_at(mesh, 2, 1.0)
        contact = physics.add_contact_pair('pair', slave, master, 100.0, _AUGMENTED, contact_offset=_CLEARANCE)
        physics.finalize()
        physics.step()
        nodal, points = contact.nodal_state(), contact.contact_points()
        settled = physics.solution_state()['u'].reshape(-1, 3)
        partner = np.einsum('na,nad->nd', points['master_coordinates'], mesh.points[points['master_nodes']])
        drawn = np.einsum('na,nad->nd', points['slave_coordinates'], mesh.points[points['slave_nodes']])
        table = physics.contact_table(contact)
        errors.update({f'{discretization} {name}': error for name, error in {
            'vertex pressures': np.abs(nodal['pressure'] / pressure - 1.0).max(),
            'F_n': abs(table['F_n'] / pressure - 1.0),
            'gaps': np.abs(nodal['gap']).max() / _PRESS,
            'surfaces': np.abs(settled[mesh.faces[np.concatenate([slave, master])], 2] / (-0.5 * _PRESS) - 1.0).max(),
            'reaction': abs(physics.reaction(SimpleNamespace(dof_mask=top))[2] / -pressure - 1.0),
            'covered area': abs(points['weight'].sum() - 1.0),
            'pairing': np.abs(drawn - partner - np.array([0.0, 0.0, _CLEARANCE])).max(),
        }.items()})
    return scaled_worst_result({name: float(error) for name, error in errors.items()},
                               {name: _PATCH_TOLERANCE for name in errors})


# ---- nonlinear_solid_3d_contact_friction: a unit cube (P1, 3 x 3 x 1 cells, nu 0) whose contact face is held in the
# plane, pressed 1e-3 in the first step on (a) a wider block (non-matching mesh, its top held in the plane) and (b) a
# rigid plane, then moved against it by w = 1e-4 along (0.8, 0.6), then dragged on by 0.04 per step over the mesh lines
# of the other body. Penalty method, eps_T = 1e-3 eps: stick is an elastic spring, F_t = eps_T w x area (well below mu
# F_n), slip |F_t| = mu F_n against the slip, all with one direction at every point; the supports of the cube carry the
# contact force. The wider block's faces tilt by ~1e-3 where it bulges (tolerances 1e-3); a gap g that tilts
# slips by g x angle, so the pair is drawn only 1e-5 apart.
_STICK = 1e-4
_DRAG = 0.04
_THIN = 1e-5
_TANGENTIAL = 1e-3
_CELLS = 3
_FRICTION_TOLERANCES = {'stick force': 2e-3, 'stick direction': 1e-3, 'slip force': 1e-3, 'slip direction': 1e-3,
                        'reaction': 1e-6}


def _shift(t) -> float:
    """Tangential movement of the cube (pair) or, reversed, the plane."""
    return _STICK * min(max(t - 1.0, 0.0), 1.0) + _DRAG * max(t - 2.0, 0.0)


def _check_friction(results_by_name):
    checks = SubChecks()
    size = math.sqrt(4.0 * 0.5 / _CELLS ** 2 / math.sqrt(3.0))   # face size of the cube's cells
    stick_force = _TANGENTIAL * 100.0 * _YOUNGS / size * _STICK
    base = 1.0 + _THIN
    cube = ((0.1, 1.1, _CELLS), (0.1, 1.1, _CELLS), (base, base + 1.0, 1))
    for run in ('pair', 'plane'):
        mesh = _block_mesh(((0.0, 1.5, 2), (0.0, 1.5, 2), (0.0, 1.0, 1)), cube) if run == 'pair' else _block_mesh(cube)
        physics = _solid(mesh, 0.0, discretization='linear', stepping=True, time_step=1.0)
        contact_face = _faces_at(mesh, 2, base)
        friction = {'friction': _MU, 'tangential_factor': _TANGENTIAL}
        if run == 'pair':
            moves = [lambda t, share=share: share * _shift(t) for share in _OBLIQUE[:2]]
            physics.hold_faces(_faces_at(mesh, 2, 0.0), 0.0, 0.0, 0.0)
            physics.hold_faces(_faces_at(mesh, 2, 1.0), 0.0, 0.0)
            contact = physics.add_contact_pair('contact', contact_face, _faces_at(mesh, 2, 1.0), 100.0, 'penalty',
                                               contact_offset=_THIN, **friction)
            along = -_OBLIQUE   # friction on the cube, against its movement
        else:
            moves = [0.0, 0.0]
            contact = physics.add_contact('contact', contact_face, (0.0, 0.0, base), (0.0, 0.0, 1.0),
                                          lambda t: tuple(_OBLIQUE * _shift(t)), 100.0, 'penalty', **friction)
            along = _OBLIQUE    # the plane drags the cube along
        held = (physics.hold_faces(contact_face, *moves)
                | physics.hold_faces(_faces_at(mesh, 2, base + 1.0), *moves, lambda t: -_PRESS * min(t, 1.0)))
        physics.finalize()
        for start in range(5):   # press, stick, three drags
            physics.step(float(start), 1.0)
            table = physics.contact_table(contact)
            shear = np.array(contact.state['shear'] if run == 'pair' else contact.state['total'], dtype=np.float64)
            if run == 'plane':
                shear[2] = 0.0
            if start == 1:
                kind, expected = 'stick', stick_force
            elif start > 1:
                kind, expected = 'slip', _MU * table['F_n']
            else:
                continue
            label = f'{run}, step {start + 1}'
            checks.add_relative(f'{label}: {kind} force', table['F_t'], expected,
                                _FRICTION_TOLERANCES[f'{kind} force'])
            checks.add_error(f'{label}: {kind} direction', np.linalg.norm(shear / table['F_t'] - along),
                             _FRICTION_TOLERANCES[f'{kind} direction'])
            sticking = 1.0 if kind == 'stick' else 0.0
            checks.add_error(f'{label}: {kind} area', abs(table['stick_area'] - sticking), 1e-9)
            total = np.array([table[f'F_{axis}'] for axis in 'xyz'])
            reaction = np.array(physics.reaction(SimpleNamespace(dof_mask=held)))
            checks.add_error(f'{label}: reaction', np.linalg.norm(reaction + total) / table['F_n'],
                             _FRICTION_TOLERANCES['reaction'])
        checks.add_bound(f'{run}: stick below the bound', stick_force, 0.9 * _MU * table['F_n'])
    return checks.result()


# ---- nonlinear_solid_3d_contact_pair_model: two steel boxes 1 x 1 x 0.5 mm with one void cell layer (0.25 mm) between
# them, contact_offset 0.25 mm, rollers on x_lo, y_lo, z_lo, the top pushed down 1 um (P1, augmented Lagrangian):
# F_n = E x 1 um / 1 mm x 1 mm^2 and the reaction of the push within 1e-6; checks the contact_pair feature through the
# builder.
_MODEL = {'cell': 0.25e-3, 'side': 1e-3, 'height': 0.5e-3, 'push': 1e-6, 'youngs': 200e9}
_MODEL_TOLERANCE = 1e-6


def _model_specs():
    side, height, cell = _MODEL['side'], _MODEL['height'], _MODEL['cell']
    top = 2.0 * height + cell
    boxes = [GeometrySpec(name, 'box', {'x0': 0.0, 'y0': 0.0, 'z0': low, 'x1': side, 'y1': side, 'z1': low + height})
             for name, low in (('lower', 0.0), ('upper', height + cell))]
    features = [FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo', 'z_lo']),
                FeatureSpec('push', 'displacement', ['z_hi'], {'u_x': None, 'u_y': None, 'u_z': -_MODEL['push']}),
                FeatureSpec('interface', 'contact_pair', ['upper'],
                            {'master': ['lower'], 'method': _AUGMENTED, 'contact_offset': cell})]
    return {'boxes': _spec('3D contact pair of two boxes', (side, side, top),
                           {'discretization': 'linear', 'tolerance': 1e-9, 'contact_tolerance': 1e-8}, features,
                           {'youngs_modulus': _MODEL['youngs'], 'poisson_ratio': 0.25}, cell,
                           StudySpec(type=STATIONARY_STUDY), geometry=boxes, selection=('lower', 'upper'))}


def _check_model(results_by_name):
    results = results_by_name['boxes']
    expected = float32_value(_MODEL['youngs']) * _MODEL['push'] / (2.0 * _MODEL['height']) * _MODEL['side'] ** 2
    table = results.result(_PHYSICS, 'interface')
    errors = {'F_n': abs(float(table['F_n']) / expected - 1.0),
              'reaction': abs(float(results.result(_PHYSICS, 'push')['F_z']) / -expected - 1.0),
              'contact_area': abs(float(table['contact_area']) / _MODEL['side'] ** 2 - 1.0)}
    return scaled_worst_result(errors, {name: _MODEL_TOLERANCE for name in errors}, expected_F_n=expected)


CONTACT_3D_CASES = (
    SelfTestCase(
        name='nonlinear_solid_3d_contact_tangent',
        label='Nonlinear solid (3D) contact: consistent tangent, balance and refusals',
        description=('Contact of two displaced blocks (mortar pair, frictionless and with friction) and of a rigid '
                     'plane with friction, P1 and P2, active / open and stick / slip points mixed: tangent against '
                     f'central differences ({_FD_TOLERANCE:g}), symmetry, zero resulting force and moment of the pair; '
                     'self-contact, shared nodes and faces inside the solid are refused. error = number of failed '
                     'sub-checks (tolerance 0).'),
        specs=no_runs, check=_check_tangent),
    SelfTestCase(
        name='nonlinear_solid_3d_contact_pair_patch',
        label='Nonlinear solid (3D) contact: mortar patch test on non-matching meshes',
        description=('Two cubes with non-matching meshes pressed together without friction, P1 and P2: the uniform '
                     f'pressure E d / 2 at every slave vertex, forces, gaps and the point pairing within '
                     f'{_PATCH_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=no_runs, check=_check_patch),
    SelfTestCase(
        name='nonlinear_solid_3d_contact_friction',
        label='Nonlinear solid (3D) contact: stick and oblique slip',
        description=('A cube pressed on a wider block and on a rigid plane, moved a little (stick: the elastic spring '
                     'eps_T w) and then dragged obliquely (slip: |F_t| = mu F_n against the movement); the supports '
                     'balance the contact force. error = number of failed sub-checks (tolerance 0).'),
        specs=no_runs, check=_check_friction),
    SelfTestCase(
        name='nonlinear_solid_3d_contact_pair_model',
        label='Nonlinear solid (3D) contact: contact_pair feature between two boxes',
        description=('Two steel boxes apart by a void clearance closed by contact_offset, pressed together: F_n = E d '
                     f'A / H and its reaction within {_MODEL_TOLERANCE:g}. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_model_specs, check=_check_model),
)
