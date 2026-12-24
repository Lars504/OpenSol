"""Self-tests of the nonlinear_solid_3d rigid_contact with round obstacles (round_obstacles3d.py, contact3d.py;
definition_nonlinear_solid3d registers them): consistent tangent against central differences, stick and slip under rigid
rotations about the obstacle, Hertz's pressure under a sphere, and a cylinder dragged over a block (builder). CPU."""
import inspect
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import FeatureSpec, StudySpec
from .selftests_contact3d import (_AUGMENTED, _FD_TOLERANCE, _JITTER, _MU, _PHYSICS, _STATE, _STEP, _SYMMETRY_TOLERANCE,
                                  _YOUNGS, _block_mesh, _dense_tangent, _faces_at, _set_friction_bounds, _solid,
                                  _state_signs)
from .selftests_nonlinear_solid3d import _spec

# ---- nonlinear_solid_3d_round_contact_tangent (no model run): the lower face of a 2 x 2 x 1 cell block of 2 x 1.8 x 1
# mm against each round obstacle below (sphere, cylinder) or around it (socket, bore), as in
# nonlinear_solid_3d_contact_tangent: dofs displaced by up to 30 um, pressures of both signs, stick and slip points. The
# committed state lies back by a slip of _FAR (0.1 to 0.6 rad round the 3 mm obstacles: both forms of arc_ratio).
_BLOCK = ((0.0, 2e-3, 2), (0.0, 1.8e-3, 2), (0.0, 1e-3, 1))
_RADIUS = 3e-3
_OBLIQUE_AXIS = (0.9, 0.3, 0.05)
_FAR = np.array([1.1e-3, 0.7e-3, 0.0])
_OBSTACLES = {'sphere': -_RADIUS, 'socket': _RADIUS, 'cylinder': -_RADIUS, 'bore': _RADIUS}   # shape: height of the centre


def _obstacle(shape, mesh, method, friction, motion=lambda t: (0.0, 0.0, 0.0)):
    from .contact3d import RigidPlaneContact3D
    return RigidPlaneContact3D(shape, _faces_at(mesh, 2, 0.0), (1e-3, 0.8e-3, _OBSTACLES[shape]), (0.0, 0.0, 1.0), motion,
                               100.0, method, friction=friction, shape=shape, radius=_RADIUS, axis=_OBLIQUE_AXIS)


def _check_tangent(results_by_name):
    from ...fem.dofs3d import lagrange_dofs_3d
    from .contact import CONTACT_TOLERANCE, ContactSearchStale
    from .nonlinear_solid import NonlinearSolidPhysics
    from .nonlinear_solid3d import NonlinearSolid3DPhysics
    checks = SubChecks()
    mesh = _block_mesh(_BLOCK)
    solid = np.ones(mesh.n_elements, dtype=bool)
    rng = np.random.default_rng(20261224)
    for order in (1, 2):
        full = lagrange_dofs_3d(mesh, order)
        n_vector = 3 * full.n_dofs
        displacement = rng.uniform(-_JITTER, _JITTER, n_vector)
        for shape in _OBSTACLES:
            for friction in (0.0, _MU):
                contact = _obstacle(shape, mesh, _AUGMENTED, friction)
                contact.bind(full, solid, 200e9)
                gap = contact.gap(displacement, 0.0)
                contact.multipliers = contact.penalty * (gap + _STATE * _state_signs(gap.shape))
                if friction:
                    back = (displacement.reshape(-1, 3) - _FAR).ravel()
                    contact.committed_s = contact.evaluate(back, 0.0, n_vector)[2]['s']
                    _set_friction_bounds(contact, displacement, n_vector)
                _, tangent, record = contact.evaluate(displacement, 0.0, n_vector)
                stiffness = _dense_tangent(contact, tangent(), n_vector)
                direction = rng.uniform(-1.0, 1.0, n_vector)
                difference = (contact.evaluate(displacement - _STEP * direction, 0.0, n_vector)[0]
                              - contact.evaluate(displacement + _STEP * direction, 0.0, n_vector)[0]) / (2.0 * _STEP)
                label = f"P{order} {shape}{' with friction' if friction else ''}"
                checks.add_error(f'{label}: tangent', np.abs(stiffness @ direction - difference).max()
                                 / np.abs(difference).max(), _FD_TOLERANCE)
                checks.add_error(f'{label}: symmetry', np.abs(stiffness - stiffness.T).max() / np.abs(stiffness).max(),
                                 _SYMMETRY_TOLERANCE)
                active = record['pressure'] > 0.0
                checks.add(f'{label}: active and open points', active.any() and not active.all())
                if friction:
                    checks.add(f'{label}: stick and slip points', record['stick'].any() and not record['stick'].all())
    turned = _obstacle('sphere', mesh, 'penalty', _MU)
    turned.bind(lagrange_dofs_3d(mesh, 1), solid, 200e9)
    turned.committed_s, still = -turned.committed_s, np.zeros(3 * mesh.n_points)
    turned.evaluate(still, 0.0, still.size)   # no point is loaded yet
    turned.bound_pressure = np.ones(turned.bound_pressure.shape)
    checks.add_raises('a half turn in one increment is cut', lambda: turned.evaluate(still, 0.0, still.size),
                      ContactSearchStale)
    checks.add_raises('a sphere without a radius is refused',
                      lambda: NonlinearSolid3DPhysics.add_contact(None, 'ball', [0], (0, 0, 0), (0, 0, 1), None, 1.0,
                                                                  'penalty', shape='sphere'))
    for physics in (NonlinearSolidPhysics, NonlinearSolid3DPhysics):   # = the setting contact_tolerance
        default = inspect.signature(physics.__init__).parameters['contact_tolerance'].default
        checks.add(f'{physics.__name__}: contact_tolerance default', default == CONTACT_TOLERANCE, default)
    return checks.result()


# ---- nonlinear_solid_3d_round_contact_rotation (no model run): the same block (P1) turned rigidly about the centre of a
# sphere / the axis of a cylinder, _TURNS increments of _TURN rad, then back; penalty method, given friction bounds. The
# radial gaps stay, so each point moves along the surface alone. Stick (huge bound): on the cylinder at every point, on
# the sphere at the points on the great circle of the turn, the friction traction is eps_T R theta (R / rho) against the
# movement whatever the increments, and 0 again at every point after the way back (the carried lambda_T). On the
# cylinder an extra shift along the axis adds eps_T z. Slip: b R / rho against the movement of each point.
_TURN, _TURNS = 0.2, 4
_ALONG = 0.05e-3                                    # m along the cylinder axis per increment
_EXACT = 1e-9
_SMALL_BOUND = 1e3                                  # Pa: every point slips


def _turned(points, centre, axis, angle) -> np.ndarray:
    relative = points - centre
    along = np.outer(relative @ axis, axis)
    return (centre + along + math.cos(angle) * (relative - along) + math.sin(angle) * np.cross(axis, relative))


def _check_rotation(results_by_name):
    from ...fem.dofs3d import lagrange_dofs_3d
    checks = SubChecks()
    mesh = _block_mesh(_BLOCK)
    full = lagrange_dofs_3d(mesh, 1)
    points, n_vector = np.asarray(full.dof_points(), dtype=np.float64), 3 * full.n_dofs
    for shape in ('sphere', 'cylinder'):
        axis = np.array(_OBLIQUE_AXIS) / np.linalg.norm(_OBLIQUE_AXIS) if shape == 'cylinder' else np.array([1.0, 0.0, 0.0])
        shift = _ALONG if shape == 'cylinder' else 0.0
        for run, bound in (('stick', 1e30), ('slip', _SMALL_BOUND)):
            contact = _obstacle(shape, mesh, 'penalty', _MU)
            contact.bind(full, np.ones(mesh.n_elements, dtype=bool), 200e9)
            start = contact.reference - contact.point
            level = start @ axis
            rho = np.linalg.norm(start - (level[..., None] * axis if shape == 'cylinder' else 0.0), axis=-1)
            circle = np.abs(level) < 1e-12 if shape == 'sphere' else np.ones(level.shape, dtype=bool)
            worst = 0.0
            for step, forward in (*((turn, True) for turn in range(1, _TURNS + 1)),
                                  *((turn, False) for turn in range(_TURNS - 1, -1, -1))):
                contact.bound_pressure = np.full(contact.bound_pressure.shape, bound / _MU)
                moved = _turned(points, contact.point, axis, step * _TURN) + step * shift * axis
                record = contact.evaluate((moved - points).ravel(), 0.0, n_vector)[2]
                contact.accept(record)
                if run == 'stick' and step == 0:
                    unit = contact.tangential_penalty * _RADIUS * _TURN
                    checks.add_error(f'{shape}: nothing left after the way back',
                                     (np.linalg.norm(record['friction'], axis=-1) / unit).max(), _EXACT)
                    continue
                around = np.cross(axis, moved[contact.local] - contact.point)
                around = around / np.linalg.norm(around, axis=-1)[..., None]
                if run == 'stick':
                    expected = -(contact.tangential_penalty * step)[..., None] * (
                        (_TURN * _RADIUS * _RADIUS / rho)[..., None] * around + shift * axis)
                else:
                    share = np.array([_TURN * _RADIUS, shift]) / math.hypot(_TURN * _RADIUS, shift)
                    expected = -bound * (1.0 if forward else -1.0) * (
                        (share[0] * _RADIUS / rho)[..., None] * around + share[1] * axis)
                error = np.linalg.norm(record['friction'] - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
                worst = max(worst, float(error[circle].max()))
            checks.add_error(f'{shape}: {run} traction', worst, _EXACT, n_points=int(circle.sum()))
    return checks.result()


# ---- nonlinear_solid_3d_round_contact_hertz: a quarter (rollers on the symmetry planes) of a block 10 a wide and deep,
# its lower face fixed, under a rigid sphere R = 1 moved down by a^2 / R, a = 0.02, frictionless augmented Lagrangian, P1
# cells of a / 5 around the contact and growing outwards. The approach of a finite block is not the half-space's, but the
# local field is: with the force F found, Hertz's p_max = (6 F E*^2 / (pi^3 R^2))^(1/3) and area pi (3 F R / (4
# E*))^(2/3), E* = E / (1 - nu^2). The area counts whole nodes (about h / a) and P1 is stiff at 5 cells per radius.
_HERTZ_RADIUS = 1.0
_CONTACT_RADIUS = 0.02
_HERTZ_POISSON = 0.25
_HERTZ_TOLERANCES = {'p_max': 0.08, 'contact area': 0.2, 'reaction': 1e-6}   # a coarse mesh (a priori)


def _graded(extent, cell, n_fine, growth) -> np.ndarray:
    """Coordinates from 0: n_fine cells, then cells growing by `growth` up to the extent."""
    values = [cell * index for index in range(n_fine + 1)]
    step = cell
    while values[-1] + 1.5 * step * growth < extent:
        step *= growth
        values.append(values[-1] + step)
    return np.array(values + [extent])


def _check_hertz(results_by_name):
    from types import SimpleNamespace

    from ...fem.mesh3d import structured_box_mesh
    checks = SubChecks()
    extent = 10.0 * _CONTACT_RADIUS
    across = _graded(extent, _CONTACT_RADIUS / 5.0, 7, 1.7)
    mesh = structured_box_mesh(across, across, np.sort(extent - _graded(extent, _CONTACT_RADIUS / 5.0, 4, 1.7)))
    physics = _solid(mesh, _HERTZ_POISSON, discretization='linear')
    physics.hold_faces(_faces_at(mesh, 0, 0.0), u_x=0.0)
    physics.hold_faces(_faces_at(mesh, 1, 0.0), u_y=0.0)
    foot = physics.hold_faces(_faces_at(mesh, 2, 0.0), 0.0, 0.0, 0.0)
    approach = _CONTACT_RADIUS ** 2 / _HERTZ_RADIUS
    contact = physics.add_contact('ball', _faces_at(mesh, 2, extent), (0.0, 0.0, extent + _HERTZ_RADIUS), (0.0, 0.0, 1.0),
                                  lambda t: (0.0, 0.0, -approach), 100.0, _AUGMENTED, shape='sphere',
                                  radius=_HERTZ_RADIUS)
    physics.finalize()
    physics.step()
    table = physics.contact_table(contact)
    force = -4.0 * table['F_z']
    modulus = _YOUNGS / (1.0 - _HERTZ_POISSON ** 2)
    peak = (6.0 * force * modulus ** 2 / (math.pi ** 3 * _HERTZ_RADIUS ** 2)) ** (1.0 / 3.0)
    area = math.pi * (3.0 * force * _HERTZ_RADIUS / (4.0 * modulus)) ** (2.0 / 3.0)
    checks.add_relative('p_max', table['pressure_max'], peak, _HERTZ_TOLERANCES['p_max'])
    checks.add_relative('contact area', 4.0 * table['contact_area'], area, _HERTZ_TOLERANCES['contact area'])
    checks.add_relative('reaction', physics.reaction(SimpleNamespace(dof_mask=foot))[2], -table['F_z'],
                        _HERTZ_TOLERANCES['reaction'])
    checks.add_bound('penetration', abs(table['gap_min']) / approach, 1e-3)
    half_space = 4.0 / 3.0 * modulus * math.sqrt(_HERTZ_RADIUS) * approach ** 1.5
    return checks.result(n_nodes=int(mesh.n_points), force_over_half_space=force / half_space)


# ---- nonlinear_solid_3d_round_contact_drag (builder): a steel block 4 x 4 x 2 mm on its fixed lower face; a rigid
# cylinder R = 5 mm along y is pressed 2 um into the top (t = 0 .. 1), then moved 20 um along its own axis (t = 1 .. 2):
# full slip, so F_y = mu F_n and F_z = -(the vertical part), the supports balance both; time-dependent, penalty.
_DRAG_SIZE = (4e-3, 4e-3, 2e-3)
_DRAG = {'radius': 5e-3, 'press': 2e-6, 'pull': 20e-6, 'cell': 0.5e-3}
_DRAG_TOLERANCES = {'friction force': 1e-5, 'reaction': 1e-6}


def _drag_specs():
    radius = _DRAG['radius']
    features = [FeatureSpec('foot', 'fixed', ['z_lo']),
                FeatureSpec('roll', 'rigid_contact', ['z_hi'],
                            {'shape': 'cylinder', 'radius': radius, 'axis_x': 0.0, 'axis_y': 2.0, 'axis_z': 0.0,
                             'point_x': 0.5 * _DRAG_SIZE[0], 'point_z': _DRAG_SIZE[2] + radius,
                             'motion_z': f"-{_DRAG['press']!r}*min(t, 1)", 'motion_y': f"{_DRAG['pull']!r}*max(t - 1, 0)",
                             'friction_coefficient': _MU})]
    return {'drag': _spec('rigid cylinder dragged over a block', _DRAG_SIZE,
                          {'discretization': 'linear', 'time_step': 0.5, 'tolerance': 1e-9, 'contact_tolerance': 1e-8,
                           'contact_iterations': 60}, features, {'youngs_modulus': 200e9, 'poisson_ratio': 0.3},
                          _DRAG['cell'], StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 2.0}))}


def _check_drag(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    results = results_by_name['drag']
    table, foot = results.result(_PHYSICS, 'roll'), results.result(_PHYSICS, 'foot')
    normal = float(table['F_n'])
    checks.add_bound('pressed', normal, 0.0, at_least=True)
    checks.add_relative('friction force', table['F_y'], _MU * normal, _DRAG_TOLERANCES['friction force'])
    checks.add_relative('F_t', table['F_t'], _MU * normal, _DRAG_TOLERANCES['friction force'])
    checks.add_error('no stick', table['stick_area'], 0.0)
    for axis in 'xyz':
        checks.add_error(f'reaction {axis}', abs(float(foot[f'F_{axis}']) + float(table[f'F_{axis}'])) / normal,
                         _DRAG_TOLERANCES['reaction'])
    for name, params, text in (('radius', {'radius': None}, 'radius'), ('axis', {'axis_y': 0.0}, 'axis')):
        spec = _drag_specs()['drag']
        spec.physics[0].features[1].params.update(params)
        messages = [issue.message for issue in validate(spec) if issue.level == 'error']
        checks.add(f'a missing {name} is refused', any(text in message for message in messages), messages)
    return checks.result(table={name: value for name, value in table.items() if isinstance(value, float)})


ROUND_CONTACT_3D_CASES = (
    SelfTestCase(
        name='nonlinear_solid_3d_round_contact_tangent',
        label='Nonlinear solid (3D) contact with round obstacles: consistent tangent',
        description=('The face of a displaced block against a rigid sphere, socket, cylinder and bore, without and with '
                     'friction, P1 and P2, active / open and stick / slip points mixed, slips of up to 0.6 rad: tangent '
                     f'against central differences ({_FD_TOLERANCE:g}) and its symmetry; the constructors of both '
                     'nonlinear solids share the contact_tolerance of the settings. error = number of failed '
                     'sub-checks (tolerance 0).'),
        specs=no_runs, check=_check_tangent),
    SelfTestCase(
        name='nonlinear_solid_3d_round_contact_rotation',
        label='Nonlinear solid (3D) contact with round obstacles: friction under rigid rotations',
        description=('A block turned rigidly about a sphere / a cylinder (with a shift along its axis) in increments '
                     'and back: stick traction eps_T x arc length, slip traction at the bound, both against the '
                     f'movement, and no traction left at the end ({_EXACT:g}). error = number of failed sub-checks '
                     '(tolerance 0).'),
        specs=no_runs, check=_check_rotation),
    SelfTestCase(
        name='nonlinear_solid_3d_round_contact_hertz',
        label='Nonlinear solid (3D) contact with round obstacles: Hertz pressure under a sphere',
        description=('A quarter block under a rigid sphere, linear tetrahedra with 5 cells per contact radius: largest '
                     f"pressure ({_HERTZ_TOLERANCES['p_max']:g}) and contact area ({_HERTZ_TOLERANCES['contact area']:g}) "
                     "of Hertz's half-space at the force found, support reaction and vanishing penetration (augmented "
                     'Lagrangian). error = number of failed sub-checks (tolerance 0).'),
        specs=no_runs, check=_check_hertz),
    SelfTestCase(
        name='nonlinear_solid_3d_round_contact_drag',
        label='Nonlinear solid (3D) contact with round obstacles: cylinder dragged over a block',
        description=('A rigid cylinder pressed into a block and pulled along its axis (feature rigid_contact, '
                     'time-dependent): full slip with F_t = mu F_n, balanced by the support; a missing radius and a '
                     'zero axis are refused. error = number of failed sub-checks (tolerance 0).'),
        specs=_drag_specs, check=_check_drag),
)
