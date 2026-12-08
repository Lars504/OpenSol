"""Self-tests of the shell type (definition_shell registers them): the flat shell against the plate type (the same
MITC3 bending block: deflections, frequencies and time histories agree to round-off) and the Mindlin Navier series,
the buckling load of a simply supported square plate in uniaxial compression (4 pi^2 D / a^2), the Scordelis-Lo roof
(MacNeal-Harder reference 0.3024) on the cylinder and as an explicit surface, the pinched hemisphere with a hole on
the sphere (0.094), pressurised open and closed (seam) cylinders against the membrane solution u_r = p R^2 / (E h),
N_hoop = p R, and the refusal of supports that leave a rigid motion free. Flat facets with CST membranes converge at
first order in the forces: the curved-shell tolerances are first estimates for the meshes given."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_plate import navier_mindlin_centre

_PHYSICS = 'structure'
_SHELL, _PLATE = 'shell', 'plate'   # = definition_shell.SHELL_TYPE_NAME, definition_plate.PLATE_TYPE_NAME
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_KAPPA = 5.0 / 6.0

# ---- flat square: the plate self-test's plate (a = 1 m, aluminium, 32 x 32 cells, q = 1 kPa, h = a / 100)
_SIDE, _CELLS, _THIN = 1.0, 32, 0.01
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (70e9, 0.3, 2700.0))   # = selftests_plate
_PRESSURE = 1e3
_MATCH_TOLERANCE = 1e-6      # shell / plate - 1 (probes are float32 samples)
_NAVIER_TOLERANCE = 2e-2
_BALANCE_TOLERANCE = 1e-9
_EDGE_LOAD = 1e3             # N / m of the buckling case
_BUCKLING_TOLERANCE = 3e-2


def _flat_spec(title, type_name, features, study, settings=None):
    """A square plate / flat shell a x a, aluminium, triangles a / _CELLS, a centre point, cpu backend; settings: extra
    physics settings."""
    settings = {'thickness': _THIN, 'shear_correction': _KAPPA, **(settings or {})}
    if type_name == _SHELL:
        settings['surface'] = 'flat'
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_SIDE, size_y=_SIDE),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _SIDE, 'y': 0.5 * _SIDE})],
        materials=[MaterialSpec('aluminium', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                         'rho': _RHO}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=settings, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SIDE / _CELLS)],
        solver_defaults=cpu_defaults(), study=study)


def _hold(name, faces, *dofs):
    return FeatureSpec(name, 'constraint', list(faces), {dof: True for dof in dofs})


def _shell_simply_supported():
    """The plate's hard simple support as shell features: pinned edges, theta_X held on x faces, theta_Y on y faces
    (beta_y = -theta_X, beta_x = theta_Y)."""
    return [FeatureSpec('edges', 'pinned', list(_FACES)), _hold('turn_x', ['x_lo', 'x_hi'], 'theta_x'),
            _hold('turn_y', ['y_lo', 'y_hi'], 'theta_y')]


def _probe_value(results, name) -> float:
    return float(np.asarray(results.result(_PHYSICS, name)['values'], dtype=np.float64)[-1])


# ---- shell_flat_plate: a flat shell under q against the plate type on the same mesh (simply supported and clamped:
# the bending block is the plate's, the membrane decouples), the Navier series and the support force balance.
def _flat_static_specs():
    stationary = StudySpec(type=STATIONARY_STUDY)
    load = FeatureSpec('load', 'pressure', ['all'], {'pressure': _PRESSURE})
    plate_probe = FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})
    shell_probe = FeatureSpec('w_centre', 'shell_probe', ['centre'], {'component': 'u_z'})
    return {
        'plate_ss': _flat_spec('plate, simply supported', _PLATE,
                               [FeatureSpec('edges', 'simply_supported', list(_FACES)), load, plate_probe], stationary),
        'shell_ss': _flat_spec('flat shell, simply supported', _SHELL, [*_shell_simply_supported(), load, shell_probe],
                               stationary),
        'plate_clamped': _flat_spec('plate, clamped', _PLATE, [FeatureSpec('edges', 'clamped', list(_FACES)), load,
                                                               plate_probe], stationary),
        'shell_fixed': _flat_spec('flat shell, fixed', _SHELL, [FeatureSpec('edges', 'fixed', list(_FACES)), load,
                                                                shell_probe], stationary)}


def _check_flat_static(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for shell, plate in (('shell_ss', 'plate_ss'), ('shell_fixed', 'plate_clamped')):
        measured, reference = (_probe_value(results_by_name[name], 'w_centre') for name in (shell, plate))
        errors[f'{shell} / {plate}'] = abs(measured / reference - 1.0)
        tolerances[f'{shell} / {plate}'] = _MATCH_TOLERANCE
        details[shell] = (measured, reference)
        force = float(results_by_name[shell].result(_PHYSICS, 'edges')['F_z'])
        errors[f'{shell} balance'] = abs(force / (-_PRESSURE * _SIDE ** 2) - 1.0)
        tolerances[f'{shell} balance'] = _BALANCE_TOLERANCE
    expected = navier_mindlin_centre(_THIN)
    measured = _probe_value(results_by_name['shell_ss'], 'w_centre')
    errors['shell_ss Navier'], tolerances['shell_ss Navier'] = abs(measured / expected - 1.0), _NAVIER_TOLERANCE
    details['navier'] = expected
    return scaled_worst_result(errors, tolerances, values=details)


# ---- shell_flat_modes: the three lowest modes of the simply supported flat shell against the plate type (the
# membrane and drilling modes lie far above).
def _flat_modes_specs():
    study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 3})
    table = FeatureSpec('modes', 'resonance_table')
    return {'plate': _flat_spec('plate modes', _PLATE, [FeatureSpec('edges', 'simply_supported', list(_FACES)), table],
                                study),
            'shell': _flat_spec('flat shell modes', _SHELL, [*_shell_simply_supported(), table], study)}


def _frequencies(results):
    rows = results.result(_PHYSICS, 'modes')['rows']
    if len(rows) < 3:
        raise ValueError(f'expected 3 modes, got {len(rows)}')
    return sorted(float(row[1]) for row in rows)[:3]


def _check_flat_modes(results_by_name):
    shell, plate = (_frequencies(results_by_name[name]) for name in ('shell', 'plate'))
    errors = {f'f_{index}': abs(value / reference - 1.0)
              for index, (value, reference) in enumerate(zip(shell, plate), start=1)}
    return scaled_worst_result(errors, {name: _MATCH_TOLERANCE for name in errors}, shell=shell, plate=plate)


# ---- shell_plate_buckling: the flat square under N_xx = -N0 (edge load on x_hi, rollers u_X on x_lo and u_Y on
# y_lo: a uniform membrane state), hard simple support: lambda N0 = 4 pi^2 D / a^2 (Kirchhoff, m = n = 1; the Mindlin
# shift at a / h = 100 is ~1e-3).
def _buckling_specs():
    features = [_hold('ss_x', ['x_lo', 'x_hi'], 'u_z', 'theta_x'), _hold('ss_y', ['y_lo', 'y_hi'], 'u_z', 'theta_y'),
                _hold('roller_x', ['x_lo'], 'u_x'), _hold('roller_y', ['y_lo'], 'u_y'),
                FeatureSpec('push', 'edge_load', ['x_hi'], {'f_x': -_EDGE_LOAD, 'f_y': 0.0, 'f_z': 0.0}),
                FeatureSpec('buckling', 'buckling_table')]
    return {'buckling': _flat_spec('flat shell, uniaxial buckling', _SHELL, features,
                                   StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 1}))}


def _check_buckling(results_by_name):
    rows = results_by_name['buckling'].result(_PHYSICS, 'buckling')['rows']
    if not rows:
        raise ValueError('no buckling mode found')
    measured = float(rows[0][1])
    flexural = _YOUNGS * _THIN ** 3 / (12.0 * (1.0 - _POISSON ** 2))
    expected = 4.0 * math.pi ** 2 * flexural / (_SIDE ** 2 * _EDGE_LOAD)
    return scaled_worst_result({'load_factor': abs(measured / expected - 1.0)},
                               {'load_factor': _BUCKLING_TOLERANCE}, measured=measured, expected=expected)


# ---- shell_scordelis_lo: the MacNeal-Harder roof, a cylinder sector R = 25, L = 50, +-40 deg, h = 0.25, E = 4.32e8,
# nu = 0, self-weight 90 per area (-Z), rigid diaphragms (u_X = u_Z = 0) at the ends, the long edges free: the
# vertical displacement at the middle of a free edge is -0.3024. Quarter model x (arc) in [0, 40 deg R], y in [0, L / 2]
# with symmetry on the crown (x = 0) and at mid-length (y = L / 2), two meshes.
_ROOF_RADIUS, _ROOF_LENGTH, _ROOF_ANGLE, _ROOF_THICKNESS = 25.0, 50.0, math.radians(40.0), 0.25
_ROOF_YOUNGS = float32_value(4.32e8)
_ROOF_WEIGHT = 90.0
_ROOF_REFERENCE = -0.3024
_ROOF_MESHES = {'coarse': (1.0, 0.12), 'fine': (0.5, 0.04)}   # name: (dx [m], tolerance)


def _roof_spec(dx):
    arc, half = _ROOF_RADIUS * _ROOF_ANGLE, 0.5 * _ROOF_LENGTH
    features = [_hold('diaphragm', ['y_lo'], 'u_x', 'u_z'), FeatureSpec('crown', 'symmetry', ['x_lo']),
                FeatureSpec('midspan', 'symmetry', ['y_hi']),
                FeatureSpec('weight', 'surface_load', ['all'], {'f_x': 0.0, 'f_y': 0.0, 'f_z': -_ROOF_WEIGHT}),
                FeatureSpec('u_edge', 'shell_probe', ['edge_mid'], {'component': 'u_z'})]
    return ModelSpec(
        title=f'Self-test: Scordelis-Lo roof, dx = {dx:g} m', domain=DomainSpec(size_x=arc, size_y=half),
        geometry=[GeometrySpec('edge_mid', 'point', {'x': arc, 'y': half})],
        materials=[MaterialSpec('roof', properties={'youngs_modulus': _ROOF_YOUNGS, 'poisson_ratio': 0.0, 'rho': 1.0},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _SHELL, settings={'surface': 'cylinder', 'radius': _ROOF_RADIUS,
                                                         'thickness': _ROOF_THICKNESS, 'shear_correction': _KAPPA},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=dx)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _roof_specs():
    return {name: _roof_spec(dx) for name, (dx, _) in _ROOF_MESHES.items()}


def _check_roof(results_by_name):
    measured = {name: _probe_value(results_by_name[name], 'u_edge') for name in _ROOF_MESHES}
    errors = {name: abs(value / _ROOF_REFERENCE - 1.0) for name, value in measured.items()}
    tolerances = {name: tolerance for name, (_, tolerance) in _ROOF_MESHES.items()}
    return scaled_worst_result(errors, tolerances, measured=measured, reference=_ROOF_REFERENCE)


# ---- shell_cylinder_pressure: an open cylinder R = 1 m, L = 2 m, h = 1 cm, steel, internal pressure 0.1 MPa; quarter
# model (symmetry at phi = 0, phi = 90 deg and y = 0, the end y = L free): the uniform membrane expansion u_r = p R^2
# / (E h) (free axial contraction: N_axial = 0) and the hoop force N_11 = p R at a mid-surface point.
_TUBE_RADIUS, _TUBE_LENGTH, _TUBE_THICKNESS = 1.0, 2.0, 0.01
_TUBE_YOUNGS, _TUBE_POISSON = float32_value(200e9), float32_value(0.3)
_TUBE_PRESSURE = 1e5
_TUBE_DX = _TUBE_RADIUS / 24.0
_TUBE_DISPLACEMENT_TOLERANCE = 1e-2
_TUBE_FORCE_TOLERANCE = 2e-2


def _tube_specs():
    arc = 0.5 * math.pi * _TUBE_RADIUS
    features = [FeatureSpec('crown', 'symmetry', ['x_lo']), FeatureSpec('side', 'symmetry', ['x_hi']),
                FeatureSpec('base', 'symmetry', ['y_lo']),
                FeatureSpec('inside', 'pressure', ['all'], {'pressure': _TUBE_PRESSURE}),
                FeatureSpec('u_r', 'shell_probe', ['mid'], {'component': 'u_normal'}),
                FeatureSpec('hoop', 'shell_probe', ['mid'], {'component': 'membrane_11'})]
    return {'tube': ModelSpec(
        title='Self-test: pressurised open cylinder (quarter)', domain=DomainSpec(size_x=arc, size_y=_TUBE_LENGTH),
        geometry=[GeometrySpec('mid', 'point', {'x': 0.5 * arc, 'y': 0.5 * _TUBE_LENGTH})],
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _TUBE_YOUNGS, 'poisson_ratio': _TUBE_POISSON,
                                                     'rho': 7850.0}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _SHELL, settings={'surface': 'cylinder', 'radius': _TUBE_RADIUS,
                                                         'thickness': _TUBE_THICKNESS, 'shear_correction': _KAPPA},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_TUBE_DX)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))}


def _check_tube(results_by_name):
    results = results_by_name['tube']
    expected_u = _TUBE_PRESSURE * _TUBE_RADIUS ** 2 / (_TUBE_YOUNGS * _TUBE_THICKNESS)
    expected_n = _TUBE_PRESSURE * _TUBE_RADIUS
    measured_u, measured_n = _probe_value(results, 'u_r'), _probe_value(results, 'hoop')
    errors = {'u_r': abs(measured_u / expected_u - 1.0), 'N_hoop': abs(measured_n / expected_n - 1.0)}
    tolerances = {'u_r': _TUBE_DISPLACEMENT_TOLERANCE, 'N_hoop': _TUBE_FORCE_TOLERANCE}
    return scaled_worst_result(errors, tolerances, u_r=(measured_u, expected_u), N_hoop=(measured_n, expected_n))


# ---- shell_flat_dynamics: the flat shell against the plate in time (the same bending block and mass: the histories
# agree to round-off). A sine step pressure with generalized-alpha (rho_inf 0.8) and Rayleigh damping, and the free
# vibration from the sine shape (initial values; shell theta_Y = beta_x, theta_X = -beta_y) with the total energy.
_DT = 2.0 ** -12
_DYNAMIC_STEPS = 48
_AMPLITUDE = 1e-3
_DYNAMIC_MATCH_TOLERANCE = 1e-6   # max |shell - plate| / max |plate| (float32 samples)


def _sine(amplitude, first='sin', second='sin') -> str:
    return f'{amplitude!r}*{first}(pi*x/{_SIDE!r})*{second}(pi*y/{_SIDE!r})'


def _flat_dynamics_specs():
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DYNAMIC_STEPS * _DT})
    forced = {'time_integration': 'generalized_alpha', 'time_step': _DT, 'rho_infinity': 0.8,
              'rayleigh_alpha': 5.0, 'rayleigh_beta': 1e-5}
    free = {'time_integration': 'newmark', 'time_step': _DT}
    load = FeatureSpec('load', 'pressure', ['all'], {'pressure': _sine(_PRESSURE), 'time_factor': 1.0})
    energy = FeatureSpec('energy', 'energy_monitor', params={'quantity': 'total_energy'})
    plate_probe = FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})
    shell_probe = FeatureSpec('w_centre', 'shell_probe', ['centre'], {'component': 'u_z'})
    slope = _AMPLITUDE * math.pi / _SIDE
    beta_x, beta_y = _sine(-slope, 'cos', 'sin'), _sine(-slope, 'sin', 'cos')
    plate_start = FeatureSpec('start', 'initial_values', ['all'],
                              {'w': _sine(_AMPLITUDE), 'rotation_x': beta_x, 'rotation_y': beta_y, 'velocity_w': 0.0,
                               'velocity_rotation_x': 0.0, 'velocity_rotation_y': 0.0})
    shell_start = FeatureSpec('start', 'initial_values', ['all'],
                              {'u_x': 0.0, 'u_y': 0.0, 'u_z': _sine(_AMPLITUDE), 'theta_x': _sine(slope, 'sin', 'cos'),
                               'theta_y': beta_x, 'theta_z': 0.0, 'v_x': 0.0, 'v_y': 0.0, 'v_z': 0.0, 'omega_x': 0.0,
                               'omega_y': 0.0, 'omega_z': 0.0})
    plate_support = FeatureSpec('edges', 'simply_supported', list(_FACES))
    return {
        'plate_forced': _flat_spec('plate, sine step pressure (generalized-alpha, Rayleigh)', _PLATE,
                                   [plate_support, load, plate_probe], study, forced),
        'shell_forced': _flat_spec('flat shell, sine step pressure (generalized-alpha, Rayleigh)', _SHELL,
                                   [*_shell_simply_supported(), load, shell_probe], study, forced),
        'plate_free': _flat_spec('plate, free vibration (Newmark)', _PLATE,
                                 [plate_support, plate_start, plate_probe, energy], study, free),
        'shell_free': _flat_spec('flat shell, free vibration (Newmark)', _SHELL,
                                 [*_shell_simply_supported(), shell_start, shell_probe, energy], study, free)}


def _history(results, name) -> np.ndarray:
    values = np.asarray(results.result(_PHYSICS, name)['values'], dtype=np.float64)
    if values.size != _DYNAMIC_STEPS:
        raise ValueError(f'{name}: expected {_DYNAMIC_STEPS} samples (one per step), got {values.size}')
    return values


def _check_flat_dynamics(results_by_name):
    errors = {}
    for run, series in (('forced', 'w_centre'), ('free', 'w_centre'), ('free', 'energy')):
        shell, plate = (_history(results_by_name[f'{kind}_{run}'], series) for kind in ('shell', 'plate'))
        errors[f'{run} {series}'] = float(np.abs(shell - plate).max() / np.abs(plate).max())
    return scaled_worst_result(errors, {name: _DYNAMIC_MATCH_TOLERANCE for name in errors})


# ---- shell_pinched_hemisphere: the MacNeal-Harder hemisphere with an 18 deg polar hole, R = 10, h = 0.04, E = 6.825e7,
# nu = 0.3, alternating radial point loads 2 at the equator 90 deg apart: the radial displacement under a load is
# 0.094 (the hole-free version 0.0924). Quarter model on the sphere surface: x (longitude arc) in [0, pi R / 2], y
# (latitude arc) in [0, 72 deg R]; symmetry planes X = 0 (x_lo) and Z = 0 (x_hi) carry half of each load (1 outward
# along +Z at (0, 0), 1 inward along -X at (pi R / 2, 0)); u_Y held at one equator point (the free translation).
# Bending dominated: CST membranes lock on coarse meshes, so the mesh is fine (128 cells per half circumference).
_SPHERE_RADIUS, _SPHERE_THICKNESS = 10.0, 0.04
_SPHERE_YOUNGS, _SPHERE_POISSON = float32_value(6.825e7), float32_value(0.3)
_SPHERE_HOLE = math.radians(18.0)
_SPHERE_FORCE = 1.0
_SPHERE_REFERENCE = 0.094
_SPHERE_DX = math.pi * _SPHERE_RADIUS / 128.0
_SPHERE_TOLERANCE = 3e-2


def _sphere_specs():
    quarter = 0.5 * math.pi * _SPHERE_RADIUS
    height = (0.5 * math.pi - _SPHERE_HOLE) * _SPHERE_RADIUS
    features = [FeatureSpec('plane_x', 'symmetry', ['x_lo']), FeatureSpec('plane_z', 'symmetry', ['x_hi']),
                FeatureSpec('hold_y', 'point_constraint', ['anchor'], {'u_y': True}),
                FeatureSpec('pull', 'point_force', ['pull'], {'f_x': 0.0, 'f_y': 0.0, 'f_z': _SPHERE_FORCE}),
                FeatureSpec('push', 'point_force', ['push'], {'f_x': -_SPHERE_FORCE, 'f_y': 0.0, 'f_z': 0.0}),
                FeatureSpec('u_pull', 'shell_probe', ['pull'], {'component': 'u_z'}),
                FeatureSpec('u_push', 'shell_probe', ['push'], {'component': 'u_x'})]
    return {'hemisphere': ModelSpec(
        title='Self-test: pinched hemisphere with an 18 deg hole (quarter)',
        domain=DomainSpec(size_x=quarter, size_y=height),
        geometry=[GeometrySpec('pull', 'point', {'x': 0.0, 'y': 0.0}),
                  GeometrySpec('push', 'point', {'x': quarter, 'y': 0.0}),
                  GeometrySpec('anchor', 'point', {'x': 0.5 * quarter, 'y': 0.0})],
        materials=[MaterialSpec('shell', properties={'youngs_modulus': _SPHERE_YOUNGS,
                                                     'poisson_ratio': _SPHERE_POISSON, 'rho': 1.0},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _SHELL, settings={'surface': 'sphere', 'radius': _SPHERE_RADIUS,
                                                         'thickness': _SPHERE_THICKNESS, 'shear_correction': _KAPPA},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SPHERE_DX)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))}


def _check_sphere(results_by_name):
    results = results_by_name['hemisphere']
    measured = {'pull u_Z': _probe_value(results, 'u_pull'), 'push -u_X': -_probe_value(results, 'u_push')}
    errors = {name: abs(value / _SPHERE_REFERENCE - 1.0) for name, value in measured.items()}
    return scaled_worst_result(errors, {name: _SPHERE_TOLERANCE for name in errors}, measured=measured,
                               reference=_SPHERE_REFERENCE)


# ---- shell_explicit_roof: the Scordelis-Lo roof again, now as the explicit surface Z = sqrt(R^2 - x^2) over the
# projected quarter x in [0, R sin 40 deg] (central-difference slopes, facets stretched by up to 1 / cos 40 deg).
_EXPLICIT_ROOF_DX = 0.5
_EXPLICIT_ROOF_TOLERANCE = 5e-2


def _explicit_roof_specs():
    span, half = _ROOF_RADIUS * math.sin(_ROOF_ANGLE), 0.5 * _ROOF_LENGTH
    spec = _roof_spec(_EXPLICIT_ROOF_DX)
    physics = spec.physics[0]
    settings = {**physics.settings, 'surface': 'explicit', 'surface_height': f'sqrt({_ROOF_RADIUS ** 2!r} - x**2)'}
    return {'roof': replace(spec, title='Self-test: Scordelis-Lo roof as an explicit surface',
                            domain=DomainSpec(size_x=span, size_y=half),
                            geometry=[GeometrySpec('edge_mid', 'point', {'x': span, 'y': half})],
                            physics=[replace(physics, settings=settings)])}


def _check_explicit_roof(results_by_name):
    measured = _probe_value(results_by_name['roof'], 'u_edge')
    return scaled_worst_result({'u_edge': abs(measured / _ROOF_REFERENCE - 1.0)},
                               {'u_edge': _EXPLICIT_ROOF_TOLERANCE}, measured=measured, reference=_ROOF_REFERENCE)


# ---- shell_closed_cylinder_pressure: the open tube of shell_cylinder_pressure as a full turn with a closed seam (x
# span 2 pi R, periodic mesh, x_hi tied to x_lo); half length with symmetry at y = 0; the three in-plane rigid motions
# (u_X, u_Z, rotation about Y) held by tangential dofs at three points of the y = 0 ring: u_X at the crown x = 0, u_Z
# at x = pi R / 2 and u_X at the bottom x = pi R (no reaction under the uniform pressure). Two holds are not enough:
# u_X + R w_Y = 0 at the crown and u_Z - R w_Y = 0 at the side leave one rigid motion free (refused:
# shell_free_rigid_motion_refused; SuperLU alone filled it with round-off, u_r 0.3 to 2 times p R^2 / (E h) around the
# ring). h = 5 cm (R / h = 20), not the open tube's 1 cm: the unstructured mesh leaves a small residual of the uniform
# expansion in the inextensional ring modes (n = 2, 3: free of membrane strain, bending stiffness ~ (h / R)^2 of the
# membrane one), which a full turn does not suppress by symmetry; at R / h = 100 they put +-4 % on u_r around the ring
# at any dx, at R / h = 20 under 0.7 % with dx = R / 12.
_CLOSED_TUBE_THICKNESS = 0.05
_CLOSED_TUBE_DX = _TUBE_RADIUS / 12.0


def _closed_tube_specs():
    turn = 2.0 * math.pi * _TUBE_RADIUS
    quarter = 0.25 * turn
    features = [FeatureSpec('base', 'symmetry', ['y_lo']),
                FeatureSpec('hold_x', 'point_constraint', ['crown'], {'u_x': True}),
                FeatureSpec('hold_z', 'point_constraint', ['side'], {'u_z': True}),
                FeatureSpec('hold_x_bottom', 'point_constraint', ['bottom'], {'u_x': True}),
                FeatureSpec('inside', 'pressure', ['all'], {'pressure': _TUBE_PRESSURE}),
                FeatureSpec('u_r', 'shell_probe', ['mid'], {'component': 'u_normal'}),
                FeatureSpec('u_seam', 'shell_probe', ['seam'], {'component': 'u_normal'}),
                FeatureSpec('hoop', 'shell_probe', ['mid'], {'component': 'membrane_11'})]
    return {'tube': ModelSpec(
        title='Self-test: pressurised closed cylinder (closed seam)', domain=DomainSpec(size_x=turn,
                                                                                         size_y=_TUBE_LENGTH),
        geometry=[GeometrySpec('crown', 'point', {'x': 0.0, 'y': 0.0}),
                  GeometrySpec('side', 'point', {'x': quarter, 'y': 0.0}),
                  GeometrySpec('bottom', 'point', {'x': 2.0 * quarter, 'y': 0.0}),
                  GeometrySpec('mid', 'point', {'x': 2.5 * quarter, 'y': 0.5 * _TUBE_LENGTH}),
                  GeometrySpec('seam', 'point', {'x': turn, 'y': 0.5 * _TUBE_LENGTH})],
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _TUBE_YOUNGS, 'poisson_ratio': _TUBE_POISSON,
                                                     'rho': 7850.0}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _SHELL, settings={'surface': 'cylinder', 'radius': _TUBE_RADIUS,
                                                         'closed_seam': True, 'thickness': _CLOSED_TUBE_THICKNESS,
                                                         'shear_correction': _KAPPA},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CLOSED_TUBE_DX)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))}


def _check_closed_tube(results_by_name):
    results = results_by_name['tube']
    expected_u = _TUBE_PRESSURE * _TUBE_RADIUS ** 2 / (_TUBE_YOUNGS * _CLOSED_TUBE_THICKNESS)
    expected_n = _TUBE_PRESSURE * _TUBE_RADIUS
    measured_u, measured_n = _probe_value(results, 'u_r'), _probe_value(results, 'hoop')
    seam_u = _probe_value(results, 'u_seam')
    errors = {'u_r': abs(measured_u / expected_u - 1.0), 'u_r at the seam': abs(seam_u / expected_u - 1.0),
              'N_hoop': abs(measured_n / expected_n - 1.0)}
    tolerances = {'u_r': _TUBE_DISPLACEMENT_TOLERANCE, 'u_r at the seam': _TUBE_DISPLACEMENT_TOLERANCE,
                  'N_hoop': _TUBE_FORCE_TOLERANCE}
    return scaled_worst_result(errors, tolerances, u_r=(measured_u, expected_u), u_r_seam=seam_u,
                               N_hoop=(measured_n, expected_n))


# ---- shell_free_rigid_motion_refused: the closed tube without its bottom hold leaves the rotation about the axis
# through (R, 0, R) (where the crown's and the side's tangent lines meet) free. SuperLU factors such a K without
# complaint (smallest / largest pivot of the equilibrated factor 7e-11 here, against >= 1e-3 with the third hold), so
# the run must stop: by the rigid-motion check, which names the motion, and with that check bypassed by the pivot
# floor; a buckling model with no hold on u_Y is refused by the validation already.
_FREE_MOTION_TEXT = 'free rigid-body motion'


def _refusal(spec, bypass_rigid_check=False) -> str:
    """Message of the BuildFailed / StudyFailed event of a run of spec ('' when it completes); bypass_rigid_check
    leaves the refusal to the factorisation's pivot floor."""
    from ...model.study import BuildFailed, RunControl, StudyFailed, run_study
    from . import shell
    messages = []

    def emit(event):
        if isinstance(event, (BuildFailed, StudyFailed)):
            messages.append(event.message)
    saved = shell.check_rigid_motions
    if bypass_rigid_check:
        shell.check_rigid_motions = lambda *args: None
    try:
        session = run_study(spec, emit, RunControl(live_results=False, keep_solutions=False))
    finally:
        shell.check_rigid_motions = saved
    if session is not None:
        session.close()
    return messages[0] if messages else ''


def _check_free_rigid_motion(results_by_name):
    checks = SubChecks()
    tube = _closed_tube_specs()['tube']
    tube.physics[0].features = [feature for feature in tube.physics[0].features if feature.name != 'hold_x_bottom']
    message = _refusal(tube)
    checks.add('rigid-motion check names the free rotation',
               _FREE_MOTION_TEXT in message and 'rotation about the axis along y' in message, message=message)
    message = _refusal(tube, bypass_rigid_check=True)
    checks.add('pivot floor refuses the factor', _FREE_MOTION_TEXT in message and 'pivot' in message, message=message)
    buckling = _buckling_specs()['buckling']
    buckling.physics[0].features = [feature for feature in buckling.physics[0].features if feature.name != 'roller_y']
    message = _refusal(buckling)
    checks.add('validation: no hold on u_Y', 'no support holds u_Y' in message, message=message)
    return checks.result()


SHELL_CASES = (
    SelfTestCase(
        name='shell_flat_plate',
        label='Shell: flat shell equals the plate (simply supported and clamped square under pressure)',
        description=('A flat shell (pinned edges with the along-edge rotation held; fixed edges) under a uniform '
                     'pressure against the plate type on the same 32 x 32 mesh (centre deflection within '
                     f'{_MATCH_TOLERANCE:g}: the bending block is the plate\'s), the Mindlin Navier series '
                     f'({_NAVIER_TOLERANCE:g}) and the support force balance ({_BALANCE_TOLERANCE:g}). measured = '
                     'error in tolerance units, tolerance 1.'),
        specs=_flat_static_specs, check=_check_flat_static),
    SelfTestCase(
        name='shell_flat_modes',
        label='Shell: flat shell frequencies equal the plate',
        description=('The three lowest modes of a simply supported flat shell (a / h = 100, 32 x 32 cells) against '
                     f'the plate type on the same mesh, within {_MATCH_TOLERANCE:g}. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_flat_modes_specs, check=_check_flat_modes),
    SelfTestCase(
        name='shell_plate_buckling',
        label='Shell: simply supported square plate buckling in uniaxial compression',
        description=('A flat shell (a / h = 100, 32 x 32 cells, hard simple support, rollers) compressed by an edge '
                     'load: the first load factor against 4 pi^2 D / (a^2 N0) within '
                     f'{_BUCKLING_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_buckling_specs, check=_check_buckling),
    SelfTestCase(
        name='shell_scordelis_lo',
        label='Shell: Scordelis-Lo roof (cylindrical shell under self-weight)',
        description=('The MacNeal-Harder Scordelis-Lo roof on a quarter model (flat facets on the cylinder): the '
                     'vertical displacement at the middle of the free edge against -0.3024, within '
                     f"{_ROOF_MESHES['coarse'][1]:g} (dx = {_ROOF_MESHES['coarse'][0]:g} m) and "
                     f"{_ROOF_MESHES['fine'][1]:g} (dx = {_ROOF_MESHES['fine'][0]:g} m). measured = error in "
                     'tolerance units, tolerance 1.'),
        specs=_roof_specs, check=_check_roof),
    SelfTestCase(
        name='shell_cylinder_pressure',
        label='Shell: open cylinder under internal pressure (membrane hoop solution)',
        description=('A quarter of an open cylinder (R / h = 100) under internal pressure: the radial displacement '
                     f'against p R^2 / (E h) within {_TUBE_DISPLACEMENT_TOLERANCE:g} and the hoop force against p R '
                     f'within {_TUBE_FORCE_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_tube_specs, check=_check_tube),
    SelfTestCase(
        name='shell_flat_dynamics',
        label='Shell: flat shell equals the plate in time (step pressure, free vibration, energy)',
        description=('A simply supported flat shell against the plate type on the same mesh over 48 steps: a sine step '
                     'pressure with generalized-alpha and Rayleigh damping, and the free vibration from the sine '
                     'shape (initial values) with Newmark and the total energy monitor; the centre histories and '
                     f'energies agree within {_DYNAMIC_MATCH_TOLERANCE:g} of their peak. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_flat_dynamics_specs, check=_check_flat_dynamics),
    SelfTestCase(
        name='shell_pinched_hemisphere',
        label='Shell: pinched hemisphere with an 18 deg hole (sphere surface, MacNeal-Harder)',
        description=('A quarter of the MacNeal-Harder hemisphere on the sphere surface (128 cells per half '
                     'circumference, symmetry planes X = 0 and Z = 0, u_Y held at one point): the radial '
                     f'displacement under both loads against 0.094, within {_SPHERE_TOLERANCE:g}. measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_sphere_specs, check=_check_sphere),
    SelfTestCase(
        name='shell_explicit_roof',
        label='Shell: Scordelis-Lo roof as an explicit surface Z = sqrt(R^2 - x^2)',
        description=('The Scordelis-Lo quarter roof meshed on its plan view with the explicit surface (central-'
                     f'difference slopes), dx = {_EXPLICIT_ROOF_DX:g} m: the free-edge midpoint deflection against '
                     f'-0.3024 within {_EXPLICIT_ROOF_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_explicit_roof_specs, check=_check_explicit_roof),
    SelfTestCase(
        name='shell_closed_cylinder_pressure',
        label='Shell: pressurised closed cylinder (closed seam)',
        description=('A full-turn cylinder (closed seam on a periodic mesh, R = 1 m, h = 5 cm, steel, dx = R / 12; '
                     'the in-plane rigid motions held by tangential dofs at three points) under internal pressure: u_r '
                     '= p R^2 / (E h) at a mid point and on the seam '
                     f'({_TUBE_DISPLACEMENT_TOLERANCE:g}) and the hoop force p R ({_TUBE_FORCE_TOLERANCE:g}). '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_closed_tube_specs, check=_check_closed_tube),
    SelfTestCase(
        name='shell_free_rigid_motion_refused',
        label='Shell: a support set that leaves a rigid motion free is refused',
        description=('The closed cylinder of shell_closed_cylinder_pressure without its bottom hold (the rotation '
                     'about an axis parallel to the cylinder left free) must stop with a free rigid-body motion error: '
                     'by the rigid-motion check (naming the rotation) and, with that check bypassed, by the pivot '
                     'floor of the equilibrated factor; the flat buckling model without its u_Y roller by the model '
                     'validation. measured = failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_free_rigid_motion),
)
