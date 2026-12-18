"""Self-tests of the infinite_elements feature (fem.infinite_elements, physics/magnetic/infinite_elements): a
permeable cylinder (planar triangles, magnetostatics and magnetic_fields_ac), a permeable sphere (axisymmetric
triangles, full and half model on a mirror plane; tetrahedra, gmsh) in a uniform applied field against the closed
forms, and the energy of a bifilar line in open space; each against the same window truncated without the layer
(the external field held on its faces, or A = 0), which must be clearly worse. cpu backend, Automatic host direct
solvers. Registered by definition_magnetostatics / definition_ac / definition3d."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import last_value, scaled_worst_result, skip_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _MAGNETIC, MAGNETOSTATICS_TYPE_NAME, _derived_value, _energy_value
from .selftests_3d import MAGNETOSTATICS_3D_TYPE_NAME
from .selftests_ac import MAGNETIC_AC_TYPE_NAME

# Layout (every case): object radius a at the centre of a window of half-width 2.4 a; the layer from 1.6 a to 2.2 a
# about the centre (a 'cartesian' frame from the inner box of half-width 1.6 a to the window faces); field probes at
# 1.3 a (3 elements from the object and from the layer) and inside the object.
_RADIUS = 1e-3                     # m, a
_HALF = 2.4 * _RADIUS              # m, window half-width (axisymmetric: r_max)
_LAYER = (1.6 * _RADIUS, 2.2 * _RADIUS)   # m, inner / outer radius of the ring / shell layer
_PROBE_RADIUS = 1.3 * _RADIUS      # m, exterior probes
_PERMEABILITY = 10.0               # mu_dc of the cylinder / sphere
_FIELD = 1e-3                      # T, applied B
_ELEMENT = 0.1 * _RADIUS           # m, uniform triangles
_FIELD_TOLERANCE = 1e-2            # |B - B_exact| / B0 at the probes with infinite elements (P2, faceted outline)
_IMPROVEMENT = 0.5                 # worst infinite-element error / worst truncated error must stay below it
_AC_FREQUENCY = 50.0               # Hz (no conductor: the AC solve is the static one)

# bifilar line: wires of radius b, centres d apart (along x through the centre), +-I
_WIRE_RADIUS = 0.2 * _RADIUS       # m, b
_WIRE_SPACING = 1.0 * _RADIUS      # m, d
_WIRE_CURRENT = 1.0                # A
_WIRE_ELEMENT = 0.025 * _RADIUS    # m, triangles in the wires (0.125 a elsewhere)
_ENERGY_TOLERANCE = 5e-3           # relative W per m with infinite elements

# 3D sphere (gmsh tetrahedra)
_ELEMENT_3D = (0.3 * _RADIUS, 0.25 * _RADIUS)   # m, maximum element size, inside the sphere
# Inside the inner sphere of the layer / in the layer: the mapped dipole potential bends sharply near the outer
# surface, so two P2 elements across the layer make the exterior ~10 % too stiff (B inside +3 % of B0).
_LAYER_ELEMENT_3D = (0.18 * _RADIUS, 0.2 * _RADIUS)   # m
_FIELD_TOLERANCE_3D = 3e-2         # |B_abs - B_exact| / B0: faceted sphere, three P2 elements across the shell

_CYLINDER_K = (_PERMEABILITY - 1.0) / (_PERMEABILITY + 1.0)   # 2D: exterior A = B0 (r + K a^2 / r) sin(theta)
_SPHERE_K = (_PERMEABILITY - 1.0) / (_PERMEABILITY + 2.0)     # 3D: exterior dipole moment K a^3 B0

# probe offsets from the centre: planar (x, y), axisymmetric (r, z) (z >= 0: the half model holds them too)
_PLANAR_PROBES = {'centre': (0.0, 0.0), 'inside': (0.5 * _RADIUS, 0.2 * _RADIUS),
                  **{f'out{angle}': (_PROBE_RADIUS * math.cos(math.radians(angle)),
                                     _PROBE_RADIUS * math.sin(math.radians(angle))) for angle in (0, 45, 90)}}
_AXIAL_PROBES = {'inside': (0.3 * _RADIUS, 0.3 * _RADIUS), 'inside_side': (0.6 * _RADIUS, 0.1 * _RADIUS),
                 **{f'out{angle}': (_PROBE_RADIUS * math.sin(math.radians(angle)),
                                    _PROBE_RADIUS * math.cos(math.radians(angle))) for angle in (10, 50, 85)}}
_PROBES_3D = {'centre': (0.0, 0.0, 0.0), 'inside': (0.0, 0.0, 0.5 * _RADIUS), 'axis': (0.0, 0.0, _PROBE_RADIUS),
              'equator': (_PROBE_RADIUS, 0.0, 0.0)}


# ---- closed forms ----
def _cylinder_field(offset):
    """(B_x, B_y) [T] of the permeable cylinder (radius a, mu) in B0 x: 2 mu / (mu + 1) B0 inside, B0 (1 + K rho cos 2
    theta, K rho sin 2 theta) outside (rho = a^2 / r^2)."""
    x, y = offset
    r_squared = x * x + y * y
    if r_squared <= _RADIUS ** 2:
        return (1.0 + _CYLINDER_K) * _FIELD, 0.0
    rho = _RADIUS ** 2 / r_squared
    cos2, sin2 = (x * x - y * y) / r_squared, 2.0 * x * y / r_squared
    return _FIELD * (1.0 + _CYLINDER_K * rho * cos2), _FIELD * _CYLINDER_K * rho * sin2


def _sphere_field(offset):
    """B (3,) [T] of the permeable sphere (radius a, mu) in B0 z at a 3D offset from its centre: 3 mu / (mu + 2) B0
    inside, B0 z + K a^3 B0 (3 (z . n) n - z) / r^3 outside."""
    point = np.asarray(offset, dtype=np.float64)
    r = float(np.linalg.norm(point))
    axis = np.array([0.0, 0.0, 1.0])
    if r <= _RADIUS:
        return 3.0 * _PERMEABILITY / (_PERMEABILITY + 2.0) * _FIELD * axis
    normal = point / r
    return _FIELD * (axis + _SPHERE_K * (_RADIUS / r) ** 3 * (3.0 * normal[2] * normal - axis))


def _bifilar_energy():
    """W [J/m] of the bifilar line in open space: L' I^2 / 2, L' = mu0 / pi (ln(d / b) + 1 / 4) (exact for round
    wires with uniform current, d > 2 b)."""
    return 0.5 * MU0 / math.pi * (math.log(_WIRE_SPACING / _WIRE_RADIUS) + 0.25) * _WIRE_CURRENT ** 2


# ---- specs ----
def _circle(name, centre, radius):
    return GeometrySpec(name, 'circle', {'cx': centre[0], 'cy': centre[1], 'r': radius})


def _ring(centre):
    """Geometry of the radial layer 'layer' = circle(2.2 a) - circle(1.6 a) about centre."""
    return [_circle('layer_outer', centre, _LAYER[1]), _circle('layer_hole', centre, _LAYER[0]),
            GeometrySpec('layer', 'difference', {'base': 'layer_outer', 'subtract': ['layer_hole']})]


def _frame(centre, size):
    """Geometry of the cartesian layer 'layer' = window - inner square of half-width 1.6 a about centre."""
    low, high = (centre[0] - _LAYER[0], centre[1] - _LAYER[0]), (centre[0] + _LAYER[0], centre[1] + _LAYER[0])
    return [GeometrySpec('layer_window', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size[0], 'y1': size[1]}),
            GeometrySpec('layer_hole', 'rectangle', {'x0': low[0], 'y0': low[1], 'x1': high[0], 'y1': high[1]}),
            GeometrySpec('layer', 'difference', {'base': 'layer_window', 'subtract': ['layer_hole']})]


def _layer_feature(kind, centre):
    return FeatureSpec('open_space', 'infinite_elements', ['layer'],
                       {'geometry_type': kind, 'center_x': centre[0], 'center_y': centre[1]})


def _points(probes, centre):
    return [GeometrySpec(f'p_{name}', 'point', {'x': centre[0] + offset[0], 'y': centre[1] + offset[1]})
            for name, offset in probes.items()]


def _field_values(probes, components):
    return [DerivedValueSpec(f'{component}_{name}', component, [], 'at', point=f'p_{name}')
            for name in probes for component in components]


def _model_2d(title, type_name, size, features, materials, geometry, derived_values, settings, mesh=None):
    """Stationary 2D magnetic model (magnetostatics or magnetic_fields_ac) on 'triangles', P2, cpu backend."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings={'discretization': 'quadratic', **settings},
                             features=list(features))],
        meshes=[mesh or MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived_values))


def _cylinder_model(layer, type_name=MAGNETOSTATICS_TYPE_NAME):
    """Planar permeable cylinder in B0 x; layer 'cylindrical' / 'cartesian' / None (truncated: the field held on the
    window edge)."""
    size = (2.0 * _HALF, 2.0 * _HALF)
    centre = (_HALF, _HALF)
    ac = type_name == MAGNETIC_AC_TYPE_NAME
    geometry = [_circle('cylinder', centre, _RADIUS), *_points(_PLANAR_PROBES, centre)]
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': _FIELD, 'B_y': 0.0})]
    if layer is not None:
        geometry += _ring(centre) if layer == 'cylindrical' else _frame(centre, size)
        features.append(_layer_feature(layer, centre))
    components = ('B_x_re', 'B_y_re') if ac else ('B_x', 'B_y')
    return _model_2d(
        f"Self-test: permeable cylinder in a uniform field, {layer or 'truncated'} window ({type_name})", type_name,
        size, features,
        [MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
         MaterialSpec('core', properties={'mu_dc': _PERMEABILITY}, selection=['cylinder'])],
        geometry, _field_values(_PLANAR_PROBES, components), {'frequency': _AC_FREQUENCY} if ac else {})


def _cylinder_runs():
    return {layer or 'truncated': _cylinder_model(layer) for layer in ('cylindrical', 'cartesian', None)}


def _cylinder_ac_runs():
    return {'cylindrical': _cylinder_model('cylindrical', MAGNETIC_AC_TYPE_NAME)}


def _axial_sphere_model(run):
    """Axisymmetric permeable sphere in B0 z: 'full' (z in [0, 4.8 a], centre at z = 2.4 a), 'half' (z in [0, 2.4 a],
    centre at z = 0 on a symmetry face: the field crosses it normally), 'truncated' (the full window, no layer)."""
    half = run == 'half'
    size = (_HALF, _HALF if half else 2.0 * _HALF)
    centre = (0.0, 0.0 if half else _HALF)
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FIELD})]
    geometry = [_circle('sphere', centre, _RADIUS), *_points(_AXIAL_PROBES, centre)]
    if run != 'truncated':
        geometry += _ring(centre)
        features.append(_layer_feature('spherical', centre))
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo']))
    return _model_2d(
        f'Self-test: permeable sphere in a uniform field, axisymmetric {run} window (magnetostatics)',
        MAGNETOSTATICS_TYPE_NAME, size, features,
        [MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
         MaterialSpec('core', properties={'mu_dc': _PERMEABILITY}, selection=['sphere'])],
        geometry, _field_values(_AXIAL_PROBES, ('B_x', 'B_y')), {'geometry': 'axisymmetric'})


def _axial_sphere_runs():
    return {run: _axial_sphere_model(run) for run in ('full', 'half', 'truncated')}


def _bifilar_runs():
    """'infinite' / 'truncated': wires +-I (coils, 1 turn) at the centre +- d / 2 in x, the cylindrical layer or A = 0
    on the window edge; derived W."""
    size = (2.0 * _HALF, 2.0 * _HALF)
    centre = (_HALF, _HALF)
    mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=1.25 * _ELEMENT,
                    refinements=[RefinementSpec('wire_go', _WIRE_ELEMENT), RefinementSpec('wire_back', _WIRE_ELEMENT)])
    runs = {}
    for run in ('infinite', 'truncated'):
        geometry = [_circle('wire_go', (centre[0] - 0.5 * _WIRE_SPACING, centre[1]), _WIRE_RADIUS),
                    _circle('wire_back', (centre[0] + 0.5 * _WIRE_SPACING, centre[1]), _WIRE_RADIUS)]
        features = [FeatureSpec('go', 'coil', ['wire_go'], {'current': _WIRE_CURRENT, 'turns': 1}),
                    FeatureSpec('back', 'coil', ['wire_back'], {'current': -_WIRE_CURRENT, 'turns': 1})]
        if run == 'infinite':
            geometry += _ring(centre)
            features.append(_layer_feature('cylindrical', centre))
        runs[run] = _model_2d(f'Self-test: bifilar line energy, {run} window (magnetostatics)',
                              MAGNETOSTATICS_TYPE_NAME, size, features, [], geometry, [_energy_value()], {}, mesh=mesh)
    return runs


def _sphere_3d_runs():
    """'spherical' / 'truncated': the permeable sphere in B0 z on gmsh tetrahedra (P2), the spherical shell layer or
    the field held on the window faces; B_abs probes. {} without gmsh."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    side = 2.0 * _HALF
    centre = {'cx': _HALF, 'cy': _HALF, 'cz': _HALF}
    runs = {}
    for run in ('spherical', 'truncated'):
        geometry = [GeometrySpec('sphere', 'sphere', {**centre, 'r': _RADIUS}),
                    *(GeometrySpec(f'p_{name}', 'point', {'x': _HALF + x, 'y': _HALF + y, 'z': _HALF + z})
                      for name, (x, y, z) in _PROBES_3D.items())]
        features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _FIELD}),
                    *(FeatureSpec(f'probe_{name}', 'probe', [f'p_{name}'], {'component': 'B_abs'})
                      for name in _PROBES_3D)]
        refinements = [RefinementSpec('sphere', _ELEMENT_3D[1])]
        if run == 'spherical':
            refinements = [RefinementSpec('layer_hole', _LAYER_ELEMENT_3D[0]),
                           RefinementSpec('layer_outer', _LAYER_ELEMENT_3D[1])]
            geometry += [GeometrySpec('layer_outer', 'sphere', {**centre, 'r': _LAYER[1]}),
                         GeometrySpec('layer_hole', 'sphere', {**centre, 'r': _LAYER[0]}),
                         GeometrySpec('layer', 'difference', {'base': 'layer_outer', 'subtract': ['layer_hole']})]
            features.append(FeatureSpec('open_space', 'infinite_elements', ['layer'],
                                        {'geometry_type': 'spherical', 'center_x': _HALF, 'center_y': _HALF,
                                         'center_z': _HALF}))
        runs[run] = ModelSpec(
            title=f'Self-test: permeable sphere in a uniform field, {run} window (magnetostatics_3d, gmsh)',
            domain=DomainSpec(size_x=side, size_y=side, size_z=side), geometry=geometry,
            materials=[MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
                       MaterialSpec('core', properties={'mu_dc': _PERMEABILITY}, selection=['sphere'])],
            physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_3D_TYPE_NAME, settings={'discretization': 'quadratic'},
                                 features=features)],
            meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_ELEMENT_3D[0],
                             max_ratio=1.3, mesher='gmsh', refinements=refinements)],
            solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))
    return runs


# ---- checks ----
def _field_errors(results, probes, expected_of, components):
    """{probe_component: |B - B_exact| / B0} of the 'at' derived values."""
    errors = {}
    for name, offset in probes.items():
        expected = expected_of(offset)
        for component, value in zip(components, expected):
            errors[f'{name}_{component}'] = abs(_derived_value(results, f'{component}_{name}') - value) / _FIELD
    return errors


def _compared(infinite_errors, truncated_errors, details):
    """scaled_worst_result of every infinite-element run's probe errors (tolerance _FIELD_TOLERANCE) and of the
    improvement over the truncated window (worst infinite / worst truncated, tolerance _IMPROVEMENT)."""
    errors, tolerances = {}, {}
    for run, run_errors in infinite_errors.items():
        for name, error in run_errors.items():
            errors[f'{run}_{name}'] = error
            tolerances[f'{run}_{name}'] = _FIELD_TOLERANCE
    if truncated_errors is not None:
        truncated = max(truncated_errors.values())
        for run, run_errors in infinite_errors.items():
            errors[f'{run}_vs_truncated'] = max(run_errors.values()) / truncated if truncated > 0.0 else math.inf
            tolerances[f'{run}_vs_truncated'] = _IMPROVEMENT
        details['truncated_errors'] = truncated_errors
    return scaled_worst_result(errors, tolerances, **details)


def _axial_offset(offset):
    """The axisymmetric (r, z) offset as the 3D one in the x-z plane, and the (B_r, B_z) of the closed form."""
    field = _sphere_field((offset[0], 0.0, offset[1]))
    return field[0], field[2]


def _check_cylinder(results_by_name):
    components = ('B_x', 'B_y')
    errors = {run: _field_errors(results_by_name[run], _PLANAR_PROBES, _cylinder_field, components)
              for run in ('cylindrical', 'cartesian')}
    truncated = _field_errors(results_by_name['truncated'], _PLANAR_PROBES, _cylinder_field, components)
    return _compared(errors, truncated, {'B_inside_expected': (1.0 + _CYLINDER_K) * _FIELD})


def _check_cylinder_ac(results_by_name):
    errors = {'cylindrical': _field_errors(results_by_name['cylindrical'], _PLANAR_PROBES, _cylinder_field,
                                           ('B_x_re', 'B_y_re'))}
    return _compared(errors, None, {'B_inside_expected': (1.0 + _CYLINDER_K) * _FIELD})


def _check_axial_sphere(results_by_name):
    components = ('B_x', 'B_y')
    errors = {run: _field_errors(results_by_name[run], _AXIAL_PROBES, _axial_offset, components)
              for run in ('full', 'half')}
    truncated = _field_errors(results_by_name['truncated'], _AXIAL_PROBES, _axial_offset, components)
    return _compared(errors, truncated, {'B_inside_expected': 3.0 * _PERMEABILITY / (_PERMEABILITY + 2.0) * _FIELD})


def _check_bifilar(results_by_name):
    expected = _bifilar_energy()
    measured = {run: _derived_value(results_by_name[run], 'W') for run in ('infinite', 'truncated')}
    infinite = abs(measured['infinite'] / expected - 1.0)
    truncated = abs(measured['truncated'] / expected - 1.0)
    errors = {'energy': infinite, 'vs_truncated': infinite / truncated if truncated > 0.0 else math.inf}
    return scaled_worst_result(errors, {'energy': _ENERGY_TOLERANCE, 'vs_truncated': _IMPROVEMENT},
                               measured=measured, expected=expected, truncated_error=truncated)


def _check_sphere_3d(results_by_name):
    if not results_by_name:
        return skip_result('gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
    run_errors = {}
    for run in ('spherical', 'truncated'):
        run_errors[run] = {name: abs(last_value(results_by_name[run], _MAGNETIC, f'probe_{name}')
                                     - float(np.linalg.norm(_sphere_field(offset)))) / _FIELD
                           for name, offset in _PROBES_3D.items()}
    errors = {f'spherical_{name}': error for name, error in run_errors['spherical'].items()}
    tolerances = dict.fromkeys(errors, _FIELD_TOLERANCE_3D)
    truncated = max(run_errors['truncated'].values())
    errors['vs_truncated'] = max(run_errors['spherical'].values()) / truncated if truncated > 0.0 else math.inf
    tolerances['vs_truncated'] = _IMPROVEMENT
    return scaled_worst_result(errors, tolerances, truncated_errors=run_errors['truncated'])


_LAYOUT = (f'object radius a = {_RADIUS * 1e3:g} mm, mu_dc {_PERMEABILITY:g}, window half-width {_HALF / _RADIUS:g} a, '
           f'layer {_LAYER[0] / _RADIUS:g} a - {_LAYER[1] / _RADIUS:g} a about the centre (pole_distance 0: the outer '
           f'surface at infinity), applied B0 = {_FIELD:g} T')
_COMPARISON = (f'The same window without the layer (external field held on its faces) must be clearly worse: worst '
               f'infinite-element error / worst truncated error <= {_IMPROVEMENT:g}. error = the largest error over '
               'its tolerance; tolerance 1.')

INFINITE_2D_CASES = (
    SelfTestCase(
        name='magnet_fem_infinite_cylinder', label='Magnetostatics on triangles: infinite elements, permeable cylinder',
        description=(f'Planar, P2 on uniform {_ELEMENT / _RADIUS:g} a triangles: {_LAYOUT} along x. Runs with a '
                     "'cylindrical' ring layer and a 'cartesian' frame layer (window minus the inner square of "
                     f'half-width {_LAYER[0] / _RADIUS:g} a): B_x, B_y (derived values at points) at the centre, inside '
                     f'and at r = {_PROBE_RADIUS / _RADIUS:g} a (0, 45, 90 degrees) against B_in = 2 mu / (mu + 1) B0 '
                     'and the exterior B0 (1 + K a^2 / r^2 cos 2 theta, K a^2 / r^2 sin 2 theta), K = (mu - 1) / (mu + '
                     f'1); |B - B_exact| / B0 <= {_FIELD_TOLERANCE:g}. {_COMPARISON}'),
        specs=_cylinder_runs, check=_check_cylinder),
    SelfTestCase(
        name='magnet_fem_infinite_sphere_axisymmetric',
        label='Magnetostatics on triangles: infinite elements, permeable sphere (axisymmetric)',
        description=(f'Axisymmetric, P2 on uniform {_ELEMENT / _RADIUS:g} a triangles: {_LAYOUT} along z, spherical '
                     "layer; runs 'full' (centre at z = 2.4 a) and 'half' (z >= 0, centre on the symmetry face y_lo, "
                     'which the axial field crosses normally): B_r, B_z at two inside points and at r = '
                     f'{_PROBE_RADIUS / _RADIUS:g} a (10, 50, 85 degrees from the axis) against B_in = 3 mu / (mu + '
                     '2) B0 and the exterior dipole B0 z + K a^3 B0 (3 (z . n) n - z) / r^3, K = (mu - 1) / (mu + 2); '
                     f'|B - B_exact| / B0 <= {_FIELD_TOLERANCE:g}. {_COMPARISON}'),
        specs=_axial_sphere_runs, check=_check_axial_sphere),
    SelfTestCase(
        name='magnet_fem_infinite_bifilar_energy',
        label='Magnetostatics on triangles: infinite elements, bifilar line energy in open space',
        description=(f'Planar, P2: two round wires of radius {_WIRE_RADIUS / _RADIUS:g} a, centres '
                     f'{_WIRE_SPACING / _RADIUS:g} a apart, carrying +-{_WIRE_CURRENT:g} A (coils, 1 turn; triangles '
                     f'{_WIRE_ELEMENT / _RADIUS:g} a in the wires, {1.25 * _ELEMENT / _RADIUS:g} a elsewhere), '
                     'cylindrical layer as magnet_fem_infinite_cylinder: the energy scalar (the layer counts) against '
                     "L' I^2 / 2, L' = mu0 / pi (ln(d / b) + 1 / 4) (exact for round wires), relative "
                     f'{_ENERGY_TOLERANCE:g}; the window without the layer (A = 0 on its edge) misses the exterior '
                     f'energy: its error must be >= 1 / {_IMPROVEMENT:g} x larger. error = the largest error over its '
                     'tolerance; tolerance 1.'),
        specs=_bifilar_runs, check=_check_bifilar),
)

INFINITE_AC_CASES = (
    SelfTestCase(
        name='magnet_ac_fem_infinite_cylinder',
        label='Magnetic fields AC on triangles: infinite elements, permeable cylinder',
        description=(f'magnetic_fields_ac at {_AC_FREQUENCY:g} Hz without conductors (the static solution, phase 0): '
                     'the cylindrical-layer run of magnet_fem_infinite_cylinder; B_x_re, B_y_re at the points against '
                     f'the same closed forms, |B - B_exact| / B0 <= {_FIELD_TOLERANCE:g}. error = the largest error '
                     'over its tolerance; tolerance 1.'),
        specs=_cylinder_ac_runs, check=_check_cylinder_ac),
)

INFINITE_3D_CASES = (
    SelfTestCase(
        name='magnet3d_fem_infinite_sphere',
        label='Magnetostatics 3D on tetrahedra: infinite elements, permeable sphere (gmsh)',
        description=(f'Heavy, needs gmsh (else skipped and noted): {_LAYOUT} along z, spherical shell layer '
                     '(difference of two spheres), P2 on gmsh tetrahedra '
                     f'({_ELEMENT_3D[0] / _RADIUS:g} a maximum; {_LAYER_ELEMENT_3D[0] / _RADIUS:g} a inside the layer, '
                     f'{_LAYER_ELEMENT_3D[1] / _RADIUS:g} a in it; without the layer {_ELEMENT_3D[1] / _RADIUS:g} a in '
                     'the sphere; growth 1.3): B_abs probes at the centre, at z = a / 2, and at r = '
                     f'{_PROBE_RADIUS / _RADIUS:g} a on the axis and the equator against B_in = 3 mu / (mu + 2) B0 and '
                     f'the exterior dipole; |B_abs - B_exact| / B0 <= {_FIELD_TOLERANCE_3D:g} (faceted sphere, '
                     f'three P2 elements across the layer). {_COMPARISON}'),
        specs=_sphere_3d_runs, check=_check_sphere_3d, heavy=True),
)
