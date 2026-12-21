"""Self-tests of the infinite_elements feature (fem.infinite_elements, physics/magnetic/infinite_elements): a
permeable cylinder (planar triangles, magnetostatics and magnetic_fields_ac), a permeable sphere (axisymmetric
triangles, full and half model on a mirror plane; tetrahedra, gmsh) in a uniform applied field against the closed
forms, and the energy of a bifilar line in open space (round wires on triangles; squares on rectangular cells in a
cartesian frame); each against the same window truncated without the layer (the external field held on its faces, or
A = 0), which must be clearly worse. An anisotropic cylinder (mu_dc_xx != mu_dc_yy) in an oblique field
(magnetostatics and magnetic_fields_ac, layer only). magnetic_fields_transient (P1): a
conducting permeable cylinder (planar) and half sphere (axisymmetric, on a mirror plane) in a stepped field, a few
long backward-Euler steps to the DC limit = the open-space closed forms, and the exact energy balance. The edge-element
types (magnetic_fields_ac_3d, magnetic_fields_transient_3d): an air coil and a permeable block in a field with a
cartesian layer against magnetostatics_3d, the energy identities and transient = AC. cpu backend, Automatic host
direct solvers. Registered by definition_magnetostatics / definition_ac / definition_transient / definition3d /
definition_ac3d."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value, relative_error, scaled_worst_result, skip_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _CELL, _MAGNETIC, MAGNETOSTATICS_TYPE_NAME, _derived_value, _energy_value, _model
from .selftests_3d import MAGNETOSTATICS_3D_TYPE_NAME, _box
from .selftests_ac import MAGNETIC_AC_TYPE_NAME
from .selftests_ac_fem3d import MAGNETIC_AC_3D_TYPE_NAME
from .selftests_transient import TRANSIENT_TYPE_NAME, _scalar_value
from .selftests_transient import _spec as _transient_model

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

# Square bifilar line on rectangular cells (magnet_tensor_infinite_bifilar_energy): uniform cells h (the magnetic
# selftests' _CELL), squares of side s carrying +-I (coils, 1 turn), centres d = 3 s apart along x through the centre
# of a square window; 'infinite': a cartesian frame layer beyond the inner box (pole_distance 0), 'truncated': the same
# window without it (A = 0 on its faces). Every edge on a cell edge: the rasterised squares and frame are exact. Closed
# form W = L' I^2 / 2, L' = mu0 / pi ln(D_m / D_s): self GMD of a uniform square D_s = 0.447049 s, mutual GMD of two
# aligned squares ln D_m = ln d + s^4 / (120 d^4) (a uniform square has no second complex moment, so the series
# starts at the fourth: 1e-4 here). The truncated box (half-width 2 d) loses ~7 % of W (grounded-circle estimate
# 2 (d / 2 R)^2 / ln(d / D_s)); the layer is expected well below 1 %: FV squares of 10 cells, P1 links across 10
# layer cells.
_TENSOR_CELL = _CELL               # m, h: the uniform mesh of selftests._model
_TENSOR_SIDE = 10                  # cells, s
_TENSOR_SPACING = 30               # cells, d
_TENSOR_INNER = 50                 # cells, half-width of the modelled inner box
_TENSOR_HALF = 60                  # cells, half-width of the window (a 10-cell layer)
_SQUARE_GMD = 0.447049             # self GMD / side of a uniform square
_TENSOR_ENERGY_TOLERANCE = 1e-2    # relative W with the layer

# 3D sphere (gmsh tetrahedra)
_ELEMENT_3D = (0.3 * _RADIUS, 0.25 * _RADIUS)   # m, maximum element size, inside the sphere
# Inside the inner sphere of the layer / in the layer: the mapped dipole potential bends sharply near the outer
# surface, so two P2 elements across the layer make the exterior ~10 % too stiff (B inside +3 % of B0).
_LAYER_ELEMENT_3D = (0.18 * _RADIUS, 0.2 * _RADIUS)   # m
_FIELD_TOLERANCE_3D = 3e-2         # |B_abs - B_exact| / B0: faceted sphere, three P2 elements across the shell

_CYLINDER_K = (_PERMEABILITY - 1.0) / (_PERMEABILITY + 1.0)   # 2D: exterior A = B0 (r + K a^2 / r) sin(theta)
_SPHERE_K = (_PERMEABILITY - 1.0) / (_PERMEABILITY + 2.0)     # 3D: exterior dipole moment K a^3 B0

# Anisotropic cylinder (principal axes x, y) in an oblique B0, cylindrical layer: the cos / sin parts of the interface
# conditions decouple, so each axis is the isotropic solution with its own K_i = (mu_ii - 1) / (mu_ii + 1): B_in,i =
# (1 + K_i) B0_i = 2 mu_ii / (mu_ii + 1) B0_i (uniform), the exterior B0 plus one dipole per axis. Here B_in = (1.386,
# 0.952) B0 at 34.5 degrees; mu_dc_xx / mu_dc_yy swapped (in the A_z form nu_yy multiplies dA / dx) gives (1.650,
# 0.800) B0 at 25.9 degrees: 0.26 / 0.15 B0 and 0.15 rad off, >= 150x the tolerances; one axis read for both is >=
# 0.15 B0 off.
_ANISOTROPIC_PERMEABILITY = (4.0, 20.0)   # mu_dc_xx, mu_dc_yy of the cylinder
_ANISOTROPIC_ANGLE = 30.0                 # degrees, applied B0 from x
_ANISOTROPIC_APPLIED = (_FIELD * math.cos(math.radians(_ANISOTROPIC_ANGLE)),
                        _FIELD * math.sin(math.radians(_ANISOTROPIC_ANGLE)))   # T, (B0_x, B0_y)
_ANISOTROPIC_K = tuple((mu - 1.0) / (mu + 1.0) for mu in _ANISOTROPIC_PERMEABILITY)
_ANISOTROPIC_INSIDE = tuple((1.0 + k) * b for k, b in zip(_ANISOTROPIC_K, _ANISOTROPIC_APPLIED))   # T, B_in
_ANISOTROPIC_TOLERANCE = 1e-3   # |B - B_exact| / B0: measured <= 1.2e-4 (the exterior probes; interior ~1.5e-5)
_ANGLE_TOLERANCE = 1e-3         # rad, direction of B_in: measured ~3e-6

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


def _anisotropic_cylinder_field(offset):
    """(B_x, B_y) [T] of the cylinder of mu_dc_xx, mu_dc_yy (principal axes x, y) in the oblique B0: (1 + K_x) B0_x,
    (1 + K_y) B0_y inside; outside B0 + (a^2 / r^2) sum_i K_i B0_i (2 n_i n - e_i) (n = r / |r|), the isotropic
    dipole of each axis."""
    x, y = offset
    r_squared = x * x + y * y
    if r_squared <= _RADIUS ** 2:
        return _ANISOTROPIC_INSIDE
    rho = _RADIUS ** 2 / r_squared
    r = math.sqrt(r_squared)
    nx, ny = x / r, y / r
    (bx, by), (kx, ky) = _ANISOTROPIC_APPLIED, _ANISOTROPIC_K
    return (bx + rho * (kx * bx * (2.0 * nx * nx - 1.0) + ky * by * 2.0 * ny * nx),
            by + rho * (kx * bx * 2.0 * nx * ny + ky * by * (2.0 * ny * ny - 1.0)))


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


def _square_bifilar_energy():
    """W [J/m] of two uniform square conductors (side s, centres d apart, +-I) in open space: L' I^2 / 2 with L' =
    mu0 / pi (ln d + s^4 / (120 d^4) - ln(0.447049 s))."""
    side, spacing = _TENSOR_SIDE * _TENSOR_CELL, _TENSOR_SPACING * _TENSOR_CELL
    mutual = math.log(spacing) + (side / spacing) ** 4 / 120.0
    return 0.5 * MU0 / math.pi * (mutual - math.log(_SQUARE_GMD * side)) * _WIRE_CURRENT ** 2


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


def _anisotropic_cylinder_runs(type_name=MAGNETOSTATICS_TYPE_NAME):
    """'cylindrical': the cylinder of mu_dc_xx, mu_dc_yy = _ANISOTROPIC_PERMEABILITY (no mu_dc) in the oblique B0
    (external_field B_x, B_y), cylindrical layer; B_x, B_y (AC: _re) at the planar probes."""
    size = (2.0 * _HALF, 2.0 * _HALF)
    centre = (_HALF, _HALF)
    ac = type_name == MAGNETIC_AC_TYPE_NAME
    mu_xx, mu_yy = _ANISOTROPIC_PERMEABILITY
    components = ('B_x_re', 'B_y_re') if ac else ('B_x', 'B_y')
    return {'cylindrical': _model_2d(
        f'Self-test: anisotropic permeable cylinder in an oblique uniform field, cylindrical layer ({type_name})',
        type_name, size,
        [FeatureSpec('applied', 'external_field', ['all'],
                     {'B_x': _ANISOTROPIC_APPLIED[0], 'B_y': _ANISOTROPIC_APPLIED[1]}),
         _layer_feature('cylindrical', centre)],
        [MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
         MaterialSpec('core', properties={'mu_dc_xx': mu_xx, 'mu_dc_yy': mu_yy}, selection=['cylinder'])],
        [_circle('cylinder', centre, _RADIUS), *_points(_PLANAR_PROBES, centre), *_ring(centre)],
        _field_values(_PLANAR_PROBES, components), {'frequency': _AC_FREQUENCY} if ac else {})}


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


def _square_bifilar_runs():
    """'infinite' / 'truncated' on uniform rectangular cells (selftests._model, host SuperLU): squares 'square_go' /
    'square_back' (+-I, coils of 1 turn), the cartesian frame 'layer' = window - inner box or nothing; derived W."""
    cell = _TENSOR_CELL
    size = 2.0 * _TENSOR_HALF * cell
    centre = _TENSOR_HALF * cell
    inner = _TENSOR_INNER * cell

    def square(name, offset):
        low = (_TENSOR_HALF + offset - _TENSOR_SIDE // 2) * cell
        bottom = (_TENSOR_HALF - _TENSOR_SIDE // 2) * cell
        return GeometrySpec(name, 'rectangle', {'x0': low, 'y0': bottom, 'x1': low + _TENSOR_SIDE * cell,
                                                'y1': bottom + _TENSOR_SIDE * cell})
    runs = {}
    for run in ('infinite', 'truncated'):
        geometry = [square('square_go', -_TENSOR_SPACING // 2), square('square_back', _TENSOR_SPACING // 2)]
        features = [FeatureSpec('go', 'coil', ['square_go'], {'current': _WIRE_CURRENT, 'turns': 1}),
                    FeatureSpec('back', 'coil', ['square_back'], {'current': -_WIRE_CURRENT, 'turns': 1})]
        if run == 'infinite':
            geometry += [GeometrySpec('layer_window', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size, 'y1': size}),
                         GeometrySpec('layer_hole', 'rectangle', {'x0': centre - inner, 'y0': centre - inner,
                                                                  'x1': centre + inner, 'y1': centre + inner}),
                         GeometrySpec('layer', 'difference', {'base': 'layer_window', 'subtract': ['layer_hole']})]
            features.append(_layer_feature('cartesian', (centre, centre)))
        runs[run] = _model(f'Self-test: square bifilar line energy on rectangular cells, {run} window',
                           features, geometry=geometry, derived_values=[_energy_value()], size=(size, size),
                           direct=True)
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


def _check_anisotropic_cylinder(results_by_name, components=('B_x', 'B_y')):
    """Probe components against _anisotropic_cylinder_field (_ANISOTROPIC_TOLERANCE of B0) and the direction of B at the two
    interior probes against atan2(B_in,y, B_in,x) (_ANGLE_TOLERANCE rad)."""
    results = results_by_name['cylindrical']
    errors = _field_errors(results, _PLANAR_PROBES, _anisotropic_cylinder_field, components)
    tolerances = dict.fromkeys(errors, _ANISOTROPIC_TOLERANCE)
    expected_angle = math.atan2(_ANISOTROPIC_INSIDE[1], _ANISOTROPIC_INSIDE[0])
    angles = {}
    for name in ('centre', 'inside'):
        angles[name] = math.atan2(_derived_value(results, f'{components[1]}_{name}'),
                                  _derived_value(results, f'{components[0]}_{name}'))
        errors[f'{name}_angle'] = abs(angles[name] - expected_angle)
        tolerances[f'{name}_angle'] = _ANGLE_TOLERANCE
    return scaled_worst_result(errors, tolerances, B_inside_expected=_ANISOTROPIC_INSIDE,
                               angle_expected_deg=math.degrees(expected_angle),
                               angle_measured_deg={name: math.degrees(angle) for name, angle in angles.items()},
                               applied_angle_deg=_ANISOTROPIC_ANGLE)


def _check_anisotropic_cylinder_ac(results_by_name):
    return _check_anisotropic_cylinder(results_by_name, ('B_x_re', 'B_y_re'))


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


def _check_square_bifilar(results_by_name):
    expected = _square_bifilar_energy()
    measured = {run: _derived_value(results_by_name[run], 'W') for run in ('infinite', 'truncated')}
    infinite = abs(measured['infinite'] / expected - 1.0)
    truncated = abs(measured['truncated'] / expected - 1.0)
    errors = {'energy': infinite, 'vs_truncated': infinite / truncated if truncated > 0.0 else math.inf}
    return scaled_worst_result(errors, {'energy': _TENSOR_ENERGY_TOLERANCE, 'vs_truncated': _IMPROVEMENT},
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
        name='magnet_fem_infinite_anisotropic_cylinder',
        label='Magnetostatics on triangles: anisotropic permeable cylinder in an oblique field',
        description=('The cylindrical-layer run of magnet_fem_infinite_cylinder with an anisotropic cylinder, '
                     f'mu_dc_xx {_ANISOTROPIC_PERMEABILITY[0]:g}, mu_dc_yy {_ANISOTROPIC_PERMEABILITY[1]:g} '
                     f'(principal axes x, y), in B0 = {_FIELD:g} T at {_ANISOTROPIC_ANGLE:g} degrees from x: per axis '
                     'the isotropic solution with K_i = (mu_ii - 1) / (mu_ii + 1), so B_in,i = 2 mu_ii / (mu_ii + 1) '
                     'B0_i (uniform: the interior field turns to 34.5 degrees) and the exterior B0 + (a^2 / r^2) sum_i '
                     'K_i B0_i (2 n_i n - e_i). B_x, B_y at the centre, inside and the three exterior points, |B - '
                     f'B_exact| / B0 <= {_ANISOTROPIC_TOLERANCE:g} (measured <= 1.2e-4 at the exterior points), and the '
                     f'direction of B at the two interior points, {_ANGLE_TOLERANCE:g} rad. Swapped mu_dc_xx / '
                     'mu_dc_yy would read (1.650, 0.800) B0 at 25.9 degrees inside (0.26 B0, 0.15 rad off: >= 150x the '
                     'tolerances); equal-component cases cannot see it. error = the largest error over its tolerance; '
                     'tolerance 1.'),
        specs=_anisotropic_cylinder_runs, check=_check_anisotropic_cylinder),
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
    SelfTestCase(
        name='magnet_tensor_infinite_bifilar_energy',
        label='Magnetostatics on rectangular cells: cartesian infinite elements, square bifilar line energy',
        description=(f'Planar, uniform {_TENSOR_CELL * 1e6:g} um cells h: two squares of side s = {_TENSOR_SIDE} h, '
                     f'centres d = {_TENSOR_SPACING} h apart, carrying +-{_WIRE_CURRENT:g} A (coils, 1 turn) in a '
                     f'window of half-width {_TENSOR_HALF} h with a cartesian frame layer beyond the inner box of '
                     f'half-width {_TENSOR_INNER} h (pole_distance 0; every edge on a cell edge): the energy scalar '
                     "(the layer counts) against L' I^2 / 2, L' = mu0 / pi (ln d + s^4 / (120 d^4) - ln(0.447049 s)) "
                     '(the geometric mean distances of uniform squares), relative '
                     f'{_TENSOR_ENERGY_TOLERANCE:g}; the window without the layer (A = 0 on its '
                     f'faces, ~7 % low) must be >= 1 / {_IMPROVEMENT:g} x worse. Host SuperLU. error = the largest '
                     'error over its tolerance; tolerance 1.'),
        specs=_square_bifilar_runs, check=_check_square_bifilar),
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
    SelfTestCase(
        name='magnet_ac_fem_infinite_anisotropic_cylinder',
        label='Magnetic fields AC on triangles: anisotropic permeable cylinder in an oblique field',
        description=(f'magnetic_fields_ac at {_AC_FREQUENCY:g} Hz without conductors: the layout of '
                     'magnet_fem_infinite_anisotropic_cylinder (mu_dc_xx '
                     f'{_ANISOTROPIC_PERMEABILITY[0]:g}, mu_dc_yy {_ANISOTROPIC_PERMEABILITY[1]:g}, B0 at '
                     f'{_ANISOTROPIC_ANGLE:g} degrees), which pins the per-axis complex reluctivities of this type\'s '
                     'own curl assembly (_complex_reluctivities, not the magnetostatics system_fem path); B_x_re, '
                     f'B_y_re against the same closed forms ({_ANISOTROPIC_TOLERANCE:g} B0) and the interior direction '
                     f'({_ANGLE_TOLERANCE:g} rad). error = the largest error over its tolerance; tolerance 1.'),
        specs=lambda: _anisotropic_cylinder_runs(MAGNETIC_AC_TYPE_NAME), check=_check_anisotropic_cylinder_ac),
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


# ---- 3D edge-element (Nedelec A) types: magnetic_fields_ac_3d / magnetic_fields_transient_3d ----
# Builtin Kuhn cubes of 2 units (unit _NEDELEC_UNIT): the half model (x >= the coil midplane, symmetry on x_lo) of an
# air coil around x (the magnetic_ac_3d_coil_inductance winding without its core), the modelled region a box of 6 x 10
# x 10 units around it, a 'cartesian' frame layer of 6 units (3 cells) on the other five faces; window 12 x 22 x 22.
_NEDELEC_UNIT = 4e-5               # m
_NEDELEC_CELL = 2 * _NEDELEC_UNIT  # m, Kuhn cubes
_NEDELEC_LAYER = 6                 # units, layer thickness (also the offset of the modelled region in y and z)
_NEDELEC_INNER = (6, 10, 10)       # units, the modelled region (x from the midplane)
_NEDELEC_TURNS, _NEDELEC_CURRENT = 25, 0.2   # half of the 50 turns, A
_NEDELEC_FREQUENCY = 1e3           # Hz (no conductor: the static field)
_NEDELEC_BLOCK_MU = 10.0           # the permeable block of the external-field runs
_NEDELEC_FIELD = 1e-3              # T, applied B_x (normal to the symmetry plane x_lo)
_NEDELEC_STEP = 1e-6               # s, the transient run's single backward-Euler step at constant current
_NEDELEC_IDENTITY_TOLERANCE = 1e-4   # W = L I^2 / 4 (AC), I lambda / 2 (transient): the gauge term
_NEDELEC_SAME_TOLERANCE = 1e-6     # transient L = lambda / I vs AC: one real system (same gauge, no sigma)
_NEDELEC_REFERENCE_TOLERANCE = 5e-2  # edge elements vs the reduced scalar potential (P2), one mesh and layer
_NEDELEC_TRANSIENT = 'magnetic_fields_transient_3d'   # = definition_transient3d.MAGNETIC_TRANSIENT_3D_TYPE_NAME
_NEDELEC_ENERGY = 'W_transient'


def _units(*values):
    return tuple(value * _NEDELEC_UNIT for value in values)


def _nedelec_window(layer):
    """(window size [m], (low, high) corners of the modelled region [m]); without the layer the region is the window."""
    offset = _NEDELEC_LAYER if layer else 0
    inner = _NEDELEC_INNER
    size = _units(inner[0] + offset, inner[1] + 2 * offset, inner[2] + 2 * offset)
    return size, (_units(0, offset, offset), _units(inner[0], inner[1] + offset, inner[2] + offset))


def _nedelec_spec(run, type_name, source, layer=True, window_layer=True):
    """One half-model run: source 'coil' (the air coil) or 'external' (the mu_dc 10 block in B_x, a B_abs probe in
    it); layer: the cartesian infinite-element frame (selection 'layer' = window minus the modelled region);
    window_layer: the window keeps the layer's size (False: the modelled region alone)."""
    size, (low, high) = _nedelec_window(window_layer)
    offset = low[1] / _NEDELEC_UNIT
    centre = 0.5 * (low[1] + high[1])
    geometry, materials = [], []
    features = [FeatureSpec('midplane', 'symmetry', ['x_lo'])]
    if source == 'coil':
        geometry += [_box('coil_outer', _units(0, offset + 2, offset + 2), _units(2, offset + 8, offset + 8)),
                     _box('coil_inner', _units(0, offset + 4, offset + 4), _units(2, offset + 6, offset + 6)),
                     GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']})]
        params = {'axis': 'x', 'turns': _NEDELEC_TURNS, 'current': _NEDELEC_CURRENT}
        if type_name == _NEDELEC_TRANSIENT:
            params.update({'drive': 'current', 'waveform': 'constant'})
        features.append(FeatureSpec('coil', 'coil', ['winding'], params))
    else:
        geometry += [_box('block', _units(0, offset + 2, offset + 2), _units(4, offset + 8, offset + 8)),
                     GeometrySpec('p_block', 'point', {'x': _NEDELEC_UNIT, 'y': centre, 'z': centre})]
        materials.append(MaterialSpec('block', properties={'mu_dc': _NEDELEC_BLOCK_MU}, selection=['block']))
        features += [FeatureSpec('applied', 'external_field', ['all'], {'B_x': _NEDELEC_FIELD, 'B_y': 0.0, 'B_z': 0.0}),
                     FeatureSpec('probe_block', 'probe', ['p_block'], {'component': 'B_abs'})]
    if layer:
        geometry += [_box('window_box', (0.0, 0.0, 0.0), size), _box('region', low, high),
                     GeometrySpec('layer', 'difference', {'base': 'window_box', 'subtract': ['region']})]
        features.append(FeatureSpec('open_space', 'infinite_elements', ['layer'],
                                    {'geometry_type': 'cartesian', 'center_x': 0.0, 'center_y': centre,
                                     'center_z': centre}))
    settings = {'discretization': 'quadratic'}
    study = StudySpec(type=STATIONARY_STUDY)
    derived = []
    if type_name == MAGNETIC_AC_3D_TYPE_NAME:
        settings['frequency'] = _NEDELEC_FREQUENCY
    elif type_name == _NEDELEC_TRANSIENT:
        settings.update({'time_step': _NEDELEC_STEP, 'time_scheme': 'backward_euler'})
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _NEDELEC_STEP})
        derived = [DerivedValueSpec(_NEDELEC_ENERGY, f'{_MAGNETIC}_energy', [], GLOBAL_DERIVED_OPERATION)]
    return ModelSpec(
        title=f'Self-test: infinite elements on edge elements, {run} ({type_name})',
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=geometry, materials=materials,
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_NEDELEC_CELL,
                         mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _nedelec_runs():
    return {'ac': _nedelec_spec('coil', MAGNETIC_AC_3D_TYPE_NAME, 'coil'),
            'reference': _nedelec_spec('coil', MAGNETOSTATICS_3D_TYPE_NAME, 'coil'),
            'truncated': _nedelec_spec('coil, no layer', MAGNETIC_AC_3D_TYPE_NAME, 'coil', layer=False,
                                     window_layer=False),
            'transient': _nedelec_spec('coil', _NEDELEC_TRANSIENT, 'coil'),
            'ac_external': _nedelec_spec('block in a field', MAGNETIC_AC_3D_TYPE_NAME, 'external'),
            'reference_external': _nedelec_spec('block in a field', MAGNETOSTATICS_3D_TYPE_NAME, 'external')}


def _check_nedelec(results_by_name):
    """AC energy identity, transient = AC (L and the identity), AC vs magnetostatics_3d (coil inductance, the block's
    B_abs), the improvement over the truncated window."""
    checks = SubChecks()
    coils = {run: results_by_name[run].result(_MAGNETIC, 'coil') for run in ('ac', 'reference', 'truncated')}
    inductances = {run: float(coil['inductance']) for run, coil in coils.items()}
    energy = float(coils['ac']['energy'])
    checks.add_error('ac_energy_identity', abs(energy - 0.25 * inductances['ac'] * _NEDELEC_CURRENT ** 2) / energy,
                     _NEDELEC_IDENTITY_TOLERANCE)
    transient = results_by_name['transient']
    linkage = float(transient.result(_MAGNETIC, 'coil')['flux_linkage'])
    stored = float(transient.summary()['derived'][_NEDELEC_ENERGY])
    checks.add_error('transient_energy_identity', abs(stored - 0.5 * _NEDELEC_CURRENT * linkage) / stored,
                     _NEDELEC_IDENTITY_TOLERANCE)
    checks.add_error('transient_vs_ac', relative_error(linkage / _NEDELEC_CURRENT, inductances['ac']),
                     _NEDELEC_SAME_TOLERANCE)
    infinite = relative_error(inductances['ac'], inductances['reference'])
    truncated = relative_error(inductances['truncated'], inductances['reference'])
    checks.add_error('ac_vs_magnetostatics_3d', infinite, _NEDELEC_REFERENCE_TOLERANCE)
    checks.add_error('vs_truncated', infinite / truncated if truncated > 0.0 else math.inf, _IMPROVEMENT)
    block = {run: last_value(results_by_name[run], _MAGNETIC, 'probe_block')
             for run in ('ac_external', 'reference_external')}
    checks.add_relative('external_block_B', block['ac_external'], block['reference_external'],
                        _NEDELEC_REFERENCE_TOLERANCE)
    return checks.result(inductances=inductances, transient_inductance=linkage / _NEDELEC_CURRENT, block_B=block)


INFINITE_AC_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_infinite_elements',
        label='Magnetic fields AC / transient 3D: infinite elements (cartesian layer) against magnetostatics_3d',
        description=(
            f'Half models (symmetry on the coil midplane x_lo) on builtin Kuhn cubes of {_NEDELEC_CELL * 1e6:g} um, '
            'quadratic: an air coil around x (the magnetic_ac_3d_coil_inductance winding without its core, '
            f'{_NEDELEC_TURNS} turns x {_NEDELEC_CURRENT:g} A) in a {_NEDELEC_INNER[0]} x {_NEDELEC_INNER[1]} x '
            f'{_NEDELEC_INNER[2]} x {_NEDELEC_UNIT * 1e6:g} um region inside a cartesian infinite_elements frame '
            f'{_NEDELEC_LAYER * _NEDELEC_UNIT * 1e6:g} um thick on the other five faces (pole_distance 0: open space). '
            f'magnetic_fields_ac_3d at {_NEDELEC_FREQUENCY:g} Hz: the energy (the layer from its mapped curl matrix) '
            f'against L I^2 / 4 of the coil inductance ({_NEDELEC_IDENTITY_TOLERANCE:g}); magnetic_fields_transient_3d '
            'one backward-Euler step at constant current: L = lambda / I against the AC inductance (the same real '
            f'system: {_NEDELEC_SAME_TOLERANCE:g}) and its energy against I lambda / 2 '
            f'({_NEDELEC_IDENTITY_TOLERANCE:g}); the AC inductance against magnetostatics_3d (reduced scalar '
            f'potential, P2) with the same layer ({_NEDELEC_REFERENCE_TOLERANCE:g}: the two discretisations bracket '
            'the open-space value), and that error at most '
            f'{_IMPROVEMENT:g} x the one of the modelled region alone (insulation on its faces; the layer\'s outer '
            'faces would be ~1 %, below the gap of the two discretisations). External '
            f'field: a mu_dc {_NEDELEC_BLOCK_MU:g} block in B_x = {_NEDELEC_FIELD:g} T (normal to the symmetry plane; '
            'the layer centred on it; the reduced field in the layer): B_abs inside the block against '
            f'magnetostatics_3d with the same layer ({_NEDELEC_REFERENCE_TOLERANCE:g}). error = the largest error '
            'over its tolerance; tolerance 1.'),
        specs=_nedelec_runs, check=_check_nedelec, heavy=True),
)


# ---- magnetic_fields_transient (P1 triangles): a conducting permeable object in a stepped uniform field ----
# The layout above with sigma_dc in the object and B0 f(t), f = 1 from t = 0+ ('constant'); the steps are long against
# the eddy-current time mu0 mu sigma a^2, so after a few of them the field is the magnetostatic open-space one.
_TRANSIENT_SIGMA = 1e6             # S/m: mu0 mu sigma a^2 = 12.6 us
_TRANSIENT_STEP = 1e-3             # s, ~80 x that: three backward-Euler steps leave ~(1 / 80)^3 of the eddy field
_TRANSIENT_STEPS = 3
_TRANSIENT_TOLERANCE = 3e-2        # |B - B_exact| / B0 inside (P1: element-constant B on a faceted outline)
_TRANSIENT_AXIAL_TOLERANCE = 5e-2  # the axisymmetric sphere's B_z (B_in = 2.5 B0): P1, first order in h
_TRANSIENT_BALANCE_TOLERANCE = 1e-8   # |energy_balance_error| / input_energy: one exact linear solve per step
_TRANSIENT_PROBES = {'centre': (0.0, 0.0), 'inside': (0.5 * _RADIUS, 0.2 * _RADIUS)}
_TRANSIENT_AXIAL_PROBES = {'inside': (0.3 * _RADIUS, 0.3 * _RADIUS), 'inside_side': (0.6 * _RADIUS, 0.1 * _RADIUS)}
_TRANSIENT_BALANCE, _TRANSIENT_INPUT = 'balance_error', 'input'


def _transient_spec(run):
    """'cylindrical' / 'truncated': the planar cylinder in B0 x with the ring layer, or the field held on the window
    edge; 'half': the axisymmetric sphere in B0 z on z >= 0 (symmetry on y_lo, the spherical layer centred on it). B_x,
    B_y probes inside the object, the energy balance and input as derived values."""
    half = run == 'half'
    probes = _TRANSIENT_AXIAL_PROBES if half else _TRANSIENT_PROBES
    size = (_HALF, _HALF) if half else (2.0 * _HALF, 2.0 * _HALF)
    centre = (0.0, 0.0) if half else (_HALF, _HALF)
    field = {'B_x': 0.0, 'B_y': _FIELD} if half else {'B_x': _FIELD, 'B_y': 0.0}
    geometry = [_circle('core', centre, _RADIUS), *_points(probes, centre)]
    features = [FeatureSpec('applied', 'external_field', ['all'], {**field, 'waveform': 'constant'}),
                *(FeatureSpec(f'probe_{name}_{component}', 'probe', [f'p_{name}'], {'component': component})
                  for name in probes for component in ('B_x', 'B_y'))]
    if run != 'truncated':
        geometry += _ring(centre)
        features.append(_layer_feature('spherical' if half else 'cylindrical', centre))
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_lo']))
    settings = {'time_step': _TRANSIENT_STEP, 'time_scheme': 'backward_euler'}
    if half:
        settings['geometry'] = 'axisymmetric'
    return _transient_model(
        f"Self-test: conducting permeable {'sphere' if half else 'cylinder'} in a stepped field, {run} window "
        f'({TRANSIENT_TYPE_NAME})', size, features, _ELEMENT,
        [MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
         MaterialSpec('core', properties={'mu_dc': _PERMEABILITY, 'sigma_dc': _TRANSIENT_SIGMA}, selection=['core'])],
        geometry, settings, _TRANSIENT_STEPS * _TRANSIENT_STEP,
        derived_values=[_scalar_value(_TRANSIENT_BALANCE, 'energy_balance_error'),
                        _scalar_value(_TRANSIENT_INPUT, 'input_energy')])


def _transient_runs():
    return {run: _transient_spec(run) for run in ('cylindrical', 'truncated', 'half')}


def _transient_errors(results, probes, expected_of):
    """{probe_component: |B - B_exact| / B0} of the last probe samples."""
    errors = {}
    for name, offset in probes.items():
        for component, value in zip(('B_x', 'B_y'), expected_of(offset)):
            errors[f'{name}_{component}'] = abs(last_value(results, _MAGNETIC, f'probe_{name}_{component}')
                                                - value) / _FIELD
    return errors


def _check_transient(results_by_name):
    """The DC-limit fields of the layer runs against the closed forms, the improvement over the truncated window, the
    energy balance of the layer runs."""
    errors = {'cylindrical': _transient_errors(results_by_name['cylindrical'], _TRANSIENT_PROBES, _cylinder_field),
              'half': _transient_errors(results_by_name['half'], _TRANSIENT_AXIAL_PROBES, _axial_offset)}
    truncated = _transient_errors(results_by_name['truncated'], _TRANSIENT_PROBES, _cylinder_field)
    checks = SubChecks()
    for run, run_errors in errors.items():
        for name, error in run_errors.items():
            checks.add_error(f'{run}_{name}', error, _TRANSIENT_AXIAL_TOLERANCE if run == 'half' else
                             _TRANSIENT_TOLERANCE)
    worst_truncated = max(truncated.values())
    checks.add_error('cylindrical_vs_truncated', max(errors['cylindrical'].values()) / worst_truncated
                     if worst_truncated > 0.0 else math.inf, _IMPROVEMENT)
    balances = {}
    for run in ('cylindrical', 'half'):
        results = results_by_name[run]
        balances[run] = abs(_derived_value(results, _TRANSIENT_BALANCE)) / abs(_derived_value(results,
                                                                                              _TRANSIENT_INPUT))
        checks.add_error(f'{run}_energy_balance', balances[run], _TRANSIENT_BALANCE_TOLERANCE)
    return checks.result(truncated_errors=truncated, balances=balances)


INFINITE_TRANSIENT_CASES = (
    SelfTestCase(
        name='magnetic_transient_infinite_elements',
        label='Magnetic fields transient: infinite elements, conducting permeable objects in a stepped field',
        description=(f'magnetic_fields_transient (P1) on uniform {_ELEMENT / _RADIUS:g} a triangles: {_LAYOUT}, the '
                     f'object also conducting (sigma_dc {_TRANSIENT_SIGMA:g} S/m, mu0 mu sigma a^2 = 12.6 us) and the '
                     "field a step ('constant' waveform from t = 0+), applied at infinity; "
                     f'{_TRANSIENT_STEPS} backward-Euler steps of {_TRANSIENT_STEP * 1e3:g} ms reach the DC limit. '
                     "Runs: planar cylinder in B0 x with the 'cylindrical' ring layer; axisymmetric half sphere in B0 "
                     'z (z >= 0, symmetry on y_lo crossed normally by the field, the spherical layer centred on it). '
                     'B_x, B_y probes inside the object against 2 mu / (mu + 1) B0 (cylinder) and 3 mu / (mu + 2) B0 '
                     f'(sphere), |B - B_exact| / B0 <= {_TRANSIENT_TOLERANCE:g} (the sphere '
                     f'{_TRANSIENT_AXIAL_TOLERANCE:g}: P1 B_z, first order in h); the cylinder in the window without '
                     'the layer (the field held on its edge) must be clearly worse (worst error ratio <= '
                     f'{_IMPROVEMENT:g}); energy_balance_error / input_energy <= {_TRANSIENT_BALANCE_TOLERANCE:g} in '
                     'the layer runs (the reduced field in the layer, the lift work). error = the largest error over '
                     'its tolerance; tolerance 1.'),
        specs=_transient_runs, check=_check_transient),
)
