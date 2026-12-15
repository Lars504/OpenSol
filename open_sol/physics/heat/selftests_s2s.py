"""Self-tests heat_s2s_parallel_plates (2D: tensor and triangles) and heat_s2s_parallel_plates_3d (tensor and
tetrahedra): a heated, nearly isothermal grey plate facing an equal black plate held at T2 across a non-conducting gap
(surface_to_surface_radiation, open enclosure), against the closed-form view factors (2D crossed strings, 3D Hottel's
aligned parallel rectangles). The plates have equal footprints, so the side faces of either see nothing of the other
and the grey plate sees no part of itself: its loss is eps1 sigma (S1 T1^4 - A F12 T2^4 - (S1 - A F12) T_amb^4) with
S1 its whole surface. heat_s2s_medium_validation: validation only, the element-mesh rules (non-conducting medium,
conducting owner) on the same models; registered by definition.register."""
import math

import numpy as np

from ...core.constants import STEFAN_BOLTZMANN, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import with_exact_cg
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

HEAT_TYPE_NAME = 'heat'        # = definition.PHYSICS_TYPE_NAME (definition imports this module)
PHYSICS_NAME = 'heat'
CELL = 1e-5                    # m, uniform cells / elements; every plate face on the lattice
PLATE_CONDUCTIVITY = 1e3       # W/(m K): the heated plate isothermal to ~1e-4 K
EMISSIVITY = 0.6               # heated plate; the held plate is black (eps 1: no reflection back)
AMBIENT_T = 293.15             # K, T_amb and T0 (the k = 0 gap keeps it)
HELD_T = 300.0                 # K, the black plate
MARGIN = 3                     # cells between the plates and the window edges (2D)
MARGIN_3D = 1                  # the same in 3D: one layer of non-conducting cells around the plates
# 2D: plates WIDTH_2D x THICKNESS cells, GAP_2D cells apart (y)
WIDTH_2D, THICKNESS, GAP_2D = 20, 2, 10
POWER_2D = 2e8                 # W/m^3 in the heated plate: T1 ~ 497 K
# 3D: square plates SIDE_3D^2 x THICKNESS cells, GAP_3D cells apart (z)
SIDE_3D, GAP_3D = 6, 6
POWER_3D = 2e8                 # W/m^3: T1 ~ 455 K
TOLERANCE_2D = 2e-4            # of the rise T1 - T_amb: crossed strings exact on the lattice segments
TRIANGLE_TOLERANCE = 1e-3      # P2 edges linearised at their midpoint T (the plate T varies by ~1e-4 K)
TOLERANCE_3D = 1e-3            # 2 x 2 Gauss points of the contour integral per pair (gap >= 6 patch widths)


def _crossed_strings(width, gap) -> float:
    """A F12 per unit length [m] of two aligned facing segments of `width` `gap` apart (Hottel's crossed strings)."""
    return math.sqrt(width * width + gap * gap) - gap


def _parallel_squares(side, gap) -> float:
    """F12 of two aligned parallel squares (side, gap apart): Hottel's closed form for rectangles with X = Y."""
    x = y = side / gap
    root_x, root_y = math.sqrt(1.0 + x * x), math.sqrt(1.0 + y * y)
    value = (0.5 * math.log((1.0 + x * x) * (1.0 + y * y) / (1.0 + x * x + y * y))
             + x * root_y * math.atan(x / root_y) + y * root_x * math.atan(y / root_x)
             - x * math.atan(x) - y * math.atan(y))
    return 2.0 * value / (math.pi * x * y)


def _plate_temperature(power, surface, exchange) -> float:
    """T1 [K] of the heated plate: power = eps1 sigma (S1 T1^4 - A F12 T2^4 - (S1 - A F12) T_amb^4) (per unit length
    in 2D), surface S1, exchange A F12."""
    fourth = (power / (EMISSIVITY * STEFAN_BOLTZMANN) + exchange * HELD_T ** 4
              + (surface - exchange) * AMBIENT_T ** 4) / surface
    return fourth ** 0.25


def _expected_2d() -> float:
    width, thickness = WIDTH_2D * CELL, THICKNESS * CELL
    return _plate_temperature(POWER_2D * width * thickness, 2.0 * (width + thickness),
                              _crossed_strings(width, GAP_2D * CELL))


def _expected_3d() -> float:
    side, thickness = SIDE_3D * CELL, THICKNESS * CELL
    area = side * side
    return _plate_temperature(POWER_3D * area * thickness, 2.0 * area + 4.0 * side * thickness,
                              area * _parallel_squares(side, GAP_3D * CELL))


def _features(power):
    """Q in the heated plate, the held black plate, both radiating into one open enclosure, a probe in the heated
    plate."""
    shared = {'T_amb': AMBIENT_T, 'side': 'outside', 'enclosure': 'open', 'shadowing': True}
    return [FeatureSpec('source', 'heat_source', ['heated'], {'Q': power}),
            FeatureSpec('sink', 'fixed_temperature_domain', ['held'], {'temperature': HELD_T}),
            FeatureSpec('grey', 'surface_to_surface_radiation', ['heated'], {'emissivity': EMISSIVITY, **shared}),
            FeatureSpec('black', 'surface_to_surface_radiation', ['held'], {'emissivity': 1.0, **shared}),
            FeatureSpec('plate', 'temperature_probe', ['probe_point'])]


def _materials():
    return [MaterialSpec('vacuum', properties={'k': 0.0}, selection=['all']),
            MaterialSpec('plates', properties={'k': PLATE_CONDUCTIVITY}, selection=['heated', 'held'])]


def _spec_2d(kind):
    """Plates along x: the heated one at y = MARGIN cells, the held one GAP_2D cells above it."""
    low_x, high_x = MARGIN * CELL, (MARGIN + WIDTH_2D) * CELL
    heated_y = (MARGIN * CELL, (MARGIN + THICKNESS) * CELL)
    held_y = (heated_y[1] + GAP_2D * CELL, heated_y[1] + (GAP_2D + THICKNESS) * CELL)
    geometry = [GeometrySpec('heated', 'rectangle', {'x0': low_x, 'y0': heated_y[0], 'x1': high_x, 'y1': heated_y[1]}),
                GeometrySpec('held', 'rectangle', {'x0': low_x, 'y0': held_y[0], 'x1': high_x, 'y1': held_y[1]}),
                GeometrySpec('probe_point', 'point', {'x': 0.5 * (low_x + high_x) - 0.5 * CELL,
                                                      'y': heated_y[0] + 0.5 * CELL})]
    spec = ModelSpec(
        title=f'Self-test: radiation between parallel plates ({kind})',
        domain=DomainSpec(size_x=(WIDTH_2D + 2 * MARGIN) * CELL, size_y=held_y[1] + MARGIN * CELL),
        geometry=geometry, materials=_materials(),
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings={'T0': AMBIENT_T}, features=_features(POWER_2D))],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))
    if kind == TRIANGLE_MESH:
        spec.meshes = [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=CELL)]
        return spec
    spec.mesh = MeshSpec(mode='uniform', dx=CELL)
    return with_exact_cg(spec)


def _spec_3d(kind):
    """Square plates in xy: the heated one at z = MARGIN_3D cells, the held one GAP_3D cells above it."""
    low, high = MARGIN_3D * CELL, (MARGIN_3D + SIDE_3D) * CELL
    heated_z = (MARGIN_3D * CELL, (MARGIN_3D + THICKNESS) * CELL)
    held_z = (heated_z[1] + GAP_3D * CELL, heated_z[1] + (GAP_3D + THICKNESS) * CELL)
    size = (SIDE_3D + 2 * MARGIN_3D) * CELL
    centre = 0.5 * (low + high) - 0.5 * CELL
    geometry = [GeometrySpec('heated', 'box', {'x0': low, 'y0': low, 'z0': heated_z[0],
                                               'x1': high, 'y1': high, 'z1': heated_z[1]}),
                GeometrySpec('held', 'box', {'x0': low, 'y0': low, 'z0': held_z[0],
                                             'x1': high, 'y1': high, 'z1': held_z[1]}),
                GeometrySpec('probe_point', 'point', {'x': centre, 'y': centre, 'z': heated_z[0] + 0.5 * CELL})]
    spec = ModelSpec(
        title=f'Self-test: radiation between parallel squares ({kind})',
        domain=DomainSpec(size_x=size, size_y=size, size_z=held_z[1] + MARGIN_3D * CELL),
        geometry=geometry, materials=_materials(),
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings={'T0': AMBIENT_T}, features=_features(POWER_3D))],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))
    if kind == TETRAHEDRON_MESH:
        spec.meshes = [MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=CELL, mesher='builtin')]
        return spec
    spec.mesh = MeshSpec(mode='uniform', dx=CELL)
    return with_exact_cg(spec)


def _probe(results) -> float:
    values = np.asarray(results.result(PHYSICS_NAME, 'plate')['values'], dtype=np.float64)
    return float(values[-1]) if values.size else float('nan')


def _check(results_by_name, expected, tolerances):
    """Per run |T1 - T1_exact| / (T1_exact - T_amb) over its tolerance; error = the largest ratio x the first
    tolerance (the record's tolerance)."""
    measured = {name: _probe(results) for name, results in results_by_name.items()}
    errors = {name: abs(value - expected) / (expected - AMBIENT_T) for name, value in measured.items()}
    ratios = [errors[name] / tolerances[name] if math.isfinite(errors[name]) else math.inf for name in errors]
    first = next(iter(tolerances.values()))
    return {'measured': next(iter(measured.values())), 'expected': expected, 'error': max(ratios) * first,
            'tolerance': first,
            'details': {'measured_K': measured, 'relative_errors': errors, 'tolerances': tolerances}}


S2S_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_s2s_parallel_plates', label='Heat: surface-to-surface radiation between parallel plates',
        description=(f'Stationary 2D heat, {CELL * 1e6:g} um cells / P2 triangles (cpu): a {WIDTH_2D} x {THICKNESS} '
                     f'cell plate (k = {PLATE_CONDUCTIVITY:g} W/(m K), Q = {POWER_2D:g} W/m^3, eps {EMISSIVITY:g}) '
                     f'facing an equal black plate held at {HELD_T:g} K {GAP_2D} cells away across k = 0 cells, both '
                     'surface_to_surface_radiation in one open enclosure (T_amb = T0 = '
                     f'{AMBIENT_T:g} K). Exact: W F12 = sqrt(W^2 + H^2) - H (crossed strings; the faces of the '
                     'lattice sum to it exactly), T1 = ((Q W t / (eps1 sigma) + W F12 T2^4 + (P1 - W F12) T_amb^4) '
                     '/ P1)^(1/4) with P1 the perimeter (the sides see nothing of the held plate). error = |T1 - '
                     'T1_exact| / (T1_exact - T_amb) at a probe in the heated plate; tolerances: tensor '
                     f'{TOLERANCE_2D:g}, triangles {TRIANGLE_TOLERANCE:g}.'),
        specs=lambda: {'tensor': _spec_2d('tensor'), 'triangles': _spec_2d(TRIANGLE_MESH)},
        check=lambda results_by_name: _check(results_by_name, _expected_2d(),
                                             {'tensor': TOLERANCE_2D, 'triangles': TRIANGLE_TOLERANCE})),
    SelfTestCase(
        name='heat_s2s_parallel_plates_3d', label='Heat 3D: surface-to-surface radiation between parallel squares',
        description=(f'Stationary 3D heat, {CELL * 1e6:g} um voxels / P2 tetrahedra (builtin mesher, cpu): a '
                     f'{SIDE_3D} x {SIDE_3D} x {THICKNESS} cell plate (Q = {POWER_3D:g} W/m^3, eps {EMISSIVITY:g}) '
                     f'facing an equal black plate held at {HELD_T:g} K {GAP_3D} cells away (k = 0 between), one '
                     'open enclosure. Exact: Hottel\'s F12 of aligned parallel squares (X = Y = a / c), T1 = ((Q a^2 '
                     't / (eps1 sigma) + a^2 F12 T2^4 + (S1 - a^2 F12) T_amb^4) / S1)^(1/4), S1 = 2 a^2 + 4 a t. '
                     'error = |T1 - T1_exact| / (T1_exact - T_amb) at a probe in the heated plate; tolerance '
                     f'{TOLERANCE_3D:g} (2 x 2 Gauss points per pair of the contour-integral view factors).'),
        specs=lambda: {'tensor': _spec_3d('tensor'), 'tetrahedra': _spec_3d(TETRAHEDRON_MESH)},
        check=lambda results_by_name: _check(results_by_name, _expected_3d(),
                                             {'tensor': TOLERANCE_3D, 'tetrahedra': TOLERANCE_3D})),
)


# ---- heat_s2s_medium_validation: the element-mesh medium / owner rules at check time (no run) ----
_MEDIUM_TEXT = 'radiating medium must not conduct'
_OWNER_TEXT = 'without thermal conductivity on its solid side'
_S2S_FEATURES = ('grey', 'black')


def _with_material_k(spec, material, conductivity):
    """spec with the conductivity of one of its materials replaced (vacuum: the gap; plates: both plates)."""
    for entry in spec.materials:
        if entry.name == material:
            entry.properties = {**entry.properties, 'k': conductivity}
    return spec


def _validation_specs():
    """{label: (spec, expected message part, None for a model that must carry neither error)}."""
    cases = {}
    for kind, build in ((TRIANGLE_MESH, _spec_2d), (TETRAHEDRON_MESH, _spec_3d)):
        cases[f'{kind}_clean'] = (build(kind), None)
        cases[f'{kind}_conducting_gap'] = (_with_material_k(build(kind), 'vacuum', 0.5), _MEDIUM_TEXT)
        cases[f'{kind}_insulating_plates'] = (_with_material_k(build(kind), 'plates', 0.0), _OWNER_TEXT)
    return cases


def _check_validation(_results_by_name):
    """Per case the number of radiating features missing the expected error (clean: the number of either error)."""
    from ...model.schema import get_registry
    from ...model.selftest_helpers import worst_result
    from ...model.validate import validate
    registry = get_registry()
    paths = {name: ('feature', PHYSICS_NAME, name) for name in _S2S_FEATURES}
    errors = {}
    for label, (spec, text) in _validation_specs().items():
        issues = [issue for issue in validate(spec, registry)
                  if issue.level == 'error' and tuple(issue.path) in paths.values()]
        if text is None:
            errors[label] = float(sum(_MEDIUM_TEXT in issue.message or _OWNER_TEXT in issue.message
                                      for issue in issues))
        else:
            errors[label] = float(sum(not any(tuple(issue.path) == path and text in issue.message
                                              for issue in issues) for path in paths.values()))
    return worst_result(errors, 0.5)


S2S_SELFTEST_CASES += (
    SelfTestCase(
        name='heat_s2s_medium_validation', label='Heat: surface-to-surface radiation medium rules at check time',
        description=('Validation only (no run) of the parallel-plate models on P2 triangles and builtin tetrahedra: '
                     'with the gap given k = 0.5 W/(m K) both radiating features carry the error that the radiating '
                     'medium must not conduct, with k = 0 plates the error of a non-conducting solid side, and the '
                     'unchanged models carry neither (judged on the material preview, 3D on its layers). error = '
                     'per case the radiating features missing the expected error (clean: the errors present); '
                     'tolerance 0.5.'),
        specs=lambda: {}, check=_check_validation),
)
