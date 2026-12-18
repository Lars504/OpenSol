"""Self-tests of electrostatics_bem against closed forms: the kernels (fem.bem_laplace + solver_bem.conductor_columns /
conductor_solution) on a curved ball without gmsh (isolated sphere C = 4 pi eps0 a at two panel levels and its
convergence, the potential and field at r = 2 a, two equal spheres and a sphere above a ground plane against the
bispherical series, floating and charge drives) and on planar polygons (coax, two parallel wires, a wire above a ground
plane, the refused single conductor); the model path on planar triangles (two wires: matrix, charges, energy, probe)
and on gmsh tetrahedra (sphere above the ground plane, charge drive; skipped without gmsh). Physics modules and scipy
inside the checks; registered by definition_bem.register."""
import math

import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import SubChecks, raises, relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'electrostatics_bem'   # = definition_bem.TYPE_NAME (selftests never import definitions)
PHYSICS = 'electrostatics_bem'
_SERIES_TERMS = 100                # bispherical series: terms ~ exp(-n beta), beta >= 0.96 here

# ---- kernels: curved ball (no gmsh) ----
_RADIUS = 0.1                      # m
_BALL_CELLS = 4                    # fem.selftests_curved3d.ball_mesh: 192 outer faces (level 0), 768 panels (level 1)
_SPHERE_TOLERANCES = {0: 6e-2, 1: 2e-2}   # flat panels inscribed in the sphere: area deficit ~ h^2
_CONVERGENCE = 0.5                 # error(level 1) / error(level 0) at most (O(h^2): ~0.25)
_PAIR_SEPARATION = 3.0             # x a, centre distance of the two spheres
_GROUND_HEIGHT = 2.0               # x a, sphere centre above the ground plane
_PAIR_TOLERANCE = 2e-2             # of C_11 (C of the sphere above the plane)
_FIELD_TOLERANCE = 2e-2            # of V0 a / r (a / r^2) at r = 2 a
_PROBE_DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (0.0, 0.0, -1.0))

# ---- kernels: planar polygons ----
_A = 1e-3                          # m, wire / inner radius
_COAX = (3e-3, 4e-3)               # m, outer conductor: inner radius b, outer radius
_SEGMENT = 2.0 * math.pi * _A / 48.0   # m, chord length on every circle
_PLANAR_TOLERANCE = 5e-3           # relative (C'), absolute V (of 1 V)
_COAX_PROBE_RADIUS = 2e-3          # m
_COAX_PROBE_ANGLES = (0.0, 100.0, 230.0)   # deg


def _two_sphere_series(radius, distance, permittivity):
    """(C_11, C_12) of two equal spheres (radius, centre distance), cosh beta = d / (2 a): C_11 = 4 pi eps a sinh beta
    sum 1 / sinh((2n - 1) beta), C_12 = -4 pi eps a sinh beta sum 1 / sinh(2 n beta)."""
    beta = math.acosh(distance / (2.0 * radius))
    n = np.arange(1, _SERIES_TERMS + 1)
    scale = 4.0 * math.pi * permittivity * radius * math.sinh(beta)
    return scale * float(np.sum(1.0 / np.sinh((2 * n - 1) * beta))), -scale * float(np.sum(1.0 / np.sinh(2 * n * beta)))


def sphere_plane_capacitance(radius, height, permittivity):
    """C of a sphere (radius, centre height above a grounded plane), cosh alpha = h / a: 4 pi eps a sinh alpha
    sum 1 / sinh(n alpha) (= C_11 - C_12 of the sphere and its image)."""
    alpha = math.acosh(height / radius)
    n = np.arange(1, _SERIES_TERMS + 1)
    return 4.0 * math.pi * permittivity * radius * math.sinh(alpha) * float(np.sum(1.0 / np.sinh(n * alpha)))


def _ball_corners():
    """{level: panel corners (n, 3, 3)} of the curved ball's outer faces at panel refinement 0 and 1 (centre 0)."""
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from ..acoustics.surface3d import surface_triangles
    mesh = curved_mesh(ball_mesh(_BALL_CELLS, _RADIUS), [sphere_surface(_RADIUS)])
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    element = mesh.face_elements[faces, 0].astype(np.int64)
    return {level: surface_triangles(mesh, faces, element, level).corners for level in _SPHERE_TOLERANCES}


def _union(parts):
    """(LaplacePanels, conductor index per panel) of panel corner arrays, part k = conductor k."""
    from ...fem.bem_laplace import laplace_panels
    owner = np.concatenate([np.full(len(corners), index, dtype=np.int64) for index, corners in enumerate(parts)])
    return laplace_panels(np.concatenate(parts)), owner


def _check_sphere(checks, corners_by_level, details):
    """Isolated sphere: C against 4 pi eps0 a per level, the error ratio, V and E at r = 2 a (level 1, V0 = 1 V)."""
    from ...fem.bem_laplace import point_sums
    from .solver_bem import conductor_columns
    expected = 4.0 * math.pi * EPS0 * _RADIUS
    errors = {}
    for level, corners in corners_by_level.items():
        panels, owner = _union([corners])
        columns, _, capacitance = conductor_columns(panels, owner, 1, EPS0)
        errors[level] = relative_error(capacitance[0, 0], expected)
        checks.add_error(f'isolated sphere C level {level}', errors[level], _SPHERE_TOLERANCES[level],
                         value=float(capacitance[0, 0]), expected=expected, panels=panels.count)
        details[f'sphere_panels_level_{level}'] = panels.count
    directions = np.array(_PROBE_DIRECTIONS)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    potential, field = point_sums(panels, columns[:, 0], 2.0 * _RADIUS * directions)
    scale = 1.0 / (4.0 * math.pi * EPS0)
    checks.add_error('isolated sphere V at 2 a', float(np.max(np.abs(potential * scale - 0.5))) / 0.5,
                     _FIELD_TOLERANCE, value=(potential * scale).tolist(), expected=0.5)
    field_expected = directions / (4.0 * _RADIUS)
    checks.add_error('isolated sphere E at 2 a',
                     float(np.max(np.linalg.norm(field * scale - field_expected, axis=1))) * 4.0 * _RADIUS,
                     _FIELD_TOLERANCE)
    levels = sorted(errors)
    checks.add_error('isolated sphere convergence', errors[levels[-1]] / max(errors[levels[0]], 1e-300),
                     _CONVERGENCE, errors=[errors[level] for level in levels])


def _check_sphere_pair(checks, corners):
    """Two equal spheres (level-1 panels): the Maxwell matrix, a floating partner and two charge drives."""
    from .solver_bem import conductor_columns, conductor_solution
    shift = np.array([0.5 * _PAIR_SEPARATION * _RADIUS, 0.0, 0.0])
    panels, owner = _union([corners - shift, corners + shift])
    _, _, capacitance = conductor_columns(panels, owner, 2, EPS0)
    own, mutual = _two_sphere_series(_RADIUS, _PAIR_SEPARATION * _RADIUS, EPS0)
    expected = np.array([[own, mutual], [mutual, own]])
    checks.add_error('two spheres C', float(np.max(np.abs(capacitance - expected))) / own, _PAIR_TOLERANCE,
                     value=capacitance.tolist(), expected=expected.tolist())
    voltages, charges = conductor_solution(capacitance, ('voltage', 'floating'), (1.0, 0.0))
    checks.add_error('two spheres floating partner V', abs(voltages[1] + mutual / own), _PAIR_TOLERANCE,
                     value=float(voltages[1]), expected=-mutual / own)
    checks.add_error('two spheres floating partner q', abs(charges[0] - (own - mutual ** 2 / own)) / own,
                     _PAIR_TOLERANCE, value=float(charges[0]))
    checks.add_error('two spheres floating partner q = 0', abs(charges[1]) / own, 1e-9)
    charge = 4.0 * math.pi * EPS0 * _RADIUS
    voltages, _ = conductor_solution(capacitance, ('charge', 'charge'), (charge, charge))
    checks.add_error('two spheres charge drives V', float(np.max(np.abs(voltages - charge / (own + mutual))))
                     * (own + mutual) / charge, _PAIR_TOLERANCE, value=voltages.tolist())


def _check_sphere_plane(checks, corners):
    """A sphere (level-1 panels) with its centre _GROUND_HEIGHT a above the ground plane z = 0 (image panels)."""
    from .solver_bem import conductor_columns
    panels, owner = _union([corners + np.array([0.0, 0.0, _GROUND_HEIGHT * _RADIUS])])
    _, _, capacitance = conductor_columns(panels, owner, 1, EPS0, image=panels.mirrored(2, 0.0))
    checks.add_relative('sphere above ground plane C', capacitance[0, 0],
                        sphere_plane_capacitance(_RADIUS, _GROUND_HEIGHT * _RADIUS, EPS0), _PAIR_TOLERANCE)


def _circle(centre, radius):
    """Chords (n, 2, 2) of a circle, about _SEGMENT long, corners on the circle."""
    segments = max(16, int(math.ceil(2.0 * math.pi * radius / _SEGMENT)))
    angle = 2.0 * math.pi * np.arange(segments + 1) / segments
    points = np.column_stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)])
    return np.stack([points[:-1], points[1:]], axis=1)


def _check_planar(checks):
    """Coax (neutral gauge: mutual C' = 2 pi eps0 / ln(b / a), V = ln(b / r) / ln(b / a), no charge on the outside),
    two wires (C' = pi eps0 / acosh(d / 2 a)), a wire above the ground plane (C' = 2 pi eps0 / acosh(h / a)) and the
    single isolated conductor refused."""
    from ...fem.bem_laplace import point_sums
    from .solver_bem import conductor_columns, potential_at_infinity
    inner, (b, outside) = _circle((0.0, 0.0), _A), _COAX
    panels, owner = _union([inner, np.concatenate([_circle((0.0, 0.0), b), _circle((0.0, 0.0), outside)])])
    columns, unneutral, capacitance = conductor_columns(panels, owner, 2, EPS0, neutral=True)
    checks.add_relative('coax mutual C', -capacitance[0, 1], 2.0 * math.pi * EPS0 / math.log(b / _A), _PLANAR_TOLERANCE)
    voltages = np.array([1.0, 0.0])
    level = potential_at_infinity(unneutral, voltages)
    density = columns @ (voltages - level)
    angles = np.radians(_COAX_PROBE_ANGLES)
    points = _COAX_PROBE_RADIUS * np.column_stack([np.cos(angles), np.sin(angles)])
    potential = -point_sums(panels, density, points)[0] / (2.0 * math.pi * EPS0) + level
    expected = math.log(b / _COAX_PROBE_RADIUS) / math.log(b / _A)
    checks.add_error('coax V at r = 2 mm', float(np.max(np.abs(potential - expected))), _PLANAR_TOLERANCE,
                     value=potential.tolist(), expected=expected)
    outer_skin = np.arange(panels.count) >= len(inner) + len(_circle((0.0, 0.0), b))
    inner_charge = float(density[:len(inner)] @ panels.measure[:len(inner)])
    checks.add_error('coax no charge outside', abs(float(density[outer_skin] @ panels.measure[outer_skin]))
                     / abs(inner_charge), _PLANAR_TOLERANCE)
    panels, owner = _union([_circle((-2.0 * _A, 0.0), _A), _circle((2.0 * _A, 0.0), _A)])
    capacitance = conductor_columns(panels, owner, 2, EPS0, neutral=True)[2]
    checks.add_relative('two wires mutual C', -capacitance[0, 1], math.pi * EPS0 / math.acosh(2.0), _PLANAR_TOLERANCE)
    panels, owner = _union([_circle((0.0, 2.0 * _A), _A)])
    capacitance = conductor_columns(panels, owner, 1, EPS0, image=panels.mirrored(1, 0.0))[2]
    checks.add_relative('wire above ground plane C', capacitance[0, 0], 2.0 * math.pi * EPS0 / math.acosh(2.0),
                        _PLANAR_TOLERANCE)
    panels, owner = _union([inner])
    checks.add('single planar conductor refused',
               raises(lambda: conductor_columns(panels, owner, 1, EPS0, neutral=True)))


def _check_kernels(_):
    """Every kernel sub-check (module header)."""
    checks, details = SubChecks(), {}
    corners = _ball_corners()
    _check_sphere(checks, corners, details)
    _check_sphere_pair(checks, corners[1])
    _check_sphere_plane(checks, corners[1])
    _check_planar(checks)
    return checks.result(**details)


# ---- model: two wires on planar triangles ----
_WINDOW = (8e-3, 6e-3)             # m (display only: the dielectric is unbounded)
_WIRE_SPACING = 4e-3               # m, centre distance d = 4 a
_WIRE_ELEMENT = 2e-4               # m (curved P2 circle edges; panel_refinement 1: 2 chords per edge)
_WIRE_EPS_R = 2.0
_MODEL_TOLERANCE = 1e-2            # relative (C', charges, energy, E), absolute V (of 1 V)


def _wire_spec():
    cx, cy = 0.5 * _WINDOW[0], 0.5 * _WINDOW[1]
    geometry = [GeometrySpec('left_wire', 'circle', {'cx': cx - 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A}),
                GeometrySpec('right_wire', 'circle', {'cx': cx + 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A}),
                GeometrySpec('middle', 'point', {'x': cx, 'y': cy})]
    features = [FeatureSpec('left', 'conductor', ['left_wire'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('right', 'conductor', ['right_wire'], {'drive': 'voltage', 'voltage': 0.0}),
                FeatureSpec('cap', 'capacitance_matrix', [], {'convention': 'maxwell'}),
                FeatureSpec('probe', 'potential_probe', ['middle'])]
    return ModelSpec(
        title='Self-test: electrostatics BEM, two parallel wires (planar)',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'eps_r': _WIRE_EPS_R, 'panel_refinement': 1},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_WIRE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('energy', f'{PHYSICS}_electric_energy', operation='expression')])


def _check_wires(results_by_name):
    """C' = pi eps / acosh(d / 2 a) per metre (Maxwell [[C', -C'], [-C', C']], mutual C'), charges +-C' (1 V / 0 V),
    W' = C' / 2, and at the midpoint V = 1/2 and E_x = 1 V / (acosh(d / 2 a) x0), x0 = sqrt((d / 2)^2 - a^2) (the
    equivalent line charges +-C' at +-x0), E_y = 0."""
    checks = SubChecks()
    results = results_by_name['wires']
    permittivity = EPS0 * _WIRE_EPS_R
    beta = math.acosh(0.5 * _WIRE_SPACING / _A)
    capacitance = math.pi * permittivity / beta
    matrix = results.result(PHYSICS, 'cap')
    checks.add('matrix names', list(matrix['names']) == ['left', 'right'], value=list(matrix['names']))
    maxwell = np.array(matrix['capacitance'], dtype=np.float64)
    expected = capacitance * np.array([[1.0, -1.0], [-1.0, 1.0]])
    checks.add_error('Maxwell matrix', float(np.max(np.abs(maxwell - expected))) / capacitance, _MODEL_TOLERANCE,
                     value=maxwell.tolist(), expected=expected.tolist())
    checks.add_relative('mutual C', np.array(matrix['mutual_capacitance'], dtype=np.float64)[0, 1], capacitance,
                        _MODEL_TOLERANCE)
    for name, sign in (('left', 1.0), ('right', -1.0)):
        checks.add_relative(f'charge {name}', results.result(PHYSICS, name)['charge'], sign * capacitance,
                            _MODEL_TOLERANCE)
    checks.add_relative('energy', float(results.summary()['derived']['energy']), 0.5 * capacitance, _MODEL_TOLERANCE)
    probe = results.result(PHYSICS, 'probe')
    x0 = math.sqrt((0.5 * _WIRE_SPACING) ** 2 - _A ** 2)
    field = 1.0 / (beta * x0)
    checks.add_error('probe V', abs(float(probe['V']) - 0.5), _MODEL_TOLERANCE, value=float(probe['V']), expected=0.5)
    checks.add_relative('probe E_x', probe['E_x'], field, _MODEL_TOLERANCE)
    checks.add_error('probe E_y', abs(float(probe['E_y'])) / field, _MODEL_TOLERANCE, value=float(probe['E_y']))
    return checks.result(capacitance_per_metre=capacitance)


# ---- model: sphere above the ground plane on gmsh tetrahedra ----
_BOX = 0.6                         # m, cube window (display only)
_CENTRE = (0.3, 0.3, 0.3)
_GROUND_Z = 0.1                    # m: centre height 2 a above the plane
_SIZES = (0.08, 0.025)             # m: element size, on the sphere (as pressure_acoustics_bem_3d's sphere)
_CHARGE = 1e-11                    # C
_SPHERE_MODEL_TOLERANCE = 2e-2


def _sphere_specs():
    """{'sphere': spec} on gmsh tetrahedra; {} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    geometry = [GeometrySpec('sphere', 'sphere', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'cz': _CENTRE[2], 'r': _RADIUS})]
    features = [FeatureSpec('ball', 'conductor', ['sphere'], {'drive': 'charge', 'charge': _CHARGE}),
                FeatureSpec('cap', 'capacitance_matrix', [], {'convention': 'maxwell'})]
    settings = {'panel_refinement': 1, 'ground_plane': True, 'ground_position': _GROUND_Z, 'field_output': False}
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_SIZES[0], max_ratio=1.3,
                    mesher='gmsh', geometry_order=2, refinements=[RefinementSpec('sphere', _SIZES[1])])
    return {'sphere': ModelSpec(
        title='Self-test: electrostatics BEM, charged sphere above a ground plane',
        domain=DomainSpec(size_x=_BOX, size_y=_BOX, size_z=_BOX), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)], meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('energy', f'{PHYSICS}_electric_energy', operation='expression')])}


def _check_sphere_model(results_by_name):
    """C (1 x 1 Maxwell matrix) against the series, the conductor voltage Q / C and the energy Q^2 / (2 C)."""
    if not results_by_name:
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': 1.0,
                'details': {'skipped': 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'}}
    results = results_by_name['sphere']
    capacitance = sphere_plane_capacitance(_RADIUS, _CENTRE[2] - _GROUND_Z, EPS0)
    checks = SubChecks()
    checks.add_relative('C', np.array(results.result(PHYSICS, 'cap')['capacitance'], dtype=np.float64)[0, 0],
                        capacitance, _SPHERE_MODEL_TOLERANCE)
    checks.add_relative('voltage', results.result(PHYSICS, 'ball')['voltage'], _CHARGE / capacitance,
                        _SPHERE_MODEL_TOLERANCE)
    checks.add_relative('energy', float(results.summary()['derived']['energy']), 0.5 * _CHARGE ** 2 / capacitance,
                        _SPHERE_MODEL_TOLERANCE)
    return checks.result(capacitance=capacitance)


BEM_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_bem_kernels',
        label='Electrostatics BEM: sphere, sphere pair, ground plane, coax and wire kernels vs closed forms',
        description=(f'CPU, no gmsh: fem.bem_laplace + solver_bem.conductor_columns in vacuum. A curved ball '
                     f'(fem.selftests_curved3d.ball_mesh of {_BALL_CELLS} cells, radius {_RADIUS:g} m, P2 surface; '
                     'panel refinement 0: 192 panels, 1: 768): isolated C = 4 pi eps0 a within '
                     f'{_SPHERE_TOLERANCES[0]:g} / {_SPHERE_TOLERANCES[1]:g}, the error ratio of the two levels <= '
                     f'{_CONVERGENCE:g}, V = a / r and E at r = 2 a (1 V, within {_FIELD_TOLERANCE:g}); two equal '
                     f'spheres {_PAIR_SEPARATION:g} a apart (Maxwell matrix vs the bispherical series, a floating '
                     'partner, two charge drives) and a sphere 2 a above a ground plane (image panels), within '
                     f'{_PAIR_TOLERANCE:g} of C_11. Planar polygons (chords ~{_SEGMENT * 1e3:.3g} mm): coax a = 1, '
                     "b = 3 mm (outer conductor 3-4 mm; neutral gauge) mutual C' = 2 pi eps0 / ln(b / a), V at r = 2 "
                     "mm, no charge on the outer skin; two wires d = 4 a, C' = pi eps0 / acosh(2); a wire 2 a above "
                     f"the ground plane, C' = 2 pi eps0 / acosh(2); each within {_PLANAR_TOLERANCE:g}; the single "
                     'planar conductor refused. error = number of failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_kernels, backends=('cpu',)),
    SelfTestCase(
        name='electrostatics_bem_two_wires',
        label='Electrostatics BEM: two parallel wires on planar triangles (matrix, charges, energy, probe)',
        description=(f'Stationary electrostatics_bem on built-in triangles ({_WIRE_ELEMENT * 1e3:g} mm, curved '
                     f'circle edges, panel_refinement 1), eps_r {_WIRE_EPS_R:g}: wires a = 1 mm, d = 4 a, at 1 V and '
                     "0 V. Maxwell matrix C' [[1, -1], [-1, 1]], C' = pi eps / acosh(d / 2 a); mutual C'; charges "
                     "+-C'; energy C' / 2 (derived value); midpoint probe V = 1/2, E_x = 1 V / (acosh(d / 2 a) x0), x0 "
                     f'= sqrt(d^2 / 4 - a^2), E_y = 0; each within {_MODEL_TOLERANCE:g}. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=lambda: {'wires': _wire_spec()}, check=_check_wires,
        variants=(SelfTestVariant('gpu', tolerance=0.0, backend='gpu'),)),
    SelfTestCase(
        name='electrostatics_bem_sphere_ground_plane',
        label='Electrostatics BEM: charged sphere above a ground plane on gmsh tetrahedra',
        description=(f'Needs gmsh (else skipped and noted): a sphere of radius {_RADIUS:g} m, centre 2 a above the '
                     f'ground_plane, in a {_BOX:g} m cube (gmsh tetrahedra {_SIZES[0]:g} m, {_SIZES[1]:g} m on the '
                     f'sphere, geometry_order 2, panel_refinement 1), charge drive {_CHARGE:g} C: C against 4 pi '
                     'eps0 a sinh(alpha) sum 1 / sinh(n alpha), cosh alpha = h / a, the voltage Q / C and the energy '
                     f'Q^2 / (2 C), each within {_SPHERE_MODEL_TOLERANCE:g}. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=_sphere_specs, check=_check_sphere_model),
)
