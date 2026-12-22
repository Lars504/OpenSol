"""Self-tests of electrostatics_bem against closed forms: the kernels (fem.bem_laplace + solver_bem.conductor_columns /
conductor_solution) on a curved ball without gmsh (isolated sphere C = 4 pi eps0 a at two panel levels and its
convergence, the potential and field at r = 2 a, two equal spheres and a sphere above a ground plane against the
bispherical series, floating and charge drives), on planar polygons (coax, two parallel wires, a wire above a ground
plane, the refused single conductor) and on axisymmetric (r, z) ring panels (an isolated sphere with V = a / r and
its field outside, two coaxial spheres, a sphere above a ground plane, a thin disc C = 8 eps0 a), the sphere pair,
the sphere above the plane, the coax and the coaxial ring spheres also by method 'aca' (fem.bem_hmatrix, on the same
panels; with its point sums at probe grids); the model path on planar triangles (two wires: matrix, charges, energy,
probe; its SPICE export read back by core.circuit_netlist), on axisymmetric triangles (a sphere against the axis,
its export too) and on gmsh tetrahedra (sphere above the ground plane, charge drive; skipped without gmsh). Model
mirror planes (image panels of both signs) and dielectric bodies (fem.bem_regions) at kernel level and as a quarter
model of a coated coax on planar triangles. Physics modules and scipy inside the checks; registered by
definition_bem.register. BEM_EXTERIOR_SELFTEST_CASES (registered by the potential definition): the FEM-BEM exterior
of fem.bem_coupling at kernel level (a cube surface: the flux of a point source, alone and with an insulating plane's
image; a square: the energy of a dipole trace and the planar gauge; a ring-panel sphere: the Steklov eigenvalues
(l + 1) / a of l = 0, 1) and on models (two wires in a small planar electrostatics window; a sphere on gmsh
tetrahedra, skipped without gmsh)."""
import math

import numpy as np

from ...core.constants import AXISYMMETRIC, EPS0, GEOMETRY_SETTING, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import SubChecks, raises, relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)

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
_NEAR_RADIUS = 1.2                 # x a: probes where the nearest panels take the analytic point tier
_NEAR_FIELD_TOLERANCE = 5e-2       # of V0 a / r there (flat panels ~0.2 a across, 0.2 a away)
_PROBE_DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (0.0, 0.0, -1.0))

# ---- kernels: planar polygons ----
_A = 1e-3                          # m, wire / inner radius
_COAX = (3e-3, 4e-3)               # m, outer conductor: inner radius b, outer radius
_SEGMENT = 2.0 * math.pi * _A / 48.0   # m, chord length on every circle
_PLANAR_TOLERANCE = 5e-3           # relative (C'), absolute V (of 1 V)
_COAX_PROBE_RADIUS = 2e-3          # m
_COAX_PROBE_ANGLES = (0.0, 100.0, 230.0)   # deg
_ACA_FACTOR = 10.0                 # method 'aca' vs dense: max |C_aca - C_dense| / max |C| <= this x the ACA tolerance
                                   # (also the H-matrix point sums vs the direct ones, of the largest |V| / |E|)
_GRID_POINTS = {3: 5, 2: 11}       # probe grid points per axis of the H-matrix point sums (<= 125 / 121: a point
                                   # tree of several leaves, else one leaf box covers the panels and nothing is far)
_GRID_CLEARANCE = 0.1              # x the radius: grid points this close to a conductor surface (or inside) dropped

# ---- kernels: axisymmetric (r, z) ring panels ----
_RING_CHORDS = 96                  # chords of a sphere's meridian (half circle from axis to axis), ~0.033 a each
_RING_TOLERANCE = 5e-3             # C (isolated, coaxial pair, above the plane: of C_11), V of a / r outside the sphere
_RING_FIELD_TOLERANCE = 1e-2       # |E - a x / |x|^3| / |E| outside the sphere (1 V)
# probe points (r, z) / a around the isolated sphere's centre: r = 2 a, on the axis and just outside the surface
# (0.03 - 0.05 a away: the analytic ring tier)
_RING_PROBES = ((2.0, 0.0), (0.0, 2.0), (1.2, -1.6), (0.0, -1.05), (1.05, 0.0), (0.6, 0.84))
_DISC_CHORDS = 64                  # graded disc chords r_k = a sin(pi k / (2 N)): fine at the rim (edge singularity)
_DISC_TOLERANCE = 1e-2             # C = 8 eps0 a of the thin disc (open screen: one density for both faces)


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
    from ...fem.surface_triangles import surface_triangles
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
    near_potential = point_sums(panels, columns[:, 0], _NEAR_RADIUS * _RADIUS * directions)[0] * scale
    checks.add_error('isolated sphere V near the surface (analytic point tier)',
                     float(np.max(np.abs(near_potential * _NEAR_RADIUS - 1.0))), _NEAR_FIELD_TOLERANCE,
                     value=near_potential.tolist(), expected=1.0 / _NEAR_RADIUS)
    levels = sorted(errors)
    checks.add_error('isolated sphere convergence', errors[levels[-1]] / max(errors[levels[0]], 1e-300),
                     _CONVERGENCE, errors=[errors[level] for level in levels])


def _grid_probes(centres, radius, low, high):
    """Grid points (_GRID_POINTS per axis of the box low..high) at least (1 + _GRID_CLEARANCE) radius from every
    centre."""
    axes = [np.linspace(a, b, _GRID_POINTS[len(low)]) for a, b in zip(low, high)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(axes))
    keep = np.ones(points.shape[0], dtype=bool)
    for centre in centres:
        keep &= np.linalg.norm(points - np.asarray(centre), axis=1) >= (1.0 + _GRID_CLEARANCE) * radius
    return points[keep]


def _check_point_sums(checks, name, panels, density, probes, image):
    """fem.bem_hmatrix.point_sums_hmatrix (solver_bem.ACA_TOLERANCE) against the direct bem_laplace.point_sums at the
    probes: V and E within _ACA_FACTOR x the tolerance of their largest values, with compressed far blocks."""
    from ...fem.bem_hmatrix import point_sums_hmatrix
    from ...fem.bem_laplace import point_sums
    from .solver_bem import ACA_TOLERANCE
    statistics = {}
    potential, field = point_sums_hmatrix(panels, density, probes, tolerance=ACA_TOLERANCE, image=image,
                                          statistics=statistics)
    expected_potential, expected_field = point_sums(panels, density, probes, image=image)
    checks.add_error(f'{name} H-matrix point sums V', float(np.max(np.abs(potential - expected_potential))
                                                             / np.max(np.abs(expected_potential))),
                     _ACA_FACTOR * ACA_TOLERANCE, points=int(probes.shape[0]), **statistics)
    checks.add_error(f'{name} H-matrix point sums E', float(np.max(np.linalg.norm(field - expected_field, axis=1))
                                                             / np.max(np.linalg.norm(expected_field, axis=1))),
                     _ACA_FACTOR * ACA_TOLERANCE)
    checks.add(f'{name} H-matrix point sums far blocks', statistics['far_blocks'] > 0 and statistics['max_rank'] > 0,
               far_blocks=statistics['far_blocks'], max_rank=statistics['max_rank'])


def _check_aca(checks, name, panels, owner, conductors, dense, probes, far_blocks=False, recompression=True,
               **options):
    """Method 'aca' (solver_bem.ACA_TOLERANCE) on the same panels: its (recompressed) Maxwell matrix within
    _ACA_FACTOR x the tolerance of the dense one (of the largest entry); far_blocks: at least one far block compressed
    (else only the exact near blocks would be checked) and (recompression) the recompression stored fewer far values
    than the ACA made; the H-matrix point sums at the probes of the aca charges of conductor 0 at 1 V, the others 0 V
    (_check_point_sums). Returns the aca matrix."""
    from .solver_bem import ACA_TOLERANCE, conductor_columns, potential_at_infinity
    statistics = {}
    columns, unneutral, capacitance = conductor_columns(panels, owner, conductors, EPS0, method='aca',
                                                        aca_tolerance=ACA_TOLERANCE, statistics=statistics, **options)
    checks.add_error(f'{name} aca vs dense', float(np.max(np.abs(capacitance - dense)) / np.max(np.abs(dense))),
                     _ACA_FACTOR * ACA_TOLERANCE, value=capacitance.tolist(), expected=dense.tolist(),
                     **{key: statistics[key] for key in ('far_blocks', 'max_rank', 'aca_max_rank', 'cg_iterations')})
    if far_blocks:
        checks.add(f'{name} aca far blocks', statistics['far_blocks'] > 0 and statistics['max_rank'] > 0,
                   far_blocks=statistics['far_blocks'], max_rank=statistics['max_rank'])
    if far_blocks and recompression:
        checks.add(f'{name} aca recompression saves far memory',
                   statistics['far_values'] < statistics['aca_far_values'], far_values=statistics['far_values'],
                   aca_far_values=statistics['aca_far_values'], max_rank=statistics['max_rank'],
                   aca_max_rank=statistics['aca_max_rank'])
    voltages = np.zeros(conductors)
    voltages[0] = 1.0
    level = potential_at_infinity(unneutral, voltages) if options.get('neutral') else 0.0
    _check_point_sums(checks, name, panels, columns @ (voltages - level), probes, options.get('image'))
    return capacitance


def _check_sphere_pair(checks, corners):
    """Two equal spheres (level-1 panels): the Maxwell matrix (dense and aca), a floating partner and two charge
    drives."""
    from .solver_bem import conductor_columns, conductor_solution
    shift = np.array([0.5 * _PAIR_SEPARATION * _RADIUS, 0.0, 0.0])
    panels, owner = _union([corners - shift, corners + shift])
    _, _, capacitance = conductor_columns(panels, owner, 2, EPS0)
    own, mutual = _two_sphere_series(_RADIUS, _PAIR_SEPARATION * _RADIUS, EPS0)
    expected = np.array([[own, mutual], [mutual, own]])
    checks.add_error('two spheres C', float(np.max(np.abs(capacitance - expected))) / own, _PAIR_TOLERANCE,
                     value=capacitance.tolist(), expected=expected.tolist())
    reach = (0.5 * _PAIR_SEPARATION + 1.5) * _RADIUS
    probes = _grid_probes([-shift, shift], _RADIUS, (-reach, -1.5 * _RADIUS, -1.5 * _RADIUS),
                          (reach, 1.5 * _RADIUS, 1.5 * _RADIUS))
    compressed = _check_aca(checks, 'two spheres', panels, owner, 2, capacitance, probes, far_blocks=True)
    checks.add_error('two spheres C (aca)', float(np.max(np.abs(compressed - expected))) / own, _PAIR_TOLERANCE)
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
    centre = np.array([0.0, 0.0, _GROUND_HEIGHT * _RADIUS])
    panels, owner = _union([corners + centre])
    image = panels.mirrored(2, 0.0)
    _, _, capacitance = conductor_columns(panels, owner, 1, EPS0, image=image)
    checks.add_relative('sphere above ground plane C', capacitance[0, 0],
                        sphere_plane_capacitance(_RADIUS, _GROUND_HEIGHT * _RADIUS, EPS0), _PAIR_TOLERANCE)
    probes = _grid_probes([centre], _RADIUS, (-2.0 * _RADIUS, -2.0 * _RADIUS, 0.25 * _RADIUS),
                          (2.0 * _RADIUS, 2.0 * _RADIUS, (_GROUND_HEIGHT + 1.75) * _RADIUS))
    _check_aca(checks, 'sphere above ground plane', panels, owner, 1, capacitance, probes, image=image)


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
    probes = _grid_probes([(0.0, 0.0)], _A, (-1.25 * outside, -1.25 * outside), (1.25 * outside, 1.25 * outside))
    radius = np.linalg.norm(probes, axis=1)
    probes = probes[(radius < (1.0 - _GRID_CLEARANCE) * b) | (radius > (1.0 + _GRID_CLEARANCE) * outside)]
    _check_aca(checks, 'coax', panels, owner, 2, capacitance, probes, neutral=True)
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


def _meridian(centre_z, radius, count):
    """Chords (count, 2, 2) of a sphere's meridian r = a sin t, z = centre_z - a cos t, t from 0 to pi (axis to
    axis)."""
    angle = math.pi * np.arange(count + 1) / count
    points = np.column_stack([radius * np.sin(angle), centre_z - radius * np.cos(angle)])
    points[[0, -1], 0] = 0.0   # on the axis exactly
    return np.stack([points[:-1], points[1:]], axis=1)


def _rings(parts):
    """(axisymmetric LaplacePanels, conductor index per panel) of (r, z) chord arrays, part k = conductor k."""
    from ...fem.bem_laplace import laplace_panels
    owner = np.concatenate([np.full(len(corners), index, dtype=np.int64) for index, corners in enumerate(parts)])
    return laplace_panels(np.concatenate(parts), axisymmetric=True), owner


def _check_axisymmetric(checks, details):
    """Ring panels (vacuum): an isolated sphere (C = 4 pi eps0 a; at 1 V V = a / |x|, E = a x / |x|^3 at the probes),
    two coaxial spheres (Maxwell matrix vs the bispherical series, and method aca with its point sums), a sphere above
    the ground plane z = 0 (images) and a thin disc (C = 8 eps0 a)."""
    from ...fem.bem_laplace import point_sums
    from .solver_bem import conductor_columns
    sphere = 4.0 * math.pi * EPS0 * _RADIUS
    panels, owner = _rings([_meridian(0.0, _RADIUS, _RING_CHORDS)])
    columns, _, capacitance = conductor_columns(panels, owner, 1, EPS0)
    checks.add_relative('ring sphere C', capacitance[0, 0], sphere, _RING_TOLERANCE, panels=panels.count)
    probes = _RADIUS * np.array(_RING_PROBES)
    distance = np.linalg.norm(probes, axis=1)
    potential, field = point_sums(panels, columns[:, 0], probes)
    scale = 1.0 / (4.0 * math.pi * EPS0)
    expected = _RADIUS / distance
    checks.add_error('ring sphere V outside (a / r)', float(np.max(np.abs(potential * scale / expected - 1.0))),
                     _RING_TOLERANCE, value=(potential * scale).tolist(), expected=expected.tolist())
    field_expected = _RADIUS * probes / distance[:, None] ** 3
    checks.add_error('ring sphere E outside', float(np.max(np.linalg.norm(field * scale - field_expected, axis=1)
                                                           / np.linalg.norm(field_expected, axis=1))),
                     _RING_FIELD_TOLERANCE, value=(field * scale).tolist(), expected=field_expected.tolist())
    offset = 0.5 * _PAIR_SEPARATION * _RADIUS
    panels, owner = _rings([_meridian(-offset, _RADIUS, _RING_CHORDS), _meridian(offset, _RADIUS, _RING_CHORDS)])
    _, _, capacitance = conductor_columns(panels, owner, 2, EPS0)
    own, mutual = _two_sphere_series(_RADIUS, _PAIR_SEPARATION * _RADIUS, EPS0)
    expected = np.array([[own, mutual], [mutual, own]])
    checks.add_error('ring coaxial spheres C', float(np.max(np.abs(capacitance - expected))) / own, _RING_TOLERANCE,
                     value=capacitance.tolist(), expected=expected.tolist())
    grid = _grid_probes([(0.0, -offset), (0.0, offset)], _RADIUS, (0.0, -offset - 1.5 * _RADIUS),
                        (1.5 * _RADIUS, offset + 1.5 * _RADIUS))
    _check_aca(checks, 'ring coaxial spheres', panels, owner, 2, capacitance, grid, far_blocks=True,
               recompression=False)
    panels, owner = _rings([_meridian(_GROUND_HEIGHT * _RADIUS, _RADIUS, _RING_CHORDS)])
    capacitance = conductor_columns(panels, owner, 1, EPS0, image=panels.mirrored(1, 0.0))[2]
    checks.add_relative('ring sphere above ground plane C', capacitance[0, 0],
                        sphere_plane_capacitance(_RADIUS, _GROUND_HEIGHT * _RADIUS, EPS0), _RING_TOLERANCE)
    rim = _RADIUS * np.sin(0.5 * math.pi * np.arange(_DISC_CHORDS + 1) / _DISC_CHORDS)
    points = np.column_stack([rim, np.zeros(rim.size)])
    panels, owner = _rings([np.stack([points[:-1], points[1:]], axis=1)])
    capacitance = conductor_columns(panels, owner, 1, EPS0)[2]
    checks.add_relative('ring disc C = 8 eps0 a', capacitance[0, 0], 8.0 * EPS0 * _RADIUS, _DISC_TOLERANCE,
                        panels=panels.count)
    details['ring_sphere_panels'] = _RING_CHORDS


def _check_kernels(_):
    """Every kernel sub-check (module header)."""
    checks, details = SubChecks(), {}
    corners = _ball_corners()
    _check_sphere(checks, corners, details)
    _check_sphere_pair(checks, corners[1])
    _check_sphere_plane(checks, corners[1])
    _check_planar(checks)
    _check_axisymmetric(checks, details)
    return checks.result(**details)


# ---- model: two wires on planar triangles ----
_WINDOW = (8e-3, 6e-3)             # m (display only: the dielectric is unbounded)
_WIRE_SPACING = 4e-3               # m, centre distance d = 4 a
_WIRE_ELEMENT = 2e-4               # m (curved P2 circle edges; panel_refinement 1: 2 chords per edge)
_WIRE_EPS_R = 2.0
_MODEL_TOLERANCE = 1e-2            # relative (C', charges, energy, E), absolute V (of 1 V)
_SUBCKT_TOLERANCE = 1e-8           # SPICE export read back, of max |C| (12 digits written; branches within 1e-9 of
                                   # the diagonal dropped as round-off)
_MATRIX = 'cap'                    # the capacitance_matrix feature of the model cases (its export: cap.sub)


def _wire_spec():
    cx, cy = 0.5 * _WINDOW[0], 0.5 * _WINDOW[1]
    geometry = [GeometrySpec('left_wire', 'circle', {'cx': cx - 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A}),
                GeometrySpec('right_wire', 'circle', {'cx': cx + 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A}),
                GeometrySpec('middle', 'point', {'x': cx, 'y': cy})]
    features = [FeatureSpec('left', 'conductor', ['left_wire'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('right', 'conductor', ['right_wire'], {'drive': 'voltage', 'voltage': 0.0}),
                FeatureSpec(_MATRIX, 'capacitance_matrix', [], {'convention': 'maxwell'}),
                FeatureSpec('probe', 'potential_probe', ['middle'])]
    return ModelSpec(
        title='Self-test: electrostatics BEM, two parallel wires (planar)',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'eps_r': _WIRE_EPS_R, 'panel_refinement': 1},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_WIRE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('energy', f'{PHYSICS}_electric_energy', operation='expression')])


def _check_subckt(checks, matrix):
    """The SPICE export of a capacitance_matrix result read back by core.circuit_netlist.parse_netlist (the subcircuit
    instanced with its pin ref grounded): capacitors only, whose values (to ground: the capacitance to the reference;
    between two pins: the branch capacitance; a branch dropped as round-off: 0) give the mutual form of the result's
    Maxwell matrix C (diagonal the row sums, off-diagonal -C_ij; planar 2D per metre, written for 1 m: the same
    numbers) within _SUBCKT_TOLERANCE of max |C|."""
    from ...core.circuit_netlist import parse_netlist
    names = [str(name) for name in matrix['names']]
    text = str(matrix.get('export_text', ''))
    header = f".subckt {_MATRIX} {' '.join(names)} ref"
    exported = matrix.get('export_file') == f'{_MATRIX}.sub' and header in text.split('\n')
    checks.add('subckt file', exported, value=matrix.get('export_note'))
    if not exported:
        return
    try:
        netlist = parse_netlist(f"{text}\nXdut {' '.join(names)} 0 {_MATRIX}\n.end\n", 'capacitance_matrix export')
    except ValueError as error:
        checks.add('subckt parses', False, value=str(error))
        return
    kinds = sorted({element.kind for element in netlist.elements})
    checks.add('subckt capacitors only', kinds == ['C'] and not netlist.couplings, value=kinds)
    terminal = {index: names.index(node) for index, node in enumerate(netlist.nodes) if node in names}
    maxwell = np.array(matrix['capacitance'], dtype=np.float64)
    maxwell = 0.5 * (maxwell + maxwell.T)   # the export writes the symmetric part
    expected = -maxwell
    np.fill_diagonal(expected, maxwell.sum(axis=1))
    measured = np.zeros_like(maxwell)
    for element in netlist.elements:
        if element.kind != 'C':
            continue
        ends = [None if node == -1 else terminal.get(node, -1) for node in element.nodes]
        if -1 in ends or ends == [None, None]:   # an internal node or both ends grounded: no branch of the matrix
            measured[...] = math.nan
            continue
        i, j = ends
        if i is None or j is None:
            k = j if i is None else i
            measured[k, k] += element.value
        else:
            measured[i, j] += element.value
            measured[j, i] += element.value
    checks.add_error('subckt capacitors = mutual C',
                     float(np.max(np.abs(measured - expected)) / np.max(np.abs(maxwell))), _SUBCKT_TOLERANCE,
                     value=measured.tolist(), expected=expected.tolist())


def _check_wires(results_by_name):
    """C' = pi eps / acosh(d / 2 a) per metre (Maxwell [[C', -C'], [-C', C']], mutual C'), charges +-C' (1 V / 0 V),
    W' = C' / 2, and at the midpoint V = 1/2 and E_x = 1 V / (acosh(d / 2 a) x0), x0 = sqrt((d / 2)^2 - a^2) (the
    equivalent line charges +-C' at +-x0), E_y = 0."""
    checks = SubChecks()
    results = results_by_name['wires']
    permittivity = EPS0 * _WIRE_EPS_R
    beta = math.acosh(0.5 * _WIRE_SPACING / _A)
    capacitance = math.pi * permittivity / beta
    matrix = results.result(PHYSICS, _MATRIX)
    checks.add('matrix names', list(matrix['names']) == ['left', 'right'], value=list(matrix['names']))
    maxwell = np.array(matrix['capacitance'], dtype=np.float64)
    expected = capacitance * np.array([[1.0, -1.0], [-1.0, 1.0]])
    checks.add_error('Maxwell matrix', float(np.max(np.abs(maxwell - expected))) / capacitance, _MODEL_TOLERANCE,
                     value=maxwell.tolist(), expected=expected.tolist())
    checks.add_relative('mutual C', np.array(matrix['mutual_capacitance'], dtype=np.float64)[0, 1], capacitance,
                        _MODEL_TOLERANCE)
    _check_subckt(checks, matrix)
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


# ---- model: a sphere against the axis on axisymmetric (r, z) triangles ----
_AXI_WINDOW = (0.3, 0.6)           # m, (r, z) window (display only)
_AXI_CENTRE = 0.3                  # m, sphere centre on the axis
_AXI_ELEMENT = 0.0125              # m (curved P2 circle edges; panel_refinement 1: 2 chords per edge)
_AXI_PROBE = 1.5                   # x a: probe at r = 1.5 a beside the centre
_AXI_TOLERANCE = 1e-2              # relative (C, charge, energy, V, E_x), E_y of |E|


def _axisymmetric_spec():
    geometry = [GeometrySpec('sphere', 'circle', {'cx': 0.0, 'cy': _AXI_CENTRE, 'r': _RADIUS}),
                GeometrySpec('beside', 'point', {'x': _AXI_PROBE * _RADIUS, 'y': _AXI_CENTRE})]
    features = [FeatureSpec('ball', 'conductor', ['sphere'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec(_MATRIX, 'capacitance_matrix', [], {'convention': 'maxwell'}),
                FeatureSpec('probe', 'potential_probe', ['beside'])]
    settings = {GEOMETRY_SETTING: AXISYMMETRIC, 'panel_refinement': 1}
    return ModelSpec(
        title='Self-test: electrostatics BEM, sphere on axisymmetric triangles',
        domain=DomainSpec(size_x=_AXI_WINDOW[0], size_y=_AXI_WINDOW[1]), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_AXI_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('energy', f'{PHYSICS}_electric_energy', operation='expression')])


def _check_axisymmetric_sphere(results_by_name):
    """C = 4 pi eps0 a (Maxwell matrix, the charge at 1 V), energy C / 2, probe V = 1 / 1.5, E_x = 1 V / (1.5^2 a),
    E_y = 0."""
    checks = SubChecks()
    results = results_by_name['sphere']
    capacitance = 4.0 * math.pi * EPS0 * _RADIUS
    matrix = results.result(PHYSICS, _MATRIX)
    checks.add_relative('C', np.array(matrix['capacitance'], dtype=np.float64)[0, 0], capacitance, _AXI_TOLERANCE)
    _check_subckt(checks, matrix)
    checks.add_relative('charge', results.result(PHYSICS, 'ball')['charge'], capacitance, _AXI_TOLERANCE)
    checks.add_relative('energy', float(results.summary()['derived']['energy']), 0.5 * capacitance, _AXI_TOLERANCE)
    probe = results.result(PHYSICS, 'probe')
    field = 1.0 / (_AXI_PROBE ** 2 * _RADIUS)
    checks.add_relative('probe V', probe['V'], 1.0 / _AXI_PROBE, _AXI_TOLERANCE)
    checks.add_relative('probe E_x', probe['E_x'], field, _AXI_TOLERANCE)
    checks.add_error('probe E_y', abs(float(probe['E_y'])) / field, _AXI_TOLERANCE, value=float(probe['E_y']))
    return checks.result(capacitance=capacitance)


# ---- model: sphere above the ground plane on gmsh tetrahedra ----
_BOX = 0.6                         # m, cube window (display only)
_CENTRE = (0.3, 0.3, 0.3)
_GROUND_Z = 0.1                    # m: centre height 2 a above the plane
_SIZES = (0.08, 0.02)              # m: element size, on the sphere (0.2 a: at 0.25 a a gmsh 5 sliver folds when curved)
_CHARGE = 1e-11                    # C
_SPHERE_MODEL_TOLERANCE = 2e-2


def _sphere_specs():
    """{'sphere': spec} on gmsh tetrahedra; {} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    geometry = [GeometrySpec('sphere', 'sphere', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'cz': _CENTRE[2], 'r': _RADIUS})]
    features = [FeatureSpec('ball', 'conductor', ['sphere'], {'drive': 'charge', 'charge': _CHARGE}),
                FeatureSpec(_MATRIX, 'capacitance_matrix', [], {'convention': 'maxwell'})]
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
    checks.add_relative('C', np.array(results.result(PHYSICS, _MATRIX)['capacitance'], dtype=np.float64)[0, 0],
                        capacitance, _SPHERE_MODEL_TOLERANCE)
    checks.add_relative('voltage', results.result(PHYSICS, 'ball')['voltage'], _CHARGE / capacitance,
                        _SPHERE_MODEL_TOLERANCE)
    checks.add_relative('energy', float(results.summary()['derived']['energy']), 0.5 * _CHARGE ** 2 / capacitance,
                        _SPHERE_MODEL_TOLERANCE)
    return checks.result(capacitance=capacitance)


# ---- kernels: model mirror planes and dielectric bodies (fem.bem_regions) ----
# Tolerances: a cut model has the panels of the full one; its entries differ by the outer quadrature of the
# touching pairs only (target and source trade places there)
_MIRROR_TOLERANCE = 1e-4           # cut against full model, relative
_MIRROR_SEGMENTS = 96              # chords per full circle (corners at 0 and 180 deg: on the cutting plane)
_COATING = 2e-3                    # m, outer radius of the coating on the inner coax conductor (_A, _COAX)
_COATING_EPS = (4.0, 1000.0)       # relative permittivities of the coating
_INTERFACE_TOLERANCE = 5e-3        # P1 potential / P0 flux on chords ~0.13 a: ~(chord / a)^2 / 4
_SPLIT_EPS = (4.0, 2.0)            # coax filled above / below y = 0
_SPLIT_PANELS = 24                 # panels of each interface between the conductors (~0.08 a)
_SPLIT_TOLERANCE = 1e-2            # local values (charge of half a conductor, V at the interface points)
_FLOATING_EPS = 1e6                # a dielectric cylinder this polarisable is a floating conductor to ~1e-6
_NEUTRALITY = 1e-9                 # row sums of C of max |C| (exact by construction)
_COATED_BALL_TOLERANCE = 6e-2      # 192 flat panels per sphere (as _SPHERE_TOLERANCES[0])


def _half_circle(centre, radius):
    """The chords (n, 2, 2) with y >= centre y of a circle of _MIRROR_SEGMENTS chords, ends exactly on y = centre y."""
    angle = 2.0 * math.pi * np.arange(_MIRROR_SEGMENTS // 2 + 1) / _MIRROR_SEGMENTS
    points = np.column_stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)])
    points[[0, -1], 1] = centre[1]
    return np.stack([points[:-1], points[1:]], axis=1)


def _check_mirror_planes(_):
    """Two wires d = 4 a: the upper halves with an even plane through both axes (planar gauge; dense and aca, with the
    H-matrix point sums), and half of one wire with that plane and an odd plane between them, against the full pair and
    C' = pi eps0 / acosh(2); a ring sphere cut by an even plane."""
    from ...fem.bem_hmatrix import point_sums_hmatrix
    from ...fem.bem_laplace import plane_images, point_sums
    from .solver_bem import ACA_TOLERANCE, conductor_columns, infinity_row
    checks = SubChecks()
    upper = [_half_circle((-2.0 * _A, 0.0), _A), _half_circle((2.0 * _A, 0.0), _A)]
    lower = [corners[::-1, ::-1] * np.array([1.0, -1.0]) for corners in upper]
    panels, owner = _union([np.concatenate(pair) for pair in zip(upper, lower)])
    full, unneutral, capacitance = conductor_columns(panels, owner, 2, EPS0, neutral=True)
    exact = math.pi * EPS0 / math.acosh(2.0)
    checks.add_relative("full pair C'", -capacitance[0, 1], exact, _PLANAR_TOLERANCE)
    voltages = np.array([1.0, 0.0])
    probes = _grid_probes([(-2.0 * _A, 0.0), (2.0 * _A, 0.0)], _A, (-4.0 * _A, 0.2 * _A), (4.0 * _A, 4.0 * _A))
    level = infinity_row(unneutral) @ voltages
    expected = -point_sums(panels, full @ (voltages - level), probes)[0] / (2.0 * math.pi * EPS0) + level
    half, owner = _union(upper)
    images = plane_images(half, ((1, 0.0, 1.0),))
    columns, unneutral, drawn = conductor_columns(half, owner, 2, EPS0, image=images, neutral=True)
    checks.add_error('even plane: 2 C of the halves', float(np.max(np.abs(2.0 * drawn - capacitance)))
                     / float(np.max(np.abs(capacitance))), _MIRROR_TOLERANCE, value=(2.0 * drawn).tolist(),
                     expected=capacitance.tolist())
    level = infinity_row(unneutral) @ voltages
    density = columns @ (voltages - level)
    sums, _ = point_sums(half, density, probes, image=images)
    checks.add_error('even plane: V at a grid',
                     float(np.max(np.abs(-sums / (2.0 * math.pi * EPS0) + level - expected))), _MIRROR_TOLERANCE)
    statistics = {}
    compressed = conductor_columns(half, owner, 2, EPS0, image=images, neutral=True, method='aca',
                                   aca_tolerance=ACA_TOLERANCE, statistics=statistics)[2]
    checks.add_error('even plane: aca vs dense', float(np.max(np.abs(compressed - drawn)) / np.max(np.abs(drawn))),
                     _ACA_FACTOR * ACA_TOLERANCE)
    checks.add('even plane: aca far blocks', statistics['far_blocks'] > 0, value=statistics['far_blocks'])
    fast, _ = point_sums_hmatrix(half, density, probes, tolerance=ACA_TOLERANCE, image=images)
    checks.add_error('even plane: H-matrix point sums', float(np.max(np.abs(fast - sums)) / np.max(np.abs(sums))),
                     _ACA_FACTOR * ACA_TOLERANCE)
    quarter, owner = _union(upper[1:])
    planes = ((0, 0.0, -1.0), (1, 0.0, 1.0))
    drawn = conductor_columns(quarter, owner, 1, EPS0, image=plane_images(quarter, planes))[2]
    checks.add_relative('odd and even plane: 2 C of the quarter', 2.0 * drawn[0, 0],
                        capacitance[0, 0] - capacitance[0, 1], _MIRROR_TOLERANCE)   # +1 V / -1 V
    checks.add('parallel planes refused', raises(lambda: plane_images(half, ((1, 0.0, 1.0), (1, 1.0, -1.0)))))
    meridian = _meridian(0.0, _RADIUS, _RING_CHORDS)[_RING_CHORDS // 2:]
    meridian[0, 0, 1] = 0.0                                  # the equator exactly on the plane z = 0
    rings, owner = _rings([meridian])
    drawn = conductor_columns(rings, owner, 1, EPS0, image=plane_images(rings, ((1, 0.0, 1.0),)))[2]
    checks.add_relative('ring sphere cut by an even plane: 2 C', 2.0 * drawn[0, 0], 4.0 * math.pi * EPS0 * _RADIUS,
                        _RING_TOLERANCE)
    return checks.result()


def _skeleton(loops, permittivity, conductors, planes=(), closed=True, axisymmetric=False):
    """RegionSkeleton of polylines ((m, 2, 2) corners, front side, back side): consecutive chords share a dof, a closed
    one its ends too; every region closes on all `planes`."""
    from ...fem.bem_regions import RegionSkeleton, conductor_side
    dofs, front, back, start = [], [], [], 0
    for corners, ahead, behind in loops:
        count = len(corners)
        ids = start + np.stack([np.arange(count), np.arange(1, count + 1)], axis=1)
        if closed:
            ids[-1, 1] = start
        start += count + (0 if closed else 1)
        dofs.append(ids)
        front.append(np.full(count, ahead, dtype=np.int64))
        back.append(np.full(count, behind, dtype=np.int64))
    dofs, front, back = np.concatenate(dofs), np.concatenate(front), np.concatenate(back)
    holder = np.full(start, -1, dtype=np.int64)
    for index in range(conductors):
        side = conductor_side(index)
        holder[dofs[(front == side) | (back == side)]] = index
    return RegionSkeleton(np.concatenate([corners for corners, _, _ in loops]), dofs, front, back, start, holder,
                          tuple(permittivity), (tuple(planes),) * len(permittivity), axisymmetric)


def _check_coated_coax(checks):
    """Inner conductor a, coating to _COATING (region 1), gap to b (region 2, the background permittivity), outer
    conductor: C' = 2 pi eps0 / (ln(c / a) / eps + ln(b / c)), the potential in the coating and the gap from the
    equivalent charges, rows of C summing to 0."""
    from ...fem.bem_laplace import point_sums
    from ...fem.bem_regions import conductor_side, dielectric_columns
    b, outside = _COAX
    inner, outer = conductor_side(0), conductor_side(1)
    circles = [_circle((0.0, 0.0), radius) for radius in (_A, _COATING, b, outside)]   # normals point to the centre
    sides = ((inner, 1), (1, 2), (2, outer), (outer, 0))
    for permittivity in _COATING_EPS:
        skeleton = _skeleton([(corners, *side) for corners, side in zip(circles, sides)],
                             (1.0, permittivity, 1.0), 2)
        solution = dielectric_columns(skeleton, 2)
        resistance = math.log(_COATING / _A) / permittivity + math.log(b / _COATING)
        name = f'coated coax eps {permittivity:g}'
        checks.add_relative(f"{name} C'", -solution.capacitance[0, 1], 2.0 * math.pi / resistance, _INTERFACE_TOLERANCE)
        checks.add_error(f'{name} rows sum to 0', float(np.max(np.abs(solution.capacitance.sum(axis=1))))
                         / float(np.max(np.abs(solution.capacitance))), _NEUTRALITY)
        on_inner = np.arange(len(circles[0]))
        charge = float(solution.free[on_inner, 0] @ skeleton.panels.measure[on_inner])
        checks.add_relative(f'{name} free charge density', charge, 2.0 * math.pi / resistance, _INTERFACE_TOLERANCE)
        radii = np.array([1.5e-3, 2.5e-3])
        points = np.column_stack([0.6 * radii, 0.8 * radii])
        potential = (-point_sums(skeleton.panels, solution.equivalent[:, 0], points)[0] / (2.0 * math.pi)
                     + solution.infinity[0])
        expected = np.array([1.0 - math.log(radii[0] / _A) / (permittivity * resistance),
                             math.log(b / radii[1]) / resistance])
        checks.add_error(f'{name} V in the coating and the gap', float(np.max(np.abs(potential - expected))),
                         _INTERFACE_TOLERANCE, value=potential.tolist(), expected=expected.tolist())


def _check_split_coax(checks):
    """Coax a / b filled with _SPLIT_EPS above and below y = 0: the field stays V0 / (r ln(b / a)), so C' = pi eps0
    (eps_1 + eps_2) / ln(b / a), the charge of the inner upper half pi eps0 eps_1 / ln(b / a) and V along the
    interfaces ln(b / r) / ln(b / a) (triple lines at both conductors; the potential varies along the interface)."""
    from ...fem.bem_regions import RegionSkeleton, conductor_side, dielectric_columns
    b, outside = _COAX
    inner, outer = conductor_side(0), conductor_side(1)
    upper = [_half_circle((0.0, 0.0), radius) for radius in (_A, b, outside)]             # normals point to the centre
    lower = [corners[::-1, ::-1] * np.array([1.0, -1.0]) for corners in upper]
    steps = np.column_stack([np.linspace(_A, b, _SPLIT_PANELS + 1), np.zeros(_SPLIT_PANELS + 1)])
    right = np.stack([steps[:-1], steps[1:]], axis=1)                                     # normals point up
    left = right[::-1, ::-1] * np.array([-1.0, 1.0])
    parts = ((upper[0], inner, 1), (lower[0], inner, 2), (upper[1], 1, outer), (lower[1], 2, outer),
             (upper[2], outer, 0), (lower[2], outer, 0), (right, 1, 2), (left, 1, 2))
    corners = np.concatenate([part for part, _, _ in parts])
    front, back = (np.concatenate([np.full(len(part[0]), part[side], dtype=np.int64) for part in parts])
                   for side in (1, 2))
    corner_dofs, points = _numbered(corners, 1e-6 * _A)
    holder = np.full(len(points), -1, dtype=np.int64)
    for index, side in enumerate((inner, outer)):
        holder[corner_dofs[(front == side) | (back == side)]] = index
    skeleton = RegionSkeleton(corners, corner_dofs, front, back, len(points), holder, (1.0, *_SPLIT_EPS), ((),) * 3)
    solution = dielectric_columns(skeleton, 2)
    scale = math.pi / math.log(b / _A)
    checks.add_relative("split coax C'", -solution.capacitance[0, 1], scale * sum(_SPLIT_EPS), _INTERFACE_TOLERANCE)
    above = np.arange(len(upper[0]))
    checks.add_relative('split coax charge on the upper half', solution.free[above, 0]
                        @ skeleton.panels.measure[above], scale * _SPLIT_EPS[0], _SPLIT_TOLERANCE)
    interface = np.flatnonzero(holder < 0)
    radii = np.linalg.norm(points[interface], axis=1)
    checks.add_error('split coax V on the interfaces', float(np.max(np.abs(
        solution.potentials[interface, 0] - np.log(b / radii) / math.log(b / _A)))), _SPLIT_TOLERANCE,
        points=int(interface.size))


def _check_polarisable_cylinder(checks):
    """A dielectric cylinder of _FLOATING_EPS between two wires against an uncharged conductor in its place (the
    homogeneous single-layer solve): the charge of the driven wire."""
    from ...fem.bem_regions import conductor_side, dielectric_columns
    from .solver_bem import conductor_columns, conductor_solution
    wires = [_circle((-2.5 * _A, 0.0), _A), _circle((2.5 * _A, 0.0), _A)]
    middle = _circle((0.0, 0.3 * _A), _A)
    skeleton = _skeleton([(wires[0], conductor_side(0), 0), (wires[1], conductor_side(1), 0), (middle, 1, 0)],
                         (1.0, _FLOATING_EPS), 2)
    charge = dielectric_columns(skeleton, 2).capacitance[0, 0]
    panels, owner = _union([*wires, middle])
    maxwell = conductor_columns(panels, owner, 3, EPS0, neutral=True)[2]
    _, charges = conductor_solution(maxwell, ('voltage', 'voltage', 'floating'), (1.0, 0.0, 0.0))
    checks.add_relative('polarisable cylinder = floating conductor', EPS0 * charge, charges[0], _INTERFACE_TOLERANCE)


def _check_coated_spheres(checks):
    """Conducting sphere a coated to 2 a (eps = _COATING_EPS[0]), C = 4 pi eps0 / ((1 / a - 1 / (2 a)) / eps + 1 / (2
    a)): ring panels, their upper half with an even plane, and an octant of flat triangles with three (uncoated too)."""
    from ...fem.bem_laplace import plane_images
    from ...fem.bem_regions import RegionSkeleton, conductor_side, dielectric_columns
    from .solver_bem import conductor_columns
    permittivity, metal = _COATING_EPS[0], conductor_side(0)
    expected = 4.0 * math.pi / (0.5 / (_RADIUS * permittivity) + 0.5 / _RADIUS)
    meridians = [_meridian(0.0, scale * _RADIUS, _RING_CHORDS) for scale in (1.0, 2.0)]   # normals point to the axis
    skeleton = _skeleton([(meridians[0], metal, 1), (meridians[1], 1, 0)], (1.0, permittivity), 1, closed=False,
                         axisymmetric=True)
    checks.add_relative('coated ring sphere C', dielectric_columns(skeleton, 1).capacitance[0, 0], expected,
                        _RING_TOLERANCE)
    skeleton = _skeleton([(meridians[0], metal, 1), (_meridian(0.5 * _RADIUS, 2.0 * _RADIUS, _RING_CHORDS), 1, 0)],
                         (1.0, 1.0), 1, closed=False, axisymmetric=True)   # an eccentric "coating" of vacuum
    checks.add_relative('ring sphere in a vacuum body C', dielectric_columns(skeleton, 1).capacitance[0, 0],
                        4.0 * math.pi * _RADIUS, _RING_TOLERANCE)
    halves = [corners[_RING_CHORDS // 2:].copy() for corners in meridians]
    for corners in halves:
        corners[0, 0, 1] = 0.0
    skeleton = _skeleton([(halves[0], metal, 1), (halves[1], 1, 0)], (1.0, permittivity), 1, closed=False,
                         axisymmetric=True, planes=((1, 0.0, 1.0),))
    checks.add_relative('coated ring sphere cut by an even plane: 2 C',
                        2.0 * dielectric_columns(skeleton, 1).capacitance[0, 0], expected, _RING_TOLERANCE)
    ball = _ball_corners()[0]                                # normals point outwards
    corners = ball[(ball.mean(axis=1) > 0.0).all(axis=1)]    # one octant, mirrored in three even planes
    corners[corners < 1e-9 * _RADIUS] = 0.0
    planes = tuple((axis, 0.0, 1.0) for axis in range(3))
    ids, points = _numbered(corners, 1e-6 * _RADIUS)
    count, n = len(points), len(corners)
    regions = np.repeat([1, 0], n)
    skeleton = RegionSkeleton(np.concatenate([corners, 2.0 * corners]), np.concatenate([ids, ids + count]), regions,
                              np.repeat([metal, 1], n), 2 * count, np.repeat([0, -1], count), (1.0, permittivity),
                              (planes, planes))
    checks.add_relative('octant of a coated ball: 8 C (triangles)',
                        8.0 * dielectric_columns(skeleton, 1).capacitance[0, 0], expected, _COATED_BALL_TOLERANCE)
    skeleton = RegionSkeleton(corners, ids, regions[n:], np.full(n, metal), count, np.zeros(count, dtype=np.int64),
                              (1.0,), (planes,))
    panels, owner = _union([corners])
    single = conductor_columns(panels, owner, 1, 1.0, image=plane_images(panels, planes))[2][0, 0]
    checks.add_relative('uncoated octant C = the single-layer solve',
                        dielectric_columns(skeleton, 1).capacitance[0, 0], single, _INTERFACE_TOLERANCE)


def _check_mesh_skeleton(checks):
    """mesh_skeleton on the outer faces of the curved tetrahedron ball, split once: corners that share a number coincide
    (else it raises) and the closed surface has n / 2 + 2 points (Euler: none is numbered twice)."""
    from ...fem.bem_regions import conductor_side, mesh_skeleton
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    mesh = curved_mesh(ball_mesh(_BALL_CELLS, _RADIUS), [sphere_surface(_RADIUS)])
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    front, back = np.zeros(faces.size, dtype=np.int64), np.full(faces.size, conductor_side(0))
    skeleton, _ = mesh_skeleton(mesh, faces, front, back, mesh.face_elements[faces, 0], (1.0,), ((),), (), level=1,
                                tolerance=1e-9 * _RADIUS)
    checks.add('split mesh faces: points of a closed surface', skeleton.n_dofs == len(skeleton.corners) // 2 + 2,
               value=skeleton.n_dofs, panels=len(skeleton.corners))


def _check_dielectrics(_):
    checks = SubChecks()
    _check_coated_coax(checks)
    _check_split_coax(checks)
    _check_polarisable_cylinder(checks)
    _check_coated_spheres(checks)
    _check_mesh_skeleton(checks)
    return checks.result()


# ---- model: a quarter of a coated coax on planar triangles (two symmetry planes, dielectrics 'materials') ----
_QUARTER_WINDOW = 4e-3             # m, square window; the coax axis at its corner
_QUARTER_SHELL = (3e-3, 3.5e-3)    # m, inner and outer radius of the outer conductor
_QUARTER_PROBE = 1.5e-3            # m, probe radius (in the coating) at (0.6, 0.8)
_QUARTER_FIELD_TOLERANCE = 2e-2    # relative E in the coating (permittivity ratio 4)


def _quarter_spec():
    inner, outer = _QUARTER_SHELL
    circles = {'core': _A, 'coat': _COATING, 'cavity': inner, 'can': outer}
    geometry = [GeometrySpec(name, 'circle', {'cx': 0.0, 'cy': 0.0, 'r': radius}) for name, radius in circles.items()]
    geometry += [GeometrySpec('shell', 'difference', {'base': 'can', 'subtract': ['cavity']}),
                 GeometrySpec('inside', 'point', {'x': 0.6 * _QUARTER_PROBE, 'y': 0.8 * _QUARTER_PROBE})]
    features = [FeatureSpec('wire', 'conductor', ['core'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('screen', 'conductor', ['shell'], {'drive': 'voltage', 'voltage': 0.0}),
                FeatureSpec('mirrors', 'symmetry', ['x_lo', 'y_lo']),
                FeatureSpec(_MATRIX, 'capacitance_matrix', [], {'convention': 'maxwell'}),
                FeatureSpec('probe', 'potential_probe', ['inside'])]
    return ModelSpec(
        title='Self-test: electrostatics BEM, a quarter of a coated coax (planar)',
        domain=DomainSpec(size_x=_QUARTER_WINDOW, size_y=_QUARTER_WINDOW), geometry=geometry,
        materials=[MaterialSpec('coating', properties={'eps_dc': _COATING_EPS[0]}, selection=['coat'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'dielectrics': 'materials', 'panel_refinement': 1},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_WIRE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('energy', f'{PHYSICS}_electric_energy', operation='expression')])


def _check_quarter(results_by_name):
    """Totals of the whole coax from its quarter: C' = 2 pi eps0 / (ln(c / a) / eps + ln(b / c)) (Maxwell matrix),
    charges +-C', energy C' / 2, V and |E| = C' / (2 pi eps0 eps r) in the coating."""
    checks = SubChecks()
    results = results_by_name['quarter']
    permittivity = _COATING_EPS[0]
    resistance = math.log(_COATING / _A) / permittivity + math.log(_QUARTER_SHELL[0] / _COATING)
    capacitance = 2.0 * math.pi * EPS0 / resistance
    maxwell = np.array(results.result(PHYSICS, _MATRIX)['capacitance'], dtype=np.float64)
    expected = capacitance * np.array([[1.0, -1.0], [-1.0, 1.0]])
    checks.add_error('Maxwell matrix', float(np.max(np.abs(maxwell - expected))) / capacitance, _MODEL_TOLERANCE,
                     value=maxwell.tolist(), expected=expected.tolist())
    for name, sign in (('wire', 1.0), ('screen', -1.0)):
        checks.add_relative(f'charge {name}', results.result(PHYSICS, name)['charge'], sign * capacitance,
                            _MODEL_TOLERANCE)
    checks.add_relative('energy', float(results.summary()['derived']['energy']), 0.5 * capacitance, _MODEL_TOLERANCE)
    probe = results.result(PHYSICS, 'probe')
    potential = 1.0 - math.log(_QUARTER_PROBE / _A) / (permittivity * resistance)
    checks.add_error('probe V', abs(float(probe['V']) - potential), _MODEL_TOLERANCE, value=float(probe['V']),
                     expected=potential)
    checks.add_relative('probe |E|', probe['e_abs'], 1.0 / (permittivity * resistance * _QUARTER_PROBE),
                        _QUARTER_FIELD_TOLERANCE)
    checks.add_relative('probe E direction', probe['E_x'] / probe['E_y'], 0.75, _QUARTER_FIELD_TOLERANCE)
    return checks.result(capacitance_per_metre=capacitance)


BEM_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_bem_kernels',
        label='Electrostatics BEM: sphere, sphere pair, ground plane, coax and wire kernels vs closed forms',
        description=(f'CPU, no gmsh: fem.bem_laplace + solver_bem.conductor_columns in vacuum. A curved ball '
                     f'(fem.selftests_curved3d.ball_mesh of {_BALL_CELLS} cells, radius {_RADIUS:g} m, P2 surface; '
                     'panel refinement 0: 192 panels, 1: 768): isolated C = 4 pi eps0 a within '
                     f'{_SPHERE_TOLERANCES[0]:g} / {_SPHERE_TOLERANCES[1]:g}, the error ratio of the two levels <= '
                     f'{_CONVERGENCE:g}, V = a / r and E at r = 2 a (1 V, within {_FIELD_TOLERANCE:g}), V at r = '
                     f'{_NEAR_RADIUS:g} a (analytic point tier, within {_NEAR_FIELD_TOLERANCE:g}); two equal '
                     f'spheres {_PAIR_SEPARATION:g} a apart (Maxwell matrix vs the bispherical series, a floating '
                     'partner, two charge drives) and a sphere 2 a above a ground plane (image panels), within '
                     f'{_PAIR_TOLERANCE:g} of C_11. Method aca (H-matrix, default tolerance) on the same panels of the '
                     'sphere pair (against the series too, and with compressed far blocks), the sphere above the '
                     'plane, the coax and the coaxial ring spheres (with compressed far blocks, no recompression '
                     'claim): Maxwell matrix within {_ACA_FACTOR:g} x the ACA tolerance of the dense one '
                     '(recompressed far blocks; the sphere pair: fewer far values stored than the ACA made), and the '
                     'H-matrix point sums (fem.bem_hmatrix.point_sums_hmatrix, with far blocks) of the conductor-0 '
                     'charges at a probe grid outside the conductors: V and E within the same factor of the direct '
                     f'sums (of their largest values). Planar polygons (chords ~{_SEGMENT * 1e3:.3g} mm): coax a = 1, '
                     "b = 3 mm (outer conductor 3-4 mm; neutral gauge) mutual C' = 2 pi eps0 / ln(b / a), V at r = 2 "
                     "mm, no charge on the outer skin; two wires d = 4 a, C' = pi eps0 / acosh(2); a wire 2 a above "
                     f"the ground plane, C' = 2 pi eps0 / acosh(2); each within {_PLANAR_TOLERANCE:g}; the single "
                     f'planar conductor refused. Axisymmetric ring panels ({_RING_CHORDS} meridian chords per sphere, '
                     'dense): an isolated sphere C = 4 pi eps0 a and at 1 V the potential a / |x| at r = 2 a, on the '
                     f'axis and 0.03 - 0.05 a outside the surface (within {_RING_TOLERANCE:g}) and its field a x / '
                     f'|x|^3 (within {_RING_FIELD_TOLERANCE:g} of |E|); two coaxial spheres {_PAIR_SEPARATION:g} a '
                     'apart (Maxwell matrix vs the bispherical series) and a sphere 2 a above the ground plane z = 0, '
                     f'within {_RING_TOLERANCE:g} of C_11; a thin disc ({_DISC_CHORDS} chords graded toward the rim) '
                     f'C = 8 eps0 a within {_DISC_TOLERANCE:g}. error '
                     '= number of failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_kernels, backends=('cpu',), heavy=True),
    SelfTestCase(
        name='electrostatics_bem_two_wires',
        label='Electrostatics BEM: two parallel wires on planar triangles (matrix, charges, energy, probe)',
        description=(f'Stationary electrostatics_bem on built-in triangles ({_WIRE_ELEMENT * 1e3:g} mm, curved '
                     f'circle edges, panel_refinement 1), eps_r {_WIRE_EPS_R:g}: wires a = 1 mm, d = 4 a, at 1 V and '
                     "0 V. Maxwell matrix C' [[1, -1], [-1, 1]], C' = pi eps / acosh(d / 2 a); mutual C'; charges "
                     "+-C'; energy C' / 2 (derived value); midpoint probe V = 1/2, E_x = 1 V / (acosh(d / 2 a) x0), x0 "
                     f'= sqrt(d^2 / 4 - a^2), E_y = 0; each within {_MODEL_TOLERANCE:g}. The SPICE export '
                     f'{_MATRIX}.sub read back by core.circuit_netlist.parse_netlist: capacitors only, equal to the '
                     'mutual form of the Maxwell matrix (the branch C\' between the wires; the round-off branches to '
                     f'ref dropped) within {_SUBCKT_TOLERANCE:g} of max |C|. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {'wires': _wire_spec()}, check=_check_wires,
        variants=(SelfTestVariant('gpu', tolerance=0.0, backend='gpu'),)),
    SelfTestCase(
        name='electrostatics_bem_axisymmetric_sphere',
        label='Electrostatics BEM: sphere against the axis on axisymmetric (r, z) triangles',
        description=(f"Stationary electrostatics_bem with geometry 'axisymmetric' on built-in triangles "
                     f'({_AXI_ELEMENT * 1e3:g} mm, curved circle edges, panel_refinement 1) in a '
                     f'{_AXI_WINDOW[0]:g} x {_AXI_WINDOW[1]:g} m (r, z) window, vacuum: a sphere a = {_RADIUS:g} m '
                     'drawn as a circle centred on the axis (its axis edges are no panels) at 1 V. C = 4 pi eps0 a '
                     '(Maxwell matrix and the charge), energy C / 2 (derived value), a probe at r = '
                     f'{_AXI_PROBE:g} a beside the centre: V = a / r, E_x = a / r^2 (1 V), E_y = 0; each within '
                     f'{_AXI_TOLERANCE:g}; the SPICE export {_MATRIX}.sub read back by parse_netlist: one capacitor '
                     f'to ref equal to C_11 within {_SUBCKT_TOLERANCE:g}. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {'sphere': _axisymmetric_spec()}, check=_check_axisymmetric_sphere, backends=('cpu',)),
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
    SelfTestCase(
        name='electrostatics_bem_mirror_planes',
        label='Electrostatics BEM: cut models with even and odd image planes against the full model',
        description=(f'CPU, no mesh, vacuum: two wires a = 1 mm, d = 4 a ({_MIRROR_SEGMENTS} chords per circle). The '
                     'upper halves with an even plane through both axes (planar gauge): 2 C and V at a grid equal '
                     f'the full pair within {_MIRROR_TOLERANCE:g}, method aca (with far blocks) and the H-matrix point '
                     f'sums the dense ones within {_ACA_FACTOR:g} x the ACA tolerance; half a wire with that plane '
                     'and an odd plane midway: 2 C = C_11 - C_12 of the pair; two parallel planes refused. The full '
                     f"pair's C' = pi eps0 / acosh(2) within {_PLANAR_TOLERANCE:g}. A ring-panel sphere cut by an even "
                     f'plane: 2 C = 4 pi eps0 a within {_RING_TOLERANCE:g}. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {}, check=_check_mirror_planes, backends=('cpu',)),
    SelfTestCase(
        name='electrostatics_bem_dielectrics',
        label='Electrostatics BEM: coated and split coax, polarisable cylinder, coated spheres (regions)',
        description=('CPU, no mesh: fem.bem_regions.dielectric_columns on hand-built skeletons. Coax a = 1, b = 3 mm '
                     f"with a coating to {_COATING * 1e3:g} mm, eps {_COATING_EPS[0]:g} and {_COATING_EPS[1]:g}: C' = "
                     '2 pi eps0 / (ln(c / a) / eps + ln(b / c)), the free charge of the inner conductor and V in the '
                     f'coating and the gap (equivalent charges) within {_INTERFACE_TOLERANCE:g}, rows of C summing to '
                     f'0 within {_NEUTRALITY:g}. The coax filled with eps {_SPLIT_EPS[0]:g} above and '
                     f"{_SPLIT_EPS[1]:g} below y = 0 (triple lines): C' = pi eps0 (eps_1 + eps_2) / ln(b / a) within "
                     f'{_INTERFACE_TOLERANCE:g}, the charge of the inner upper half and V = ln(b / r) / ln(b / a) '
                     f'along the interfaces within {_SPLIT_TOLERANCE:g}. A cylinder of eps {_FLOATING_EPS:g} between '
                     'two wires against an '
                     'uncharged conductor there (single-layer solve). A sphere coated to 2 a, eps '
                     f'{_COATING_EPS[0]:g}: C = 4 pi eps0 / ((1 / a - 1 / 2 a) / eps + 1 / 2 a) on ring panels, '
                     'with an eccentric body of vacuum instead of the coating (C = 4 pi eps0 a), and '
                     f'their half with an even plane within {_RING_TOLERANCE:g}, on an octant of 192 triangles per '
                     f'surface with three even planes within {_COATED_BALL_TOLERANCE:g}; without the coating the '
                     'single-layer capacitance. The point numbering of split curved mesh faces. error = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_dielectrics, backends=('cpu',)),
    SelfTestCase(
        name='electrostatics_bem_quarter_coated_coax',
        label='Electrostatics BEM: a quarter of a coated coax on planar triangles (symmetry planes, materials)',
        description=(f"Stationary electrostatics_bem, dielectrics 'materials', on built-in triangles "
                     f'({_WIRE_ELEMENT * 1e3:g} mm, curved circle edges, panel_refinement 1): wire a = 1 mm at 1 V, '
                     f'coating eps {_COATING_EPS[0]:g} to {_COATING * 1e3:g} mm, screen '
                     f'{_QUARTER_SHELL[0] * 1e3:g}-{_QUARTER_SHELL[1] * 1e3:g} mm at 0 V, symmetry on x_lo and y_lo '
                     "through the axis. Totals of the whole coax: Maxwell matrix, charges +-C' and energy C' / 2, C' = "
                     '2 pi eps0 / (ln(c / a) / eps + ln(b / c)), and V in the coating within '
                     f'{_MODEL_TOLERANCE:g}, E there within {_QUARTER_FIELD_TOLERANCE:g}. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=lambda: {'quarter': _quarter_spec()}, check=_check_quarter, backends=('cpu',)),
)


# ---- FEM-BEM exterior (fem.bem_coupling) ----
_CUBE_CELLS = 4                    # squares per cube edge (192 panels, 98 trace dofs)
_CUBE_SOURCE = (0.40, 0.45, 0.55)  # x the side: a point source inside the unit cube
_CUBE_TOLERANCE = 2e-2             # flux of 1 / r through the cube (4 pi): P1 traces, edge-singular densities
#                                    (measured 1.2e-2, 7e-3 with the plane; ~h^2)
_SQUARE_CELLS = 32                 # segments per side of the unit square
_SQUARE_SOURCE = (0.45, 0.55)      # dipole position (x the side), moment along (1, 0.5)
_SQUARE_TOLERANCE = 2e-2           # u^T D u against u^T b (b the Galerkin flux of the exact normal derivative)
_STEKLOV_CHORDS = 48               # chords of the ring-panel sphere's meridian (pole to pole)
_STEKLOV_TOLERANCE = 2e-2          # its Steklov forms per radian: 1^T D 1 = 2 a, u^T D u = 4 a / 3 (u = z / a)
_GAUSS = ((0.5 - math.sqrt(0.15), 5.0 / 18.0), (0.5, 8.0 / 18.0), (0.5 + math.sqrt(0.15), 5.0 / 18.0))


def _numbered(corners, spacing):
    """(corner_dofs (n, k), dof points (m, d)) of panel corners on a lattice of `spacing` (exact integer keys)."""
    keys = np.rint(corners / spacing).astype(np.int64)
    unique, inverse = np.unique(keys.reshape(-1, corners.shape[2]), axis=0, return_inverse=True)
    return inverse.reshape(corners.shape[:2]).astype(np.int64), unique * spacing


def _cube_corners(faces):
    """Outward triangles (n, 3, 3) of the unit cube's window faces `faces`, _CUBE_CELLS^2 squares of two each."""
    t = np.linspace(0.0, 1.0, _CUBE_CELLS + 1)
    parts = []
    for face in faces:
        axis, high = 'xyz'.index(face[0]), face.endswith('hi')
        first, second = (other for other in range(3) if other != axis)
        points = np.zeros((_CUBE_CELLS + 1, _CUBE_CELLS + 1, 3))
        points[..., axis] = 1.0 if high else 0.0
        points[..., first], points[..., second] = np.meshgrid(t, t, indexing='ij')
        p00, p10 = points[:-1, :-1].reshape(-1, 3), points[1:, :-1].reshape(-1, 3)
        p11, p01 = points[1:, 1:].reshape(-1, 3), points[:-1, 1:].reshape(-1, 3)
        triangles = np.concatenate([np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)])
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        flip = normal[:, axis] * (1.0 if high else -1.0) < 0.0
        triangles[flip] = triangles[flip][:, (0, 2, 1)]
        parts.append(triangles)
    return np.concatenate(parts)


def _surface(corners, spacing, planes, window):
    """(ExteriorSurface, dof points) of oriented panels whose trace dofs are their lattice corners."""
    from ...fem.bem_coupling import ExteriorSurface, image_sets
    from ...fem.bem_laplace import laplace_panels
    corner_dofs, points = _numbered(corners, spacing)
    images = image_sets(corners, corner_dofs, planes, window)
    surface = ExteriorSurface(laplace_panels(corners), corner_dofs, np.arange(len(points), dtype=np.int64), images,
                              (), tuple(planes))
    return surface, points


def _check_block_shape(checks, name, unit):
    """Symmetric and positive semidefinite (to rounding)."""
    scale = float(np.max(np.abs(unit)))
    checks.add_error(f'{name} symmetric', float(np.max(np.abs(unit - unit.T))) / scale, 1e-12)
    checks.add_error(f'{name} positive semidefinite', max(-float(np.linalg.eigvalsh(unit)[0]) / scale, 0.0), 1e-9)


def _check_exterior_kernels(_):
    """Cube: the flux of 1 / |x - s| (4 pi) through the block, alone and with the x_lo face an insulating plane (the
    image source doubles the field: 4 pi through the other five faces); square: u^T D u = u^T b for a dipole trace
    (the exterior energy), D 1 = 0 (the planar gauge); ring-panel sphere: the Steklov forms of P_0 and P_1; every
    block symmetric positive semidefinite."""
    from ...core.constants import FACES_3D
    from ...fem.bem_coupling import ExteriorSurface, exterior_block
    from ...fem.bem_laplace import laplace_panels
    checks = SubChecks()
    spacing = 1.0 / _CUBE_CELLS
    source = np.array(_CUBE_SOURCE)
    window = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    surface, points = _surface(_cube_corners(FACES_3D), spacing, (), window)
    block = exterior_block(surface, 1.0)
    trace = 1.0 / np.linalg.norm(points - source, axis=1)
    checks.add_relative('cube point-source flux', block.outward_flux(trace), 4.0 * math.pi, _CUBE_TOLERANCE,
                        dofs=block.n_dofs, panels=block.panels)
    checks.add('cube anchors', block.anchors and not block.neutral)
    _check_block_shape(checks, 'cube block', block.unit)
    surface, points = _surface(_cube_corners(FACES_3D[1:]), spacing, (('x_lo', 1.0),), window)
    block = exterior_block(surface, 1.0)
    image = source * np.array([-1.0, 1.0, 1.0])
    trace = 1.0 / np.linalg.norm(points - source, axis=1) + 1.0 / np.linalg.norm(points - image, axis=1)
    checks.add_relative('cube with insulating plane flux', block.outward_flux(trace), 4.0 * math.pi,
                        _CUBE_TOLERANCE)
    _check_block_shape(checks, 'cube-plane block', block.unit)
    # unit square: `loop` counter-clockwise, its segments taken backwards
    t = np.linspace(0.0, 1.0, _SQUARE_CELLS + 1)
    loop = np.concatenate([np.column_stack([t[:-1], np.zeros(_SQUARE_CELLS)]),
                           np.column_stack([np.ones(_SQUARE_CELLS), t[:-1]]),
                           np.column_stack([t[:0:-1], np.ones(_SQUARE_CELLS)]),
                           np.column_stack([np.zeros(_SQUARE_CELLS), t[:0:-1]])])
    corners = np.stack([np.roll(loop, -1, axis=0), loop], axis=1)   # clockwise segments: the left normal points out
    surface, points = _surface(corners, 1.0 / _SQUARE_CELLS, (), (0.0, 0.0, 1.0, 1.0))
    block = exterior_block(surface, 1.0)
    moment, centre = np.array([1.0, 0.5]), np.array(_SQUARE_SOURCE)

    def dipole(x):
        r = x - centre
        r2 = np.sum(r * r, axis=-1)
        value = (r @ moment) / r2
        gradient = moment / r2[..., None] - 2.0 * (r @ moment)[..., None] * r / (r2 * r2)[..., None]
        return value, gradient
    trace = dipole(points)[0]
    side = corners[:, 1] - corners[:, 0]
    length = np.linalg.norm(side, axis=1)
    normal = np.column_stack([-side[:, 1], side[:, 0]]) / length[:, None]
    flux = np.zeros(len(points))
    for xi, weight in _GAUSS:
        _, gradient = dipole(corners[:, 0] + xi * side)
        g = -np.sum(gradient * normal, axis=1) * weight * length
        np.add.at(flux, surface.corner_dofs[:, 0], (1.0 - xi) * g)
        np.add.at(flux, surface.corner_dofs[:, 1], xi * g)
    checks.add_relative('square dipole energy', trace @ block.unit @ trace, trace @ flux, _SQUARE_TOLERANCE)
    checks.add('square planar gauge', block.neutral and not block.anchors)
    checks.add_error('square D 1 = 0', float(np.max(np.abs(block.row_sums))) / float(np.max(np.abs(block.unit))),
                     1e-10)
    _check_block_shape(checks, 'square block', block.unit)
    # ring-panel sphere (axisymmetric, radius a, no planes): S P_l = (l + 1) / a P_l, so per radian
    # 1^T D 1 = (1 / a) 4 pi a^2 / (2 pi) = 2 a and, u = z / a = P_1,
    # u^T D u = (2 / a) (4 pi a^2 / 3) / (2 pi) = 4 a / 3
    corners = _meridian(0.0, _RADIUS, _STEKLOV_CHORDS)[:, ::-1]   # pole to pole, reversed: the left normal points out
    points = np.concatenate([corners[:, 1], corners[-1:, 0]])     # the meridian's points, bottom pole first
    corner_dofs = np.stack([np.arange(1, len(points)), np.arange(len(points) - 1)], axis=1).astype(np.int64)
    surface = ExteriorSurface(laplace_panels(corners, axisymmetric=True), corner_dofs,
                              np.arange(len(points), dtype=np.int64), (), (), ())
    block = exterior_block(surface, 1.0)
    ones, axial = np.ones(len(points)), points[:, 1] / _RADIUS
    checks.add_relative('ring sphere 1^T D 1 = 2 a', float(ones @ block.unit @ ones), 2.0 * _RADIUS,
                        _STEKLOV_TOLERANCE, dofs=block.n_dofs, panels=block.panels)
    checks.add_relative('ring sphere P_1 form = 4 a / 3', float(axial @ block.unit @ axial), 4.0 * _RADIUS / 3.0,
                        _STEKLOV_TOLERANCE)
    checks.add('ring sphere anchors', block.anchors and not block.neutral and block.axisymmetric)
    _check_block_shape(checks, 'ring sphere block', block.unit)
    return checks.result()


# model: two wires (a = 1 mm, d = 4 a) in an 8 x 6 mm planar window open beyond every face (mutual C' = pi eps0 /
# acosh(d / 2 a): the exterior carries the field the small window cuts off), and a sphere (a = 0.1 m) in a 0.3 m cube
# on gmsh tetrahedra (C = 4 pi eps0 a)
_EXTERIOR_ELEMENT = 1.5e-4         # m, planar triangles (P2, curved circle edges)
_EXTERIOR_WIRE_TOLERANCE = 1e-2
_EXTERIOR_BOX = 0.3                # m, cube window around the sphere
_EXTERIOR_SIZES = (0.06, 0.025)    # m: element size, on the sphere
_EXTERIOR_GRADING = 2.0            # max_ratio: the cube faces coarse (the dense block ~ panels^2)
_EXTERIOR_SPHERE_TOLERANCE = 2e-2


def _exterior_wire_spec():
    from ...model.spec import MaterialSpec
    cx, cy = 0.5 * _WINDOW[0], 0.5 * _WINDOW[1]
    geometry = [GeometrySpec('left_wire', 'circle', {'cx': cx - 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A}),
                GeometrySpec('right_wire', 'circle', {'cx': cx + 0.5 * _WIRE_SPACING, 'cy': cy, 'r': _A})]
    features = [FeatureSpec('left', 'terminal', ['left_wire'], {'voltage': 1.0}),
                FeatureSpec('right', 'terminal', ['right_wire'], {'voltage': 0.0}),
                FeatureSpec('open', 'bem_exterior', [], {'eps_r_exterior': 1.0}),
                FeatureSpec('C', 'capacitance_matrix', [], {'convention': 'maxwell'})]
    return ModelSpec(
        title='Self-test: two wires in a small window with a BEM exterior (electrostatics, planar)',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=geometry,
        materials=[MaterialSpec('vacuum', properties={'eps_dc': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('electrostatics', 'electrostatics', settings={'discretization': 'quadratic'},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_EXTERIOR_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _exterior_sphere_spec():
    from ...model.spec import MaterialSpec
    centre = 0.5 * _EXTERIOR_BOX
    geometry = [GeometrySpec('sphere', 'sphere', {'cx': centre, 'cy': centre, 'cz': centre, 'r': _RADIUS})]
    features = [FeatureSpec('ball', 'terminal', ['sphere'], {'voltage': 1.0}),
                FeatureSpec('open', 'bem_exterior', [], {'eps_r_exterior': 1.0}),
                FeatureSpec('C', 'capacitance_matrix', [], {'convention': 'maxwell'})]
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_EXTERIOR_SIZES[0],
                    max_ratio=_EXTERIOR_GRADING, mesher='gmsh', geometry_order=2,
                    refinements=[RefinementSpec('sphere', _EXTERIOR_SIZES[1])])
    return ModelSpec(
        title='Self-test: isolated sphere in a cube with a BEM exterior (electrostatics, tetrahedra)',
        domain=DomainSpec(size_x=_EXTERIOR_BOX, size_y=_EXTERIOR_BOX, size_z=_EXTERIOR_BOX), geometry=geometry,
        materials=[MaterialSpec('vacuum', properties={'eps_dc': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('electrostatics', 'electrostatics', settings={'discretization': 'quadratic'},
                             features=features)], meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _exterior_specs():
    """{'wires': planar spec, 'sphere': gmsh tetrahedra spec (absent without gmsh)}."""
    from ...fem.gmsh_io import find_gmsh
    specs = {'wires': _exterior_wire_spec()}
    if find_gmsh() is not None:
        specs['sphere'] = _exterior_sphere_spec()
    return specs


def _check_exterior_models(results_by_name):
    """Wires: Maxwell C' [[1, -1], [-1, 1]] (planar gauge: the rows sum to 0); sphere: C = 4 pi eps0 a."""
    checks = SubChecks()
    capacitance = math.pi * EPS0 / math.acosh(0.5 * _WIRE_SPACING / _A)
    maxwell = np.array(results_by_name['wires'].result('electrostatics', 'C')['capacitance'], dtype=np.float64)
    expected = capacitance * np.array([[1.0, -1.0], [-1.0, 1.0]])
    checks.add_error('wires Maxwell matrix', float(np.max(np.abs(maxwell - expected))) / capacitance,
                     _EXTERIOR_WIRE_TOLERANCE, value=maxwell.tolist(), expected=expected.tolist())
    details = {'capacitance_per_metre': capacitance}
    if 'sphere' in results_by_name:
        matrix = results_by_name['sphere'].result('electrostatics', 'C')['capacitance']
        checks.add_relative('sphere C', matrix[0][0], 4.0 * math.pi * EPS0 * _RADIUS, _EXTERIOR_SPHERE_TOLERANCE)
    else:
        details['sphere'] = 'skipped: gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'
    return checks.result(**details)


BEM_EXTERIOR_SELFTEST_CASES = (
    SelfTestCase(
        name='bem_exterior_kernels',
        label=('FEM-BEM exterior: point-source flux through a cube (with a plane image), dipole energy of a square, '
               'Steklov forms of a ring-panel sphere'),
        description=('CPU, no mesh: fem.bem_coupling Steklov blocks of P1 traces on hand-built panels. Unit cube '
                     f'({_CUBE_CELLS} x {_CUBE_CELLS} squares of two triangles per face): the flux of 1 / |x - s| '
                     f'through the block = 4 pi within {_CUBE_TOLERANCE:g}, and with x_lo an insulating plane (the '
                     'image source; Gamma the other five faces) again 4 pi. Unit square (planar 2D, '
                     f'{_SQUARE_CELLS} segments per side): u^T D u against u^T b for a dipole trace (b the Galerkin '
                     f'flux of its exact normal derivative) within {_SQUARE_TOLERANCE:g}, D 1 = 0 (zero net flux '
                     f'gauge). Axisymmetric ring-panel sphere ({_STEKLOV_CHORDS} meridian chords, no planes: V, the '
                     "ring double layer and Maue's cosine-kernel W): the Steklov eigenvalues (l + 1) / a as the forms "
                     f'per radian 1^T D 1 = 2 a and u^T D u = 4 a / 3 (u = z / a) within {_STEKLOV_TOLERANCE:g}, '
                     'anchoring. Every block symmetric and positive semidefinite. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {}, check=_check_exterior_kernels, backends=('cpu',)),
    SelfTestCase(
        name='bem_exterior_models',
        label='FEM-BEM exterior: two wires in a small planar window, an isolated sphere in a cube (gmsh)',
        description=('Stationary electrostatics with bem_exterior on every window face, vacuum. Planar P2 triangles '
                     f'({_EXTERIOR_ELEMENT * 1e3:g} mm) in an {_WINDOW[0] * 1e3:g} x {_WINDOW[1] * 1e3:g} mm window: '
                     "terminals a = 1 mm, d = 4 a at 1 V / 0 V, Maxwell matrix C' [[1, -1], [-1, 1]], C' = pi eps0 / "
                     f'acosh(d / 2 a), within {_EXTERIOR_WIRE_TOLERANCE:g}. With gmsh (else noted as skipped): a '
                     f'sphere a = {_RADIUS:g} m at 1 V in a {_EXTERIOR_BOX:g} m cube (tetrahedra '
                     f'{_EXTERIOR_SIZES[0]:g} m, {_EXTERIOR_SIZES[1]:g} m on the sphere, '
                     f'max_ratio {_EXTERIOR_GRADING:g}, '
                     'geometry_order 2), C = 4 pi '
                     f'eps0 a within {_EXTERIOR_SPHERE_TOLERANCE:g}. error = number of failed sub-checks, tolerance '
                     '0.'),
        specs=_exterior_specs, check=_check_exterior_models, backends=('cpu',), heavy=True),
)
