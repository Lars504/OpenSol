"""Self-tests of the superfluid film on faces of 3D solids: waves around a sphere (curved ball mesh without gmsh, and the
model path with it), a flat square against the closed form and the planar type, a held side, and which faces carry film;
plus the 3D template."""
# Closed forms as in the selftests header: omega^2 = r d k^2 (f + sigma k^2 / rho). Sphere: k^2 = l (l + 1) / R^2, 2 l + 1
# waves each; with the curvature energy of the liquid (the law of the solver, not of the ball case, whose law is flat) the
# surface tension term has (l - 1) (l + 2) / R^2 in place of k^2 (selftests._sphere_omega). Square of side a with free edges:
# k^2 = (pi / a)^2 (m^2 + n^2); one side held: m -> m + 1/2.
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import (_ALPHA, _FLAT, _FRACTION, _PHYSICS, _RHO, _SIGMA, _TABLE, _THICKNESS, _add_equipartition, _column,
                        _film, _mass, _modes_study, _omega, _sphere_omega, _spec, _triangles)

_SURFACE = 'superfluid_film_3d'            # = definition_common.SURFACE_TYPE_NAME (selftests never import definitions)
_LEVELS = ((1, 3), (2, 5))                 # (l, number of waves)
_SPHERE_COUNT = sum(count for _, count in _LEVELS)


def _sphere_omegas(radius, omega):
    """The 8 angular frequencies omega(l, radius) of l = 1 and 2."""
    return np.concatenate([np.full(count, omega(degree, radius)) for degree, count in _LEVELS])


# ---- superfluid_film_3d_ball (no runs): the surface of a curved ball mesh. At 0.2 um the surface tension term is half of
# the van der Waals one at l = 2; the law has no wall curvature: k^2 in the surface tension term. Quadratic faces of
# about R / 5: relative error (k h)^4 / 720 and of the P2 surface < 1e-3.
_BALL_RADIUS, _BALL_CELLS, _BALL_TOLERANCE = 0.2e-6, 10, 1e-3


def _check_ball(results_by_name):
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .laws import VanDerWaals
    from .linear import film_about
    from .modes import solve_film_modes
    from .space_surface import surface_film_space
    checks, radius = SubChecks(), _BALL_RADIUS
    mesh = curved_mesh(ball_mesh(_BALL_CELLS, radius), [sphere_surface(radius)])
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    space = surface_film_space(mesh, faces, np.ones(mesh.n_elements, dtype=bool))
    checks.add_relative('area', space.area, 4.0 * math.pi * radius ** 2, _BALL_TOLERANCE)
    outward = np.einsum('mqc,mqc->mq', space.normals, space.points) / radius
    checks.add_bound('normals_outward', float(outward.min()), 0.99, at_least=True)
    film = film_about(space, _THICKNESS, VanDerWaals(_ALPHA), density=_RHO, superfluid_density=_FRACTION * _RHO,
                      surface_tension=_SIGMA)
    modes = solve_film_modes(film, 0.0, _SPHERE_COUNT).modes
    checks.add('count', len(modes) == _SPHERE_COUNT, len(modes))
    if len(modes) == _SPHERE_COUNT:
        found = np.array([mode.omega.real for mode in modes])
        expected = _sphere_omegas(radius, lambda degree, size: _omega(math.sqrt(degree * (degree + 1)) / size))
        checks.add_error('frequency', float(np.abs(found / expected - 1.0).max()), _BALL_TOLERANCE,
                         found=(found / (2.0 * math.pi)).tolist(), expected=(expected / (2.0 * math.pi)).tolist())
        # any wave of l = 1 is cos(angle to some axis): int = 4 pi R^2 / 3; the mesh misses its crest by a few degrees
        mass = _mass(math.sqrt(2.0) / radius, 4.0 * math.pi * radius ** 2 / 3.0)
        checks.add_error('effective_mass', max(abs(mode.effective_mass() / mass - 1.0) for mode in modes[:3]), 3e-2)
        checks.add_error('equipartition', max(mode.equipartition_error for mode in modes), 1e-7)
    return checks.result(faces=len(faces))


# ---- superfluid_film_3d_square: the top of a box on builtin tetrahedra (10 cells a side), the planar type on triangles,
# the box coated all around, and a slab through the whole model whose film is held at x = 0
_SIDE, _HEIGHT, _SQUARE_TOLERANCE = 10e-6, 3e-6, 1e-3
_SQUARE_NUMBERS = (1.0, 1.0, 2.0, 4.0, 4.0)      # m^2 + n^2
_HELD_NUMBERS = (0.25, 1.25)


def _tetrahedra(dx):
    return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=dx)


def _box_spec(title, coating, count, margin=0.2 * _SIDE, features=()):
    """A box of side _SIDE and _HEIGHT standing free by `margin` around (x, y) and by 0.2 _SIDE in z."""
    lift, side = 0.2 * _SIDE, _SIDE + 2.0 * margin
    return _spec(title, DomainSpec(size_x=side, size_y=side, size_z=_HEIGHT + 2.0 * lift), _tetrahedra(0.1 * _SIDE),
                 _SURFACE, {},
                 [coating, FeatureSpec(_TABLE, 'resonance_table'),
                  FeatureSpec('at_corner', 'resonance_table', ['corner']), FeatureSpec('rest', 'film_table'), *features],
                 _modes_study(count),
                 [GeometrySpec('block', 'box', {'x0': margin, 'y0': margin, 'z0': lift, 'x1': margin + _SIDE,
                                                'y1': margin + _SIDE, 'z1': lift + _HEIGHT}),
                  GeometrySpec('corner', 'point', {'x': margin + _SIDE, 'y': margin + _SIDE, 'z': lift + _HEIGHT})])


def _square_specs():
    top = _film('block', coated_faces='direction', direction_z=1.0, direction_angle=10.0)
    plane = _spec('waves of a square film (plane)', DomainSpec(size_x=_SIDE, size_y=_SIDE), _triangles(0.1 * _SIDE), _FLAT,
                  {}, [_film('all'), FeatureSpec(_TABLE, 'resonance_table')], _modes_study(len(_SQUARE_NUMBERS)))
    return {'top': _box_spec('waves on top of a box (3D)', top, len(_SQUARE_NUMBERS)), 'plane': plane,
            'around': _box_spec('waves around a box (3D)', _film('block'), 2),
            'held': _box_spec('waves of a held slab (3D)', top, len(_HELD_NUMBERS), margin=0.0,
                              features=[FeatureSpec('hold', 'held_edge', ['x_lo'])])}


def _check_square(results_by_name):
    checks = SubChecks()
    for name, numbers in (('top', _SQUARE_NUMBERS), ('plane', _SQUARE_NUMBERS), ('held', _HELD_NUMBERS)):
        results = results_by_name[name]
        expected = _omega(np.sqrt(numbers) * math.pi / _SIDE) / (2.0 * math.pi)
        found = np.sort(_column(results, 'frequency'))
        checks.add(f'{name}_count', len(found) == len(expected), len(found))
        if len(found) == len(expected):
            checks.add_error(f'{name}_frequency', float(np.abs(found / expected - 1.0).max()), _SQUARE_TOLERANCE,
                             found=found.tolist(), expected=expected.tolist())
        _add_equipartition(checks, name, results)
    third = _mass(math.sqrt(2.0) * math.pi / _SIDE, 0.25 * _SIDE ** 2)       # cos cos: 1 at every corner
    for name, table in (('top', _TABLE), ('top', 'at_corner'), ('plane', _TABLE)):
        masses = _column(results_by_name[name], 'effective_mass', table)
        order = np.argsort(_column(results_by_name[name], 'frequency', table))
        if len(order) == len(_SQUARE_NUMBERS):
            checks.add_relative(f'{name}_{table}_effective_mass', masses[order][2], third, 3e-3)
    around = results_by_name['around']
    checks.add_relative('top_area', _column(results_by_name['top'], 'area', 'rest')[0], _SIDE ** 2, 1e-6)
    checks.add_relative('around_area', _column(around, 'area', 'rest')[0], 2.0 * _SIDE ** 2 + 4.0 * _SIDE * _HEIGHT, 1e-6)
    checks.add('around_parts', len(_column(around, 'part', 'rest')) == 1)
    _add_equipartition(checks, 'around', around)
    return checks.result()


# ---- superfluid_film_3d_sphere: the model path on gmsh tetrahedra with curved elements of R / 4 on the sphere
_SPHERE_RADIUS, _SPHERE_TOLERANCE = 5e-6, 2e-3


def _sphere_specs():
    """{} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    side = 3.2 * _SPHERE_RADIUS
    middle = 0.5 * side
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=0.7 * _SPHERE_RADIUS, max_ratio=1.4,
                    mesher='gmsh', geometry_order=2, refinements=[RefinementSpec('sphere', 0.25 * _SPHERE_RADIUS)])
    return {'sphere': _spec(
        'waves around a sphere (3D)', DomainSpec(size_x=side, size_y=side, size_z=side), mesh, _SURFACE, {},
        [_film('sphere'), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table'),
         FeatureSpec('surface', 'film_surface'), FeatureSpec('moving', 'mode_shapes')],
        _modes_study(_SPHERE_COUNT),
        [GeometrySpec('sphere', 'sphere', {'cx': middle, 'cy': middle, 'cz': middle, 'r': _SPHERE_RADIUS})])}


def _check_sphere(results_by_name):
    checks = SubChecks()
    if not results_by_name:
        checks.add('skipped', True, 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
        return checks.result()
    results = results_by_name['sphere']
    found = np.sort(_column(results, 'frequency'))
    expected = _sphere_omegas(_SPHERE_RADIUS, _sphere_omega) / (2.0 * math.pi)
    checks.add('count', len(found) == _SPHERE_COUNT, len(found))
    if len(found) == _SPHERE_COUNT:
        checks.add_error('frequency', float(np.abs(found / expected - 1.0).max()), _SPHERE_TOLERANCE,
                         found=found.tolist(), expected=expected.tolist())
    area = 4.0 * math.pi * _SPHERE_RADIUS ** 2
    checks.add_relative('area', _column(results, 'area', 'rest')[0], area, _SPHERE_TOLERANCE)
    _add_equipartition(checks, 'sphere', results)
    surface, moving = results.result(_PHYSICS, 'surface'), results.result(_PHYSICS, 'moving')
    series, middle = surface['series'], 1.6 * _SPHERE_RADIUS
    checks.add_relative('surface_area', float(np.sum(series['area'])), area, 2e-2)          # flat triangles
    away = np.stack([np.asarray(series[axis]) - middle for axis in 'xyz'], axis=1)
    normals = np.stack([np.asarray(series[f'normal_{axis}']) for axis in 'xyz'], axis=1)
    checks.add_error('surface_radius', float(np.abs(np.linalg.norm(away, axis=1) / _SPHERE_RADIUS - 1.0).max()), 1e-3)
    checks.add_bound('surface_normals', float((away * normals).sum(axis=1).min() / _SPHERE_RADIUS), 0.98, at_least=True)
    checks.add('surface_file', str(surface['export_text']).startswith('# vtk DataFile'), surface['export_file'])
    shape = np.shape(moving['displacement_re'])
    checks.add('moving_surface', shape == (_SPHERE_COUNT, len(series['x']), 3), list(shape))
    return checks.result()


# ---- superfluid_film_3d_time: the top of a slab through the whole model, 5 x 5 cells, a quarter period of its lowest wave
_WAVE_HEIGHT, _WAVE_STEPS = 0.05 * _THICKNESS, 10


def _wave_specs():
    quarter, layer = 0.5 * math.pi / float(_omega(math.pi / _SIDE)), 0.2 * _SIDE
    return {'top': _spec(
        'a wave on top of a slab in time (3D)', DomainSpec(size_x=_SIDE, size_y=_SIDE, size_z=3.0 * layer), _tetrahedra(layer),
        _SURFACE, {'time_step': quarter / _WAVE_STEPS},
        [_film('slab', coated_faces='direction', direction_z=1.0, direction_angle=10.0),
         FeatureSpec('start', 'initial_mode', [], {'amplitude': _WAVE_HEIGHT}), FeatureSpec('energy', 'energy_history')],
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': quarter, 'n_snapshots': 1}),
        [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': layer, 'x1': _SIDE, 'y1': _SIDE, 'z1': 2.0 * layer})])}


def _check_wave(results_by_name):
    checks, energy = SubChecks(), results_by_name['top'].result(_PHYSICS, 'energy')
    total, kinetic = np.asarray(energy['values']), np.asarray(energy['kinetic'])
    checks.add('steps', len(total) >= _WAVE_STEPS + 1, len(total))
    checks.add_error('energy', float(np.abs(total / total[0] - 1.0).max()), 1e-7)
    checks.add_error('volume', float(np.abs(energy['volume_change']).max()) / (_SIDE ** 2 * _THICKNESS), 1e-12)
    # E = (1/2) m_eff omega^2 A^2 of the small wave; a wave cos(k x) along one side or any mix of the two of equal frequency
    # has its crest in a corner: int eta^2 dA / A^2 between a^2 / 2 (one) and a^2 / 4 (equal parts)
    k = math.pi / _SIDE
    single = 0.5 * _mass(k, 0.5 * _SIDE ** 2) * float(_omega(k)) ** 2 * _WAVE_HEIGHT ** 2
    checks.add('height', 0.49 <= total[0] / single <= 1.05, float(total[0] / single))
    checks.add_bound('starts_at_rest', kinetic[0] / total[0], 1e-12)
    checks.add_bound('all_motion_after_a_quarter', kinetic[-1] / total[-1], 0.95, at_least=True)
    return checks.result()


# ---- superfluid_film_3d_faces (no runs): two plates across the whole model, 0.2 um thick and _GAP apart (their sides lie on
# the window: no film there), 4 x 4 cells of 0.25 um
_UNIT, _GAP = 1e-6, 40e-9


def _plate_film(thickness=_THICKNESS, coated='both', empty_column=False, uncoated_gap=False, drawn=(), **region):
    """(finalized SurfaceFilmPhysics, mesh) of the lower plate or both; drawn: as SurfaceFilmPhysics."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from .solver import ALPHA_ARRAY, MEAN_THICKNESS, Filling, HeliumState
    from .solver_surface import SurfaceFilmPhysics
    edges = np.linspace(0.0, _UNIT, 5)
    levels = np.array([0.0, 0.3e-6, 0.5e-6, 0.5e-6 + _GAP, 0.7e-6 + _GAP, _UNIT + _GAP])
    mesh = structured_box_mesh(edges, edges, levels)
    x, y, z = mesh.centroids().T
    lower, upper = (z > levels[1]) & (z < levels[2]), (z > levels[3]) & (z < levels[4])
    column = (np.abs(x - 0.5 * _UNIT) < 0.25 * _UNIT) & (np.abs(y - 0.5 * _UNIT) < 0.25 * _UNIT)
    domain = TetrahedronDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = SurfaceFilmPhysics(
        domain, empty=column if empty_column else None, mirror_axes=(0,), drawn=drawn,
        filling=Filling(MEAN_THICKNESS, thickness),
        helium=HeliumState(0.5, _RHO, _SIGMA, lambda local: np.full(np.shape(local), _FRACTION)))
    film.add_region('coating', lower | upper if coated == 'both' else lower, _ALPHA, **region)
    if uncoated_gap:
        film.add_uncoated((z > levels[2]) & (z < levels[3]))
    film.finalize()
    return film, mesh


def _check_faces(results_by_name):
    checks = SubChecks()
    both, _ = _plate_film()
    checks.add_relative('both_area', both.static_space.area, 4.0 * _UNIT ** 2, 1e-9)
    checks.add('both_parts', both.static_space.n_components == 4, both.static_space.n_components)
    checks.add_relative('both_volume', float(both.profile.volume.sum()), 4.0 * _UNIT ** 2 * _THICKNESS, 1e-9)
    checks.add('mirror_factor', both.mirror_factor == 2.0, both.mirror_factor)
    checks.add_raises('filled_gap', lambda: _plate_film(thickness=0.6 * _GAP)[0].profile)
    hole, _ = _plate_film(coated='lower', empty_column=True)
    checks.add_relative('hole_area', hole.static_space.area, 2.0 * 0.75 * _UNIT ** 2 + 4.0 * 0.5 * _UNIT * 0.2e-6, 1e-9)
    checks.add('hole_parts', hole.static_space.n_components == 1, hole.static_space.n_components)
    covered, _ = _plate_film(coated='lower', uncoated_gap=True)
    checks.add_relative('covered_area', covered.static_space.area, _UNIT ** 2, 1e-9)
    checks.add_error('covered_side', abs(float(covered.static_space.dof_points[:, 2].max()) / 0.3e-6 - 1.0), 1e-9)
    top, _ = _plate_film(coated='lower', direction=(0.0, 0.0, 2.0), angle=10.0)
    checks.add_error('top_side', float(np.abs(top.static_space.dof_points[:, 2] / 0.5e-6 - 1.0).max()), 1e-9)
    checks.add_raises('no_face_that_way', lambda: _plate_film(coated='lower', direction=(1.0, 0.0, 0.0), angle=10.0))
    place = np.array([0.13e-6, 0.38e-6, 0.5e-6])
    dofs, weights = top.film_point(place, 'the test point')
    checks.add_error('film_point', float(np.abs(weights @ top.static_space.dof_points[dofs] - place).max()) / _UNIT, 1e-9)
    checks.add_raises('point_off_film', lambda: top.film_point((0.1e-6, 0.1e-6, 0.95e-6), 'the test point'))

    def plate(top):
        return [lambda points: (points[:, 2] > 0.3e-6) & (points[:, 2] < top)]
    checks.add('on_the_drawing', _plate_film(coated='lower', drawn=plate(0.5e-6))[0].static_space is not None)
    checks.add_raises('off_the_drawing', lambda: _plate_film(coated='lower', drawn=plate(0.4e-6)))
    geometry = hole.surface_geometry()
    checks.add_relative('triangle_area', float(geometry['areas'].sum()), hole.static_space.area, 1e-9)
    return checks.result()


SURFACE_FILM_CASES = (
    SelfTestCase(
        'superfluid_film_3d_ball', 'Superfluid film 3D: waves around a sphere (curved faces, no mesher)',
        f'The surface of a curved ball mesh of 0.2 um radius: three waves of l = 1 and five of l = 2 at omega^2 = r d k^2 '
        f'(3 alpha / d^4 + sigma k^2 / rho), k^2 = l (l + 1) / R^2, to {_BALL_TOLERANCE:g}; area, outward normals, '
        'effective mass of l = 1 to 3 % (the mesh misses the crest), equal kinetic and surface energy.',
        no_runs, _check_ball),
    SelfTestCase(
        'superfluid_film_3d_square', 'Superfluid film 3D: the top of a box against a flat square film',
        'The five lowest waves on the top of a box (builtin tetrahedra, 10 cells a side) and of the planar type on the '
        f'same square, k^2 = (pi / a)^2 (m^2 + n^2), to {_SQUARE_TOLERANCE:g}; effective mass of the third one, also for a '
        'point at the corner; a slab whose film is held on one side of the model (quarter waves); the box coated all '
        'around: one film of the whole area.',
        _square_specs, _check_square),
    SelfTestCase(
        'superfluid_film_3d_sphere', 'Superfluid film 3D: coated sphere on gmsh tetrahedra',
        f'The model path with curved elements of R / 4: l = 1 (three waves) and l = 2 (five) to {_SPHERE_TOLERANCE:g}, the '
        'coated area, equal energies, the surface data (radius, normals, area, VTK text) and the moving surface. Skipped '
        'without gmsh.',
        _sphere_specs, _check_sphere),
    SelfTestCase(
        'superfluid_film_3d_time', 'Superfluid film 3D: a wave in time',
        'The lowest wave of the film on top of a slab, 5 % of the thickness high, over a quarter period: energy to 1e-7, '
        'volume to 1e-12, the energy of the start against m_eff omega^2 A^2 / 2, all of it motion at the end.',
        _wave_specs, _check_wave),
    SelfTestCase(
        'superfluid_film_3d_faces', 'Superfluid film 3D: which faces carry film, closed gaps',
        'Two plates across the model: free faces, none on the sides of the model; the walls of a hole made of vacuum; '
        'faces covered by an uncoated solid; only faces that point up; points read on the film and refused beside it; a gap '
        'of 40 nm filled by two films of 24 nm is refused, and so is a plate that the mesh makes thicker than drawn.',
        no_runs, _check_faces),
)


# ---- template ----
_LABEL = 'Third sound on a coated silica disk (3D)'
_DESCRIPTION = (
    'A silica disk (20 um radius, 2 um thick) on a silicon post in 3D, coated all around with 10 nm of superfluid helium at '
    '0.5 K: the eight waves nearest 0 Hz, which run over the top, the rim and the underside, with their effective masses. '
    'The mesh has triangles on the faces of the solids alone (film_only: switch it off to add light or heat). The '
    'surface feature writes a VTK file. The axisymmetric film gives the same waves one azimuthal order at a time: use '
    '3D for shapes without that symmetry. wall_curvature is off: the film would thin within 55 nm of the sharp edges, '
    'far less than these elements.')


def coated_disk_3d_spec(backend='auto'):
    """Template 'superfluid_disk_3d'."""
    radius, side = 20e-6, 48e-6
    centre, base, top = 0.5 * side, 6e-6, 8e-6
    return ModelSpec(
        title='Superfluid film: coated silica disk (3D)', description=_DESCRIPTION,
        domain=DomainSpec(size_x=side, size_y=side, size_z=12e-6),
        geometry=[GeometrySpec('disk', 'cylinder_z', {'cx': centre, 'cy': centre, 'r': radius, 'z0': base, 'z1': top}),
                  GeometrySpec('post', 'cylinder_z', {'cx': centre, 'cy': centre, 'r': 5e-6, 'z0': 0.0, 'z1': base})],
        materials=[MaterialSpec('silicon', library='silicon', selection=['post']),
                   MaterialSpec('silica', library='silica', selection=['disk'])],
        physics=[PhysicsSpec(_PHYSICS, _SURFACE, settings={'wall_curvature': False}, features=[
            FeatureSpec('coating', 'film', ['disk']), FeatureSpec(_TABLE, 'resonance_table'),
            FeatureSpec('film_at_rest', 'film_table'), FeatureSpec('surface', 'film_surface')])],
        meshes=[MeshSpec(name='faces', kind=TETRAHEDRON_MESH, mode='uniform', dx=2.5e-6, mesher='builtin',
                         film_only=True)],
        solver_defaults=SolverDefaultsSpec(backend=backend), study=_modes_study(8))


SURFACE_TEMPLATES = (
    ('superfluid_disk_3d', _LABEL, _DESCRIPTION, coated_disk_3d_spec,
     'Superfluid helium on the whole surface of a silica disk on a post in 3D: its lowest third-sound waves.'),
)
