"""Self-tests of vortices and persistent currents on films over 3D solids: flow on a sphere, on a bowl with an edge and on a
ring against closed forms, the splitting of waves on a sphere, a disk on a post against the outline type, refusals."""
# Even film, D = rho_s d, kappa = h / m4, a0 = core radius.
#   sphere of radius R, vortices n_i at x_i with sum n_i = 0 (x: place from the middle, n: normal, chord s_ij = |x_i - x_j|):
#       v = kappa / (2 pi) sum_i n_i n x (x - x_i) / |x - x_i|^2,   E of a pair +-1 = kappa^2 D / (2 pi) ln(s / a0),
#       L = kappa D R sum_i n_i x_i;   a pair moves at kappa / (4 pi R tan(g / 2)), g the angle between the two
#   half a sphere with an edge, vortex at the angle t from the pole: flat disk |w| < 1 by w = tan(t / 2) e^(i phi),
#       E = kappa^2 D / (4 pi) ln(2 R (1 - a^2) / ((1 + a^2) a0)), a = tan(t / 2)
#   ring with the section r = a .. b, height c, S = closed line integral of ds / r around the section = 2 ln(b / a) + c / a
#       + c / b: a quantum through the hole v = kappa / (2 pi r), E = kappa^2 D S / (4 pi), L = kappa D area / (2 pi);
#       a quantum around the arm v = kappa / (S r), E = pi kappa^2 D / S; no energy between the two
#   disk of radius R and height c on a post of radius a (no film on it), vortex on top at r: seen from the axis the film is a flat
#       disk of radius b = (R^2 / a) exp(c / R) (int ds / r over side and underside = c / R + ln(R / a)), on top drawn as it is, so
#       E = kappa^2 D / (4 pi) ln((b^2 - r^2) / (b a0)), speed kappa r / (2 pi (b^2 - r^2)) counter-clockwise
#   waves of degree l on a sphere, +1 and -1 at its poles: the waves +-m differ by (2 l + 1) kappa (rho_s / rho) / (4 pi^2 R^2)
#       in frequency, the same for every m
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_vortices import _ALPHA, _CORE, _FRACTION, _MASS, _OUTLINE, _PHYSICS, _RHO, _TYPED, _cell, _tables
from .selftests_vortices import CIRCULATION_QUANTUM

_SOLID_FILM = 'superfluid_film_3d'         # = definition_common.SURFACE_TYPE_NAME (selftests never import definitions)
_R = 1e-6
_AXIS = np.array([2.0, -3.0, 6.0]) / 7.0                                    # no direction of the mesh


# ---- superfluid_film_3d_vortex_flow (no runs) ----
_BALL_CELLS, _SECTION = 8, (0.6e-6, 1.4e-6, 0.6e-6)                         # section of the ring: a, b, height
_RING_CELLS = 32, 6, 4                                                      # around, across, up


def _ring_mesh(curved=True):
    """Ring around z, its underside at z = 0: a bent box of tetrahedra, its mantles curved or of flat facets."""
    from ...fem.curved3d import AnalyticSurface, curved_mesh
    from ...fem.mesh3d import _KUHN_PATHS, build_tetrahedron_mesh
    inner, outer, height = _SECTION
    counts = _RING_CELLS
    turn, out, up = np.meshgrid(*(np.arange(count + extra) for count, extra in zip(counts, (0, 1, 1))), indexing='ij')
    angle, radius = 2.0 * math.pi * turn / counts[0], inner + (outer - inner) * out / counts[1]
    points = np.stack([radius * np.cos(angle), radius * np.sin(angle), height * up / counts[2]], axis=-1).reshape(-1, 3)
    cells = np.stack(np.meshgrid(*(np.arange(count) for count in counts), indexing='ij'), axis=-1).reshape(-1, 3)
    tets = []
    for path in _KUHN_PATHS:
        corner = cells.copy()
        nodes = [corner.copy()]
        for step in path:
            corner[:, step] += 1
            nodes.append(corner.copy())
        tets.append(np.stack([(node[:, 0] % counts[0] * (counts[1] + 1) + node[:, 1]) * (counts[2] + 1) + node[:, 2]
                              for node in nodes], axis=1))
    mesh = build_tetrahedron_mesh(points, np.concatenate(tets))
    return mesh if not curved else curved_mesh(
        mesh, [AnalyticSurface('cylinder', np.zeros(3), size, 2, height) for size in (inner, outer)])


def _loops(mesh, kept=None):
    """The film on the outside of a mesh, or on its faces with kept(centres (n, 3))."""
    from .space_surface import surface_film_space
    from .surface_loops import SurfaceLoops
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    if kept is not None:
        faces = faces[kept(mesh.points[mesh.faces[faces]].mean(axis=1))]
    return SurfaceLoops(surface_film_space(mesh, faces, np.ones(mesh.n_elements, dtype=bool)), 'the film')


def _flow(loops, places, handles=(), free_lines=(-1,)):
    from .vortex_flow_surface import SurfaceFlow
    spots = [loops.locate(place)[1:3] for place in places]
    return SurfaceFlow(loops, np.full(loops.space.n_dofs, _MASS), spots, handles, free_lines)


def _add_velocity(checks, name, space, solution, exact, tolerance, places=()):
    """Root mean square error of v0 at the points of the film farther than R / 10 from the places."""
    found = solution.velocity(np.full(len(places), 1e-6 * _CORE))
    far = np.ones(space.weights.shape, dtype=bool)
    for place in places:
        far &= np.linalg.norm(space.points - place, axis=-1) > 0.1 * _R
    weights = np.where(far, space.weights, 0.0)
    checks.add_error(f'{name}_velocity', math.sqrt((weights * ((found - exact) ** 2).sum(axis=-1)).sum()
                                                   / (weights * (exact ** 2).sum(axis=-1)).sum()), tolerance)
    checks.add_error(f'{name}_tangent', float(np.abs((found * space.normals).sum(axis=-1)).max()
                                              / np.linalg.norm(found, axis=-1).max()), 1e-12)


def _check_flow(results_by_name):
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    checks, kappa = SubChecks(), CIRCULATION_QUANTUM
    unit = kappa ** 2 * _MASS / (4.0 * math.pi)                             # [J]
    ball = curved_mesh(ball_mesh(_BALL_CELLS, _R), [sphere_surface(_R)])

    # a pair 100 degrees apart on the whole sphere
    loops, angle = _loops(ball), math.radians(100.0)
    aside = np.cross(_AXIS, [0.0, 0.0, 1.0])
    places = _R * np.stack([_AXIS, math.cos(angle) * _AXIS + math.sin(angle) * aside / np.linalg.norm(aside)])
    flow = _flow(loops, places)
    pair, space = flow.solve([1, -1], [], []), loops.space
    away = space.points[None] - places[:, None, None]
    slope = away / (away ** 2).sum(axis=-1, keepdims=True)
    exact = kappa / (2.0 * math.pi) * np.cross(space.points / np.linalg.norm(space.points, axis=-1, keepdims=True),
                                               slope[0] - slope[1])
    _add_velocity(checks, 'pair', space, pair, exact, 5e-3, places)
    checks.add_relative('pair_energy', pair.energy(_CORE), 2.0 * unit * math.log(2.0 * _R * math.sin(0.5 * angle) / _CORE), 1e-4)
    spin = kappa * _MASS * _R * (places[0] - places[1])
    checks.add_error('pair_angular_momentum', np.linalg.norm(pair.angular_momentum() - spin) / np.linalg.norm(spin), 1e-3)
    drift = np.linalg.norm(pair.vortex_velocities(_CORE)[0], axis=1)
    checks.add_error('pair_drift', np.abs(drift / (kappa / (4.0 * math.pi * _R * math.tan(0.5 * angle))) - 1.0).max(), 2e-3)
    checks.add_raises('closed_sum', lambda: flow.solve([1, 1], [], []))

    # half the sphere, a vortex halfway to the edge: its quantum goes around the edge
    loops, inner = _loops(ball, lambda centres: centres[:, 2] > 0.0), 0.5
    tilt = 2.0 * math.atan(inner)
    bowl = _flow(loops, [_R * np.array([0.6 * math.sin(tilt), 0.8 * math.sin(tilt), math.cos(tilt)])],
                 free_lines=[0]).solve([1], [0.0], [])
    checks.add('bowl_lines', len(loops.lines) == 1 and not loops.genus.any(), len(loops.lines))
    checks.add_relative('bowl_circulation', abs(bowl.circulations[0]), kappa, 1e-12)
    checks.add_relative('bowl_energy', bowl.energy(_CORE), unit * math.log(
        2.0 * _R * (1.0 - inner ** 2) / ((1.0 + inner ** 2) * _CORE)), 1e-4)

    # the ring: currents through its hole and around its arm
    loops, (a, b, height) = _loops(_ring_mesh()), _SECTION
    around = 2.0 * math.log(b / a) + height / a + height / b
    area = 2.0 * math.pi * ((b ** 2 - a ** 2) + (a + b) * height)
    middle = next(cut for cut in loops.sections([0.0, 0.0, 0.4 * height]) if cut['axis'] == 2)
    arm = next(cut for cut in loops.sections([0.5 * (a + b), 0.02 * a, 0.4 * height]) if cut['axis'] == 1)
    checks.add('ring_handles', loops.genus.tolist() == [1] and not loops.lines, loops.genus.tolist())
    handles, dependent = loops.handle_loops(0, [middle['loop'], arm['loop']])
    checks.add('ring_loops', dependent is None and len(handles) == 2, len(handles))
    flow, space = _flow(loops, [], handles), loops.space
    hole, tube, both = (flow.solve([], [], quanta) for quanta in ([1, 0], [0, 1], [1, 1]))
    r = np.hypot(space.points[..., 0], space.points[..., 1])
    along = np.stack([-space.points[..., 1], space.points[..., 0], np.zeros_like(r)], axis=-1) / r[..., None]
    _add_velocity(checks, 'hole', space, hole, kappa / (2.0 * math.pi * r)[..., None] * along, 5e-3)
    # counter-clockwise seen from +y through the arm on the +x side, where the way along the ring is +y
    _add_velocity(checks, 'arm', space, tube, kappa / (around * r)[..., None] * np.cross(along, space.normals), 5e-3)
    checks.add_relative('hole_energy', hole.energy(_CORE), unit * around, 1e-3)
    checks.add_relative('arm_energy', tube.energy(_CORE), 4.0 * math.pi ** 2 * unit / around, 1e-3)
    checks.add_relative('both_energy', both.energy(_CORE), hole.energy(_CORE) + tube.energy(_CORE), 1e-6)
    checks.add_relative('hole_angular_momentum', hole.angular_momentum()[2], kappa * _MASS * area / (2.0 * math.pi), 1e-3)
    _check_flat_corner(checks, loops)
    return checks.result()


def _check_flat_corner(checks, bent) -> None:
    """A vortex on top, 10 nm from a corner of the mesh on the outer rim: what flat facets change of its speed is the false
    part that the program works out."""
    _, outer, height = _SECTION
    places = [[outer - 10e-9, 0.0, height], [-0.5 * sum(_SECTION[:2]), 0.0, height]]
    (right, _), (wrong, errors) = (_flow(loops, places).solve([1, -1], [], []).vortex_velocities(_CORE)
                                   for loops in (bent, _loops(_ring_mesh(curved=False))))
    false, speed = float(np.linalg.norm(wrong[0] - right[0])), float(np.linalg.norm(right[0]))
    checks.add('flat_corner_matters', false > 2.0 * speed, [false, speed])
    checks.add_error('flat_corner_known', abs(float(errors[0]) / false - 1.0), 0.05)


# ---- superfluid_film_3d_vortex_sphere (no runs) ----
def _check_sphere(results_by_name):
    from ...fem.curved3d import curved_mesh
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .modes import EXTRA_PAIRS
    from .solver import ALPHA_ARRAY, MEAN_THICKNESS, Filling, HeliumState
    from .solver_surface import SurfaceFilmPhysics
    from .vortex_traps_surface import SurfaceTraps
    from .vortices import CORE_RADIUS, film_vortices
    checks, cells = SubChecks(), 8
    mesh = ball_mesh(2 * cells, 2.0 * _R)                                   # the solid and empty space around it
    solid = np.linalg.norm(mesh.points, axis=1)[mesh.tets].max(axis=1) < _R * (1.0 + 1e-9)
    mesh = curved_mesh(build_tetrahedron_mesh(mesh.points, mesh.tets, region=(~solid).astype(int),
                                              region_names=('ball', 'empty')), [sphere_surface(_R)])
    unit = CIRCULATION_QUANTUM * _FRACTION / (4.0 * math.pi ** 2 * _R ** 2)            # [Hz]
    found = {}

    def solved(places, quanta, count, twice=False):
        """The `total` rows for these vortices; twice: also with only two modes at rest to compare with, and the notes."""
        domain = TetrahedronDomain(mesh, backend='cpu')
        domain.materials.add_property(ALPHA_ARRAY)
        film = SurfaceFilmPhysics(domain, filling=Filling(MEAN_THICKNESS, 3e-9), order=2, helium=HeliumState(
            0.2, _RHO, 3.5e-4, lambda temperature: np.full(np.shape(temperature), _FRACTION)))
        film.add_region('coating', solid, _ALPHA)
        vortices = film_vortices(film)
        film.partner_modes = EXTRA_PAIRS                     # as the feature vortex_splitting
        vortices.add_vortices('poles', places, quanta)
        results, whole = [], vortices._modes_at_rest

        def observe(_, eigen):
            results.append(vortices.splitting(eigen))
            if twice:
                def few(rest, asked):
                    modes = whole(rest, asked)
                    return replace(modes, modes=modes.modes[:2], beyond=())
                vortices._modes_at_rest = few
                results.append(vortices.splitting(eigen))
        film.add_mode_observer('split', observe)
        film.finalize()
        film.step()
        film.solve_eigenfrequencies(count)
        return domain, film, [([row for row in rows if row[2] == 'total'], notes) for rows, notes in results]
    for sign in (1, -1):                                                        # l = 1 and 2: 3 + 5 waves
        domain, film, ((found[sign], _),) = solved([_R * _AXIS, -_R * _AXIS], [sign, -sign], 8)
    # strong flows and one wave asked for: the dents of the vortices hold the pair of l = 1 2 % apart, then 6 %, behind the
    # third wave; with two waves at rest in hand the row is off, then missing
    for quanta, angle, apart, told in ((70, 1.2, 0.015, 'off solved_splitting'), (160, 1.5, 0.05, 'no row')):
        strong, short = solved(_R * np.array([[0.0, 0.0, 1.0], [math.sin(angle), 0.0, math.cos(angle)]]), [quanta, -quanta],
                               1, True)[2]
        checks.add(f'strong_flow_told_{quanta}', len(strong[0]) == 1 and not strong[1] and [
            told in text for text in short[1]] == [True], (strong[1], short[1]))
        checks.add_bound(f'held_apart_{quanta}', strong[0][0][8] / strong[0][0][1], apart, at_least=True)
        checks.add_relative(f'strong_flow_solved_{quanta}', strong[0][0][9], strong[0][0][10], 0.06)
    film = SurfaceFilmPhysics(domain, filling=Filling(MEAN_THICKNESS, 3e-9), order=2, helium=film.helium)
    film.add_region('coating', solid, _ALPHA)
    SurfaceTraps(film, 'traps', core_radius=CORE_RADIUS)
    try:
        film.finalize()                                                         # before anything is solved
        checks.add('closed_traps', False, 'accepted')
    except ValueError as error:
        checks.add('closed_traps', 'the film is closed' in str(error), str(error))
    totals = found[1]
    checks.add('pairs', len(totals) == len(found[-1]) == 3, len(totals))      # l = 1: one, l = 2: m = 1 and 2
    if len(totals) != 3 or len(found[-1]) != 3:
        return checks.result()
    for name, row, factor in zip(('l1', 'l2_first', 'l2_second'), totals, (3.0, 5.0, 5.0)):
        same = math.copysign(1.0, float(np.array(row[11:14], dtype=float) @ _AXIS))       # sign and axis go together
        checks.add_relative(f'{name}_splitting', same * row[9], factor * unit, 1e-2)
    checks.add_relative('l1_solved', totals[0][10], totals[0][9], 1e-3)
    checks.add_error('l1_axis', float(np.linalg.norm(np.abs(np.array(totals[0][11:14], dtype=float)) - np.abs(_AXIS))), 1e-2)
    checks.add_error('turned', max(abs(turned[9] / row[9] + 1.0) for turned, row in zip(found[-1], totals)), 1e-9)
    return checks.result()


# ---- superfluid_film_3d_vortices ----
_DISK, _POST, _HEIGHT, _GROUND = 2e-6, 0.6e-6, 0.5e-6, 1e-6
_MIDDLE, _TOP = 2.3e-6, 1.5e-6
_WARM = (('film_temperature', [], {'entropy': 50.0, 'specific_heat': 300.0, 'thermal_conductivity': 0.1}),
         ('evaporation', [], {'latent_heat': 2.1e4, 'vapour_pressure': 80.0, 'accommodation_coefficient': 0.8}),
         ('substrate_conductance', ['disk'], {'conductance': 300.0}))                  # shifts the splitting by 0.3 %


def _model(title, physics_type, geometry, features, mesh, size, settings, count):
    """wall_curvature off: an even film; at the sharp edges it would be thin within less than one of these elements."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size))), geometry=geometry,
        physics=[PhysicsSpec(_PHYSICS, physics_type, settings={
            **_TYPED, 'target_frequency': 0.0, 'wall_curvature': False, **settings}, features=[
            FeatureSpec('coating', 'film', ['disk'], {'alpha_vdw': _ALPHA}), FeatureSpec('bare', 'uncoated_solid', ['post']),
            *features, *_tables(), FeatureSpec('split', 'vortex_splitting'), FeatureSpec('waves', 'resonance_table')])],
        meshes=[mesh], solver_defaults=cpu_defaults(), study=StudySpec(EIGENFREQUENCY_STUDY, {'n_resonances': count}))


def _solid_model(features, title='one vortex on top of a disk on a post', **settings):
    return _model(
        title, _SOLID_FILM, [GeometrySpec(name, 'cylinder_z', {'cx': _MIDDLE, 'cy': _MIDDLE, 'r': radius, 'z0': low, 'z1': high})
                             for name, radius, low, high in (('disk', _DISK, _GROUND, _TOP), ('post', _POST, 0.0, _GROUND))],
        features, MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=0.3e-6, mesher='builtin',
                           sweep_axis='z', curvature_factor=0.4, geometry_order=2),
        (2.0 * _MIDDLE, 2.0 * _MIDDLE, 2e-6), settings, 3)


def _vortex(x, y=0.0, z=_TOP, quanta=1) -> FeatureSpec:
    """At (x, y) from the axis of the disk."""
    return FeatureSpec('one', 'vortex', [], {'positions': [[_MIDDLE + x, _MIDDLE + y, z]], 'quantum_number': quanta})


def _disk_specs():
    boxes = [GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': low, 'x1': radius, 'y1': high})
             for name, radius, low, high in (('disk', _DISK, _GROUND, _TOP), ('post', _POST, 0.0, _GROUND))]
    ring = FeatureSpec('one', 'spread_vortices', [], {'net_quanta': 1, 'inner_radius': 0.5 * _DISK})
    warm, settings = [FeatureSpec(name, name, places, params) for name, places, params in _WARM], {
        'temperature': 1.2, 'target_frequency': 3.4e5}
    return {'solid': _solid_model([_vortex(0.3 * _DISK, 0.4 * _DISK), *warm], **settings),
            'outline': _model('the same vortex spread over a ring', _OUTLINE, boxes, [ring, *warm],
                              MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.1e-6),
                              (2.6e-6, 2e-6), {'azimuthal_order': 1, **settings}, 2)}


def _check_disk(results_by_name):
    checks, solid, outline = SubChecks(), results_by_name['solid'], results_by_name['outline']
    checks.add_relative('splitting', _cell(solid, 'split', 'first_order_splitting'),
                        _cell(outline, 'split', 'first_order_splitting'), 2e-3)
    heated = [_cell(film, 'split', 'solved_splitting') / _cell(film, 'split', 'first_order_splitting')
              for film in (solid, outline)]
    checks.add_relative('solved', *heated, 1e-3)                                     # the heat of the waves is in it
    checks.add('heat_matters', heated[1] > 1.002, heated)
    checks.add_error('axis', abs(_cell(solid, 'split', 'axis_z') - 1.0), 1e-3)
    checks.add_relative('angular_momentum', _cell(solid, 'flow', 'angular_momentum_z'),
                        _cell(outline, 'flow', 'angular_momentum'), 1e-3)
    # b = 4.3 R here: a wall at the rim would carry the vortex 24 x faster
    r, b = 0.5 * _DISK, _DISK ** 2 / _POST * math.exp(_HEIGHT / _DISK)
    speed = CIRCULATION_QUANTUM * r / (2.0 * math.pi * (b * b - r * r))
    found = np.array([_cell(solid, 'list', f'velocity_{axis}') for axis in 'xyz'])
    checks.add_error('drift', float(np.linalg.norm(found - speed * np.array([-0.8, 0.6, 0.0]))) / speed, 3e-3)
    checks.add('drift_error', _cell(solid, 'list', 'velocity_error') < 3e-2 * speed
               and not solid.result(_PHYSICS, 'list')['warnings'], _cell(solid, 'list', 'velocity_error'))
    checks.add_relative('edge_distance', _cell(solid, 'list', 'edge_distance'), math.hypot(0.5 * _DISK - _POST, _HEIGHT), 1e-2)
    waves = solid.result(_PHYSICS, 'waves')
    place = waves['columns'].index('crests_around')
    checks.add('crests', waves['crest_axis'] == 'z' and [row[place] for row in waves['rows']] == [1, 1, 0]
               and _cell(solid, 'split', 'crests_around') == 1, [row[place:] for row in waves['rows']])
    # over the side and the underside the way around the vortex on top becomes the way around the post
    rows = solid.result(_PHYSICS, 'list')['rows']
    checks.add('edge_line', len(rows) == 2 and rows[1][0] == 'edge' and rows[1][5] == 1, [row[0] for row in rows])
    from ...core.film_scene import FilmScene
    scene = FilmScene.from_arrays(solid.result(_PHYSICS, 'film_view')['scene'])
    checks.add('picture', len(scene.vortices) == 1 and scene.vortices[0].normal[2] > 0.999 and scene.flow is not None,
               len(scene.vortices))
    _check_laid(checks, *(results.session.physics[_PHYSICS] for results in (solid, outline)))
    return checks.result()


def _check_laid(checks, solid, outline) -> None:
    """Two vortices of an earlier run on a flat disk, laid onto the disk of both models (earlier_vortices), and what is
    refused; places and edge lines only, nothing is solved."""
    from types import SimpleNamespace

    from .vortex_start import VortexStart
    middle, offsets = np.array([5e-6, 7e-6]), np.array([[0.3, 0.4], [-0.6, 0.1]]) * _DISK
    line = {'number': None, 'x': middle[0], 'y': middle[1], 'quanta': 0}

    def laid(solver, places=offsets, current=None, **where):
        """The FilmVortices of a solver, placed anew."""
        nothing = dict.fromkeys(('set_background_velocity', 'add_static_potential', 'add_linear_term'), lambda *_: None)
        fresh = type(solver.vortices)(SimpleNamespace(
            label='film', static_space=solver.static_space, element_sizes=solver.element_sizes, **nothing))
        edges = [{**line, 'kind': 'outer_edge', 'area': math.pi * _DISK ** 2}]
        if current is not None:
            edges.append({**line, 'kind': 'hole', 'number': 1, 'quanta': current, 'area': math.pi * _POST ** 2})
        film = {'box': [*(middle - _DISK), *(middle + _DISK)], 'area': math.pi * _DISK ** 2}
        rows = [{'held': 'free', 'x': x, 'y': y} for x, y in middle + places]
        fresh.set_start('left', VortexStart('', '', {'title': 'flat', 'time': 1.0, 'film': film, 'edges': edges,
                                                     'vortices': rows}, middle + places,
                                            np.ones(len(places), dtype=np.int64), [4, 7], None), **where)
        fresh._place()
        return fresh
    top, body = laid(outline), laid(solid)
    checks.add_error('laid_radii', float(np.abs(np.array([radii[0] for _, _, radii, _ in top._rings]) / np.linalg.norm(
        offsets, axis=1) - 1.0).max()), 1e-12)
    axis = np.array([_MIDDLE, _MIDDLE])
    checks.add_error('laid_places', float(np.abs(body.positions - np.column_stack(
        [axis + offsets, np.full(2, _TOP)])).max()) / _DISK, 1e-6)
    checks.add('laid_current', (body.line_quanta * body.loops.axis_of_line(0)[1]).tolist() == [2],
               body.line_quanta.tolist())
    checks.add('laid_none', len(laid(solid, offsets[:0]).quanta) == len(laid(outline, offsets[:0])._rings) == 0)
    for name, words, solver, more in (
            ('outside', 'outside the face', outline, {'places': offsets * 2.1}),
            ('outside_3d', 'outside the face', solid, {'places': offsets * 2.1}),
            ('at_the_rim', 'from an edge of the face', solid, {'places': offsets * 1.99}),
            ('hole', 'the same size', outline, {'current': 1}),
            ('hole_3d', '1 hole(s)', solid, {'current': 1}),
            ('axis', 'not the middle', outline, {'axis_position': (0.0, 0.0)}),
            ('axis_3d', 'beside the face', solid, {'axis_position': (0.0, 0.0)}),
            ('face', 'no level face', solid, {'face_height': 0.5 * (_TOP + _GROUND)})):
        try:
            laid(solver, **more)
        except ValueError as error:
            checks.add(f'laid_{name}', words in str(error), str(error))
        else:
            checks.add(f'laid_{name}', False, 'accepted')


# ---- superfluid_film_3d_vortex_run ----
def _run_specs():
    """One vortex drifts into a pinning site: over the solid in time, over its outline for a duration."""
    ends, start, spot, turn = 1.3e-3, 0.5 * _DISK, 0.535 * _DISK, 20.0
    hold = {'radius': 0.1e-6, 'critical_velocity': 0.02}
    solid = _solid_model([
        _vortex(start), FeatureSpec('move', 'vortex_motion', [], {'friction': 0.2, 'samples': 4}),
        FeatureSpec('hold', 'pin_site', [], {'positions': [[
            _MIDDLE + spot * math.cos(math.radians(turn)), _MIDDLE + spot * math.sin(math.radians(turn)), _TOP]], **hold})])
    boxes = [GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': low, 'x1': radius, 'y1': high})
             for name, radius, low, high in (('disk', _DISK, _GROUND, _TOP), ('post', _POST, 0.0, _GROUND))]
    outline = _model('the same over an outline', _OUTLINE, boxes, [
        FeatureSpec('one', 'vortex', [], {'positions': [[start, _TOP]]}),
        FeatureSpec('move', 'vortex_motion', [], {'friction': 0.2, 'samples': 4, 'duration': ends}),
        FeatureSpec('hold', 'pin_site', [], {'positions': [[spot, _TOP]], 'angles': [turn], **hold})],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.1e-6), (2.6e-6, 2e-6), {}, 2)
    solid.meshes[0].dx = 0.4e-6
    solid.study, outline.study = StudySpec(TIME_DEPENDENT_STUDY, {'duration': ends}), StudySpec('stationary', {})
    lit = _solid_model([_vortex(0.1 * _DISK), FeatureSpec('move', 'vortex_motion', [], {'duration': 1e-9, 'samples': 1})])
    lit.meshes[0].dx, lit.study = 0.4e-6, StudySpec('stationary', {})
    away = f'sqrt((x - {_MIDDLE}) ** 2 + (y - {_MIDDLE}) ** 2)'
    for model, radius, height in ((outline, 'x', 'y'), (lit, away, 'z')):                                # light on top
        model.physics[0].features += [
            FeatureSpec('lamp', 'typed_optical_resonance', [], {
                'optical_frequency': 1.934e14, 'shift_per_thickness': -1e18, 'linewidth': 1e8,
                'light_profile': f'exp(-({radius} / (0.6 * um)) ** 2) * ({height} > {_TOP - 1e-9})'}),
            FeatureSpec('g0', 'optomechanical_coupling', [], {'typed_resonance': f'{_PHYSICS}.lamp'})]
    for model in (solid, outline, lit):
        model.physics[0].features = [own for own in model.physics[0].features
                                     if own.type not in ('vortex_splitting', 'resonance_table')]
    return {'solid': solid, 'outline': outline, 'lit': lit}


def _check_run(results_by_name):
    checks = SubChecks()
    solid, outline = (results_by_name[name].result(_PHYSICS, 'move') for name in ('solid', 'outline'))
    caught = [[(event['kind'], event['held_by']) for event in own['events']] for own in (solid, outline)]
    checks.add('caught', caught[0] == caught[1] == [('capture', 'site')], caught)
    checks.add_relative('time_of_capture', solid['events'][0]['time'], outline['events'][0]['time'], 1e-3)
    for name in ('friction_loss', 'capture_loss', 'pin_energy'):
        checks.add_relative(name, solid['series'][name][-1], outline['series'][name][-1], 1e-3)
    balance = np.asarray(solid['series']['energy_balance'])
    checks.add_error('balance', float(np.ptp(balance) / balance[0]), 1e-5)
    from .vortex_light_path import light_pull                                      # energies of the flow against the film
    for name, tolerance in (('outline', 3e-2), ('lit', 5e-2)):
        film = results_by_name[name].session.physics[_PHYSICS]
        pull = light_pull(film, film.typed_lights['lamp'], film.optomechanical_couplings[0])
        checks.add_relative(f'light_shift_{name}', results_by_name[name].result(_PHYSICS, 'move')['series'][
            'light_shift_g0'][0], float(pull @ (film.profile.thickness - film.vortices._rest_thickness)) / (
                2.0 * math.pi), tolerance)
    checks.add('no_warnings', not (solid['warnings'] or outline['warnings']), solid['warnings'] or outline['warnings'])
    return checks.result()


# ---- superfluid_film_3d_vortex_refusals (no runs) ----
def _check_refusals(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()

    def errors(*features, study=None, **settings):
        model = _solid_model(features, 'refusals', **settings)
        if study is not None:
            model.study = study
        return ' | '.join(issue.message for issue in validate(model) if issue.level == 'error')
    for name, text, features in (
            ('no_place', 'has no place', [FeatureSpec('one', 'vortex')]),
            ('no_hole', 'marks no hole', [FeatureSpec('current', 'persistent_current')]),
            ('corner_helium', 'along corners', [_vortex(0.0), FeatureSpec('corner', 'corner_helium')])):
        found = errors(*features)
        checks.add(name, text in found, found)
    found = errors(_vortex(0.0), study=StudySpec(TIME_DEPENDENT_STUDY, {'duration': 1e-6}))
    checks.add('in_time', 'Add a vortex_motion' in found, found)
    found = errors(_vortex(0.0), FeatureSpec('move', 'vortex_motion'), FeatureSpec('push', 'pressure_signal', ['disk'], {}),
                   study=StudySpec(TIME_DEPENDENT_STUDY, {'duration': 1e-6}))
    checks.add('waves_in_time', 'at rest' in found, found)
    found = errors(_vortex(0.0), FeatureSpec('move', 'vortex_motion'), FeatureSpec('warm', 'film_temperature'),
                   study=StudySpec(TIME_DEPENDENT_STUDY, {'duration': 1e-6}))
    checks.add('heat_in_time', 'nothing warms it' in found and 'heat_signal' not in found, found)
    found = errors(_vortex(0.0), FeatureSpec('move', 'vortex_motion', [], {'duration': 1e-6}),
                   FeatureSpec('traps', 'trap_table'), discretization='linear')
    checks.add('linear', found.count("'quadratic'") == 2, found)
    found = errors(_vortex(0.0), FeatureSpec('current', 'persistent_current', ['post']))
    checks.add('accepted', not found, found)
    return checks.result()


SURFACE_VORTEX_CASES = (
    SelfTestCase(
        'superfluid_film_3d_vortex_flow', 'Superfluid film (3D): flow of vortices and currents on curved solids',
        'A pair of opposite vortices on a sphere, one vortex on half a sphere with an edge, and one quantum through the hole and '
        'around the arm of a ring: speed, energy, angular momentum and drift against closed forms; two equal vortices on a '
        'closed film are refused. What a corner of flat facets adds to the speed of a vortex near it is in velocity_error.',
        no_runs, _check_flow),
    SelfTestCase(
        'superfluid_film_3d_vortex_sphere', 'Superfluid film (3D): splitting of waves on a sphere by vortices',
        'Opposite vortices at the ends of a tilted axis split the waves of degree 1 and 2 by the known frequency, the same for '
        'every order; axis of the waves, the solve with flow, and the opposite sign. A strong flow with one wave asked for, '
        'and the warning where too few waves at rest are compared. A trap_table is refused on '
        'this closed film before anything is solved.',
        no_runs, _check_sphere),
    SelfTestCase(
        'superfluid_film_3d_vortices', 'Superfluid film (3D): a vortex on a disk on a post',
        'A vortex halfway out on top splits the lowest waves as the same vortex spread over a ring in the axisymmetric '
        'type, both with the heat of the waves; '
        'angular momentum, drift against the conformal map of the film, tables, crests around and picture. Vortices '
        'of an earlier run on a flat disk laid onto both, and what is refused.',
        _disk_specs, _check_disk),
    SelfTestCase(
        'superfluid_film_3d_vortex_run', 'Superfluid film (3D): a vortex drifts into a pinning site in time',
        'Time-dependent run of a disk on a post, film at rest: a vortex with friction reaches a site, at the time and with the '
        'losses that the axisymmetric type finds; energy balance.',
        _run_specs, _check_run),
    SelfTestCase(
        'superfluid_film_3d_vortex_refusals', 'Superfluid film (3D): refused flows',
        'A vortex without a place, a current without a hole, helium in corners, linear elements under a '
        'vortex that moves or is trapped, and waves and heat in a run in time are refused; a complete set is accepted.',
        no_runs, _check_refusals),
)
