"""Self-tests of a superfluid film on a vibrating solid (wall_motion.py, coupling solid_superfluid_motion): bodies on springs
that carry all their helium along, elastic spheres in (r, z) with a crossing of film and solid, their losses and their pull on
light, and the same in 3D."""
# Body on springs k: a film much faster than the spring moves with it, eta = 0, phi = V . x, so
#   omega^2 = k / (m_solid + rho (d x area + volume of the holes)),
# whatever the shape, the mesh and rho_s. A film much slower follows only along the normal, with its normal fluid along the
# wall too: the added mass int [rho d w^2 + rho_n d |U_t|^2] dA.
# Continuation U + dw of the wall into a mouth (no layer above it): the same frequencies, eta - a dw, once the surface energy of
# dw alone, a stiffness of the order sigma that the model leaves out, is given to the spring.
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...core.constants import HBAR, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests import _ALPHA, _FRACTION, _RHO, _SIGMA, _TYPED

_FILM = 12e-9
_SIDES, _HOLE = (0.5e-6, 0.4e-6, 0.2e-6), (0.2e-6, 0.2e-6)       # box with a rectangular hole through its middle
_SLOW = 1e-4                    # frequency of the springs against that of the film


def _given_modes(mesh, function, count, inside=None):
    """wall_motion.SolidModes of displacements function(points (n, d)) -> (n, 3, count), at the nodes and edges of the
    elements `inside` (None: all)."""
    from .wall_motion import SolidModes
    corners = mesh.tets if hasattr(mesh, 'tets') else mesh.triangles
    of_element = mesh.element_edges
    middles = (mesh.edge_midpoints if hasattr(mesh, 'edge_midpoints') and getattr(mesh, 'curved', False)
               else mesh.points[mesh.edges].mean(axis=1))
    chosen = np.ones(len(corners), dtype=bool) if inside is None else inside
    entities = np.union1d(corners[chosen], mesh.n_points + of_element[chosen])
    return SolidModes('body', np.arange(1, count + 1), np.ones(count), np.ones(count), np.eye(count), entities,
                      function(np.concatenate([mesh.points, middles])[entities]), 2)


def _film_on(space, bulk, thickness=_FILM, layer=_FILM):
    """LinearFilm of a uniform film; layer: thickness of the helium above the mouths."""
    from .laws import VanDerWaals
    from .linear import LinearFilm
    mouths = space.free_surface
    film = LinearFilm(space, thickness=np.where(mouths, layer, thickness), density=_RHO, surface_tension=_SIGMA,
                      restoring=np.where(mouths, 0.0, VanDerWaals(_ALPHA).restoring(thickness)),
                      superfluid_density=np.where(mouths, _RHO, _FRACTION * _RHO))
    if bulk is not None:
        film.extend_potential(*bulk.coupling(space, _RHO))
    return film


def _springs(film, motion, mass, stiffness):
    """MovingWall of bodies with diagonal mass [kg] and spring constants [N/m]."""
    from .wall_motion import moving_wall
    sides = None if motion.bulk is None else (motion.bulk, *motion.bulk_shapes)
    return moving_wall(film, motion.shapes, np.diag(mass), np.diag(stiffness), bulk=sides)


def _check_body(checks, name, space, bulk, modes, helium, along_normal, potential):
    """Translations of a body: helium [kg] all of it (int rho |U|^2 dV) per mode; along_normal: mass the wall must carry even
    under a slow film; potential (n_phi, count): V . x at the grown dofs."""
    from .modes import solve_film_modes
    from .wall_motion import WallMotion
    motion, film, count = WallMotion(space, modes, bulk), _film_on(space, bulk), len(helium)
    wall = _springs(film, motion, helium, helium)
    flow = film.potential_stiffness @ potential
    checks.add_error(f'{name}_flow', float(np.abs(flow - wall.carried).max() / np.abs(flow).max()), 1e-9)
    checks.add_error(f'{name}_force', float(np.abs(wall.lifted).max() / _SIGMA), 1e-9)
    total = potential.T @ wall.carried + wall.added_mass
    checks.add_error(f'{name}_helium', float(np.abs(total - np.diag(helium)).max() / helium.max()), 1e-6)
    checks.add_error(f'{name}_slow_film', float(np.abs(wall.added_mass.diagonal() / along_normal - 1.0).max()), 1e-6)
    lowest = solve_film_modes(film, 0.0, 1).modes[0].omega.real
    springs = helium * (_SLOW * lowest * np.arange(1.0, count + 1.0)) ** 2
    film.add_wall_motion(_springs(film, motion, helium, springs))
    expected = np.sqrt(springs / (2.0 * helium))
    found = solve_film_modes(film, float(expected[0]) / (2.0 * math.pi), count).modes
    checks.add_error(f'{name}_frequency', float(np.abs(np.array([mode.omega.real for mode in found]) / expected - 1.0).max()),
                     1e-6)
    checks.add_error(f'{name}_no_wave', max(float(np.abs(mode.eta).max()) for mode in found), 1e-6)
    checks.add_error(f'{name}_solid_share', max(abs(mode.solid_share - 0.75) for mode in found), 1e-6)   # its elastic half too
    checks.add_error(f'{name}_equipartition', max(mode.equipartition_error for mode in found), 1e-7)


def _grown(space, bulk, function):
    """function(points) at the dofs of the film, then at the interior ones of the volume."""
    values = function(space.dof_points)
    result = np.empty((space.n_dofs + int(bulk.split(space)[1].sum()),) + values.shape[1:])
    result[:space.n_dofs], result[bulk.grown_dofs(space)] = values, function(bulk.dof_points)
    return result


def _translations(points):
    return np.broadcast_to(np.eye(3), (len(points), 3, 3))


def _ball(cells, radius):
    """(mesh, film space) of a curved ball coated all over."""
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .space_surface import surface_film_space
    mesh = curved_mesh(ball_mesh(cells, radius), [sphere_surface(radius)])
    return mesh, surface_film_space(mesh, np.flatnonzero(mesh.face_elements[:, 1] < 0), np.ones(mesh.n_elements, dtype=bool))


def _check_ripple(checks, mesh, space, radius):
    """Sphere whose wall moves by w Y n + u grad_Omega Y, Y = P_2 (w, u alone): Y^T B, Y^T C and the added mass of the header of
    superfluid_vibrating_sphere, here with a film of 0.3 R so that the term d^2 counts (15 % of B). The curvature of the mesh
    sets the error of Y^T C: 0.076, 0.036, 0.020, 0.0092 at 4, 6, 8, 12 cells, order 2."""
    from .wall_motion import WallMotion
    thickness = 0.3 * radius

    def harmonic(points):
        return (3.0 * points[:, 2] ** 2 - (points ** 2).sum(axis=1)) / (2.0 * radius ** 2)

    def ripples(points):
        value, normal = harmonic(points)[:, None], points / radius
        slope = points * np.array([-1.0, -1.0, 2.0]) / radius                      # R grad Y
        return np.stack([value * normal, slope - 2.0 * value * normal], axis=2)
    film = _film_on(space, None, thickness)
    wall = _springs(film, WallMotion(space, _given_modes(mesh, ripples, 2)), np.zeros(2), np.ones(2))
    wave, area = harmonic(space.dof_points), 4.0 * math.pi * radius ** 2 / 5.0
    stretch, tilt = np.array([2.0, -6.0]) / radius, np.array([1.0, -1.0]) / radius
    carried = area * _RHO * thickness * (stretch + 6.0 / radius * (_FRACTION * np.array([0.0, 1.0]) + 0.5 * thickness * tilt))
    lifted = area * _SIGMA * (6.0 * tilt - stretch) / radius
    added = area * _RHO * thickness * np.diag([1.0, 6.0 * (1.0 - _FRACTION)])
    checks.add_error('ripple_flow', float(np.abs(wave @ wall.carried / carried - 1.0).max()), 1e-2)
    checks.add_error('ripple_force', float(np.abs(wave @ wall.lifted - lifted).max() / np.abs(lifted).max()), 1e-2)
    checks.add_error('ripple_mass', float(np.abs(wall.added_mass - added).max() / added.max()), 1e-2)


def _turns(points):
    """Rotations e_c x r about the axes of the drawing."""
    return np.stack([np.cross(axis, points) for axis in np.eye(3)], axis=2)


def _check_rigid(results_by_name):
    from ...fem.mesh3d import structured_box_mesh
    from .space_surface import surface_film_space
    from .volume import BulkPotential
    from .wall_motion import WallMotion
    checks, radius = SubChecks(), 0.3e-6
    mesh, space = _ball(4, radius)
    helium = _RHO * _FILM * space.area
    normal = _RHO * _FILM * np.array([space.integral(space.normals[..., c] ** 2) for c in range(3)])
    _check_body(checks, 'sphere', space, None, _given_modes(mesh, _translations, 3), np.full(3, helium),
                normal + (1.0 - _FRACTION) * (helium - normal), space.dof_points)
    _check_ripple(checks, *_ball(12, radius), radius)

    # box, sharp edges, a hole through it full of helium
    axes = [np.array([0.0, 0.5 * (side - hole), 0.5 * side, 0.5 * (side + hole), side])
            for side, hole in zip(_SIDES, _HOLE)]
    mesh = structured_box_mesh(*axes, np.linspace(0.0, _SIDES[2], 3))
    filled = (np.abs(mesh.centroids()[:, :2] - 0.5 * np.array(_SIDES[:2])) < 0.5 * np.array(_HOLE)).all(axis=1)
    space = surface_film_space(mesh, np.flatnonzero(mesh.face_elements[:, 1] < 0), ~filled, filled_elements=filled)
    bulk = BulkPotential(mesh, filled, 2)
    areas = 2.0 * np.array([_SIDES[1] * _SIDES[2], _SIDES[0] * _SIDES[2], _SIDES[0] * _SIDES[1]])
    mouths = 2.0 * _HOLE[0] * _HOLE[1]                       # the layer above them has no normal fluid
    beside = areas.sum() - areas - mouths * np.array([1.0, 1.0, 0.0])
    _check_body(checks, 'box', space, bulk, _given_modes(mesh, _translations, 3, ~filled),
                np.full(3, _RHO * (_FILM * areas.sum() + _HOLE[0] * _HOLE[1] * _SIDES[2])),
                _RHO * _FILM * (areas + (1.0 - _FRACTION) * beside), _grown(space, bulk, lambda points: points))
    turning = _springs(_film_on(space, bulk), WallMotion(space, _given_modes(mesh, _turns, 3, ~filled), bulk),
                       np.ones(3), np.ones(3))               # the surface turns along: no force, edges and mouths included
    checks.add_error('box_turning', float(np.abs(turning.lifted).max() / (_SIGMA * _SIDES[0])), 1e-9)
    checks.add_error('box_turning_volume', float(np.abs(turning.carried.sum(axis=0)).max() / np.abs(turning.carried).max()),
                     1e-9)
    return checks.result()


# ---- superfluid_wall_motion_plate (no runs): outline of a plate with a filled hole, films on both faces and the rim: moved
# along the axis (order 0) and across it (order 1: U_r = 1, U_phi = -1, twice the mass in the turning wave); a plate that
# bends, with two continuations into the mouths
_PLATE, _BORE, _HEIGHT = 0.4e-6, 0.1e-6, 0.15e-6


def _plate(order):
    """(mesh, hole, film space, BulkPotential) of the coated plate."""
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .space_curve import outline_film_space
    from .volume import BulkPotential
    mesh = _rectangle_mesh(np.concatenate([np.linspace(0.0, _BORE, 4), np.linspace(_BORE, _PLATE, 7)[1:]]),
                           np.linspace(0.0, _HEIGHT, 4))
    hole = mesh.centroids()[:, 0] < _BORE
    outer = (mesh.edge_elements[:, 1] < 0) & (mesh.points[mesh.edges][:, :, 0] > 0.0).any(axis=1)
    space = outline_film_space(mesh, np.flatnonzero(outer), ~hole, azimuthal_order=order, filled_elements=hole)
    return mesh, hole, space, BulkPotential(mesh, hole, 2, order, axis_x=0.0)


def _check_plate(results_by_name):
    from .modes import solve_film_modes
    from .wall_motion import WallMotion
    checks = SubChecks()
    faces, rim = 2.0 * math.pi * _PLATE ** 2, 2.0 * math.pi * _PLATE * _HEIGHT          # both faces with the mouths
    coated = faces - 2.0 * math.pi * _BORE ** 2
    helium = _RHO * (_FILM * (faces + rim) + math.pi * _BORE ** 2 * _HEIGHT)
    cases = {
        0: ((0.0, 1.0, 0.0), helium, _RHO * _FILM * (faces + (1.0 - _FRACTION) * rim), lambda points: points[:, 1:]),
        1: ((1.0, 0.0, -1.0), 2.0 * helium,                                           # |(1, -j)|^2 = 2; rim: half normal
            _RHO * _FILM * (rim + (1.0 - _FRACTION) * (2.0 * coated + rim)), lambda points: points[:, :1])}
    for order, (motion, mass, along_normal, potential) in cases.items():
        mesh, hole, space, bulk = _plate(order)

        def moved(points, motion=motion):
            return np.broadcast_to(np.array(motion)[:, None], (len(points), 3, 1))
        _check_body(checks, f'order_{order}', space, bulk, _given_modes(mesh, moved, 1, ~hole), np.array([mass]),
                    np.array([along_normal]), _grown(space, bulk, potential))
        lifting = WallMotion(space, _given_modes(mesh, moved, 1, ~hole), bulk).wall(_film_on(space, bulk), (0.0, 9.81))
        checks.add_relative(f'order_{order}_weight', 1.0 + lifting.lifted.sum() / (_RHO * 9.81 * (faces + rim)),
                            2.0 - order, 1e-9)               # a wall that rises lifts all the helium on it

    # tilted about a line through the plate (order 1): u = e x (r - r0)
    def tilted(points):
        r, z = points[:, 0], points[:, 1] - 0.5 * _HEIGHT
        return np.stack([z, -r, -z], axis=1)[:, :, None]
    wall = _springs(_film_on(space, bulk), WallMotion(space, _given_modes(mesh, tilted, 1, ~hole), bulk), [1.0], [1.0])
    checks.add_error('tilted_force', float(np.abs(wall.lifted[~space.held]).max() / (_SIGMA * _PLATE)), 1e-9)

    # bending: harmonic continuation (level, as the rim) against the shape itself in the mouths, spring near a film wave
    mesh, hole, space, bulk = _plate(0)

    def bent(points):
        shape = np.zeros((len(points), 3, 1))
        shape[:, 1, 0] = 1.0 - 2.0 * (points[:, 0] / _PLATE) ** 2
        return shape
    near = solve_film_modes(_film_on(space, bulk, layer=0.0), 0.0, 2).modes[1].omega.real
    # surface energy sigma int |grad w|^2 of the bent mouths themselves, which the model leaves out of the solid's stiffness
    left_out = 16.0 * math.pi * _SIGMA * (_BORE / _PLATE) ** 4
    found = {}
    for name, inside, extra in (('level', ~hole, 0.0), ('bent', None, left_out)):
        film, motion = _film_on(space, bulk, layer=0.0), WallMotion(space, _given_modes(mesh, bent, 1, inside), bulk)
        film.add_wall_motion(_springs(film, motion, np.array([helium]), np.array([helium * near ** 2 + extra])))
        found[name] = (motion.shapes[:, 1, 0], solve_film_modes(film, near / (2.0 * math.pi), 3).modes)
    (level, first), (own, second) = found['level'], found['bent']
    checks.add_bound('continuations_differ', float(np.abs(level - own).max()), 0.05, at_least=True)
    checks.add_error('continuation_frequency', max(abs(a.omega / b.omega - 1.0) for a, b in zip(first, second)), 1e-9)
    checks.add_bound('coupled', max(mode.solid_share for mode in first), 0.01, at_least=True)
    worst, outward = 0.0, np.sign(space.dof_points[:, 1] - 0.5 * _HEIGHT)
    for a, b in zip(first, second):                          # the height in space is the same wave
        waves = [mode.eta + mode.extra['solid'][0] * outward * shape for mode, shape in ((a, level), (b, own))]
        crest = int(np.argmax(np.abs(waves[0])))
        worst = max(worst, float(np.abs(waves[1] / waves[1][crest] - waves[0] / waves[0][crest]).max()))
    checks.add_error('continuation_height', worst, 1e-7)
    return checks.result()


# ---- superfluid_vibrating_sphere: a free elastic sphere of radius R coated all over, through the whole model. Its bare modes in
# closed form (Lamb): u = grad(a j_l(p r) Y) + curl curl (r b j_l(q r) Y), p, q = W / c_L, W / c_T, no traction at R. With the
# radial amplitude w Y and the tangential one u grad_Omega Y there, N = l (l + 1), S = R^2 int Y^2 dOmega and a uniform film,
#   div_s U = (2 w - N u) / R, beta = (w - u) / R, S : grad_s U = div_s U / R,
#   L = S rho_s d N / R^2, M = rho S, A = S (rho f + sigma (l - 1) (l + 2) / R^2), C = S sigma (N (w - u) / R^2 - div_s U / R),
#   B = S (rho d div_s U + rho_s d N u / R + rho d^2 N (w - u) / (2 R^2)), Ma = 1 + S d (rho w^2 + (rho - rho_s) N u^2),
# phi gone: [[A, C], [C, W^2]] x = omega^2 [[M^2, M B], [M B, B^2]] / L x + omega^2 diag(0, Ma) x. l = 0: no flow, eta = -B a / M.
# Young's modulus is chosen so that the mode l = 2 meets the film wave l = 2 (they split by 2 g / omega ~ sqrt(mass of helium /
# mass of sphere)); the breathing mode l = 0 is then 1.68 x faster and only shifts.
_R, _SPHERE_FILM, _SPHERE_RHO, _POISSON = 2e-6, 10e-9, 2200.0, 0.25
_SPHERE_TABLE, _SOLID, _WAVES = 'modes', 'solid', 'film'


def _lamb(degree, near):
    """(W R / c_T, w, u at R for unit modal mass and Y with int Y^2 dOmega = 4 pi / (2 l + 1), density 1, R = 1) of the mode of
    the free sphere next to `near`."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import spherical_jn
    ratio = math.sqrt((1.0 - 2.0 * _POISSON) / (2.0 - 2.0 * _POISSON))              # c_T / c_L
    number = degree * (degree + 1)

    def waves(q, r):
        """Columns a, b: [u_r, u_t, sigma_rr / mu, sigma_rt / mu]; f'' from the Bessel equation."""
        rows = []
        for k, shear in ((ratio * q, False), (q, True)):
            f, slope = spherical_jn(degree, k * r), k * spherical_jn(degree, k * r, derivative=True)
            bend = -2.0 * slope / r - (k ** 2 - number / r ** 2) * f
            if shear:
                radial, across = number * f / r, f / r + slope
                radial_r, across_r = number * (slope / r - f / r ** 2), slope / r - f / r ** 2 + bend
                volume = 0.0
            else:
                radial, across, radial_r, across_r, volume = slope, f / r, bend, slope / r - f / r ** 2, -k ** 2 * f
            rows.append([radial, across, (1.0 / ratio ** 2 - 2.0) * volume + 2.0 * radial_r,
                         across_r - across / r + radial / r])
        return np.array(rows).T

    def free(q):
        stress = waves(q, 1.0)[2:]
        return stress[0, 0] if degree == 0 else np.linalg.det(stress)
    q = brentq(free, 0.95 * near, 1.05 * near, xtol=1e-14)
    stress = waves(q, 1.0)[2:]
    mix = np.array([1.0, 0.0]) if degree == 0 else np.array([-stress[0, 1], stress[0, 0]])

    def density(r):
        radial, across = waves(q, r)[:2] @ mix
        return (radial ** 2 + number * across ** 2) * r ** 2
    mass = quad(density, 1e-9, 1.0, epsrel=1e-12)[0] * 4.0 * math.pi / (2 * degree + 1)
    w, u = waves(q, 1.0)[:2] @ mix / math.sqrt(mass)
    return q, w, (u if degree else 0.0)


def _film_wave(radius=_R):
    """[rad/s] of the film wave l = 2 of the sphere at rest."""
    restoring = 3.0 * _ALPHA / _SPHERE_FILM ** 4 + 4.0 * _SIGMA / (_RHO * radius ** 2)
    return math.sqrt(_FRACTION * _SPHERE_FILM * 6.0 / radius ** 2 * restoring)


def _youngs_modulus(radius=_R):
    q, _, _ = _lamb(2, 2.64)
    return 2.0 * (1.0 + _POISSON) * _SPHERE_RHO * (_film_wave(radius) * radius / q) ** 2


def _bare(degree, radius=_R):
    """[rad/s] of the sphere without helium, l = 0 or 2."""
    return _film_wave(radius) * _lamb(degree, {0: 4.44, 2: 2.64}[degree])[0] / _lamb(2, 2.64)[0]


def _coefficients_of(degree, radius=_R):
    """The numbers of the header for one Y: area S, S^-1 of A, C, L (surface, pull, flow), B = B_f + B_s (flowing, stretched),
    radial w and tangential u for unit modal mass, Ma (mass), W^2 (square)."""
    _, w, u = _lamb(degree, {0: 4.44, 2: 2.64}[degree])
    w, u = (value / math.sqrt(_SPHERE_RHO * radius ** 3) for value in (w, u))
    number, area, d = degree * (degree + 1), 4.0 * math.pi * radius ** 2 / (2 * degree + 1), _SPHERE_FILM
    stretch = (2.0 * w - number * u) / radius
    return SimpleNamespace(
        w=w, area=area, square=_bare(degree, radius) ** 2, per_square=number / radius ** 2,
        surface=3.0 * _RHO * _ALPHA / d ** 4 + _SIGMA * (degree - 1) * (degree + 2) / radius ** 2,
        pull=_SIGMA * (number * (w - u) / radius - stretch) / radius, flow=_FRACTION * _RHO * d * number / radius ** 2,
        flowing=_FRACTION * _RHO * d * number * u / radius,
        stretched=_RHO * d * (stretch + 0.5 * d * number * (w - u) / radius ** 2),
        mass=1.0 + area * _RHO * d * (w ** 2 + (1.0 - _FRACTION) * number * u ** 2))


def _joint(degree, radius=_R):
    """(omega, solid_share, (eta, a) by columns for unit x^T M x) of the header, slowest first."""
    import scipy.linalg
    given = _coefficients_of(degree, radius)
    area, carried = given.area, given.area * (given.flowing + given.stretched)
    stiffness = np.array([[area * given.surface, area * given.pull], [area * given.pull, given.square]])
    if degree == 0:
        follow = np.array([[-carried / (_RHO * area)], [1.0]])
        stiffness, inertia = follow.T @ stiffness @ follow, np.array([[given.mass]])
    else:
        flow = np.array([_RHO * area, carried])
        inertia = np.outer(flow, flow) / (area * given.flow) + np.diag([0.0, given.mass])
    squares, vectors = scipy.linalg.eigh(stiffness, inertia)
    own = vectors[-1] ** 2 * (given.square + squares) / (2.0 * squares)              # x^T K x = omega^2 with unit x^T M x
    return np.sqrt(squares), own, vectors


def _sphere_model(degree, count, dimensions, order=0, spheres=1):
    """Coated free spheres above each other, or the octant of one with three mirror planes; `count` modes nearest the
    bare one of degree l; order: around the axis."""
    target = _bare(degree) / (2.0 * math.pi)
    flat = dimensions == 2
    side = 1.3 * _R
    film = {**_TYPED, 'mean_thickness': _SPHERE_FILM, 'target_frequency': target}
    solid = {'target_frequency': 1.0001 * target, 'discretization': 'quadratic'}
    features = [FeatureSpec(_SPHERE_TABLE, 'resonance_table')]
    if flat:
        solid.update(geometry='axisymmetric', azimuthal_order=order)
        film['azimuthal_order'] = order
        domain = DomainSpec(size_x=side, size_y=2.0 * side * spheres)
        shapes = [GeometrySpec(f'sphere{place or ""}', 'circle', {'cx': 0.0, 'cy': (2.0 * place + 1.0) * side, 'r': _R})
                  for place in range(spheres)]
        mesh = MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='uniform', dx=_R / 8.0)
    else:
        domain = DomainSpec(size_x=side, size_y=side, size_z=side)
        shapes = [GeometrySpec('sphere', 'sphere', {'cx': 0.0, 'cy': 0.0, 'cz': 0.0, 'r': _R})]
        mesh = MeshSpec(name='elements', kind=TETRAHEDRON_MESH, mode='uniform', dx=_R / 3.0, mesher='gmsh', geometry_order=2)
        features.append(FeatureSpec('planes', 'symmetry', ['x_lo', 'y_lo', 'z_lo']))
    shown = [FeatureSpec('along', 'film_profile')] if flat else [FeatureSpec('surface', 'film_surface'),
                                                                 FeatureSpec('moving', 'mode_shapes')]
    names = [shape.name for shape in shapes]
    return ModelSpec(
        title='Self-test: sphere vibrating under its superfluid film', domain=domain, geometry=shapes,
        materials=[MaterialSpec('gel', properties={'youngs_modulus': _youngs_modulus(), 'poisson_ratio': _POISSON,
                                                   'rho': _SPHERE_RHO}, selection=names)],
        physics=[PhysicsSpec(_WAVES, 'superfluid_film_axisymmetric' if flat else 'superfluid_film_3d', settings=film,
                             features=[FeatureSpec('coating', 'film', names, {'alpha_vdw': _ALPHA}),
                                       FeatureSpec(_SPHERE_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table'), *shown]),
                 PhysicsSpec(_SOLID, 'solid_mechanics' if flat else 'solid_mechanics_3d', settings=solid, features=features)],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[mesh], solver_defaults=cpu_defaults(),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}))


def _rows(results, physics):
    """{column: values} of the resonance table of a physics, by frequency."""
    table = results.result(physics, _SPHERE_TABLE)
    rows = np.array(table['rows'], dtype=np.float64).reshape(-1, len(table['columns']))
    return dict(zip(table['columns'], rows[np.argsort(rows[:, table['columns'].index('frequency')])].T))


def _add_sphere(checks, name, results, degree, copies, tolerance):
    """The film's table against _joint, each mode `copies` times; tolerance [splitting or, l = 0, shift]."""
    omega, share, _ = _joint(degree)
    expected, bare = np.repeat(omega, copies) / (2.0 * math.pi), _bare(degree) / (2.0 * math.pi)
    scale = float(np.ptp(expected)) if degree else abs(float(expected[0]) - bare)
    rows, solid = _rows(results, _WAVES), _rows(results, _SOLID)
    checks.add(f'{name}_count', len(rows['frequency']) == len(expected), len(rows['frequency']))
    if len(rows['frequency']) != len(expected):
        return
    numerical = float(solid['frequency'][np.argmin(np.abs(solid['frequency'] - bare))])
    checks.add_error(f'{name}_solid', abs(numerical / bare - 1.0), 0.1 * scale / bare, found=numerical, expected=bare)
    if degree:
        checks.add_error(f'{name}_frequency', float(np.abs(rows['frequency'] - expected).max()) / scale, tolerance,
                         found=rows['frequency'].tolist(), expected=expected.tolist())
        checks.add_error(f'{name}_share', float(np.abs(rows['solid_share'] - np.repeat(share, copies)).max()), tolerance,
                         found=rows['solid_share'].tolist(), expected=share.tolist())
    else:
        checks.add_error(f'{name}_shift', abs(float(rows['shift_from_solid'][0]) / (float(expected[0]) - bare) - 1.0),
                         tolerance, found=rows['shift_from_solid'].tolist(), expected=float(expected[0]) - bare)
        checks.add_error(f'{name}_share', abs(float(rows['solid_share'][0]) - float(share[0])), 1e-5)
    checks.add_error(f'{name}_equipartition', float(rows['equipartition_error'].max()), 1e-7)
    if copies > 1:                             # equal modes of the bare solid share the motion
        return
    # one mode of the bare solid (amplitude a for unit modal mass): solid_share m_eff f^2 = a^2 (f^2 + f_0^2) / 2
    modes = results.session.physics[_WAVES].wall_motion.modes
    own = rows['solid_mode'].astype(np.int64) - 1
    moved = modes.largest[own] * np.sqrt(2.0 * rows['solid_share'] * rows['effective_mass']
                                         / (1.0 + (modes.frequencies[own] / rows['frequency']) ** 2))
    checks.add_error(f'{name}_displacement', float(np.abs(rows['solid_displacement'] / moved - 1.0).max()), 1e-3,
                     found=rows['solid_displacement'].tolist(), expected=moved.tolist())


# Run 'filled': a stiff plate with a hole full of helium on a soft light ring that stands on a fixed floor, slow against the
# waves: all helium goes along, omega / omega_bare = (1 + helium / plate)^(-1/2). Linear triangles in the solid. 'filled_3d': a
# quarter of a square plate with a square hole on a soft post, cubes of 0.1 um cut into tetrahedra.
_FOOT, _STAND, _SPRING = (0.3e-6, 0.35e-6), 0.1e-6, 6.0                      # radii and height of the ring [m], modulus [Pa]
_CUBE, _SQUARE = 0.1e-6, (0.4e-6, 0.1e-6, 0.2e-6)                            # half sides of plate and hole, height


def _plate_masses():
    """(plate, helium) [kg]; no film where the ring touches the plate; mean_thickness x area without the mouths holds all the
    helium outside the hole (sub_structure_conventions.md)."""
    hole, foot = math.pi * _BORE ** 2, math.pi * (_FOOT[1] ** 2 - _FOOT[0] ** 2)
    faces = 2.0 * (math.pi * _PLATE ** 2 - hole) - foot + 2.0 * math.pi * _PLATE * _HEIGHT
    return _SPHERE_RHO * (math.pi * _PLATE ** 2 - hole) * _HEIGHT, _RHO * (_FILM * faces + hole * _HEIGHT)


def _plate_model():
    stiffness = _SPRING * math.pi * (_FOOT[1] ** 2 - _FOOT[0] ** 2) / _STAND
    target = math.sqrt(stiffness / _plate_masses()[0]) / (2.0 * math.pi)
    top = _STAND + _HEIGHT
    return ModelSpec(
        title='Self-test: plate with a filled hole on a soft ring',
        domain=DomainSpec(size_x=1.25 * _PLATE, size_y=1.4 * top),
        geometry=[GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': _STAND, 'x1': _PLATE, 'y1': top}),
                  GeometrySpec('hole', 'rectangle', {'x0': 0.0, 'y0': _STAND, 'x1': _BORE, 'y1': top}),
                  GeometrySpec('ring', 'rectangle', {'x0': _FOOT[0], 'y0': 0.0, 'x1': _FOOT[1], 'y1': _STAND})],
        materials=[MaterialSpec('stiff', properties={'youngs_modulus': 1e9, 'poisson_ratio': 0.0, 'rho': _SPHERE_RHO},
                                selection=['plate']),
                   MaterialSpec('soft', properties={'youngs_modulus': _SPRING, 'poisson_ratio': 0.0, 'rho': 1.0},
                                selection=['ring']),
                   MaterialSpec('vacuum', selection=['hole'])],
        physics=[PhysicsSpec(_WAVES, 'superfluid_film_axisymmetric',
                             settings={**_TYPED, 'gravity': 9.81, 'superfluid_fraction': 1.0, 'mean_thickness': _FILM,
                                       'target_frequency': target},
                             features=[FeatureSpec('coating', 'film', ['plate'], {'alpha_vdw': _ALPHA}),
                                       FeatureSpec('full', 'filled_volume', ['hole']),
                                       FeatureSpec(_SPHERE_TABLE, 'resonance_table')]),
                 PhysicsSpec(_SOLID, 'solid_mechanics', settings={'geometry': 'axisymmetric', 'target_frequency': target,
                                                              'discretization': 'linear'},
                             features=[FeatureSpec('floor', 'fixed', ['y_lo']), FeatureSpec(_SPHERE_TABLE, 'resonance_table')])],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='uniform', dx=_BORE / 3.0)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}))


def _square_masses():
    """(plate, helium) [kg] of the whole plate of filled_3d."""
    side, hole, height = _SQUARE
    open_faces = 2.0 * (side ** 2 - hole ** 2) - _CUBE ** 2 + 2.0 * side * height
    return (4.0 * _SPHERE_RHO * (side ** 2 - hole ** 2) * height,
            4.0 * _RHO * (_FILM * open_faces + hole ** 2 * height))


def _square_model():
    side, hole, height = _SQUARE
    target = math.sqrt(4.0 * _SPRING * _CUBE ** 2 / _CUBE / _square_masses()[0]) / (2.0 * math.pi)

    def box(name, low, high):
        return GeometrySpec(name, 'box', dict(zip(('x0', 'y0', 'z0', 'x1', 'y1', 'z1'), (*low, *high))))
    return ModelSpec(
        title='Self-test: square plate with a filled hole on a soft post (3D)',
        domain=DomainSpec(size_x=side + _CUBE, size_y=side + _CUBE, size_z=height + 2.0 * _CUBE),
        geometry=[box('plate', (0.0, 0.0, _CUBE), (side, side, _CUBE + height)),
                  box('hole', (0.0, 0.0, _CUBE), (hole, hole, _CUBE + height)),
                  box('post', (2.0 * _CUBE, 2.0 * _CUBE, 0.0), (3.0 * _CUBE, 3.0 * _CUBE, _CUBE))],
        materials=[MaterialSpec('stiff', properties={'youngs_modulus': 1e9, 'poisson_ratio': 0.0, 'rho': _SPHERE_RHO},
                                selection=['plate']),
                   MaterialSpec('soft', properties={'youngs_modulus': _SPRING, 'poisson_ratio': 0.0, 'rho': 1.0},
                                selection=['post']),
                   MaterialSpec('vacuum', selection=['hole'])],
        physics=[PhysicsSpec(_WAVES, 'superfluid_film_3d',
                             settings={**_TYPED, 'superfluid_fraction': 1.0, 'mean_thickness': _FILM, 'target_frequency': target},
                             features=[FeatureSpec('coating', 'film', ['plate'], {'alpha_vdw': _ALPHA}),
                                       FeatureSpec('full', 'filled_volume', ['hole']),
                                       FeatureSpec(_SPHERE_TABLE, 'resonance_table')]),
                 PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings={'target_frequency': target, 'discretization': 'linear'},
                             features=[FeatureSpec('floor', 'fixed', ['z_lo']),
                                       FeatureSpec('planes', 'symmetry', ['x_lo', 'y_lo']),
                                       FeatureSpec(_SPHERE_TABLE, 'resonance_table')])],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[MeshSpec(name='elements', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CUBE, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}))


def _add_plate(checks, name, results, plate, helium):
    rows = _rows(results, _WAVES)
    found = float(rows['shift_from_solid'][0] / (rows['frequency'][0] - rows['shift_from_solid'][0]))
    checks.add_relative(f'{name}_shift', found, (1.0 + helium / plate) ** -0.5 - 1.0, 1e-2)
    checks.add_relative(f'{name}_mass', float(rows['effective_mass'][0]), plate + helium, 1e-2)


def _check_mouths(checks, results):
    """The free surfaces of the hole, as the light sees them, move with the plate: up on top, down below; coated faces
    are left to the solid."""
    from .optomechanics import _mouth_motion
    solver = results.session.physics[_WAVES]
    space, mode = solver.static_space, solver.eigen_solve.modes[0]
    samples = SimpleNamespace(facets=space.element_entities, reference=space.reference_points, weights=space.weights,
                              normals=space.normals)
    height = space.points[..., 1] - (_STAND + 0.5 * _HEIGHT)
    expected = np.where(space.free_surface[:, None], np.sign(height), 0.0)
    moved = _mouth_motion(solver, samples, [mode])[0]
    checks.add_error('mouths_move', min(float(np.abs(moved - sign * expected).max()) for sign in (1.0, -1.0)), 1e-2)


def _check_notes(checks, name, results, floats):
    """What the log says of a solid whose modes may miss one: free motions, a target far from that of the film."""
    physics = results.session.physics
    film = physics[_WAVES]
    here = ' '.join(text for _, text in film.join_modes(physics))
    film.target_frequency *= 3.0
    far = ' '.join(text for level, text in film.join_modes(physics) if level == 'warning')
    checks.add(f'{name}_note_recoil', ('recoil' in here) == floats and 'would be missing' not in here, here)
    checks.add(f'{name}_note_target', 'would be missing' in far, far)


def _check_compression(checks):
    """omega l / c1 of a hole of 1 um: 0.5 warns for a mode of the solid only, 1.2 is refused."""
    from .wall_motion import compression_texts
    solver = SimpleNamespace(label='film', profile=SimpleNamespace(maximum=1e-8), corner_helium=lambda: None,
                             filled=SimpleNamespace(names=['hole'], extents=[1e-6]))
    speed, texts = 238.0, {}
    for ratio, share in ((0.5, 0.6), (0.5, 0.0), (0.2, 0.6), (1.2, 0.6)):
        mode = SimpleNamespace(omega=complex(ratio * speed / 1e-6), frequency=1e8, solid_share=share)
        try:
            texts[ratio, share] = ' '.join(compression_texts(solver, [mode], speed))
        except ValueError as error:
            texts[ratio, share] = f'refused: {error}'
    checks.add('compression_warning', "helium in 'hole'" in texts[0.5, 0.6] and not texts[0.5, 0.0] and not texts[0.2, 0.6]
               and texts[1.2, 0.6].startswith('refused'), list(texts.values()))


def _sphere_specs():
    return {'filled': _plate_model(), 'crossing': _sphere_model(2, 2, 2), 'breathing': _sphere_model(0, 1, 2)}


def _check_sphere(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    _add_sphere(checks, 'crossing', results_by_name['crossing'], 2, 1, 1e-2)
    _add_sphere(checks, 'breathing', results_by_name['breathing'], 0, 1, 1e-2)
    _add_plate(checks, 'filled', results_by_name['filled'], *_plate_masses())
    _check_compression(checks)
    _check_mouths(checks, results_by_name['filled'])
    for name, floats in (('filled', False), ('crossing', True)):
        _check_notes(checks, name, results_by_name[name], floats)
    changes = {'accepted': ('', lambda film, solid, spec: None),
               'order': ('azimuthal_order is 0', lambda film, solid, spec: film.settings.update(azimuthal_order=1)),
               'target': ('above 0', lambda film, solid, spec: film.settings.update(target_frequency=0.0)),
               'drive': ('not known on a vibrating solid', lambda film, solid, spec: film.features.append(
                   FeatureSpec('blow', 'pressure_drive', ['sphere']))),
               'damped_hole': ('not for the helium in full holes', lambda film, solid, spec: (
                   film.settings.update(hole_filling='automatic'), film.features.append(FeatureSpec('loss', 'linear_damping')))),
               'light': ('on both', lambda film, solid, spec: setattr(spec.study, 'type', QUANTUM_NOISE_STUDY)),
               'geometry': ("geometry 'axisymmetric'", lambda film, solid, spec: solid.settings.update(geometry='planar')),
               'second_film': ('would count twice', lambda film, solid, spec: (
                   spec.physics.append(replace(film, name='other')),
                   spec.couplings.append(CouplingSpec('ride_too', 'solid_superfluid_motion', _SOLID, 'other')))),
               'alone': ('must solve both', lambda film, solid, spec: setattr(spec.study, 'solved_physics', [_WAVES]))}
    for name, (text, change) in changes.items():
        spec = _sphere_model(2, 2, 2)
        change(*spec.physics, spec)
        errors = ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')
        checks.add(f'validation_{name}', text in errors if text else not errors, errors)
    spec = _sphere_model(2, 2, 2)
    spec.physics[1].features.append(FeatureSpec('friction', 'thermoelastic_damping'))
    said = ' | '.join(issue.message for issue in validate(spec) if issue.level == 'warning')
    checks.add('validation_outside_damping', 'too high' in said, said)
    return checks.result()


# ---- superfluid_vibrating_sphere_losses: the crossing with every loss at once. Per S, chi = phi - P v, P = B_f / L, theta the
# temperature of the film (thermal.py), J = K (A eta / rho + C a / rho + L* theta / T0), g = kappa d N / R^2 + G_eff + 2 nu R:
#   rho eta_t + B v = L phi - J,   rho phi_t = -(A eta + C a) + rho s theta - Gamma rho chi,   a_t = v,
#   rho d c theta_t = -T0 s (L phi - B_f v) - L* J - g theta,
#   Ma v_t / S + B phi_t = -C eta - W^2 (1 + j loss) a / S + s B_s theta - Gamma B_s chi,
# G_eff of the half space at the omega of each mode. Losses are typed to be of one size, about the splitting / 5 each.
# A sphere does not know its axis: the waves l = 2 of two crests around it are as fast and as damped. Two equal spheres
# have every mode twice (film in two parts, pairs of the solid at one frequency).
_RATE, _LOSS_FACTOR, _KAPITZA = 1.5e4, 5e-3, 1e4                 # Gamma [1/s], loss factor, conductance [W/(m^2 K)]
_ALONG, _HALF_SPACE = 0.5, (0.02, 2200.0, 35.0)                  # kappa [W/(m K)], (conductivity, density, specific heat)


def _lossy_model(order=0, spheres=1):
    from .selftests_thermal import _ACCOMMODATION, _ENTROPY, _LATENT, _PRESSURE, _SPECIFIC_HEAT, _TEMPERATURE
    spec = _sphere_model(2, 2 * spheres, 2, order, spheres)
    film, solid = spec.physics
    film.settings['temperature'] = _TEMPERATURE
    spec.materials[0].properties['mechanical_loss_factor'] = _LOSS_FACTOR
    film.features += [
        FeatureSpec('drag', 'linear_damping', params={'rate': _RATE}),
        FeatureSpec('warm', 'film_temperature', params={'entropy': _ENTROPY, 'specific_heat': _SPECIFIC_HEAT,
                                                        'thermal_conductivity': _ALONG}),
        FeatureSpec('gas', 'evaporation', params={'latent_heat': _LATENT, 'vapour_pressure': _PRESSURE,
                                                  'accommodation_coefficient': _ACCOMMODATION}),
        FeatureSpec('wall', 'substrate_conductance', [shape.name for shape in spec.geometry], dict(zip(
            ('conductance', 'conductivity', 'density', 'specific_heat'), (_KAPITZA, *_HALF_SPACE)))),
        FeatureSpec('budget', 'loss_table')]
    return spec


def _lossy_pair():
    """[(omega, {column of loss_table: value})] of the header, slowest first."""
    from .selftests_thermal import _CAPACITY, _ENTROPY, _TEMPERATURE, _coefficients
    given = _coefficients_of(2)
    carried, share = given.flowing + given.stretched, given.flowing / given.flow
    force, stiff = given.surface / _RHO, given.square * (1.0 + 1j * _LOSS_FACTOR) / given.area

    def modes(omega):
        plain = 3.0 * _ALPHA / _SPHERE_FILM ** 4, _FRACTION * _SPHERE_FILM                    # f, r d: k of the film wave
        wave = 2.0 * omega.real ** 2 / plain[1]
        wave /= plain[0] + math.sqrt(plain[0] ** 2 + 2.0 * _SIGMA / _RHO * wave)
        conductivity, capacity = _HALF_SPACE[0], _HALF_SPACE[1] * _HALF_SPACE[2]
        half_space = conductivity * np.sqrt(wave + 1j * omega * capacity / conductivity)
        known = _coefficients(evaporation=1.0, conductance=1.0 / (1.0 / _KAPITZA + 1.0 / half_space))
        along = _ALONG * _SPHERE_FILM * given.per_square
        mobility, heat = known['mobility'], known['heat']
        leak = known['gas'] + known['conductance'] + along
        # rows of the right-hand side over (phi, eta, theta, a, v)
        evaporated = mobility * np.array([0.0, force, heat / _TEMPERATURE, given.pull / _RHO, 0.0])
        slip, relative = np.array([1.0, 0, 0, 0, -share]), np.array([given.flow, 0, 0, 0, -given.flowing])
        rates = np.array([
            np.array([0.0, -given.surface, _RHO * _ENTROPY, -given.pull, 0.0]) - _RATE * _RHO * slip,
            np.array([given.flow, 0.0, 0.0, 0.0, -carried]) - evaporated,
            -_TEMPERATURE * _ENTROPY * relative - heat * evaporated - leak * np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
            [0.0, 0.0, 0.0, 0.0, 1.0],
            np.array([0.0, -given.pull, _ENTROPY * given.stretched, -stiff, 0.0]) - _RATE * given.stretched * slip])
        held = np.diag([_RHO, _RHO, _CAPACITY, 1.0, given.mass / given.area]).astype(np.complex128)
        held[4, 0] = carried
        values, vectors = np.linalg.eig(np.linalg.solve(held, rates))
        found = -1j * values
        chosen = np.argsort(np.where(found.real > 0.5 * _film_wave(), np.abs(found - _film_wave()), np.inf))[:2]
        chosen = chosen[np.argsort(found[chosen].real)]
        result = []
        for index in chosen:
            own, state = found[index], vectors[:, index]
            warm = 0.5 * abs(state[2]) ** 2 / _TEMPERATURE
            powers = {'evaporation': 0.5 * abs(evaporated @ state) ** 2 / mobility, 'gas_conduction': known['gas'] * warm,
                      'substrate': known['conductance'].real * warm, 'film_conduction': along * warm,
                      'solid': 0.5 * own.real * stiff.imag * abs(state[3]) ** 2,
                      'other': 0.5 * _RATE * given.flow * abs(slip @ state) ** 2}
            energy = sum(powers.values()) / (2.0 * own.imag)
            result.append((own, {'q_total': own.real / (2.0 * own.imag),
                                 **{f'q_{name}': own.real * energy / power for name, power in powers.items()}}))
        return result
    pair = []
    for index in range(2):
        omega = complex(_film_wave())
        for _ in range(20):
            omega = modes(omega)[index][0]
        pair.append(modes(omega)[index])
    return pair


def _check_losses(results_by_name):
    checks, pair = SubChecks(), _lossy_pair()
    for name, copies in (('two_spheres', 2), ('two_crests', 1)):
        _add_losses(checks, name, results_by_name[name], pair, copies)
    return checks.result()


def _add_losses(checks, label, results, pair, copies):
    """The tables of a run against _lossy_pair, each mode `copies` times."""
    rows, table = _rows(results, _WAVES), results.result(_WAVES, 'budget')
    splitting = (pair[1][0] - pair[0][0]).real
    budget = sorted((dict(zip(table['columns'], row)) for row in table['rows']), key=lambda row: row['frequency'])
    checks.add(f'{label}_count', len(budget) == 2 * copies, len(budget))
    names = [f'{label}_{name}_{copy + 1}' for name in ('lower', 'upper') for copy in range(copies)]
    for name, row, frequency, damping, (omega, expected) in zip(names, budget, rows['frequency'],
                                                                rows['frequency_imag'],
                                                                [mode for mode in pair for _ in range(copies)]):
        checks.add_error(f'{name}_frequency', abs(2.0 * math.pi * frequency - omega.real) / splitting, 1e-2,
                         found=float(frequency), expected=omega.real / (2.0 * math.pi))
        checks.add_error(f'{name}_damping', abs(2.0 * math.pi * damping - omega.imag) / splitting, 1e-2,
                         found=float(damping), expected=omega.imag / (2.0 * math.pi))
        for key, value in expected.items():
            checks.add_relative(f'{name}_{key}', row[key], value, 1e-2)
        checks.add_error(f'{name}_sum', abs(sum(1.0 / value for key, value in row.items() if key.startswith('q_')
                                                and key != 'q_total') * row['q_total'] - 1.0), 1e-6)


# ---- superfluid_vibrating_sphere_light: the coated n = 2 sphere of selftests_optomechanics (light of order M = 12, half the
# sphere drawn, its equator a mirror plane: masses of the whole), its glass tuned to the crossing l = 2. With G_u = -omega / R the shift per larger radius and the weight p of
# P_2 in the light (_shape_ratios), the surface w P_2 of the solid shifts by G_u p w and the film by G_u p e, e = (eps_h - 1) /
# (eps_s - 1); a mode (eta, a) of unit x^T M x moves by sqrt(hbar / (2 omega)):
#   2 pi g0 = sqrt(hbar / (2 omega)) |G_u| p (e eta + w a).
# eps_h is typed far above that of helium: e eta is then a quarter of w a, added in one hybrid and taken off in the other. The
# sum of (2 pi g0)^2 / omega over both is that of the uncoupled film and solid but for C, of the order sigma.
# The strain of the glass adds (photoelastic part / moving boundary) of the bare mode, from its own table, to w a.
_QUALITY, _DENSE, _PHOTOELASTIC = 1e4, 2.5, (0.121, 0.27)


def _light_model(change=None):
    from .selftests_optomechanics import (_BATH, _BUDGET, _COUPLING, _DRIVE, _RADIUS, _counts, _light,
                                          _sphere_model as coated)
    target = _bare(2, _RADIUS) / (2.0 * math.pi)
    spec = coated(
        'film and vibrations of a sphere driven by a laser', QUANTUM_NOISE_STUDY,
        {**_counts(2), 'frequency_start': 1e5, 'frequency_stop': 1e7, 'n_frequencies': 21},
        [_light(_COUPLING, mechanical_quality_factor=_QUALITY, helium_permittivity=_DENSE),
         FeatureSpec(_BATH, 'mechanical_bath', params={'first_mode': 1, 'n_modes': 2})],
        film={'target_frequency': target},
        light=[FeatureSpec(_BUDGET, 'loss_budget'),
               FeatureSpec(_DRIVE, 'cavity_drive', params={'optical_mode': 1, 'external_linewidth': 5e10, 'power': 1e-6,
                                                           'detuning': 0.0})])
    spec.materials[0].properties.update(youngs_modulus=_youngs_modulus(_RADIUS), poisson_ratio=_POISSON,
                                        rho=_SPHERE_RHO, photoelastic_p11=_PHOTOELASTIC[0],
                                        photoelastic_p12=_PHOTOELASTIC[1])
    spec.physics.append(PhysicsSpec(
        _SOLID, 'solid_mechanics',
        settings={'geometry': 'axisymmetric', 'target_frequency': 1.0001 * target, 'discretization': 'quadratic'},
        features=[FeatureSpec('equator', 'symmetry', ['y_lo']), _light(_COUPLING)]))
    spec.couplings.append(CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES))
    if change is not None:
        change(spec.physics[1], spec.physics[2])
    return spec


# 'shifted' and 'turned': the gel sphere of superfluid_vibrating_sphere in a round metal cavity with light of l = 1, M =
# 1. Vibrations l = 2 are one tensor operator: g between M = 1 and -1 by m = 2 is <1 1|T_22|1 -1> / <1 1|T_20|1 1> =
# sqrt(6) times g0 by m = 0 (TE and TM, each part by itself; the coupling 2, 1 of the two orders is sqrt(3 / 5) / sqrt(1
# / 10)). 'turned' has a flow around the axis on top. What moves the light (eta, a) commutes with itself, so sum g^2
# over the waves that run with the light = that over those against it, and the sum of g^2 / Omega over both is a
# compliance at rest, changed by v^2 only.
_CAVITY, _TM_LIGHT, _TURNED_QUANTA, _TURNED_WAVES = 1.2 * _R, 4.69671e-6, 5, 4            # that l = 1 resonance [m]


def _cavity_model(order, quanta=0):
    from .selftests_optomechanics import _BATH, _BUDGET, _COUPLING, _DRIVE, _LIGHT, _light
    spec, side = _sphere_model(2, _TURNED_WAVES if quanta else 2, 2, order=order), 1.3 * _R
    spec.title = 'Self-test: vibrating sphere and film that shift light or turn it around'
    spec.geometry += [GeometrySpec('cavity', 'circle', {'cx': 0.0, 'cy': side, 'r': _CAVITY}),
                      GeometrySpec('window', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': side, 'y1': 2.0 * side}),
                      GeometrySpec('metal', 'difference', {'base': 'window', 'subtract': ['cavity']})]
    spec.materials[0].properties.update(eps_r=4.0, photoelastic_p11=_PHOTOELASTIC[0], photoelastic_p12=_PHOTOELASTIC[1])
    scattering, (film, solid) = 'counter_propagating' if order else 'forward', spec.physics
    film.features = [film.features[0], _light(_COUPLING, scattering=scattering, helium_permittivity=_DENSE,
                                              mechanical_quality_factor=_QUALITY)]
    solid.features = [_light(_COUPLING, scattering=scattering)]
    light = PhysicsSpec(_LIGHT, 'em_fdfd_bor', features=[FeatureSpec('wall', 'pec_domain', ['metal'])], settings={
        'azimuthal_order': 1, 'wavelength': _TM_LIGHT, 'discretization': 'quadratic',
        **{f'bc_{face}': 'pec' for face in ('x_hi', 'y_lo', 'y_hi')}})
    spec.physics.insert(0, light)
    settings = {'n_mechanical_modes': spec.study.settings['n_resonances'], 'n_optical_resonances': 1}
    spec.study = StudySpec(type=OPTOMECHANICS_STUDY, settings=settings)
    if quanta:
        film.features += [FeatureSpec('turning', 'persistent_current', params={'quantum_number': quanta}),
                          FeatureSpec(_BATH, 'mechanical_bath', params={'first_mode': 1, 'n_modes': _TURNED_WAVES})]
        light.features += [FeatureSpec(_BUDGET, 'loss_budget'),
                           FeatureSpec(_DRIVE, 'cavity_drive', params={'external_linewidth': 5e9, 'power': 1e-12,
                                                                       'detuning': 0.0})]
        spec.study = StudySpec(type=QUANTUM_NOISE_STUDY, settings={
            **settings, 'frequency_start': 1e5, 'frequency_stop': 1e6, 'n_frequencies': 3})
    return spec


def _add_turned(checks, results_by_name):
    from .selftests_optomechanics import _BATH, _COUPLING
    shifted, turned = results_by_name['shifted'], results_by_name['turned']
    (_, bare), (_, own) = (_table(results, _SOLID, _COUPLING) for results in (shifted, turned))
    here = int(np.argmax(np.abs(bare['g0'])))
    there = int(np.argmin(np.abs(own['frequency'] - bare['frequency'][here])))
    for old, new in (('g0', 'counter_propagating_rate'), ('g0_moving_boundary', 'rate_moving_boundary'),
                     ('g0_photoelastic', 'rate_photoelastic')):
        checks.add_relative(new, abs(own[new][there] / bare[old][here]), math.sqrt(6.0), 5e-3)
    checks.add('no_shift', bool(np.isnan(own['g0']).all()))
    (_, still), (_, joint), (_, bath) = (_table(shifted, _WAVES, _COUPLING), _table(turned, _WAVES, _COUPLING),
                                         _table(turned, _WAVES, _BATH))
    checks.add_error('turned_parts_add_up', float(np.abs((joint['rate_film'] + joint['rate_solid'])
                                                         / joint['counter_propagating_rate'] - 1.0).max()), 1e-9)
    ways = [(bath[f'frequency_{way}'], bath[f'scattering_rate_{way}'] ** 2) for way in ('with', 'against')]
    checks.add_bound('flow_changes_each', float(np.abs(ways[0][1] / ways[1][1] - 1.0).max()), 1e-2, at_least=True)
    checks.add_relative('commuting', float(ways[0][1].sum()), float(ways[1][1].sum()), 1e-4)
    checks.add_relative('compliance', 0.5 * float(sum((rate / frequency).sum() for frequency, rate in ways)),
                        6.0 * float((still['g0'] ** 2 / still['frequency']).sum()), 5e-3)


# ---- superfluid_vibrating_sphere_heat: 'shifted' and 'turned' of above, the light absorbed in the whole sphere, whose
# heat pushes the film (fountain, evaporation) and the gel by its expansion. A turn of the sphere takes the vibration of
# no crests into that of two, and with it pull and heat of the light by the same factor sqrt(6): zeta and Q are equal,
# one with forward light and heat of order 0, one with light turned around and heat and strain of order 2. (Only the
# cold core and the mesh know the axis.)
_HEATED, _EXPANSION, _KAPITZA = 0.5, 1e-3, 30.0          # [K], [1/K] far too large: 2 / 3 of zeta, [W/(m^2 K)]


def _heated_model(order):
    spec, core = _cavity_model(order), {'cx': 0.0, 'cy': 1.3 * _R, 'r': 0.3 * _R}
    film, coated = spec.physics[1], spec.materials[0].selection
    spec.title = 'Self-test: heat of the light on a film and the sphere that vibrates under it'
    spec.geometry.append(GeometrySpec('core', 'circle', core))
    spec.materials[0].properties.update(k=5e-3, cp=8.25e-4, alpha=_EXPANSION)
    film.settings = {**{name: value for name, value in film.settings.items() if name not in (
        'helium_density', 'helium_surface_tension', 'superfluid_fraction')},
        'helium_properties': 'by_temperature', 'temperature': _HEATED}
    film.features[1].params.pop('mechanical_quality_factor')
    film.features += [FeatureSpec('warm', 'film_temperature'), FeatureSpec('gas', 'evaporation'),
                      FeatureSpec('boundary', 'substrate_conductance', coated, {'conductance': _KAPITZA}),
                      FeatureSpec('loss', 'loss_table'),
                      FeatureSpec('hot', 'light_heating', params={'heat_physics': 'heat', 'absorption_rate': 1e7})]
    spec.physics.insert(0, PhysicsSpec(
        'heat', 'heat', settings={'geometry': 'axisymmetric', 'T0': _HEATED},
        features=[FeatureSpec('cold', 'fixed_temperature_domain', ['core'], {'temperature': _HEATED})]))
    return spec


def _unlit_model():
    """_heated_model without light: the same waves, their solid named by substrate_conductance."""
    spec = _heated_model(0)
    spec.physics = [physics for physics in spec.physics if physics.type != 'em_fdfd_bor']
    for physics in spec.physics:
        physics.features = [feature for feature in physics.features
                            if feature.type not in ('light_heating', 'optomechanical_coupling')]
    film = next(physics for physics in spec.physics if physics.name == _WAVES)
    next(feature for feature in film.features if feature.name == 'boundary').params['heat_physics'] = 'heat'
    spec.study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={
        'n_resonances': spec.study.settings['n_mechanical_modes']})
    return spec


def _check_heated(results_by_name):
    from ...model.validate import validate
    from .selftests_optomechanics import _COUPLING
    checks, rows = SubChecks(), {}
    for name, rate in (('shifted', 'g0'), ('turned', 'counter_propagating_rate')):
        _, own = _table(results_by_name[name], _WAVES, _COUPLING)
        here = int(np.argmax(np.abs(own[rate])))
        rows[name] = {'rate': abs(own[rate][here]), 'quality': own['mechanical_quality'][here],
                      'zeta': own['heat_in_phase'][here] - 1j * own['heat_delayed'][here]}
        _, losses = _table(results_by_name[name], _WAVES, 'loss')
        checks.add(f'{name}_losses_add_up', bool(np.isinf(losses['q_other']).all()), losses['q_other'].tolist())
    still, turned = rows['shifted'], rows['turned']
    (_, lit), (_, unlit) = (_table(results_by_name[name], _WAVES, 'loss') for name in ('shifted', 'unlit'))
    for column in ('frequency', 'q_total'):
        checks.add_error(f'{column}_without_light', float(np.abs(unlit[column] / lit[column] - 1.0).max()), 1e-9)
    checks.add_relative('rate', turned['rate'] / still['rate'], math.sqrt(6.0), 5e-3)
    checks.add_relative('quality', turned['quality'], still['quality'], 1e-3)
    checks.add_error('zeta', abs(turned['zeta'] / still['zeta'] - 1.0), 1.5e-2, shifted=str(still['zeta']))

    def errors(change):
        spec = _heated_model(0)
        change(spec.physics[2], spec.physics[3])
        return ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')
    for name, text, change in (
            ('heat_at_the_solid', 'without its film', lambda film, solid: solid.features.append(
                FeatureSpec('own', 'light_heating', params={'absorption_rate': 1e7}))),
            ('one_temperature', 'one temperature', lambda film, solid: film.features[-1].params.update(
                heat_physics='', solid_heat_capacity=1e-15, solid_conductance=1e-9))):
        found = errors(change)
        checks.add(f'refused_{name}', text in found, found)
    return checks.result()


def _table(results, physics, feature):
    table = results.result(physics, feature)
    rows = np.array(table['rows'], dtype=np.float64).reshape(-1, len(table['columns']))
    return table, dict(zip(table['columns'], rows[np.argsort(rows[:, table['columns'].index('frequency')])].T))


def _check_light(results_by_name):
    from ...model.validate import validate
    from .selftests_optomechanics import _BATH, _COUPLING, _DRIVE, _EPS, _LIGHT, _RADIUS, _light, _shape_ratios
    checks, results = SubChecks(), results_by_name['driven']
    (table, joint), (_, bare) = (_table(results, name, _COUPLING) for name in (_WAVES, _SOLID))
    omega, share, vectors = _joint(2, _RADIUS)
    whole = 2.0 * math.pi * table['optical_frequency'] / _RADIUS * abs(_shape_ratios()[0]) / (2.0 * math.pi)
    layer = (table['helium_permittivity'] - 1.0) / (_EPS - 1.0)
    moved = np.sqrt(0.5 * HBAR / omega) * whole
    own = int(np.argmax(np.abs(bare['g0'])))
    film, walls = moved * layer * vectors[0], moved * _coefficients_of(2, _RADIUS).w * vectors[1]
    strain = walls * bare['g0_photoelastic'][own] / bare['g0_moving_boundary'][own]
    solid = walls + strain
    checks.add_bound('photoelastic', float(abs(strain / walls).min()), 0.1, at_least=True)
    checks.add_error('frequency', float(np.abs(2.0 * math.pi * joint['frequency'] - omega).max() / np.ptp(omega)), 2e-2)
    for column, expected in (('g0', film + solid), ('g0_film', film), ('g0_solid', solid),
                             ('g0_moving_boundary', film + walls), ('g0_photoelastic', strain)):
        sign = np.sign(joint['g0'] * (film + solid))
        checks.add_error(column, float(np.abs(joint[column] * sign / expected - 1.0).max()), 2e-2,
                         found=joint[column].tolist(), expected=expected.tolist())
    checks.add_error('parts_add_up', float(np.abs((joint['g0_film'] + joint['g0_solid']) / joint['g0'] - 1.0).max()), 1e-12)
    checks.add_error('share', float(np.abs(joint['solid_share'] - share).max()), 2e-2)
    # the pair against the uncoupled modes: solid from its own table, film by hand
    given = _coefficients_of(2, _RADIUS)                       # A of the film alone = x^T M x omega^2 per eta^2
    alone = math.pi * HBAR * (whole * layer) ** 2 / (given.surface * given.area)
    checks.add_relative('shared', float(np.sum(joint['g0'] ** 2 / joint['frequency'])),
                        float(bare['g0'][own] ** 2 / bare['frequency'][own]) + alone, 1e-2, film_alone=alone)
    # two joint modes in the quantum study, none of the solid's own: warm as the film, not cooled at zero detuning
    drive, (_, bath) = results.result(_LIGHT, _DRIVE), _table(results, _WAVES, _BATH)
    series = sorted(name for name in drive['series'] if name.startswith('occupation:'))
    checks.add('counted_once', series == [f'occupation:{_WAVES}:{number}' for number in (1, 2)], series)
    checks.add_relative('bath_quality', float(bath['quality_factor'][0]), _QUALITY, 1e-12)

    _add_turned(checks, results_by_name)

    def enabled(film, solid, name, physics):
        physics.features.append(FeatureSpec('extra', name))
    changes = {'accepted': ('', None),
               'partner': ('has no partner', lambda film, solid: solid.features[-1].params.update(optical_mode=2)),
               'partners': ('several partners', lambda film, solid: solid.features.append(_light('again'))),
               'bath': ('count twice', lambda film, solid: enabled(film, solid, 'mechanical_bath', solid)),
               'ring': ('and scattering (counter_propagating) there', lambda film, solid: film.features.append(
                   _light('back', scattering='counter_propagating')))}
    for name, (text, change) in changes.items():
        errors = ' | '.join(issue.message for issue in validate(_light_model(change)) if issue.level == 'error')
        checks.add(f'validation_{name}', text in errors if text else not errors, errors)
    return checks.result()


# ---- superfluid_vibrating_sphere_3d: the crossing on an octant: two of the five waves l = 2 are even about all three planes
def _solid_specs():
    """Without gmsh the plate alone (the check then passes, the octant noted as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    return {'filled_3d': _square_model(), **({} if find_gmsh() is None else {'octant': _sphere_model(2, 4, 3)})}


def _check_solid(results_by_name):
    checks = SubChecks()
    _add_plate(checks, 'filled_3d', results_by_name['filled_3d'], *_square_masses())
    if 'octant' in results_by_name:
        _add_sphere(checks, 'octant', results_by_name['octant'], 2, 2, 5e-2)
    else:
        checks.add('octant_skipped', True, 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
    return checks.result()


SUPERFLUID_WALL_MOTION_CASES = (
    SelfTestCase(
        'superfluid_wall_motion_rigid', 'Superfluid film on a moving body: all helium goes along',
        'A curved ball (3D) and a box with sharp edges and a filled hole through it, coated all over, on springs along x, y and '
        'z: the flow is phi = V . x to 1e-9, no force of the surface, omega^2 = k / (solid + all helium) and no thickness '
        'change for slow springs, for a slow film the mass of the motion along the normal and of the normal fluid. The ball '
        'rippling as P_2 along and across its normal: flow, force and added mass to 1e-2.',
        no_runs, _check_rigid),
    SelfTestCase(
        'superfluid_wall_motion_plate', 'Superfluid film on a moving plate with a filled hole (r, z)',
        'As superfluid_wall_motion_rigid on an outline: moved along its axis (order 0) and across it (order 1), tilted; a '
        'bending plate gives the same joint modes, to 1e-9, whatever the continuation of its motion into the mouths.',
        no_runs, _check_plate),
    SelfTestCase(
        'superfluid_vibrating_sphere', 'Elastic sphere vibrating under its superfluid film (r, z)',
        'Coupling solid_superfluid_motion against the closed form of a free elastic sphere with a uniform film: where the wave '
        'l = 2 of the film meets the mode l = 2 of the sphere the two split (frequencies and energy in the solid to 1e-2 of the '
        'splitting); the shift of the breathing mode by the mass and the stretching of the film to 1e-2. A plate with a '
        'filled hole on a soft ring: the mass of all its helium to 1e-2, its mouths as the light sees '
        'them. Notes on modes the solid may miss, the warning about sound in a large hole; refused models.',
        _sphere_specs, _check_sphere),
    SelfTestCase(
        'superfluid_vibrating_sphere_losses', 'Damped sphere under a damped superfluid film (r, z)',
        'The crossing of superfluid_vibrating_sphere with drag on the superflow, evaporation, heat along the film and into a '
        'solid that warms with the wave, and a loss factor of the solid: complex frequencies of the two joint modes against '
        'a hand matrix in five unknowns (1e-2 of the splitting) and the loss budget channel by channel (1e-2); two '
        'spheres at once, and waves with two crests around the axis.',
        lambda: {'two_spheres': _lossy_model(spheres=2), 'two_crests': _lossy_model(order=2)}, _check_losses),
    SelfTestCase(
        'superfluid_vibrating_sphere_light', 'Joint modes of a sphere and its superfluid film with light (r, z)',
        'The glass sphere with a whispering-gallery resonance at the crossing l = 2, quantum_noise study: g0 of the two joint '
        'modes and its parts of film and solid against integrals of sines and the closed modes (2e-2); the sum of g0^2 / '
        'Omega is that of the uncoupled modes (1e-2); two modes count, not four; refused models. A sphere in a round '
        'cavity: '
        'vibration, film and joint modes with two crests turn light of order 1 around sqrt(6) times as strongly as '
        'those with '
        'none shift it (5e-3), with a flow the sums of g^2 and g^2 / Omega over the waves both ways are kept.',
        lambda: {'driven': _light_model(), 'shifted': _cavity_model(0), 'turned': _cavity_model(2, _TURNED_QUANTA)},
        _check_light, backends=('cpu',)),
    SelfTestCase(
        'superfluid_vibrating_sphere_heat', 'Heat of the light on a vibrating sphere and its superfluid film (r, z)',
        'A gel sphere with its film in a round cavity, the light absorbed in it: the heat pushes the film by fountain '
        'and evaporation and the sphere by expansion. Turned about its centre the vibration without crests around the '
        'axis becomes one with two, so forward light on the one and light that is turned around on the other must give '
        'the same quality factor (1e-3) and the same heat_in_phase and heat_delayed (1.5e-2, 6e-3 measured, 1e-3 with '
        'elements half as large), and sqrt(6) times the rate. The losses add up; without light the waves on '
        'the warming solid (heat_physics of substrate_conductance) are the same; two refused models.',
        lambda: {'shifted': _heated_model(0), 'turned': _heated_model(2), 'unlit': _unlit_model()}, _check_heated,
        backends=('cpu',)),
    SelfTestCase(
        'superfluid_vibrating_sphere_3d', 'Elastic sphere vibrating under its superfluid film (3D, mirror planes)',
        'The crossing of superfluid_vibrating_sphere on an octant with symmetry planes (two waves and two modes of l = 2, '
        'degenerate), to 5e-2 of the splitting. A quarter of a square plate with a filled hole on a soft post: the mass of all '
        'its helium to 1e-2.',
        _solid_specs, _check_solid),
)
