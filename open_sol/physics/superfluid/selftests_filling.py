"""Self-tests of the film on bent walls and on the free surface of filled holes, on the film spaces (no model runs): the
wall of a hole up to the thickness at which it fills, waves on it and around a sphere, curvature signs in both spaces,
the meniscus in a filled well, joined parts and held volumes."""
# Closed forms, s = sigma / rho, f = 3 alpha / h^4, r = rho_s / rho. Wall of a long hole of radius R:
#   mu(h) = -alpha / h^3 - s / (R - h), a film exists up to h_c^2 = lam (R - h_c), lam = sqrt(3 alpha / s) (mu' = 0);
#   omega^2 = r h K [f + s (K - 1 / (R - h)^2)], K = (p pi / H)^2 + (m / R)^2.
# Outside of a sphere of radius R: mu(h) = -alpha / h^3 + 2 s / (R + h),
#   omega^2 = r h k^2 [f + s (k^2 - 2 / (R + h)^2)], k^2 = l (l + 1) / R^2 (h << R: s (l - 1) (l + 2) / R^2).
# Filled well of radius R in a plane under a thick film d (linear in the thinning), xi = sqrt(s / f):
#   zeta(0) - zeta(R) = -|mu_0| R^2 / (4 s) (exact),   h(R) - d = -(|mu_0| R xi / (2 s)) K0(R / xi) / K1(R / xi).
# Straight sharp edge of 90 degrees between wide faces with the film d: s h'^2 / 2 = P(h) on each, P(h) = alpha
#   (1 / h^2 + 2 h / d^3 - 3 / d^2) / 2, and at the edge 2 s h' = (pi / 2) [s + h (alpha / d^3 - alpha / h^3)].
import math
from dataclasses import replace

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from .selftests import _ALPHA, _FRACTION, _RHO, _SIGMA, _THICKNESS

_S = _SIGMA / _RHO
_HOLE, _HOLE_HEIGHT = 100e-9, 400e-9
_NM = 1e-9


def _limit(radius) -> tuple:
    """(h_c, mu_c) of the wall of a long hole."""
    length = math.sqrt(3.0 * _ALPHA / _S)
    h = 0.5 * (math.sqrt(length ** 2 + 4.0 * length * radius) - length)
    return h, _hole_potential(h, radius)


def _hole_potential(h, radius):
    return -_ALPHA / h ** 3 - _S / (radius - h)


def _beside_edge(film) -> tuple:
    """(thickness [m] at a sharp edge of 90 degrees, cross-section [m^2] that its thinning takes from the film `film` on
    each of its two faces) by the header."""
    from ...fem.quadrature import gauss_line

    def slope(h):
        return np.sqrt(_ALPHA * (1.0 / h ** 2 + 2.0 * h / film ** 3 - 3.0 / film ** 2) / _S)
    low, high = 0.1 * film, film
    for _ in range(60):
        middle = 0.5 * (low + high)
        thick = 2.0 * _S * slope(middle) < 0.5 * math.pi * (_S + middle * _ALPHA * (film ** -3 - middle ** -3))
        low, high = (low, middle) if thick else (middle, high)
    nodes, weights = gauss_line(39)
    h = low + (film - low) * nodes
    return low, (film - low) * float(weights @ ((film - h) / slope(h)))


def _rectangles(r, z):
    """TriangleMesh of the tensor grid r x z [m] in the (r, z) plane, each cell cut in two."""
    from ...fem.mesh import build_triangle_mesh
    r, z = np.asarray(r, dtype=np.float64), np.asarray(z, dtype=np.float64)
    points = np.stack(np.meshgrid(r, z, indexing='ij'), axis=-1).reshape(-1, 2)
    first = (np.arange(len(r) - 1)[:, None] * len(z) + np.arange(len(z) - 1)).reshape(-1)
    right = first + len(z)
    triangles = np.concatenate([np.stack([first, right, right + 1], axis=1), np.stack([first, right + 1, first + 1],
                                                                                      axis=1)])
    return build_triangle_mesh(points, triangles, window=(r[0], z[0], r[-1], z[-1]))


def _edges_at(mesh, axis, *values):
    """Mesh edges with both ends at one of the coordinates `values` of axis 0 (r) or 1 (z)."""
    ends = mesh.points[mesh.edges][:, :, axis]
    return np.flatnonzero(np.any([(np.abs(ends - value) < 1e-12).all(axis=1) for value in values], axis=0))


def _law(space, **vdw):
    from .laws import SurfaceLaw, VanDerWaals
    return SurfaceLaw.on_space(space, VanDerWaals(_ALPHA, **vdw), _SIGMA, _RHO)


def _solve(space, law, potential=0.0, **amount):
    from .static_profile import solve_static_profile
    return solve_static_profile(space, law, _RHO, _SIGMA, potential, **amount)


def _spread(values, expected) -> float:
    return float(np.abs(np.asarray(values) / expected - 1.0).max())


def _frequencies(space, thickness, law, count):
    from .linear import film_about
    from .modes import solve_film_modes
    film = film_about(space, thickness, law, density=_RHO, superfluid_density=_FRACTION * _RHO, surface_tension=_SIGMA)
    return np.sort([mode.omega.real for mode in solve_film_modes(film, 0.0, count).modes])


# ---- superfluid_film_hole_wall ----
def _add_law(checks) -> None:
    """Each derivative of the law against differences of the one before it: a hole, a sphere, a free surface."""
    from .laws import SurfaceLaw, VanDerWaals
    curvatures = np.array([[1.0 / 40e-9, 0.0], [-1.0 / 30e-9, -1.0 / 60e-9], [1.0 / 40e-9, 0.0]])[:, None]
    h = np.broadcast_to(np.array([6.0, 9.0, 12.0]) * _NM, (3, 3)).copy()
    h[2] = np.array([-4.0, 0.0, 5.0]) * _NM
    bent, delta = slice(0, 2), 1e-3 * 6.0 * _NM
    for name, length in (('plain', None), ('retarded', 30e-9)):
        vdw = VanDerWaals(_ALPHA, length)
        law = SurfaceLaw(vdw, _SIGMA, _RHO, curvatures, free=[False, False, True])
        chain = ('potential_energy', 'chemical_potential', 'restoring', 'third_derivative', 'fourth_derivative')
        errors = []
        for lower, upper in zip(chain, chain[1:]):
            value = getattr(law, lower)
            slope = (8.0 * (value(h + delta) - value(h - delta)) - value(h + 2.0 * delta) + value(h - 2.0 * delta)) / (
                12.0 * delta)
            errors.append(np.abs((slope - getattr(law, upper)(h)) / getattr(vdw, upper)(h[0]))[bent].max())
        checks.add_error(f'{name}_derivatives', max(errors), 1e-8)
        first, last = 0.05 * h, np.array([[-0.2], [0.3], [2.0]]) * h
        change, slope = law.mean_potential_change(h, first, last)
        energy = (law.energy_remainder(h, last) - law.energy_remainder(h, first)) / (last - first + (last == first))
        checks.add_error(f'{name}_mean_change', np.abs(change / energy - 1.0)[bent].max(), 1e-6)
        ahead, behind = (law.mean_potential_change(h, first, last + sign * delta)[0] for sign in (1.0, -1.0))
        checks.add_error(f'{name}_mean_slope', np.abs((ahead - behind) / (2.0 * delta * slope) - 1.0)[bent].max(), 1e-4)
        small = law.energy_remainder(h, 0.99e-3 * h) / law.energy_remainder(h, 1.01e-3 * h)       # series | direct
        quadratic = (0.99 / 1.01) ** 2 * (1.0 - 0.02e-3 * h * law.third_derivative(h) / (3.0 * np.where(
            law.free, 1.0, law.restoring(h))))
        checks.add_error(f'{name}_small_steps', np.abs(small[bent] / quadratic[bent] - 1.0).max(), 1e-6)
        zero = [np.abs(np.broadcast_to(getattr(law, method)(h), h.shape)[2]).max() for method in chain]
        zero += [np.abs(part[2]).max() for part in (change, slope, law.energy_remainder(h, last))]
        checks.add_error(f'{name}_free_surface', max(zero), 0.0)


def _check_hole(results_by_name):
    from .laws import SurfaceLaw, VanDerWaals, WallFills
    from .space_curve import outline_film_space
    checks = SubChecks()
    _add_law(checks)
    mesh = _rectangles([_HOLE, 1.5 * _HOLE], np.linspace(0.0, _HOLE_HEIGHT, 17))
    wall, solid = _edges_at(mesh, 0, _HOLE), np.ones(mesh.n_elements, dtype=bool)
    space = outline_film_space(mesh, wall, solid)
    law, (h_limit, mu_limit) = _law(space), _limit(_HOLE)
    thick = 0.95 * h_limit
    mu_0 = float(_hole_potential(thick, _HOLE))
    found = _solve(space, law, chemical_potential=mu_0)
    checks.add_error('thickness', _spread(found.thickness, thick), 1e-9, iterations=found.iterations)
    checks.add_error('law_thickness', _spread(law.equilibrium_thickness(-mu_0), thick), 1e-9)
    beyond = _solve(space, law, chemical_potential=mu_0, start=np.full(space.n_dofs, 1.3 * h_limit))
    checks.add_error('start_beyond_limit', _spread(beyond.thickness, thick), 1e-9)
    held = _solve(space, law, volume=space.area * thick)
    checks.add_relative('held_volume_potential', held.chemical_potential[0], mu_0, 1e-9)
    slow = _law(space, retardation_length=30e-9)
    rest = _solve(space, slow, chemical_potential=1.5 * mu_limit).thickness
    checks.add_error('retarded', _spread(-_ALPHA / (rest ** 3 * (1.0 + rest / 30e-9)) - _S / (_HOLE - rest),
                                         1.5 * mu_limit), 1e-9)
    checks.add_raises('fills', lambda: _solve(space, law, chemical_potential=0.999 * mu_limit), WallFills)
    checks.add_raises('law_fills', lambda: law.equilibrium_thickness(-0.999 * mu_limit), WallFills)
    try:
        _solve(space, law, chemical_potential=0.999 * mu_limit, wall_name=lambda element: f"'hole' {element}")
    except WallFills as error:
        checks.add('names_the_wall', "'hole'" in str(error) and '(r, z)' in str(error), str(error))
    flat = VanDerWaals(_ALPHA)
    same = [_solve(space, one, 0.0, chemical_potential=-5.0).thickness
            for one in (flat, SurfaceLaw(flat, _SIGMA, _RHO), SurfaceLaw(flat, 0.0, _RHO, space.curvatures))]
    checks.add('flat_law_identical', all((other == same[0]).all() for other in same[1:]))

    # a short hole through a plate: its film is tied to the thin film outside and outlives the limit of a long one
    plate = _rectangles(_HOLE * np.concatenate([[1.0], 1.0 + np.geomspace(0.1, 4.0, 12)]), np.linspace(0.0, 220e-9, 9))
    edges = np.union1d(_edges_at(plate, 0, _HOLE), _edges_at(plate, 1, 0.0, 220e-9))
    short = outline_film_space(plate, edges, np.ones(plate.n_elements, dtype=bool))
    tied = _solve(short, _law(short), chemical_potential=0.9 * mu_limit)
    checks.add_bound('short_hole_stays_open', tied.maximum / h_limit, 1.0, at_least=True)

    for order, numbers in ((0, (1, 2)), (1, (0, 1))):
        ring = outline_film_space(mesh, wall, solid, azimuthal_order=order)
        k_squared = (np.array(numbers) * math.pi / _HOLE_HEIGHT) ** 2 + (order / _HOLE) ** 2
        stiffness = 3.0 * _ALPHA / _THICKNESS ** 4 + _S * (k_squared - 1.0 / (_HOLE - _THICKNESS) ** 2)
        expected = np.sqrt(_FRACTION * _THICKNESS * k_squared * stiffness)
        found = _frequencies(ring, _THICKNESS, _law(ring), len(numbers))
        checks.add_error(f'waves_order_{order}', _spread(found, expected), 3e-5, found=found.tolist(),
                         expected=expected.tolist())
    return checks.result()


# ---- superfluid_film_wall_curvature ----
# An edge of angle theta on a circle has the curvature (1 - 0.31 theta^2) / R at its ends, (1 - theta^2 / 16) / R on average.
_SPHERE, _ARC_EDGES = 200e-9, 48


def _half_disc(polygon=False):
    """(mesh, arc edges, inner elements): a half disc of radius _SPHERE about the axis inside one twice as large;
    polygon: the arc as straight sides of two mesh edges each."""
    from ...fem.mesh import Curve, build_triangle_mesh
    from .space import exposed_facets
    angle = np.linspace(-0.5 * math.pi, 0.5 * math.pi, _ARC_EDGES + 1)
    arc = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    arc[[0, -1], 0] = 0.0
    if polygon:
        arc[1::2] = 0.5 * (arc[:-1:2] + arc[2::2])
    points = _SPHERE * np.concatenate([[[0.0, 0.0]], arc, 2.0 * arc])
    inner = np.arange(1, _ARC_EDGES + 1)
    outer = inner + _ARC_EDGES + 1
    fan = np.stack([np.zeros_like(inner), inner, inner + 1], axis=1)
    triangles = np.concatenate([fan, np.stack([inner, outer, outer + 1], axis=1),
                                np.stack([inner, outer + 1, inner + 1], axis=1)])
    pairs = np.stack([inner, inner + 1], axis=1)
    curves = {} if polygon else {'curves': (Curve(0.0, 0.0, _SPHERE, _SPHERE),), 'curved_pairs': pairs,
                                 'curved_ids': np.zeros(len(pairs), dtype=np.int64)}
    mesh = build_triangle_mesh(points, triangles, window=(0.0, -2.0 * _SPHERE, 2.0 * _SPHERE, 2.0 * _SPHERE), **curves)
    inner = np.arange(mesh.n_elements) < _ARC_EDGES
    return mesh, exposed_facets(mesh.edge_elements, inner), inner


def _pipe_segment():
    """Curved tetrahedra of a pipe segment, radii 1 and 2 um, 0.6 rad, 1 um high."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh

    def bend(points):
        radius, angle, z = np.asarray(points).T
        return 1e-6 * np.stack([radius * np.cos(angle), radius * np.sin(angle), z], axis=1)
    box = structured_box_mesh([1.0, 2.0], [0.0, 0.2, 0.4, 0.6], [0.0, 1.0])
    mesh = build_tetrahedron_mesh(bend(box.points), box.tets)
    middles = bend(box.points[mesh.edges].mean(axis=1))
    return replace(mesh, edge_midpoints=middles), box


def _check_sharp_edge(checks):
    """A block with one edge of 90 degrees between wide coated faces, as an outline far from the axis and in 3D."""
    from ...fem.mesh3d import structured_box_mesh
    from .convex_edges import edge_force, sharp_edges_of
    from .linear import film_about
    from .space import exposed_facets
    from .space_curve import outline_film_space
    from .space_surface import surface_film_space
    from .static_profile import solve_static_profile
    far, width = 50e-6, 5e-9
    beyond = np.array([0.0, 2.5, 6.0, 11.0, 19.0, 32.0, 53.0, 86.0, 140.0, 300.0]) * _NM
    grid = np.concatenate([-beyond[:0:-1], [0.0, width]])                                 # the block ends at 0
    ring = _rectangles(np.concatenate([[0.0], far + grid]), grid)
    box = structured_box_mesh(grid, [0.0, width], grid)
    block = (ring.points[ring.triangles].mean(axis=1) < [far, 0.0]).all(axis=1)
    solid = (box.centroids()[:, [0, 2]] < 0.0).all(axis=1)
    for name, space, length in (
            ('outline', outline_film_space(ring, exposed_facets(ring.edge_elements, block), block),
             2.0 * math.pi * far),
            ('solid', surface_film_space(box, exposed_facets(box.face_elements, solid), solid), width)):
        sharp = sharp_edges_of(space)
        checks.add_relative(f'edge_{name}_turn', float(sharp.weights.sum()), 0.5 * math.pi * length, 1e-9)
        law, mu_0 = _law(space), -_ALPHA / _THICKNESS ** 3

        def rest(potential):
            return solve_static_profile(space, law, _RHO, _SIGMA, chemical_potential=potential,
                                        edges=edge_force(space, sharp, law, _S))
        film, edges = rest(mu_0), edge_force(space, sharp, law, _S).at_rest
        edges = edges(film.thickness, film.chemical_potential, np.zeros(space.weights.shape), _RHO)
        checks.add_error(f'edge_{name}_thickness', _spread(edges.thickness, _beside_edge(_THICKNESS)[0]), 3e-3)
        # the waves' stiffness is the derivative of that film: A dh / dmu_0 = rho (int v + sum w h v)
        waves = film_about(space, film.thickness, law, density=_RHO, superfluid_density=_FRACTION * _RHO,
                           surface_tension=_SIGMA)
        waves.add_restoring_matrix(edges.matrix())
        step = 1e-4 * mu_0
        change = (rest(mu_0 + step).thickness - rest(mu_0 - step).thickness) / (2.0 * step)
        pushed = _RHO * (space.load(1.0) + edges.points.load(edges.thickness))
        checks.add_error(f'edge_{name}_stiffness', float(np.abs(waves.restoring_matrix @ change - pushed).max()
                                                         / pushed.max()), 1e-5)


def _check_curvature(results_by_name):
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .filling import FACET_TURN, wall_goes_around
    from .space_curve import drawn_bends, outline_film_space
    from .space_surface import surface_film_space
    checks = SubChecks()
    ring = _rectangles([_HOLE, 1.5 * _HOLE], [0.0, _HOLE])
    solid = np.ones(ring.n_elements, dtype=bool)
    walls = {name: outline_film_space(ring, _edges_at(ring, axis, value), solid).curvatures
             for name, axis, value in (('hole', 0, _HOLE), ('rod', 0, 1.5 * _HOLE), ('top', 1, _HOLE))}
    checks.add_error('outline_hole', np.abs(walls['hole'] * _HOLE - [0.0, 1.0]).max(), 1e-12)
    checks.add_error('outline_rod', np.abs(walls['rod'] * 1.5 * _HOLE - [0.0, -1.0]).max(), 1e-12)
    checks.add_error('outline_top', np.abs(walls['top']).max(), 0.0)

    mesh, arc, inner = _half_disc()
    sphere = outline_film_space(mesh, arc, inner)
    checks.add_error('outline_sphere', np.abs(sphere.curvatures * _SPHERE + 1.0).max(), 5e-3)
    cavity = outline_film_space(mesh, arc, ~inner)
    checks.add_error('outline_cavity', np.abs(cavity.curvatures * _SPHERE - 1.0).max(), 5e-3)
    # the same arc in straight sides of 7.5 degrees; corners of a rectangle are none, nor are two turns of a chamfer
    coarse, sides, body = _half_disc(polygon=True)
    drawn = outline_film_space(coarse, sides, ~body)
    missed = drawn_bends(drawn, FACET_TURN)
    step = 2.0 * math.pi / _ARC_EDGES
    checks.add('polygon_flat', not drawn.curvatures[..., 0].any() and np.count_nonzero(missed) == _ARC_EDGES - 4)
    checks.add_error('polygon_missed', np.abs(missed[missed != 0.0] * _SPHERE
                                              - 0.5 * step / math.sin(0.5 * step)).max(), 1e-9)
    outline = np.flatnonzero(ring.edge_elements[:, 1] < 0)
    checks.add('corners_no_arc', not drawn_bends(outline_film_space(ring, outline, solid), FACET_TURN).any()
               and not drawn_bends(outline_film_space(coarse, sides[:6], ~body), FACET_TURN).any())
    # a cavity goes on beyond the centre of its bend, a half-round dish does so at its rim only
    dish = outline_film_space(mesh, arc[(mesh.points[mesh.edges[arc]][:, :, 1] < 1e-3 * _SPHERE).all(axis=1)], ~inner)
    for name, space in (('cavity', cavity), ('dish', dish)):
        bends = space.element_average(space.curvatures.max(axis=-1))
        around = wall_goes_around(space, np.arange(space.n_elements), bends)
        checks.add(f'{name}_goes_around', bool((around == (name == 'cavity')).all()), int(around.sum()))
    law, h = _law(sphere), _THICKNESS
    mu_0 = -_ALPHA / h ** 3 + 2.0 * _S / (_SPHERE + h)            # > 0: a flat film would grow without limit
    rest = _solve(sphere, law, chemical_potential=mu_0)
    checks.add_error('sphere_thickness', _spread(rest.thickness, h), 1e-3)
    held = _solve(sphere, law, volume=sphere.area * h)
    checks.add_relative('sphere_held_potential', held.chemical_potential[0], mu_0, 1e-3)

    def expected(degrees):
        k_squared = np.array([degree * (degree + 1.0) for degree in degrees]) / _SPHERE ** 2
        return np.sqrt(_FRACTION * h * k_squared * (3.0 * _ALPHA / h ** 4
                                                    + _S * (k_squared - 2.0 / (_SPHERE + h) ** 2)))
    checks.add_error('sphere_waves', _spread(_frequencies(sphere, h, law, 3), expected((1, 2, 3))), 5e-4)

    _check_sharp_edge(checks)

    pipe, box = _pipe_segment()
    centres, everything = box.points[pipe.faces], np.ones(pipe.n_elements, dtype=bool)
    outside = pipe.face_elements[:, 1] < 0

    def scaled(axis, value):
        faces = np.flatnonzero(outside & (np.abs(centres[:, :, axis] - value) < 1e-12).all(axis=1))
        return surface_film_space(pipe, faces, everything).curvatures * 1e-6
    checks.add_error('pipe_hole', np.abs(scaled(0, 1.0) - [1.0, 0.0]).max(), 2e-2)
    checks.add_error('pipe_outside', np.abs(scaled(0, 2.0) - [0.0, -0.5]).max(), 1e-2)
    flat = max(np.abs(scaled(axis, value)).max() for axis, value in ((1, 0.0), (1, 0.6), (2, 1.0)))
    checks.add_error('pipe_flat', flat, 0.0)
    ball = curved_mesh(ball_mesh(8, _SPHERE), [sphere_surface(_SPHERE)])
    space = surface_film_space(ball, np.flatnonzero(ball.face_elements[:, 1] < 0), np.ones(ball.n_elements, dtype=bool))
    mean = space.element_average(space.curvatures.mean(axis=2))
    checks.add_error('ball_curvature', np.abs(mean * _SPHERE + 1.0).max(), 2e-2)
    checks.add_error('ball_waves', _spread(_frequencies(space, h, _law(space), 8), expected((1,) * 3 + (2,) * 5)), 3e-3)
    return checks.result(faces=space.n_elements)


# ---- superfluid_film_meniscus ----
_WELL, _DEEP = 50e-9, 30e-9


def _check_meniscus(results_by_name):
    from scipy.special import k0, k1

    from ...fem.mesh3d import structured_box_mesh
    from .laws import VanDerWaals
    from .space_curve import outline_film_space
    from .space_surface import surface_film_space
    checks = SubChecks()
    healing = math.sqrt(_S * _DEEP ** 4 / (3.0 * _ALPHA))
    r = np.concatenate([np.linspace(0.0, _WELL, 4), _WELL + np.geomspace(0.02, 8.0, 30) * healing])
    mesh = _rectangles(r, [-2.0 * _WELL, 0.0])
    filled = mesh.points[mesh.triangles].mean(axis=1)[:, 0] < _WELL
    well = outline_film_space(mesh, _edges_at(mesh, 1, 0.0), ~filled, filled_elements=filled)
    law, places = _law(well), well.dof_points[:, 0]
    centre, rim, far = (int(np.argmin(np.abs(places - value))) for value in (0.0, _WELL, r[-1]))
    mu_0 = -_ALPHA / _DEEP ** 3
    rest = _solve(well, law, chemical_potential=mu_0)
    h = rest.thickness
    checks.add('well_free_edges', int(well.free_surface.sum()) == 3 and well.n_components == 1)
    checks.add_relative('sag', h[centre] - h[rim], mu_0 * _WELL ** 2 / (4.0 * _S), 1e-5)
    ratio = _WELL / healing
    checks.add_relative('rim', h[rim] - _DEEP, mu_0 * _WELL * healing / (2.0 * _S) * k0(ratio) / k1(ratio), 0.015)
    checks.add_relative('far', h[far], _DEEP, 1e-5)

    # volumes: the space holds film and mouth, the filled elements come on top
    bulk = math.pi * _WELL ** 2 * 2.0 * _WELL
    total = bulk + rest.volume[0]
    held = _solve(well, law, volume=total - bulk)
    checks.add_error('volume_thickness', _spread(held.thickness[well.film_dofs], h[well.film_dofs]), 1e-7)
    checks.add_relative('volume_kept', float(well.load(1.0) @ held.thickness) + bulk, total, 1e-12)
    coated = float(well.load(~well.free_surface).sum())
    checks.add_relative('coated_area', coated, math.pi * (r[-1] ** 2 - _WELL ** 2), 1e-12)
    mean = _solve(well, law, volume=np.array([_DEEP * coated]))
    checks.add_relative('mean_thickness', float(well.load(1.0) @ mean.thickness), _DEEP * coated, 1e-12)
    thin = _solve(well, law, chemical_potential=-_ALPHA / (4.0 * _NM) ** 3)       # the surface lies below the plane
    sag = _ALPHA / (4.0 * _NM) ** 3 * _WELL ** 2 / (4.0 * _S)
    checks.add_relative('deep_sag', thin.thickness[rim] - thin.thickness[centre], sag, 1e-6)
    checks.add_bound('height_below_plane', thin.thickness[centre] / _NM, 0.0)
    checks.add_bound('film_positive', thin.minimum / _NM, 0.0, at_least=True)
    again = _solve(well, law, volume=float(thin.volume[0]) * 1.01, start=thin.thickness)
    checks.add_relative('restart_volume', again.volume.sum(), 1.01 * thin.volume[0], 1e-9)

    # a plate with a filled hole: the films on both faces are one part, at one chemical potential
    plate = _rectangles(r, [0.0, 2.0 * _WELL])
    faces = _edges_at(plate, 1, 0.0, 2.0 * _WELL)
    column = plate.points[plate.triangles].mean(axis=1)[:, 0] < _WELL
    joined = outline_film_space(plate, faces, ~column, filled_elements=column)
    outer = faces[(plate.points[plate.edges[faces]][:, :, 0] > _WELL - 1e-12).all(axis=1)]
    apart = outline_film_space(plate, outer, ~column)
    checks.add('parts', (joined.n_components, apart.n_components, len(joined.chains)) == (1, 2, 2))
    raised = np.where(joined.points[..., 1] > _WELL, 0.02, 0.0)
    both = _solve(joined, _law(joined), raised, volume=np.array([_DEEP * joined.area]))
    ends = np.flatnonzero(joined.dof_points[:, 0] == r[-1])
    levels = -_ALPHA / both.thickness[ends] ** 3 + np.where(joined.dof_points[ends, 1] > _WELL, 0.02, 0.0)
    checks.add_error('one_chemical_potential', _spread(levels, both.chemical_potential[0]), 1e-4)
    box = structured_box_mesh(np.arange(4.0), np.arange(4.0), np.arange(2.0))
    middle = (np.abs(box.points[box.tets].mean(axis=1)[:, :2] - 1.5) < 0.5).all(axis=1)
    sides = np.flatnonzero((box.face_elements[:, 1] < 0) & (np.ptp(box.points[box.faces][:, :, 2], axis=1) == 0.0))
    space = surface_film_space(box, sides, ~middle, filled_elements=middle)
    checks.add('parts_3d', space.n_components == 1 and int(space.free_surface.sum()) == 4 and len(space.links) > 0)

    mouth = outline_film_space(mesh, _edges_at(mesh, 1, 0.0)[well.free_surface], ~filled, filled_elements=filled)
    checks.add_raises('mouth_without_film', lambda: _solve(mouth, _law(mouth), chemical_potential=mu_0))
    checks.add_raises('law_without_mouth', lambda: _solve(well, VanDerWaals(_ALPHA), chemical_potential=mu_0))
    checks.add_raises('solid_and_filled', lambda: outline_film_space(mesh, _edges_at(mesh, 1, 0.0), ~filled | filled,
                                                                     filled_elements=filled))
    return checks.result()


FILLING_CASES = (
    SelfTestCase(
        'superfluid_film_hole_wall', 'Superfluid film: the wall of a hole until it fills',
        'The film law with the curvature energy (each derivative against differences, with retardation, 0 on free '
        'surfaces); the film on the wall of a long hole of 100 nm radius at 0.95 of the limiting thickness h_c^2 = '
        'sqrt(3 rho alpha / sigma) (R - h_c) to 1e-9, from any start and at a held volume; a refusal that names the '
        'wall just beyond the limit; a short hole that stays open there; waves of order 0 and 1 on the wall to 3e-5.',
        no_runs, _check_hole),
    SelfTestCase(
        'superfluid_film_wall_curvature', 'Superfluid film: curvature of holes and spheres',
        'Principal curvatures of hole walls (> 0), outsides and spheres (< 0) and flat faces (0) on (r, z) outlines '
        'and curved tetrahedra; the film on a sphere of 200 nm radius at mu = -alpha / h^3 + 2 sigma / (rho (R + h)) '
        'and its waves with the surface tension term of (l - 1) (l + 2), l = 1, 2, 3 (outline) and 1, 2 (tetrahedra); '
        'the curvature that an arc of straight sides misses; which hollows close around their centre; the film at a '
        'sharp edge of 90 degrees against the first integral (3e-3) and its stiffness there, on both.',
        no_runs, _check_curvature),
    SelfTestCase(
        'superfluid_film_meniscus', 'Superfluid film: the free surface of a filled hole at rest',
        'A filled well in a coated plane: sag of its surface (exact) and thinning of the film at the rim (K0, K1; '
        '1.5 %), a surface below the plane, held volume and mean thickness to round-off; a filled hole joins the films '
        'of both faces of a plate into one part with one chemical potential; refusals.',
        no_runs, _check_meniscus),
)
