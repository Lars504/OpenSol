"""Self-tests of the helium in inner corners (corners.py): the fillet at rest against the integrated film equation and a
ring of constant mean curvature, waves around the foot of a post and along a groove against closed forms, damping and
heat, the held volume, and what is refused."""
# Expected fillet (_corner), written apart from the module: r = s / D, D = alpha / h^3, H = r + 3 h / 2, A = H (H - 2 h)
# - (pi / 4) r^2 at 90 deg between equal walls, + G r^2 (F - 1) with G = 1 - pi / 4, F = 2 (X - ln(1 + X)) / X^2, X = -3
# g (u . K) r / G, g = 0.16791 (checked by the ring integrated below) and u . K = -1 / (sqrt(2) a) at the foot of a post
# of radius a; C = dA/dm by differences.
# Waves: phi = product of a function across each film, no flux at its far end, and exp(-j m phi) or cos(q x) along the
# corner, k from omega^2 = (rho_s / rho) h k^2 (f + s k^2), kappa^2 = k^2 - q^2 (q = m / a on the post). In the corner
#   omega^2 rho C phi = rho_s A q^2 phi - rho_s h sum d phi/dx_i,  x_i away from the corner,
# without its denominators a smooth function of omega whose zeros are the waves. The film turns within a healing length
# l = 56 nm at the corner, which no closed form here holds: (k l)^2 = 3e-4.
import math
from copy import copy
from dataclasses import replace

import numpy as np

from ...core.constants import K_B
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, StudySpec
from .selftests import (_ALPHA, _FRACTION, _OUTLINE, _PHYSICS, _RHO, _SIGMA, _TABLE, _add_equipartition, _column, _film,
                        _modes_study, _omega, _spec, _triangles)

_UM, _NM, _S = 1e-6, 1e-9, _SIGMA / _RHO
_FILM = 10e-9
_BEND, _ROUND = 0.16791, 1.0 - 0.25 * math.pi      # g and G of a right angle
_POST, _FLOOR, _WALL = 10e-6, 25e-6, 15e-6  # radius of the post, of the plate under it, height of the post
_WAVE_TOLERANCE = 1e-3


def _corner(thickness, bend=0.0) -> tuple:
    """(r, A, C) of the header at 90 deg; bend = u . K [1/m]."""
    def area(deficit):
        h, r = (_ALPHA / deficit) ** (1.0 / 3.0), _S / deficit
        height = r + 1.5 * h
        x, share = -3.0 * _BEND * bend * r / _ROUND, 0.0
        if x:
            share = 2.0 * (x - math.log1p(x)) / x ** 2 - 1.0
        return height * (height - 2.0 * h) - 0.25 * math.pi * r ** 2 + _ROUND * share * r ** 2
    deficit = _ALPHA / thickness ** 3
    return _S / deficit, area(deficit), (area(0.999 * deficit) - area(1.001 * deficit)) / (0.002 * deficit)


# ---- superfluid_film_corner_rest (no runs)
def _climb(deficit, alpha, end, length) -> tuple:
    """(film h, height, int (y - h) dx) of s kappa = D - alpha / (y^3 (1 + y / l)), flat film to slope `end`."""
    from scipy.integrate import solve_ivp

    def pull(y):
        return alpha / (y ** 3 * (1.0 + (y / length if length else 0.0)))
    h = (alpha / deficit) ** (1.0 / 3.0)
    for _ in range(200 if length else 0):
        h = 0.5 * (h + (alpha / (deficit * (1.0 + h / length))) ** (1.0 / 3.0))
    decay = math.sqrt(_S / ((pull(h * (1.0 - 1e-5)) - pull(h * (1.0 + 1e-5))) / (2e-5 * h)))
    small = 1e-6 * h

    def reached(_, y):
        return y[1] - end
    reached.terminal = True
    path = solve_ivp(lambda _, y: [math.sin(y[1]), (deficit - pull(y[0])) / _S, (y[0] - h) * math.cos(y[1])],
                     (0.0, 100.0 * (decay + _S / deficit)), [h + small, small / decay, small * decay], events=reached,
                     method='DOP853', rtol=1e-11, atol=[1e-14 * h, 1e-13, 1e-14 * h * h])
    return h, path.y[0, -1], path.y[2, -1]


def _integrated(deficit, opening, alphas, length=None) -> float:
    """Excess cross-section of a wedge: both walls up to the point where the surfaces meet with one slope."""
    (h1, y1, over1), (h2, y2, over2) = (_climb(deficit, alpha, 0.5 * (math.pi - opening), length) for alpha in alphas)
    sine, cosine = math.sin(opening), math.cos(opening)
    x1, x2 = (y2 + y1 * cosine) / sine, (y1 + y2 * cosine) / sine
    return over1 + over2 + (0.5 * y1 - h1) * x1 + (0.5 * y2 - h2) * x2


def _ring_area(radius, side) -> float:
    """Volume / (2 pi R) of a fillet of mean curvature 1 without film between a floor and a cylinder of radius R,
    outside it (side 1) or inside (-1)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def path(start):
        def upright(_, y):
            return y[2] - 0.5 * math.pi
        upright.terminal = True
        return solve_ivp(lambda _, y: [-side * math.cos(y[2]), math.sin(y[2]), 1.0 + side * math.sin(y[2]) / y[0]],
                         (0.0, 5.0), [start, 0.0, 0.0], events=upright, method='DOP853', rtol=1e-11, atol=1e-13,
                         max_step=0.01).y
    curve = path(brentq(lambda start: path(start)[0, -1] - radius, radius + 0.5 * side, radius + 2.0 * side,
                        xtol=1e-11))
    r, z = np.append(curve[0], radius), np.append(curve[1], 0.0)
    r, z = np.append(r, r[0]), np.append(z, z[0])
    twice = r[:-1] * z[1:] - r[1:] * z[:-1]
    return abs(float(((r[:-1] + r[1:]) * twice).sum())) / 6.0 / radius


def _check_rest(results_by_name):
    from .corners import fillet
    from .filling import cole_saam_limit
    checks = SubChecks()

    def closed(deficit, opening, alphas, length=None):
        return fillet(deficit, opening, np.array(alphas), _S, length)
    # r / h = 3 (h / 1.8 nm)^2: 31 at 5.8 nm, 93 at 10 nm; the error falls faster than (h / r)^2
    for degrees, tolerances in ((60.0, (4e-4, 2e-5)), (90.0, (1.2e-3, 6e-5)), (120.0, (6e-3, 4e-4))):
        opening = math.radians(degrees)
        for thickness, tolerance in zip((5.8 * _NM, _FILM), tolerances):
            deficit, name = _ALPHA / thickness ** 3, f'{degrees:.0f}_{thickness / _NM:.2g}nm'
            found = closed(deficit, opening, (_ALPHA, _ALPHA))
            checks.add_relative(f'area_{name}', float(found.area), _integrated(deficit, opening, (_ALPHA,) * 2),
                                tolerance)
            slope = (_integrated(0.999 * deficit, opening, (_ALPHA,) * 2)
                     - _integrated(1.001 * deficit, opening, (_ALPHA,) * 2)) / (0.002 * deficit)
            checks.add_relative(f'compliance_{name}', float(found.compliance), slope, tolerance)
    deficit = _ALPHA / _FILM ** 3
    for name, alphas, length, tolerance in (('two_solids', (_ALPHA, 2.0 * _ALPHA), None, 1e-4),
                                            ('retarded', (_ALPHA,) * 2, 2.0 * _FILM, 1e-3)):
        checks.add_relative(name, float(closed(deficit, 0.5 * math.pi, alphas, length).area),
                            _integrated(deficit, 0.5 * math.pi, alphas, length), tolerance)
        change = [float(closed(factor * deficit, 0.5 * math.pi, alphas, length).area) for factor in (0.999, 1.001)]
        checks.add_relative(f'{name}_compliance', float(closed(deficit, 0.5 * math.pi, alphas, length).compliance),
                            (change[0] - change[1]) / (0.002 * deficit), 1e-5)
    # ring without film (h / r = 1e-12), r = R / 5, outside a post and inside a well: A is off by a fifth, dA/dm by a
    # quarter and a half from a straight corner
    def ring(ratio, bend):
        return fillet(deficit, 0.5 * math.pi, np.full(2, 1e-54), _S, None, bend * math.sqrt(0.5) * ratio * deficit / _S)
    unit = (_S / deficit) ** 2
    for name, side in (('post', 1), ('well', -1)):
        found, near = ring(0.2, -side), [_ring_area(radius, side) for radius in (4.99, 5.0, 5.01)]
        checks.add_relative(f'area_{name}', float(found.area) / unit, near[1], 5e-4)
        # A = r^2 a(R / r): dA/dm = (r^2 / D) (2 a - R / r a')
        checks.add_relative(f'compliance_{name}', float(found.compliance) * deficit / unit,
                            2.0 * near[1] - 5.0 * (near[2] - near[0]) / 0.02, 1e-3)
    checks.add_relative('no_ring', float(ring(0.0, 0.0).area) / unit, _ROUND, 1e-9)
    # square hole of half side 100 nm where round gas would close (hole_filling 'automatic'): the feet have not met yet
    limit = -float(cole_saam_limit(100.0 * _NM, _ALPHA, _SIGMA, _RHO)[1])
    share = float(closed(limit, 0.5 * math.pi, (_ALPHA,) * 2).foot[0]) / (100.0 * _NM)
    checks.add('hole_limit', 0.85 < share < 1.0, share)
    return checks.result()


# ---- the solvers of the wave cases
def _state():
    from .solver import HeliumState
    return HeliumState(0.5, _RHO, _SIGMA, lambda local: np.full(np.shape(local), _FRACTION))


def _amount(thickness):
    from .laws import HELIUM_4_MASS
    from .solver import PRESSURE_RATIO, Filling
    return Filling(PRESSURE_RATIO, math.exp(-_ALPHA / thickness ** 3 * HELIUM_4_MASS / (K_B * 0.5)))


def _finished(film, corners, thickness):
    film.wall_curvature = False                # the closed forms: the same film on floor and wall
    if corners:
        film.add_corner_helium('corners')
    film.finalize()
    film.step()
    return film


def _post(order=0, thickness=_FILM, corners=True, slot=False, setting=None, near=()):
    """Solver of a post on a plate, both coated; slot: a ring slot 1 um wide in the plate, full of it; setting(film);
    near: distances [m] of more nodes from the corner."""
    from ...fem.domain import TriangleDomain
    from .selftests_filling import _rectangles
    from .solver import ALPHA_ARRAY
    from .solver_outline import AxisymmetricFilmPhysics
    r = np.sort(np.concatenate([[0.0, 0.5 * _POST], np.linspace(_POST, _FLOOR, 16), _POST + np.array(near)]))
    mesh = _rectangles(r, np.sort(np.concatenate([[-2.0 * _UM, -1.0 * _UM], np.linspace(0.0, _WALL, 14), near])))
    radius, z = mesh.points[mesh.triangles].mean(axis=1).T
    column = (np.abs(radius - 17.5 * _UM) < 0.5 * _UM) & (z < 0.0) & (z > -1.0 * _UM) & slot
    domain = TriangleDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = AxisymmetricFilmPhysics(domain, azimuthal_order=order, filling=_amount(thickness), helium=_state())
    film.add_region('coating', ((z < 0.0) | (radius < _POST)) & ~column, _ALPHA)
    if slot:
        film.add_filled('full', column)
    if setting is not None:
        setting(film)
    return _finished(film, corners, thickness)


def _groove(shape, corners=True):
    """3D solver of a right-angled groove along x, waves up to cos(pi x / 20 um): 'steps', a floor of 12 um and a wall
    of 8 um along the axes; 'half', a V of two faces of 12 um cut at its mirror plane."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from .solver import ALPHA_ARRAY
    from .solver_surface import SurfaceFilmPhysics
    x = np.linspace(0.0, _LONG, 9)             # quadratic cells, wave of 8 cells: (k h)^4 / 1440 = 3e-4
    if shape == 'steps':
        grid = structured_box_mesh(x, np.concatenate([[-_UM], np.linspace(0.0, _SIDES[0], 7)]),
                                   np.concatenate([[-_UM], np.linspace(0.0, _SIDES[1], 5)]))
        mesh, centres = grid, grid.points[grid.tets].mean(axis=1)
        solid = (centres[:, 1] < 0.0) | (centres[:, 2] < 0.0)
    else:
        grid = structured_box_mesh(x, np.linspace(0.0, _SIDES[0] / math.sqrt(2.0), 7), np.array([-1.0, 0.0, 1.0]) * _UM)
        solid = grid.points[grid.tets].mean(axis=1)[:, 2] < 0.0
        mesh = build_tetrahedron_mesh(grid.points + grid.points[:, 1:2] * [0.0, 0.0, 1.0], grid.tets)
    domain = TetrahedronDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = SurfaceFilmPhysics(domain, filling=_amount(_FILM), helium=_state(),
                              mirror_axes=(1,) if shape == 'half' else ())
    film.add_region('coating', solid, _ALPHA)
    return _finished(film, corners, _FILM)


_LONG, _SIDES = 20e-6, (12e-6, 8e-6)


def _wavenumber(omega) -> float:
    """k of omega^2 = (rho_s / rho) h k^2 (f + s k^2)."""
    force, wanted = 3.0 * _ALPHA / _FILM ** 4, omega ** 2 / (_FRACTION * _FILM)
    return math.sqrt((math.sqrt(force ** 2 + 4.0 * _S * wanted) - force) / (2.0 * _S))


def _zeros(function, count) -> np.ndarray:
    """The lowest `count` zeros [rad/s] > 0 of a function of omega."""
    from scipy.optimize import brentq
    omegas = np.linspace(1e-3, 6.0, 3000) * _omega(1e5)
    values = np.array([function(omega) for omega in omegas])
    crossed = np.flatnonzero(values[1:] * values[:-1] < 0.0)[:count]
    return np.array([brentq(function, omegas[k], omegas[k + 1], xtol=1e-6) for k in crossed])


def _post_waves(order, count, corners) -> np.ndarray:
    from scipy.special import jv, jvp, yv, yvp
    _, area, compliance = _corner(_FILM, -math.sqrt(0.5) / _POST) if corners else (0.0, 0.0, 0.0)
    q = order / _POST

    def mismatch(omega):
        k = _wavenumber(omega)
        kappa = complex(k ** 2 - q ** 2) ** 0.5
        outer = yvp(order, k * _FLOOR), jvp(order, k * _FLOOR)
        value = jv(order, k * _POST) * outer[0] - yv(order, k * _POST) * outer[1]
        slope = k * (jvp(order, k * _POST) * outer[0] - yvp(order, k * _POST) * outer[1])
        cosine, sine = np.cos(kappa * _WALL), kappa * np.sin(kappa * _WALL)
        held = (omega ** 2 * compliance - _FRACTION * area * q ** 2) * value * cosine
        return float((held + _FRACTION * _FILM * (slope * cosine + sine * value)).real)
    return _zeros(mismatch, count)


def _turning_waves(quanta, near) -> np.ndarray:
    """Waves of order 1 of _post_waves next to `near` [rad/s] under a current of so many quanta around the post, v =
    kappa n / (2 pi r): film and corner see omega - v / r. Without surface tension of the waves."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    from .laws import CIRCULATION_QUANTUM
    _, area, compliance = _corner(_FILM, -math.sqrt(0.5) / _POST)
    turn, square = _FRACTION * quanta * CIRCULATION_QUANTUM / (2.0 * math.pi), 3.0 * _ALPHA / _FILM ** 3 * _FRACTION

    def mismatch(omega):
        def slopes(r, y):
            return y[1] / r, (1.0 / r - r * (omega - turn / r ** 2) ** 2 / square) * y[0]
        value, slope = solve_ivp(slopes, (_FLOOR, _POST), (1.0, 0.0), 'DOP853', rtol=1e-9, atol=1e-12).y[:, -1]
        seen = omega - turn / _POST ** 2
        kappa = complex(seen ** 2 / square - _POST ** -2) ** 0.5
        cosine, sine = np.cos(kappa * _WALL), kappa * np.sin(kappa * _WALL)
        return float(((seen ** 2 * compliance - _FRACTION * area / _POST ** 2) * value * cosine
                      + _FRACTION * _FILM * (slope / _POST * cosine + sine * value)).real)
    return np.array([brentq(mismatch, 0.97 * omega, 1.03 * omega, xtol=1e-3) for omega in near])


def _groove_waves(widths, share, count, corners=True) -> np.ndarray:
    _, area, compliance = _corner(_FILM) if corners else (0.0, 0.0, 0.0)
    found = []
    for number in range(3):
        q = number * math.pi / _LONG

        def mismatch(omega, q=q):
            kappa = complex(_wavenumber(omega) ** 2 - q ** 2) ** 0.5
            cosines = [np.cos(kappa * width) for width in widths]
            sines = [kappa * np.sin(kappa * width) for width in widths]
            flux = sum(sine * math.prod(cosines[:k] + cosines[k + 1:]) for k, sine in enumerate(sines))
            held = share * (omega ** 2 * compliance - _FRACTION * area * q ** 2)
            return float((held * math.prod(cosines) + _FRACTION * _FILM * flux).real)
        found += list(_zeros(mismatch, count))
    return np.sort(found)[:count]


def _add_waves(checks, name, film, expected, tolerance=_WAVE_TOLERANCE) -> None:
    film.solve_eigenfrequencies(len(expected))
    found = np.sort([mode.omega.real for mode in film.eigen_solve.modes])
    checks.add_error(f'{name}_frequency', float(np.abs(found / expected - 1.0).max()), tolerance,
                     found=(found / (2.0 * math.pi)).tolist(), expected=(expected / (2.0 * math.pi)).tolist())
    checks.add_error(f'{name}_equipartition', max(mode.equipartition_error for mode in film.eigen_solve.modes), 1e-7)


# ---- superfluid_film_corner_post (no runs)
def _check_post(results_by_name):
    from .laws import CIRCULATION_QUANTUM
    from .vortices import film_vortices
    checks = SubChecks()
    radius, area, _ = _corner(_FILM, -math.sqrt(0.5) / _POST)
    for order in (0, 1):
        film = _post(order)
        checks.add(f'm{order}_quiet', not film.runtime_warnings, list(film.runtime_warnings))
        _add_waves(checks, f'm{order}', film, _post_waves(order, 3, True))
        bare = _post(order, corners=False)
        expected = _post_waves(order, 3, False)
        _add_waves(checks, f'm{order}_without', bare, expected)
        checks.add_bound(f'm{order}_slower', float((_post_waves(order, 3, True) / expected).min()), 0.8)
        coated = math.pi * (_FLOOR ** 2 - _POST ** 2) + 2.0 * math.pi * _POST * _WALL
        percent = 100.0 * (2.0 * math.pi * _POST * _corner(_FILM, -math.sqrt(0.5) / _POST)[2]
                           / (coated * _FILM ** 4 / (3.0 * _ALPHA)))
        checks.add('warned_without', any(f'{float(f"{percent:.2g}"):g} % of what' in text
                                         for text in bare.runtime_warnings), list(bare.runtime_warnings))
        shares = [film.corner_share(mode) for mode in film.eigen_solve.modes]
        checks.add(f'm{order}_share', all(0.0 < share < 1.0 for share in shares), shares)
    row, = film.corner_helium().table()
    for name, value in (('radius', radius), ('cross_section', area), ('volume', 2.0 * math.pi * _POST * area),
                        ('length', 2.0 * math.pi * _POST), ('opening', 90.0)):
        checks.add_relative(name, row[name], value, 1e-5)
    # a current around the post, 20 quanta (0.03 m/s): film and corner flow along
    film = _post(1, setting=lambda solver: film_vortices(solver).add_ring('current', 20, 1))
    checks.add('current_quiet', not film.runtime_warnings, list(film.runtime_warnings))
    film.solve_eigenfrequencies(3)
    rest = _post_waves(1, 3, True)
    expected = (_turning_waves(20, rest) - _turning_waves(-20, rest)) / (2.0 * math.pi)
    rows, _ = film.vortices.splitting(film.eigen_solve)
    rows = [row for row in rows if row[2] == 'total']
    for column, name in ((8, 'splitting'), (9, 'first_order')):
        checks.add_error(name, float(np.abs([row[column] for row in rows] / expected - 1.0).max()), 1e-3)
    turn, bare = 20 * CIRCULATION_QUANTUM / (2.0 * math.pi), copy(film.vortices)
    bare.solver = copy(film)
    bare.solver.corner_helium = lambda: None                 # the totals of the film alone
    full, alone = film.vortices.totals(1e-10), bare.totals(1e-10)
    # v^2 / 2 draws helium off the corner: A ~ D^-2, D = alpha / d^3 + (rho_s / rho) v^2 / 2: 3.3e-4,
    # and a tenth less of it for the bend
    drawn = (1.0 + _FRACTION * (turn / _POST) ** 2 / 2.0 * _FILM ** 3 / _ALPHA) ** -2
    flux = 2.0 * math.pi * _RHO * _FRACTION * area * drawn * turn
    checks.add_relative('corner_momentum', full['angular_momentum'] - alone['angular_momentum'], flux * _POST, 1e-4)
    checks.add_relative('corner_energy', full['kinetic_energy'] - alone['kinetic_energy'],
                        0.5 * flux * turn / _POST, 1e-4)
    # both growing fields: the helium of a full slot (potential) and of the corner (cross-section)
    film = _post(slot=True)
    film.solve_eigenfrequencies(2)
    checks.add_error('slot_equipartition', max(mode.equipartition_error for mode in film.eigen_solve.modes), 1e-7)
    for number, mode in enumerate(film.eigen_solve.modes, 1):
        film_side = film.film.inertia @ mode.eta
        corner_side = _RHO * 2.0 * math.pi * _POST * mode.extra['corner'].real
        checks.add_error(f'slot_conserved_{number}', abs(float(film_side.sum() + corner_side.sum()))
                         / float(np.abs(film_side).sum()), 1e-8)
    return checks.result()


# ---- superfluid_film_corner_groove (no runs)
def _check_groove(results_by_name):
    checks = SubChecks()
    film = _groove('steps')
    _add_waves(checks, 'steps', film, _groove_waves(_SIDES, 1.0, 4))
    row, = film.corner_helium().table()
    checks.add_relative('length', row['length'], _LONG, 1e-9)
    checks.add_relative('foot_share', row['foot_share'], (_corner(_FILM)[0] + 1.5 * _FILM) / (2.0 * _SIDES[1]), 1e-6)
    # <z> over the moving arc and the plain mean of its square, above both walls (selftests_corners_coupled.py "Light")
    radius, volume = _corner(_FILM)[0], _LONG * _corner(_FILM)[1]
    points, normals, shares = film.corner_helium().arcs()
    mean = (points * shares[:, None, :, None]).sum(axis=2)
    height = (1.0 - (0.25 * math.pi - 0.5) / (2.0 - 0.5 * math.pi)) * radius + 1.5 * _FILM
    checks.add_error('arc_heights', float(np.abs(mean / height - [0.0, 1.0, 1.0]).max()), 1e-6)
    centre = (radius + 1.5 * _FILM) * np.array([0.0, 1.0, 1.0])
    checks.add_error('arc_normals', float(np.abs(normals[:, None] * radius + points - centre).max()) / radius, 1e-9)
    checks.add_relative('volume', film.scalars()['helium_in_corners'], volume, 1e-5)
    half = _groove('half')
    _add_waves(checks, 'half', half, _groove_waves(_SIDES[:1], 0.5, 4))
    points = half.corner_helium().arcs()[0]
    checks.add('half_arc_drawn', bool((points[..., 1] > 0.0).all() and (points[..., 2] > points[..., 1]).all()))
    checks.add_relative('half_volume', half.scalars()['helium_in_corners'], 0.5 * volume, 1e-5)
    bare = _groove('steps', corners=False)
    checks.add('no_scalar_without', 'helium_in_corners' not in bare.scalars() and bare.film.corners is None)
    return checks.result()


# ---- superfluid_film_corner_terms (no runs): friction, heat, a uniform push, the checks, a hole that fills by itself
def _check_terms(results_by_name):
    from .corners import check_feet, check_speed, missed_text
    from .thin_film import thickness_texts
    from .filling import FACET_TURN
    from .linear import DrivenFilm
    from .modes import solve_film_modes
    from .selftests_auto_filling import _automatic, _limits
    from .selftests_filled import _mirrored_plate, _pressure, _refused
    from .thermal import FilmHeat, FilmHeatModel, corner_mesh_shift, mode_losses, vapour_exchange
    checks = SubChecks()
    film = _post(1)
    bare = solve_film_modes(film.film, 0.0, 1).modes[0]
    damped, rate = film.new_film(), 0.02 * bare.omega.real
    damped.add_flow_damping(rate)
    mode, = solve_film_modes(damped, bare.frequency, 1).modes
    checks.add_relative('friction', mode.omega.imag, 0.5 * rate, 1e-9)       # Q = omega / Gamma: Im omega = Gamma / 2
    warm = film.new_film()
    heat = FilmHeat(warm, 1.2, entropy=50.0, specific_heat=300.0, conductivity=0.1, conductance=300.0,
                    exchange=vapour_exchange(1.2, 2.1e4, 80.0, 0.8, film.profile.chemical_potential))
    mode, = solve_film_modes(warm, bare.frequency, 1).modes
    losses = mode_losses(heat, mode)
    told = [value for name, value in losses.items() if name.startswith('q_') and name not in ('q_total', 'q_other')]
    checks.add_relative('heat_balance', sum(1.0 / value for value in told), 1.0 / losses['q_total'], 1e-6, **losses)
    # heat of the corner on elements of 1 um, wider than the film needs for it, and on fine ones there
    def warmed(solver):
        model = solver.film_heat = FilmHeatModel(0.5)
        model.name, model.entropy, model.specific_heat, model.conductivity = 'warm', 0.86, 5.0, 1e-5
        model.vapour = (1.8e4, 2e-3, 1.0)
        solver.add_linear_term('warm', model.add_terms)
    waves, told = [], []
    for near in ((), 0.8 * _UM * 0.5 ** np.arange(6)):
        warm = _post(1, setting=warmed, near=near)
        warm.target_frequency = bare.frequency
        solved = warm.solve_eigenfrequencies(1)
        waves.append(solved.modes[0])
        told.append([text for text in solved.info['warnings'] if 'hangs on the mesh' in text])
        if not len(near):
            fields = waves[0].eta, waves[0].phi_amplitude, waves[0].extra['temperature']
            energy = sum(warm.film_heat.heat.energy(*fields, corner=waves[0].extra['corner']))
            shift = corner_mesh_shift(warm.film_heat.heat, warm.corner_helium(), warm.law.restoring(
                warm.film.thickness), waves[0].omega.real, waves[0].extra['corner'], energy)[0].sum()
    checks.add('heat_on_wide_elements', len(told[0]) == 1 and 'do not trust its Q' in told[0][0], told[0])
    checks.add('heat_on_fine_elements', not told[1], told[1])
    checks.add_error('mesh_shift', abs(waves[0].omega + shift - waves[1].omega) / abs(waves[1].omega - waves[0].omega),
                     0.1, shift=[shift.real, shift.imag], omegas=[str(wave.omega) for wave in waves])
    # helium that turns like a solid: every frequency moves by the turns, by rho_s / rho of the turns
    rate, space, lines = 2.0e3, film.static_space, film.corners
    turned, velocity = film.new_film(), np.zeros((film.static_space.n_elements, film.static_space.n_points, 2))
    velocity[..., 1] = rate * space.radius
    speed = lines.along(space, velocity)              # r v = W r^2 continued by a straight line: (1 um / R)^2 / 100
    checks.add_error('turns_with_the_film', float(np.abs(speed / (rate * _POST) - 1.0).max()), 2e-4)
    turned.add_background_flow(velocity, corner_speed=np.full(speed.shape, rate * _POST))
    carried = turned.grown_flow + 1j * _FRACTION * rate * turned.grown_inertia
    checks.add_error('solid_turn', abs(carried).max() / (rate * abs(turned.grown_inertia).max()), 1e-9)
    mode, = solve_film_modes(turned, bare.frequency, 1).modes
    checks.add_relative('solid_turn_wave', mode.omega.real - bare.omega.real, _FRACTION * rate, 1e-6)
    heat = FilmHeat(turned, 1.2, entropy=50.0, specific_heat=300.0, conductivity=0.1, conductance=300.0)
    losses = mode_losses(heat, solve_film_modes(turned, bare.frequency, 1).modes[0])
    told = [value for name, value in losses.items() if name.startswith('q_') and name not in ('q_total', 'q_other')]
    checks.add_relative('heat_balance_turning', sum(1.0 / value for value in told), 1.0 / losses['q_total'], 1e-6,
                        **losses)
    # a push: over the whole film nothing moves
    even = _post()
    system, omega = even.new_film(), 1.1 * bare.omega.real
    system.add_flow_damping(rate)
    driven = DrivenFilm(system)
    level = driven.solve(omega, {'phi': system.potential_source(1.0)})
    part = driven.solve(omega, {'phi': system.potential_source(
        (even.static_space.points[..., 0] > 1.5 * _POST).astype(np.float64))})
    checks.add_bound('uniform_push', float(np.abs(level.eta).max() / np.abs(part.eta).max()), 1e-8)
    checks.add_bound('corner_moves', float(np.abs(level.extra['corner']).max() / np.abs(part.extra['corner']).max()),
                     1e-8)
    # the same through the solver; eta^H times the equation of phi (eta: film and corner): Im(eta^H F) = (Gamma / omega)
    # phi^H L phi, the power of the push goes into friction
    even.add_linear_term('friction', lambda _, linear: linear.add_flow_damping(rate))
    even.add_drive('push', lambda solver, linear, _: {'phi': linear.potential_source(
        (solver.space.points[..., 0] > 1.5 * _POST).astype(np.float64))})
    even.invalidate()
    even.step()
    even.solve_frequency_response(omega / (2.0 * math.pi))
    answer = even.response
    checks.add_error('driven_by_solver', float(np.abs(answer.eta - part.eta).max() / np.abs(part.eta).max()), 1e-9)
    load = system.potential_source((even.static_space.points[..., 0] > 1.5 * _POST).astype(np.float64))
    brought = np.vdot(np.concatenate([answer.eta, answer.extra['corner']]), load).imag
    lost = rate / omega * np.vdot(answer.phi_amplitude, system.film_flux() @ answer.phi_amplitude).real
    checks.add_relative('power_of_push', float(brought), float(lost), 1e-8)
    # reach of the fillet: r + 3 h / 2 = 3.13 + 0.02 um at 15 nm is 0.32 of the radius of the post, 14.5 um at 25 nm too
    # much
    thick = _post(thickness=15.0 * _NM)
    told, well = thick.runtime_warnings, copy(thick.corners)
    well.bend = -well.bend                     # inside a round blind hole
    told_well = check_feet(well, thick.corner_helium(), thick.helium, 'film')
    checks.add('foot_well', '0.56 x its radius' in told_well and not any('blind' in text for text in told), told_well)
    checks.add('foot_warns', any('0.32 x' in text for text in told), list(told))
    _refused(checks, 'foot_too_long', 'would meet', lambda: _post(thickness=25.0 * _NM))
    told = [text for text in _post(thickness=25.0 * _NM, corners=False).runtime_warnings if 'corners' in text]
    checks.add('no_number_too_long', len(told) == 1 and 'does not fit' in told[0] and '%' not in told[0], told)
    full = replace(thick.profile, chemical_potential=np.abs(thick.profile.chemical_potential))    # above saturation
    told = missed_text(thick.static_space, thick.law, thick.corners, thick.helium, full, thick._rest_potential)
    checks.add('no_end_above_saturation', 'without end' in told, told)
    # against a post of radius 5 um on a film free plate edge: thickness / radius, (h / (h + d))^3 of a plate of d
    space, areas = film.static_space, film.part_areas

    def thick_texts(space, height, bends, mirrors=()):
        found = thickness_texts(space, ~space.free_surface, np.full(space.n_elements, height), areas, bends, mirrors, str)
        return {key: text for key, text in found}
    bends = film._wall_bends()
    checks.add_relative('bend_of_post', float(bends.max()), 1.0 / _POST, 1e-9)
    told = [thick_texts(space, share * _POST, bends) for share in (0.09, 0.12)]
    # half of a plate 4 um thick above a mirror plane, h = 3 um: 100 (3 / 7)^3 = 7.9 %; its image is the second face
    told.append(thick_texts(space, 3.0 * _UM, 0.0 * bends, (1,)))
    checks.add('too_thick_for_the_body', list(told[-1]) == ['body'] and ' 8 %' in told[-1]['body'], told[-1])
    checks.add('too_thick_for_the_wall', 'bend' not in told[0] and '12 %' in told[1].get('bend', ''), told)
    lines, held, radius = film.corners, film.corner_helium(), _corner(_FILM)[0]

    def speed(value, share=0.1):
        return check_speed(lines, held, film.helium, math.sqrt(value * _S / radius ** 3), np.array([share]), 1.0,
                           'film')
    checks.add('speed', not speed(0.29) and 'rounded shape' in speed(0.31) and not speed(10.0, 0.009), speed(0.31))
    _refused(checks, 'too_fast', 'resonance of the corner', lambda: speed(3.1))
    # square hole of half side 100 nm, an eighth drawn: a corner line of half its depth while open, none when full
    fills = _limits(100.0 * _NM)[0]

    def setting(solver):
        _automatic('adding')(solver)
        solver.add_corner_helium('corners', FACET_TURN)
    hole = _mirrored_plate((), 'square', count=2, filling=_pressure(0.98 * fills), setting=setting,
                           axes=np.array([100e-9, 100e-9]))
    row, = hole.corner_helium().table()
    checks.add_relative('hole_corner_length', row['length'], 60.0 * _NM, 1e-9)
    checks.add_relative('hole_corner_reach', row['foot_share'],
                        (_corner(0.98 * fills)[0] + 1.47 * fills) / (200.0 * _NM), 1e-6)
    checks.add_error('hole_equipartition', max(mode.equipartition_error for mode in hole.eigen_solve.modes), 1e-7)
    hole.filling = _pressure(1.02 * fills)
    hole.invalidate()
    hole.step()
    checks.add('full_hole_without', hole.holes.full.all() and hole.corners is None and hole.corner_volume == 0.0)
    for name, text, change in (('time', 'time-dependent', {'time_stepper': film}),
                               ('vortices', 'vortices', {'vortices': film})):
        other = _post()
        vars(other).update(change)
        if name == 'vortices':
            other.refuse_corners()                         # an outline takes them, a vibrating one does not
            other.solid_name = 'solid'
        _refused(checks, f'refuses_{name}', text, other.refuse_corners)
    return checks.result()


# ---- superfluid_film_corner_volume: the model path; all the helium is given as that of a film of 10 nm and its corner
def _post_spec(corners=True, study=None, features=(), **settings):
    """The post of _post on triangles of 1.5 um."""
    base = 3.0 * _UM
    volume = _FILM * _coated_area() + 2.0 * math.pi * _POST * _corner(_FILM, -math.sqrt(0.5) / _POST)[1]
    given = [FeatureSpec('corners', 'corner_helium'), FeatureSpec('lines', 'corner_table')] if corners else []
    spec = _spec(
        'post on a plate, helium in its corner', DomainSpec(size_x=_FLOOR, size_y=base + _WALL), _triangles(1.5 * _UM),
        _OUTLINE, {'filling': 'volume', 'volume': volume, 'wall_curvature': False, **settings},
        [_film('post', 'plate'), *given, FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table'),
         *features],
        study or _modes_study(2),
        [GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _FLOOR, 'y1': base}),
         GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': base, 'x1': _POST, 'y1': base + _WALL})])
    spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}')
                           for name in ('film_volume', *(('helium_in_corners',) if corners else ()))]
    return spec


def _coated_area() -> float:
    return math.pi * (_FLOOR ** 2 - _POST ** 2) + 2.0 * math.pi * _POST * _WALL


def _volume_specs():
    return {'corners': _post_spec(), 'without': _post_spec(False)}


def _check_volume(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    results = results_by_name['corners']
    derived = results.summary()['derived']
    radius, area, _ = _corner(_FILM, -math.sqrt(0.5) / _POST)
    held = 2.0 * math.pi * _POST * area
    checks.add_relative('film_volume', float(derived['film_volume']), _FILM * _coated_area(), 1e-6)
    checks.add_relative('helium_in_corners', float(derived['helium_in_corners']), held, 1e-5)
    checks.add_relative('all_the_helium', float(derived['film_volume']) + float(derived['helium_in_corners']),
                        _FILM * _coated_area() + held, 1e-9)
    checks.add_relative('chemical_potential', _column(results, 'chemical_potential', 'rest')[0], -_ALPHA / _FILM ** 3,
                        1e-5)
    checks.add_relative('table_radius', _column(results, 'radius', 'lines')[0], radius, 1e-5)
    frequencies = np.sort(_column(results, 'frequency'))
    checks.add_error('frequency', float(np.abs(2.0 * math.pi * frequencies / _post_waves(0, 2, True) - 1.0).max()),
                     2e-3)
    checks.add_bound('corner_share', float(_column(results, 'corner_share').min()), 0.0, at_least=True)
    _add_equipartition(checks, 'corners', results)
    without = results_by_name['without']
    checks.add('no_column_without', 'corner_share' not in without.result(_PHYSICS, _TABLE)['columns'])
    checks.add_relative('film_alone', float(without.summary()['derived']['film_volume']), _FILM * _coated_area() + held,
                        1e-9)
    checks.add('warns_without', 'corner_helium' in ' | '.join(without.summary().get('warnings') or []))

    def errors(model):
        return ' | '.join(issue.message for issue in validate(model) if issue.level == 'error')
    checks.add('accepted', not errors(_post_spec()), errors(_post_spec()))
    flowing = _post_spec(azimuthal_order=1, features=[FeatureSpec('pairs', 'vortex_splitting'), FeatureSpec(
        'flow', 'persistent_current', params={'quantum_number': 1})])
    checks.add('accepts_current', not errors(flowing), errors(flowing))
    table = _post_spec(False, features=[FeatureSpec('lines', 'corner_table')])
    signal = FeatureSpec('start', 'initial_thickness', params={'relative': 'cos(x)'})
    for name, text, model in (
            ('table_alone', 'corner_helium', table),
            ('no_tension', 'surface tension rounds', _post_spec(surface_tension=False)),
            ('twice', 'keep one', _post_spec(features=[FeatureSpec('more', 'corner_helium')])),
            ('shift', 'without corners', _post_spec(features=[FeatureSpec('shift', 'mode_nonlinearity')])),
            ('time', 'works in', _post_spec(features=[signal], study=StudySpec(type=TIME_DEPENDENT_STUDY)))):
        checks.add(f'refuses_{name}', text in errors(model), errors(model))
    return checks.result()


CORNER_CASES = (
    SelfTestCase(
        'superfluid_film_corner_rest', 'Superfluid film: the round helium in an inner corner',
        'Cross-section and its change with the chemical potential at openings of 60, 90 and 120 degrees, between two '
        'solids and with retardation, against the film equation integrated along the walls; rings '
        'around a post and in a well against surfaces of constant mean curvature; the reach in a square hole at the '
        'film that fills it.', no_runs,
                 _check_rest),
    SelfTestCase(
        'superfluid_film_corner_post', 'Superfluid film: waves around the foot of a post',
        'Waves of order 0 and 1 on a plate and the post on it, joined by the helium in the corner, against Bessel and '
        'cosine functions with its flow and compliance; without the feature the closed form without corner and a '
        'warning; splitting by a current around the post, its energy and angular momentum in the corner; a full slot '
        'in the plate as well.', no_runs, _check_post),
    SelfTestCase(
        'superfluid_film_corner_groove', 'Superfluid film: waves along a groove (3D)',
        'Two faces that meet at a right angle, waves across and along the edge against their closed form; a V-shaped '
        'groove cut at its mirror plane.', no_runs, _check_groove),
    SelfTestCase(
        'superfluid_film_corner_terms', 'Superfluid film: friction, heat, a push and limits of the helium in corners',
        'Q = omega / Gamma, the loss budget with evaporation and heat, the heat of the corner on '
        'elements too wide for it (warned) and on fine ones, a uniform push that moves nothing, the power of '
        'another one against friction, the checks of reach and speed, a square hole that loses its corners when it '
        'fills, and what is refused.', no_runs, _check_terms),
    SelfTestCase(
        'superfluid_film_corner_volume', 'Superfluid film: a given volume shared by film and corners',
        'Post on a plate through the model path: film and corner hold the volume at the chemical potential worked out '
        'by hand; tables, scalars, warning without the feature, refusals.', _volume_specs, _check_volume),
)
