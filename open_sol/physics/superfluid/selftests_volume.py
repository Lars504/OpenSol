"""Self-tests of superfluid helium that fills holes (volume.BulkPotential, LinearFilm.extend_potential): ripples of a
well in (r, z) and of a box, a plug between two free surfaces with its driven, damped and turning forms, and a meniscus
that breathes through the film around it."""
# Closed forms: free surface with the restoring coefficient f_m, helium of depth H on a floor, lap Phi = 0:
#   omega^2 = (rho_b / rho) k tanh(k H) (f_m + sigma k^2 / rho),   m_eff = rho^2 int |eta|^2 dA / (rho_b k tanh(k H)),
# round well of radius R: J_m'(k R) = 0; box a x b: k^2 = pi^2 (p^2 / a^2 + q^2 / b^2). A plug of length L with two free
# surfaces: H = L / 2, tanh for the waves that are even about its middle, coth for the odd ones; the plug as a whole
# (k -> 0, odd): omega_0^2 = 2 rho_b f_m / (rho L). A potential P e^{j omega t} per mass on one surface, damping Gamma:
#   eta = -(rho_b P / (rho L)) / (omega_0^2 - omega^2 + j omega Gamma)  there, the opposite on the other one.
# Drop (all of its surface free, l waves around): omega^2 = (rho_b / rho) (l / R) (f_m + sigma l (l + 1) / (rho R^2)),
# the flat-film operator of the model.
# Lumped meniscus: hole of radius R and depth H with a floor, film of thickness d from R to b R with phi = 0 at the end
# (a reservoir), 1 / omega^2 = I K. The meniscus is a parabola on a rim that rides on the film, which gives way over
# l = sqrt(sigma / (rho f)): x = 4 (l / R) K0(R / l) / K1(R / l); the film feels the potential ln(b R / r) / ln b:
#   K = rho pi R^4 (1 + x) / (8 sigma) + 2 pi R^2 [(b^2 - 1) / 4 - (ln b) / 2 - (ln b)^2 / 2] / (f (ln b)^2);
# film, and hole from the rim to the meniscus in functions J0(a_n r / R), J1(a_n) = 0, under a layer of thickness d:
#   I = rho ln(b) / (2 pi rho_s d)
#       + (rho / (rho_b pi R)) sum_n (1 + 8 / (a_n^2 (1 + x)))^2 / (a_n tanh(a_n H / R) + a_n^2 d / R).
# Without the layer the sum has no limit (linear.py header). Left out: corrections of order l / R of the small terms.
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from .selftests import _ALPHA, _RHO, _SIGMA

_RHO_BULK = 0.8 * _RHO          # superfluid density of the bulk
_FILM_FRACTION = 0.9
_RADIUS, _DEPTH = 100e-9, 60e-9
_MOUTH_FORCE = 3e9              # f_m [m/s^2]: about sigma k^2 / rho of the lowest ripples
_BESSEL = {0: (3.8317059702, 7.0155866698), 1: (1.8411837813, 5.3314427735)}      # zeros of J_m'
_WAVE_TOLERANCE = 2e-4          # quadratic elements: error ~ h^4, 1.5e-4 of the second wave on 16 x 8 cells


def _wave(wavenumber, ratio):
    """omega [rad/s] of the header; ratio: tanh or coth."""
    return np.sqrt(_RHO_BULK / _RHO * wavenumber * ratio * (_MOUTH_FORCE + _SIGMA * wavenumber ** 2 / _RHO))


def _well(order, both, radii=16, layers=8, polynomial=2):
    """(BulkPotential, film space of its free surfaces) of a round well; both: open below too."""
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .space_curve import outline_film_space
    from .volume import BulkPotential
    mesh = _rectangle_mesh(np.linspace(0.0, _RADIUS, radii + 1), np.linspace(0.0, _DEPTH, layers + 1))
    heights = mesh.points[mesh.edges][:, :, 1]
    mouths = np.flatnonzero((heights == mesh.points[:, 1].max()).all(axis=1) | (both & (heights == 0.0).all(axis=1)))
    filled = np.ones(mesh.n_elements, dtype=bool)
    bulk = BulkPotential(mesh, filled, polynomial, order, axis_x=0.0)
    return bulk, outline_film_space(mesh, mouths, ~filled, azimuthal_order=order, order=polynomial,
                                    filled_elements=filled)


def _surface(bulk, space, density=_RHO_BULK, extend=True):
    """LinearFilm of free surfaces alone."""
    from .linear import LinearFilm
    film = LinearFilm(space, thickness=0.0, restoring=_MOUTH_FORCE, superfluid_density=density, density=_RHO,
                      surface_tension=_SIGMA)
    if extend:
        film.extend_potential(*bulk.coupling(space, density))
    return film


def _check_modes(checks, name, film, expected, tolerance):
    """The lowest modes at target 0 against the ascending expected omega; equal energies, no net volume, small
    residual."""
    from .modes import solve_film_modes
    modes = solve_film_modes(film, 0.0, len(expected)).modes
    checks.add(f'{name}_count', len(modes) == len(expected), len(modes))
    if len(modes) != len(expected):
        return modes
    found = np.array([mode.omega.real for mode in modes])
    checks.add_error(f'{name}_frequency', float(np.abs(found / expected - 1.0).max()), tolerance,
                     found=(found / (2.0 * math.pi)).tolist(),
                     expected=(np.asarray(expected) / (2.0 * math.pi)).tolist())
    _check_identities(checks, name, film, modes)
    return modes


def _check_identities(checks, name, film, modes):
    checks.add_error(f'{name}_equipartition', max(mode.equipartition_error for mode in modes), 1e-8)
    checks.add_error(f'{name}_residual', max(mode.residual for mode in modes), 1e-7)
    if not film.space.azimuthal_order and not film.space.held.any():
        weights = film.space.load(1.0)
        checks.add_error(f'{name}_volume', max(abs(weights @ mode.eta) / (weights @ np.abs(mode.eta))
                                               for mode in modes), 1e-8)


# ---- superfluid_volume_ripples (no runs): wells and a box with a floor; the turning well
def _check_ripples(results_by_name):
    from ...fem.curved3d import curved_mesh
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .modes import solve_film_modes
    from .space_surface import surface_film_space
    from .volume import BulkPotential
    checks = SubChecks()
    for order, zeros in _BESSEL.items():
        bulk, space = _well(order, False)
        wavenumbers = np.array(zeros) / _RADIUS
        expected = _wave(wavenumbers, np.tanh(wavenumbers * _DEPTH))
        modes = _check_modes(checks, f'well_{order}', _surface(bulk, space), expected, _WAVE_TOLERANCE)
        checks.add_relative(f'well_{order}_volume_of_helium', bulk.volume, math.pi * _RADIUS ** 2 * _DEPTH, 1e-12)
    # all helium (rho_b = rho) in solid rotation v0 = W r along +phi: the wave exp(-j phi) is carried along, omega + W
    rate = 0.1 * expected[0]
    turning = _surface(bulk, space, density=_RHO)
    still = solve_film_modes(turning, 0.0, 1).modes[0].omega.real
    turning.add_background_flow(np.stack([np.zeros_like(space.radius), rate * space.radius], axis=-1))
    moving = solve_film_modes(turning, 1.1 * still / (2.0 * math.pi), 1).modes[0].omega.real
    checks.add_relative('well_turning', moving, still + rate, 1e-9)
    held = bulk.dof_values(space, modes[0].phi_amplitude, modes[0].extra['bulk'])[bulk.dof_points[:, 0] == 0.0]
    checks.add('well_axis_held', len(held) > 1 and not held.any(), len(held))

    # box: the lower half of the mesh would be solid; filled from `floor` up to the top
    sides, floor = (100e-9, 70e-9), 40e-9
    mesh = structured_box_mesh(np.linspace(0.0, sides[0], 9), np.linspace(0.0, sides[1], 7),
                               np.concatenate([[0.0], floor + _DEPTH * np.linspace(0.0, 1.0, 5)]))
    filled = mesh.centroids()[:, 2] > floor
    faces = np.flatnonzero((mesh.points[mesh.faces][:, :, 2] == mesh.points[:, 2].max()).all(axis=1))
    for polynomial, tolerance in ((2, 1.5e-3), (1, 3e-2)):
        bulk = BulkPotential(mesh, filled, polynomial)
        space = surface_film_space(mesh, faces, ~filled, order=polynomial, filled_elements=filled)
        numbers = np.array([(1, 0), (0, 1), (1, 1)]) if polynomial == 2 else np.array([(1, 0)])
        wavenumbers = math.pi * np.hypot(*(numbers / np.array(sides)).T)
        modes = _check_modes(checks, f'box_{polynomial}', _surface(bulk, space),
                             _wave(wavenumbers, np.tanh(wavenumbers * _DEPTH)), tolerance)
        mass = _RHO ** 2 * 0.5 * sides[0] * sides[1] / (_RHO_BULK * wavenumbers[0] * math.tanh(wavenumbers[0] * _DEPTH))
        checks.add_relative(f'box_{polynomial}_effective_mass', modes[0].effective_mass(), mass, 4.0 * tolerance)

    # drop: curved tetrahedra (the volume to 1e-3, five waves of l = 2 together)
    radius = _RADIUS
    mesh = curved_mesh(ball_mesh(6, radius), [sphere_surface(radius)])
    filled = np.ones(mesh.n_elements, dtype=bool)
    bulk = BulkPotential(mesh, filled, 2)
    space = surface_film_space(mesh, np.flatnonzero(mesh.face_elements[:, 1] < 0), ~filled, filled_elements=filled)
    checks.add_relative('drop_volume_of_helium', bulk.volume, 4.0 / 3.0 * math.pi * radius ** 3, 1e-3)
    degrees = np.repeat([1, 2], [3, 5])
    _check_modes(checks, 'drop', _surface(bulk, space),
                 np.sqrt(_RHO_BULK / _RHO * degrees / radius
                         * (_MOUTH_FORCE + _SIGMA * degrees * (degrees + 1) / (_RHO * radius ** 2))), 1.5e-3)
    return checks.result()


# ---- superfluid_volume_plug (no runs): a hole open at both ends, no film at all
def _check_plug(results_by_name):
    from .linear import DrivenFilm
    from .modes import solve_film_modes
    checks = SubChecks()
    bulk, space = _well(0, True)
    film = _surface(bulk, space)
    k = _BESSEL[0][0] / _RADIUS
    whole = math.sqrt(2.0 * _RHO_BULK * _MOUTH_FORCE / (_RHO * _DEPTH))
    expected = np.array([whole, _wave(k, math.tanh(0.5 * k * _DEPTH)), _wave(k, 1.0 / math.tanh(0.5 * k * _DEPTH))])
    modes = _check_modes(checks, 'plug', film, np.sort(expected), _WAVE_TOLERANCE)
    checks.add_error('plug_as_a_whole', abs(modes[int(np.argmin(expected))].omega.real / whole - 1.0), 1e-9)
    checks.add('one_part', space.n_components == 1, space.n_components)

    # uniform potential on the upper surface, damping of the film kind (a term of the film's dofs only)
    damping, omega, potential = 0.2 * whole, 0.8 * whole, 1e-3
    film.add_rate_term('phi', 'phi', -damping * film.inertia)
    upper = space.points[:, 0, 1] > 0.5 * _DEPTH
    driven = DrivenFilm(film)
    response = driven.solve(omega, {'phi': film.potential_source(np.where(upper, potential, 0.0)),
                                    'eta': np.zeros(space.n_dofs)})
    driven.release()
    size = _RHO_BULK * potential / (_RHO * _DEPTH) / (whole ** 2 - omega ** 2 + 1j * omega * damping)
    sizes = np.where(space.dof_points[:, 1] > 0.5 * _DEPTH, -size, size)
    checks.add_error('driven', float(np.abs(response.eta / sizes - 1.0).max()), 1e-9)
    values = bulk.dof_values(space, response.velocity_potential, 1j * response.extra['bulk'])
    slope = -_RHO * 1j * omega * size / _RHO_BULK       # Phi_z = rho eta_t / rho_b
    height = bulk.dof_points[:, 1]
    excess = values - values[np.argmin(height)] - slope * height
    checks.add_error('driven_potential', float(np.abs(excess).max() / abs(slope * _DEPTH)), 1e-9)
    damped = solve_film_modes(film, whole / (2.0 * math.pi), 1).modes[0].omega
    checks.add_error('damped', abs(damped / (math.sqrt(whole ** 2 - 0.25 * damping ** 2) + 0.5j * damping) - 1.0), 1e-8)
    return checks.result()


# ---- superfluid_volume_in_film (no runs): the coated top of a slab with a filled hole. d = 4 nm: the film is stiff
# beside the meniscus (l = 9 nm), so the hole breathes at the lumped frequency.
_FILM, _REACH = 4e-9, 2.0            # d [m], b
_LUMPED_TOLERANCE = 0.05


def _breathing():
    """omega [rad/s] of the lumped meniscus of the header, H = R."""
    from scipy.special import jn_zeros, kv
    force, log = 3.0 * _ALPHA / _FILM ** 4, math.log(_REACH)
    ratio = _RADIUS / math.sqrt(_SIGMA / (_RHO * force))
    rim = 4.0 / ratio * kv(0, ratio) / kv(1, ratio)
    compliance = (_RHO * math.pi * _RADIUS ** 4 / (8.0 * _SIGMA) * (1.0 + rim) + 2.0 * math.pi * _RADIUS ** 2 / force
                  * (0.25 * (_REACH ** 2 - 1.0) - 0.5 * log - 0.5 * log ** 2) / log ** 2)
    zeros = jn_zeros(1, 2000)                          # terms ~ 1 / a^2 beyond a = R / d = 25
    hole = np.sum((1.0 + 8.0 / (zeros ** 2 * (1.0 + rim))) ** 2
                  / (zeros * np.tanh(zeros) + zeros ** 2 * _FILM / _RADIUS)) / (math.pi * _RADIUS)
    return 1.0 / math.sqrt((log / (2.0 * math.pi * _FILM_FRACTION * _FILM) + _RHO / _RHO_BULK * hole) * compliance)


def _coated(space, bulk):
    """LinearFilm of film and mouths, by film_about."""
    from .laws import VanDerWaals
    from .linear import film_about
    density = np.where(space.free_surface, _RHO_BULK, _FILM_FRACTION * _RHO)
    film = film_about(space, _FILM, VanDerWaals(_ALPHA), density=_RHO, superfluid_density=density,
                      surface_tension=_SIGMA)
    if bulk is not None:
        film.extend_potential(*bulk.coupling(space, _RHO_BULK))
    return film


def _check_in_film(results_by_name):
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .modes import solve_film_modes
    from .space_curve import outline_film_space
    from .space_surface import surface_film_space
    from .volume import BulkPotential
    checks = SubChecks()
    healing = math.sqrt(_SIGMA * _FILM ** 4 / (3.0 * _RHO * _ALPHA))
    near = healing * np.array([0.35, 0.8, 1.5, 2.6, 4.5, 7.0])                    # grading on both sides of the rim
    radii = np.concatenate([[0.0], _RADIUS - near[::-1], [_RADIUS], _RADIUS + near, [_REACH * _RADIUS]])
    slab = _rectangle_mesh(radii, _RADIUS * np.array([0.0, 0.4, 0.7, 0.9, 1.0]))
    hole = slab.centroids()[:, 0] < _RADIUS
    top = np.flatnonzero((slab.points[slab.edges][:, :, 1] == slab.points[:, 1].max()).all(axis=1))
    bulk = BulkPotential(slab, hole, 2, axis_x=0.0)

    def ring():
        return outline_film_space(slab, top, ~hole, filled_elements=hole)
    space = ring()
    film = _coated(space, bulk)
    ones = np.ones(film.potential_stiffness.shape[0])
    excess = np.abs(film.potential_stiffness @ ones) / (abs(film.potential_stiffness) @ ones)
    checks.add_error('constant_potential', float(excess.max()), 1e-12)
    _check_identities(checks, 'ring', film, solve_film_modes(film, 0.0, 3).modes)

    space = ring()
    space.hold_dofs(space.dof_points[:, 0] > (1.0 - 1e-6) * _REACH * _RADIUS)
    film = _coated(space, bulk)
    modes = solve_film_modes(film, 0.0, 1).modes
    _check_identities(checks, 'breathing', film, modes)
    checks.add_relative('breathing_frequency', modes[0].omega.real, _breathing(), _LUMPED_TOLERANCE)

    # the same join on tetrahedra: a square hole through the middle of a slab, film on both faces, one part through the
    # hole
    width = 2.0 * _RADIUS
    side = np.linspace(0.0, width, 5)
    mesh = structured_box_mesh(side, side, np.linspace(0.0, _DEPTH, 3))
    centres = mesh.centroids()
    filled = (np.abs(centres[:, :2] - 0.5 * width) < 0.25 * width).all(axis=1)
    heights = mesh.points[mesh.faces][:, :, 2]
    faces = np.flatnonzero((heights == 0.0).all(axis=1) | (heights == mesh.points[:, 2].max()).all(axis=1))
    for polynomial in (1, 2):
        bulk = BulkPotential(mesh, filled, polynomial)
        space = surface_film_space(mesh, faces, ~filled, order=polynomial, filled_elements=filled)
        checks.add(f'slab_{polynomial}_one_part', space.n_components == 1, space.n_components)
        film = _coated(space, bulk)
        _check_identities(checks, f'slab_{polynomial}', film, solve_film_modes(film, 0.0, 4).modes)
    checks.add_relative('hole_volume', bulk.volume, 0.25 * width ** 2 * _DEPTH, 1e-12)

    # refusals
    apart = surface_film_space(mesh, faces, ~filled, filled_elements=filled)
    apart.links = apart.links[:0]
    checks.add_raises('parts_not_linked', lambda: bulk.coupling(apart, _RHO_BULK))
    checks.add_raises('other_order', lambda: BulkPotential(mesh, filled, 1).coupling(space, _RHO_BULK))
    wider = filled | (centres[:, 0] < 0.25 * width)
    checks.add_raises('other_volume', lambda: BulkPotential(mesh, wider, 2).split(space))
    with_pocket = hole | ((slab.centroids() - [radii[-2], 0.4 * _RADIUS]) * [1.0, -1.0] > 0.0).all(axis=1)
    pocket = outline_film_space(slab, top, ~with_pocket, filled_elements=with_pocket)
    checks.add_raises('no_mouth', lambda: BulkPotential(slab, with_pocket, 2, axis_x=0.0).split(pocket))
    checks.add_raises('volume_missing', lambda: _coated(space, None).system)
    checks.add_raises('film_flow_alone', lambda: film.flux_stiffness)
    checks.add_raises('flat_model', lambda: BulkPotential(_rectangle_mesh([0.0, 1.0], [0.0, 1.0]), None, 2))
    return checks.result()


SUPERFLUID_VOLUME_CASES = (
    SelfTestCase(
        'superfluid_volume_ripples', 'Superfluid volume: ripples of a well (r, z) and of a box (3D)',
        'Helium in a round well at azimuthal order 0 and 1 and in a box: two or three lowest waves of its free surface '
        f'against omega^2 = (rho_b / rho) k tanh(k H) (f + sigma k^2 / rho) to {_WAVE_TOLERANCE:g} (box: 1.5e-3, '
        'linear elements 3e-2), effective mass, equal kinetic and surface energy; helium that turns as a whole '
        'carries the wave of order 1 along (1e-9); no potential on the axis; a drop on curved tetrahedra, three and '
        'five equal waves.',
        no_runs, _check_ripples),
    SelfTestCase(
        'superfluid_volume_plug', 'Superfluid volume: a plug of helium between two free surfaces',
        'A round hole open at both ends without film: the plug as a whole at omega^2 = 2 rho_b f / (rho L) to 1e-9, '
        'ripples even and odd about its middle (tanh, coth); the plug driven by a potential on one surface and damped: '
        'complex height and potential inside to 1e-9, damped resonance.',
        no_runs, _check_plug),
    SelfTestCase(
        'superfluid_volume_in_film', 'Superfluid volume: a filled hole in a coated slab',
        'The film of a slab joined to a filled hole, outline and tetrahedra (linear, quadratic): a constant potential '
        'moves nothing, equal energies, held volume, one part through the hole; with a reservoir at the outer edge the '
        f'meniscus breathes at 1 / sqrt(I K) of the lumped picture within {_LUMPED_TOLERANCE:g}; mismatched spaces, a '
        'missing volume and a flat model are refused.',
        no_runs, _check_in_film),
)
