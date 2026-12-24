"""Self-tests of the helium in inner corners (corners.py) together with what the film couples to: a vibrating solid,
light and the return flow of steady evaporation, against closed forms."""
# Post on a plate and grooves of selftests_corners.py; A and C = dA/dm of its _corner, l the length of the corner line,
#   h the film, S its area, f = 3 alpha / h^4.
# Rigid motion: phi = V . x, eta = a = 0, all helium rho (h S + A l) goes along; at order 1 the amplitudes (1, 0, -1)
#   are two standing motions, twice that. Rocking about a point z0 under the corner, U = (z', -r, -z') with z' = z0: no
#   stretch, the share of Ma is 2 pi R [rho A (R^2 + 2 z0^2) - rho_s A z0^2].
# Dilation u = x: div_s u = 2, the corner line stretches by 1. Slower than every wave the helium has one chemical
#   potential: eta = m / f, a = C m, m = -(2 h S + A l) / Q, Q = S / f + C l, and the solid feels the spring rho (2 h S
#   + A l)^2 / Q. The round wall of the post (radius R, area S_p) gets flatter as it swells, which lowers the pressure
#   there by sigma / R: eta = (m + s / R) / f on it; with T = S_p s / (R f): m = -(2 h S + A l + T) / Q, spring rho
#   [(..)^2 / Q - T s / R].
# Light: resonance TM_M10 of an empty closed cylinder, radius b = 25 um, height H, E_z = J_M(k r) exp(-j M phi), k b =
#   2.40483 (M = 0), 9.93611 (M = 6). The solid has eps = 1 for the light and the helium eps_h = 1.001, so everywhere
#   p = -(omega / 2)(eps_h - 1) J_M^2 / (pi b^2 H J_(M+1)(k b)^2) (1e-3 apart between both directions of a surface). N
#   photons are the potential V = N hbar p / rho; at a held volume d omega = -(N hbar / rho) [int p^2 / f dA + C l p_a^2
#   - (int p / f dA + C l p_a)^2 / Q], and over all waves -2 N sum g0^2 / Omega. The corner of a round surface z = r + 3
#   h / 2 - r cos(f - 45 deg) from the post moves by w = sqrt(2) cos f - 1, |f| < 45 deg: p_a = <p(R + z)>, and at rest
#   p_i = int_0^1 2 t <p(R + t z)> dt, by adaptive quadrature. M = 0: 0.966, 0.977 of p at the edge; M = 6: 1.38, 1.24.
#   Mean height above both walls: <z> = r [1 - (pi / 4 - 1 / 2) / (2 - pi / 2)] + 3 h / 2 = 0.33505 r + 3 h / 2.
# Return flow: J = cos(q x) on a groove, chi = cos(q x) [c + b_i cosh(q (w_i - y))], c = 1 / (rho_s h q^2); at the
#   corner A q^2 chi_c = h (c - chi_c) q sum tanh(q w_i).
# Body on a soft ring through the model path: a light plate with a post, slow: omega / omega_bare = (1 + helium /
#   body)^(-1/2).
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0, HBAR
from ...model.schema import OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, PhysicsSpec, StudySpec
from .selftests import (_ALPHA, _FRACTION, _OUTLINE, _PHYSICS, _RHO, _TABLE, _column, _film, _modes_study, _spec,
                        _triangles)
from .selftests_corners import (_FILM, _FLOOR, _LONG, _POST, _S, _SIDES, _UM, _WALL, _coated_area, _corner, _groove,
                                _post, _post_spec)

_SLOW = 1e-4                                             # frequency of springs / lowest wave
_STIFF = 3.0 * _ALPHA / _FILM ** 4                       # f [m/s^2]


# ---- superfluid_film_corner_moving (no runs)
def _springs(film, shapes, mass, stiffness, gravity=None):
    from .wall_motion import moving_wall
    return moving_wall(film, shapes, np.diag(mass), np.diag(stiffness), gravity=gravity)


def _check_rigid(checks, name, solver, shapes, potential, up, helium):
    """Translations: shapes (n, 3, j), potential V . x (n, j), up (components,) of the first one, helium [kg] of
    each."""
    from .modes import solve_film_modes
    film, count = solver.new_film(), len(helium)
    wall = _springs(film, shapes, helium, helium, gravity=up)
    flow = film.potential_stiffness @ potential
    checks.add_error(f'{name}_flow', float(np.abs(flow - wall.carried).max() / np.abs(flow).max()), 1e-9)
    total = potential.T @ wall.carried + wall.added_mass
    checks.add_error(f'{name}_helium', float(np.abs(total - np.diag(helium)).max() / helium.max()), 1e-5)
    # a lift by 1 m is the potential g x 1 m everywhere
    lifted = np.concatenate([wall.lifted[:, 0], wall.lifted_corners[:, 0]])
    checks.add_error(f'{name}_weight', float(np.abs(lifted + film.potential_source(1.0)).max() / np.abs(lifted).max()),
                     1e-9)
    lowest = solve_film_modes(film, 0.0, 1).modes[0].omega.real
    springs = helium * (_SLOW * lowest * np.arange(1.0, count + 1.0)) ** 2
    expected, rate = np.sqrt(springs / (2.0 * helium)), 0.01 * lowest
    film.add_wall_motion(_springs(film, shapes, helium, springs))
    found = solve_film_modes(film, float(expected[0]) / (2.0 * math.pi), count).modes
    checks.add_error(f'{name}_frequency', 
                     float(np.abs(np.array([mode.omega.real for mode in found]) / expected - 1.0).max()), 1e-5)
    checks.add_error(f'{name}_equipartition', max(mode.equipartition_error for mode in found), 1e-7)
    film.add_flow_damping(rate)                          # a film that goes along does not rub
    mode, = solve_film_modes(film, float(expected[0]) / (2.0 * math.pi), 1).modes
    checks.add_bound(f'{name}_no_friction', abs(mode.omega.imag) / rate, 1e-5)


def _check_dilation(checks, name, solver, line):
    """u = x, line [m]: length of the corner line (half at a mirror plane)."""
    from .modes import solve_film_modes
    film, space = solver.new_film(), solver.space
    points = space.dof_points
    shapes = np.zeros((space.n_dofs, 3, 1))
    shapes[:, :points.shape[1], 0] = points
    ring = space.kind == 'outline'
    _, area, compliance = _corner(_FILM, -math.sqrt(0.5) / _POST if ring else 0.0)
    swept = 2.0 * _FILM * space.area + area * line
    room = space.area / _STIFF + compliance * line
    carried = _springs(film, shapes, [1.0], [1.0]).carried[:, 0]
    checks.add_relative(f'{name}_stretch', float(carried.sum()), _RHO * swept, 1e-5)
    drawn = line * _WALL * _S / (_POST * _STIFF) if ring else 0.0                                 # T
    level = -(swept + drawn) / room
    spring = _RHO * (level ** 2 * room - drawn * _S / _POST)
    slow = _SLOW * solve_film_modes(film, 0.0, 1).modes[0].omega.real
    film.add_wall_motion(_springs(film, shapes, [2.0 * spring / slow ** 2], [spring]))
    mode, = solve_film_modes(film, slow / (2.0 * math.pi), 1).modes
    checks.add_relative(f'{name}_spring', mode.omega.real, slow, 1e-5)
    amplitude = mode.extra['solid'][0]
    flat = points[:, 0] > (_POST + 3.0 * _UM if ring else -1.0)             # beside the turn of eta at the corner
    for part, values, expected in (('corner', mode.extra['corner'], compliance * level),
                                   ('film', mode.eta[flat], level / _STIFF)):
        checks.add_error(f'{name}_{part}', float(np.abs(values / amplitude / expected - 1.0).max()), 1e-4,
                         expected=expected)


def _check_moving(results_by_name):
    from .modes import solve_film_modes
    from .thermal import FilmHeat, mode_losses, vapour_exchange
    checks = SubChecks()
    ring = 2.0 * math.pi * _POST
    helium = _RHO * (_FILM * _coated_area() + ring * _corner(_FILM, -math.sqrt(0.5) / _POST)[1])
    posts = [_post(order) for order in (0, 1)]
    for order, vector, axis, up in ((0, (0.0, 1.0, 0.0), 1, (0.0, 1.0)), (1, (1.0, 0.0, -1.0), 0, (1.0, 0.0))):
        points = posts[order].space.dof_points
        shapes = np.broadcast_to(np.array(vector)[:, None], (len(points), 3, 1)).copy()
        _check_rigid(checks, f'post_m{order}', posts[order], shapes, points[:, [axis]], up,
                     np.array([helium * (1 + order)]))
    _check_dilation(checks, 'post', posts[0], ring)
    for shape, share, axes in (('steps', 1.0, (2, 0, 1)), ('half', 0.5, (2, 0))):
        solver = _groove(shape)
        points = solver.space.dof_points
        shapes = np.broadcast_to(np.eye(3)[:, axes], (len(points), 3, len(axes))).copy()
        line = share * _LONG
        _check_rigid(checks, shape, solver, shapes, points[:, axes], (0.0, 0.0, 1.0),
                     np.full(len(axes), _RHO * (_FILM * solver.space.area + line * _corner(_FILM)[1])))
        _check_dilation(checks, shape, solver, line)
    # rocking at order 1
    film, points, arm = posts[1].new_film(), posts[1].space.dof_points, 5.0 * _UM
    r, z = points[:, 0], points[:, 1] + arm
    flowing, carried, _, added = film.corners.wall_terms(np.stack([z, -r, -z], axis=1)[:, :, None])
    section = _RHO * _corner(_FILM, -math.sqrt(0.5) / _POST)[1]
    checks.add_error('rocking_stretch', float(np.abs(carried - flowing).max() / np.abs(flowing).max()), 1e-12)
    checks.add_relative('rocking_flow', float(flowing.sum()), _FRACTION * section * 2.0 * math.pi * arm, 1e-5)
    checks.add_relative('rocking_mass', float(added[0, 0]),
                        ring * section * (_POST ** 2 + (2.0 - _FRACTION) * arm ** 2), 1e-5)
    # a wall that bends and stretches near a wave: losses against the damping, all terms of friction and heat
    shapes = np.stack([1.0 + z / _POST, r / _POST, -0.5 * r / _POST], axis=1)[:, :, None]
    wave = solve_film_modes(film, 0.0, 1).modes[0]
    film.add_wall_motion(_springs(film, shapes, [helium], [8.0 * helium * wave.omega.real ** 2], (0.0, 9.81)))
    pair = solve_film_modes(film, wave.frequency, 2).modes
    checks.add_bound('crossing_shares', min(min(mode.solid_share, 1.0 - mode.solid_share) for mode in pair), 0.05,
                     at_least=True)
    checks.add_error('crossing_equipartition', max(mode.equipartition_error for mode in pair), 1e-7)
    heat = FilmHeat(film, 1.2, entropy=50.0, specific_heat=300.0, conductivity=0.1, conductance=300.0,
                    exchange=vapour_exchange(1.2, 2.1e4, 80.0, 0.8, posts[1].profile.chemical_potential))
    mode, = solve_film_modes(film, pair[0].frequency, 1).modes
    losses = mode_losses(heat, mode)
    told = [value for key, value in losses.items() if key.startswith('q_') and key not in ('q_total', 'q_other')]
    checks.add_relative('heat_balance', sum(1.0 / value for value in told), 1.0 / losses['q_total'], 1e-6, **losses)
    _check_return_flow(checks)
    return checks.result()


def _check_return_flow(checks):
    """The superflow that feeds an evaporation cos(q x) along a groove."""
    from .evaporation import FilmEvaporation
    solver = _groove('steps')
    solver.film_heat = SimpleNamespace(vapour=(2.1e4, 80.0, 0.8), entropy=50.0, temperature=1.2, conductances=[])
    space, q = solver.static_space, math.pi / _LONG
    law = FilmEvaporation(solver)
    law.evaporating = space.element_average(np.cos(q * space.points[..., 0]))
    velocity = law.return_flow()
    full = 1.0 / (_FRACTION * _RHO * _FILM * q ** 2)
    taken = _FILM * sum(math.tanh(q * width) for width in _SIDES)
    corner = full * taken / (_corner(_FILM)[1] * q + taken)
    x, y, z = np.moveaxis(space.points, -1, 0)
    floor = np.abs(space.normals[..., 2]) > 0.5
    across = np.where(floor, np.cosh(q * (_SIDES[0] - y)) / math.cosh(q * _SIDES[0]),
                      np.cosh(q * (_SIDES[1] - z)) / math.cosh(q * _SIDES[1]))
    expected = -q * np.sin(q * x) * (full + (corner - full) * across)
    checks.add_bound('return_flow_corner_counts', corner / full, 0.6)
    checks.add_error('return_flow', float(np.abs(velocity[..., 0] - expected).max() / np.abs(expected).max()), 2e-2)


# ---- superfluid_film_corner_light: the model of _post_spec with a closed optical cavity
_LIGHT, _COUPLING, _PUSH = 'em', 'g0', 'push'
_EPS_H, _BASE = 1.001, 3.0 * _UM
# M: zero of J_M, J_(M+1) there, photons (potential of the light below 1e-3 of alpha / h^3), wavelength to start at
_RESONANCES = {0: (2.4048255577, 0.5191474973, 2e9, 65e-6), 6: (9.9361095242, 0.2271320, 1e8, 15.8e-6)}


def _light_spec(order):
    _, _, photons, wavelength = _RESONANCES[order]
    given = {'optical_physics': _LIGHT, 'optical_mode': 1, 'helium_permittivity': _EPS_H}
    spec = _post_spec(study=StudySpec(type=OPTOMECHANICS_STUDY,
                                      settings={'n_mechanical_modes': 8, 'n_optical_resonances': 1}),
                      features=[FeatureSpec(_COUPLING, 'optomechanical_coupling', params=given),
                                FeatureSpec(_PUSH, 'optical_deformation', params={
                                    **given, 'drive': 'photon_number', 'photon_number': photons})])
    spec.materials = [MaterialSpec('clear', properties={'eps_r': 1.0}, selection=['post', 'plate'])]
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_bor', settings={
        'azimuthal_order': order, 'wavelength': wavelength, 'discretization': 'quadratic',
        'bc_x_hi': 'pec', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec'}))
    return spec


def _check_resonance(checks, order, results) -> None:
    """Shift by the helium at rest, push of the light and their sum over the waves."""
    from scipy.integrate import quad
    from scipy.special import jv
    zero, slope, photons, _ = _RESONANCES[order]
    table, name = results.result(_PHYSICS, _COUPLING), f'm{order}_'
    k = zero / _FLOOR
    omega = C0 * k
    checks.add_relative(f'{name}optical_frequency', table['optical_frequency'], omega / (2.0 * math.pi), 1e-4)
    peak = -0.5 * omega * (_EPS_H - 1.0) / (math.pi * _FLOOR ** 2 * (_BASE + _WALL) * slope ** 2)

    def pull(r):
        return peak * jv(order, k * r) ** 2

    def over_film(power):
        """int p^power dA over floor and post."""
        floor = quad(lambda r: 2.0 * math.pi * r * (pull(r) / peak) ** power, _POST, _FLOOR, epsabs=0.0)[0]
        return peak ** power * floor + 2.0 * math.pi * _POST * _WALL * pull(_POST) ** power
    radius, area, compliance = _corner(_FILM, -math.sqrt(0.5) / _POST)
    quarter = 0.25 * math.pi

    def on_arc(depth):
        """<p(R + depth z)> of the header."""
        def moved(angle):
            height = radius * (1.0 - math.cos(angle - quarter)) + 1.5 * _FILM
            return (math.sqrt(2.0) * math.cos(angle) - 1.0) * pull(_POST + depth * height) / peak
        return peak * quad(moved, -quarter, quarter, epsabs=0.0)[0] / (2.0 - 2.0 * quarter)
    line, at_arc = 2.0 * math.pi * _POST, on_arc(1.0)
    inside = peak * quad(lambda depth: 2.0 * depth * on_arc(depth) / peak, 0.0, 1.0, epsabs=0.0)[0]
    checks.add_relative(f'{name}film_at_rest', 2.0 * math.pi * table['film_optical_shift'], _FILM * over_film(1), 3e-3)
    checks.add_relative(f'{name}corner_at_rest', 2.0 * math.pi * table['corner_optical_shift'], area * line * inside,
                        5e-3, at_the_edge=pull(_POST) / inside)
    checks.add_relative(f'{name}sum_at_rest', table['helium_optical_shift'],
                        table['film_optical_shift'] + table['corner_optical_shift'], 1e-12)
    g0, frequency = _column(results, 'g0', _COUPLING), _column(results, 'frequency', _COUPLING)
    pushed = _column(results, 'optical_shift', _PUSH)[0]
    room = _coated_area() / _STIFF + compliance * line
    square = over_film(2) / _STIFF + compliance * line * at_arc ** 2
    mean = over_film(1) / _STIFF + compliance * line * at_arc
    expected = -photons * HBAR / _RHO * (square - mean ** 2 / room)
    alone = -photons * HBAR / _RHO / _STIFF * (over_film(2) - over_film(1) ** 2 / _coated_area())
    checks.add_relative(f'{name}pushed', 2.0 * math.pi * pushed, expected, 5e-3, film_alone=alone)
    checks.add_relative(f'{name}waves', pushed, -2.0 * photons * float(np.sum(g0 ** 2 / frequency)), 5e-3)


def _check_light(results_by_name):
    from dataclasses import replace
    from .optomechanics import _CornerLight, film_mode_weights, film_samples
    checks = SubChecks()
    for order in _RESONANCES:
        _check_resonance(checks, order, results_by_name[f'm{order}'])
    solver, optical = (results_by_name['m0'].session.physics[name] for name in (_PHYSICS, _LIGHT))
    # what a bath temperature weighs: all the energy of the wave
    mode = solver.eigen_solve.modes[0]
    for weighting, energy in (('strain', mode.surface_energy), ('kinetic', mode.kinetic_energy)):
        checks.add_relative(f'weights_{weighting}', float(film_mode_weights(solver, 1, weighting)[1].sum()), energy,
                            1e-6)
    # helium where the light model has another material
    samples = film_samples(solver, optical, 1, _EPS_H)
    corners = _CornerLight(solver.corner_helium(), optical, 1, samples)
    checks.add('seen', corners.hidden.max() < 1e-12 and not corners.messages('light'), corners.hidden.tolist())
    corners.hidden = np.array([0.2])
    checks.add('hidden_warns', corners.messages('light')[0][0] == 'warning')
    corners = _CornerLight(solver.corner_helium(), optical, 1, replace(samples, eps_ambient=1.1))
    checks.add_raises('hidden_refused', lambda: corners.messages('light'))
    # a state shown again keeps the corners it was solved with, whatever the light is by then
    state, held = solver.solution_state(), solver.corner_helium()
    for load in solver.optical_loads:
        load.reset()
    solver.invalidate()
    solver.step()
    dark = solver.corner_helium()
    solver.restore_solution(state)
    checks.add('restored', solver.corner_helium() is held and dark is not held and dark.pushed is None)
    return checks.result()


# ---- superfluid_film_corner_solid: plate and post on a soft ring, sizes in um: radii, bottom, top of ring, plate, post
_RING, _PLATE, _COLUMN = (6.0, 9.0, 0.0, 1.5), (0.0, 15.0, 1.5, 4.5), (0.0, 5.0, 4.5, 12.5)
_BODY_RHO = 20.0                                         # light: the helium is some 6 % of it


def _body_masses() -> tuple:
    """(body, helium) [kg]; no film where the ring touches the plate."""
    outer, foot, column = _PLATE[1], _RING[1] ** 2 - _RING[0] ** 2, _COLUMN[1]
    thick, tall = _PLATE[3] - _PLATE[2], _COLUMN[3] - _COLUMN[2]
    faces = math.pi * (2.0 * outer ** 2 - foot + 2.0 * outer * thick + 2.0 * column * tall) * _UM ** 2
    body = math.pi * (outer ** 2 * thick + column ** 2 * tall) * _UM ** 3 * _BODY_RHO
    held = 2.0 * math.pi * column * _UM * _corner(_FILM, -math.sqrt(0.5) / (column * _UM))[1]
    return body, _RHO * _FILM * faces, _RHO * held


def _solid_spec():
    names = {'ring': _RING, 'plate': _PLATE, 'post': _COLUMN}
    slow = 5e3 / (2.0 * math.pi)                         # [Hz]; the waves: above 2e5 rad/s
    area = math.pi * (_RING[1] ** 2 - _RING[0] ** 2) * _UM ** 2
    soft = _body_masses()[0] * (2.0 * math.pi * slow) ** 2 * _RING[3] * _UM / area
    spec = _spec(
        'plate with a post on a soft ring, helium in the corner', DomainSpec(size_x=20.0 * _UM, size_y=15.0 * _UM),
        _triangles(1.5 * _UM), _OUTLINE, {'target_frequency': slow, 'gravity': 9.81, 'wall_curvature': False},
        [_film('plate', 'post'), FeatureSpec('corners', 'corner_helium'), FeatureSpec('lines', 'corner_table'),
         FeatureSpec(_TABLE, 'resonance_table')], _modes_study(1),
        [GeometrySpec(name, 'rectangle', {key: value * _UM for key, value in zip(('x0', 'x1', 'y0', 'y1'), sizes)})
         for name, sizes in names.items()],
        [MaterialSpec('stiff', properties={'youngs_modulus': 1e6, 'poisson_ratio': 0.0, 'rho': _BODY_RHO},
                      selection=['plate', 'post']),
         MaterialSpec('soft', properties={'youngs_modulus': soft, 'poisson_ratio': 0.0, 'rho': 1e-3},
                      selection=['ring'])])
    spec.physics.append(PhysicsSpec('solid', 'solid_mechanics', settings={
        'geometry': 'axisymmetric', 'target_frequency': slow, 'discretization': 'linear'},
        features=[FeatureSpec('floor', 'fixed', ['y_lo']), FeatureSpec(_TABLE, 'resonance_table')]))
    spec.couplings.append(CouplingSpec('ride', 'solid_superfluid_motion', 'solid', _PHYSICS))
    return spec


def _check_solid(results_by_name):
    from ...model.validate import validate
    from .selftests_wall_motion import _light_model
    checks, results = SubChecks(), results_by_name['ride']
    body, film, held = _body_masses()
    checks.add_relative('corner_volume', _column(results, 'volume', 'lines')[0], held / _RHO, 1e-4)
    frequency, shift = (_column(results, name)[0] for name in ('frequency', 'shift_from_solid'))
    expected = (1.0 + (film + held) / body) ** -0.5 - 1.0
    checks.add_relative('shift', shift / (frequency - shift), expected, 3e-3, corner_part=held / (film + held))
    checks.add_relative('mass', _column(results, 'effective_mass')[0], body + film + held, 1e-3)
    checks.add_error('equipartition', float(_column(results, 'equipartition_error')[0]), 1e-7)

    def messages(model, level='error'):
        return ' | '.join(issue.message for issue in validate(model) if issue.level == level)
    checks.add('accepted', not messages(_solid_spec()), messages(_solid_spec()))
    with_light = _light_model(lambda film, solid: film.features.append(FeatureSpec('corners', 'corner_helium')))
    checks.add('accepted_with_light', not messages(with_light), messages(with_light))
    # order 1: the joint solve is linear in the amplitudes, no warning about products; other partners keep it
    turned = _solid_spec()
    for physics in turned.physics:
        physics.settings['azimuthal_order'] = 1
    checks.add('order_1_exact',
               not messages(turned) and 'is no single azimuthal order' not in messages(turned, 'warning'),
               [messages(turned), messages(turned, 'warning')])
    turned.couplings[0].type = 'superfluid_heat_evaporation'
    checks.add('order_1_other_couplings', 'is no single azimuthal order' in messages(turned, 'warning'))
    return checks.result()


COUPLED_CORNER_CASES = (
    SelfTestCase(
        'superfluid_film_corner_moving', 'Superfluid film: helium in inner corners on a moving wall',
        'Post and grooves that move as a whole (all helium goes along, its weight, no friction), that swell (stretch '
        'of the corner line, film and corner at one chemical potential) and that rock; the loss budget of a bending '
        'wall; the return flow of an evaporation along a groove.', no_runs, _check_moving),
    SelfTestCase(
        'superfluid_film_corner_light', 'Superfluid film: light on the helium in inner corners',
        'Post on a plate in the resonances TM010 and TM610 of a closed cylinder, the second 38 % stronger at the round '
        'surface than at the edge: shift by film and corner at rest, shift by stored light against closed forms and '
        'against the sum over the waves, energy weights of a bath, helium the light model has no free space for.',
        lambda: {f'm{order}': _light_spec(order) for order in _RESONANCES}, _check_light),
    SelfTestCase(
        'superfluid_film_corner_solid', 'Superfluid film: a body with an inner corner on a soft spring',
        'Plate with a post on a soft ring through the coupling solid_superfluid_motion: the helium of film and corner '
        'lowers the frequency; what validation accepts.', lambda: {'ride': _solid_spec()}, _check_solid),
)
