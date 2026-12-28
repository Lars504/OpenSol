"""Self-tests of light on flat superfluid films and of the vortex traps it makes: thickness under a pattern of light,
energy of a vortex over uneven film, orbits, escape speed, traps of a ring of light, escape by heat, refusals."""
# Light on a film: V = -v0 g. A small ripple of V with the wavenumber k changes the thickness by
#   dd_k = -V_k / (f + sigma k^2 / rho),   f = 3 alpha / d^4.
# Energy of a vortex (quantum 1) at x0, D = rho_s d, e0 = kappa^2 / (4 pi):
#   any D(r), x0 in the middle of a disk:   W = e0 int_a0^R D dr / r
#   first order in dD:                      dW = int dD v^2 / 2 dA, v the flow on the flat film
#   far from edges, dD_k exp(j k x):        dW = e0 dD_k [ln(2 / (k a0)) - gamma_E] exp(j k x)
#   edge of a disk on flat film:            W0 = e0 D ln((R^2 - r^2) / (R a0))
# A dark spot V = -v0 (1 - exp(-r^2 / w^2)) has V_k ~ (w^2 / 2) exp(-k^2 w^2 / 4) in int .. J0(k r) k dk.
import math
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0, EPS0, K_B, TETRAHEDRON_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import FeatureSpec, GeometrySpec, MeshSpec
from .selftests_vortices import (_ALPHA, _CORE, _FRACTION, _PHYSICS, _RHO, _THICKNESS, _TYPED, CIRCULATION_QUANTUM,
                                 PLANCK, _cell, _spec, _still)

_EPS = 1.05
_TENSION = _TYPED['helium_surface_tension']
_STIFF = 3.0 * _ALPHA / _THICKNESS ** 4                                      # f [m/s^2 per m]
_UNIT = CIRCULATION_QUANTUM ** 2 / (4.0 * math.pi)                           # e0 [m^4/s^2]
_EULER = 0.5772156649015329


def _disk(radius, side) -> list:
    return [GeometrySpec('disk', 'circle', {'cx': 0.5 * side, 'cy': 0.5 * side, 'r': radius})]


def _light(name, **params) -> FeatureSpec:
    return FeatureSpec(name, 'light_pattern', [], {'helium_permittivity': _EPS, **params})


def _field(strength, normal=0.0) -> float:
    """Peak |E|^2 [V^2/m^2] that gives v0 = strength."""
    return strength * 4.0 * _RHO / (EPS0 * (_EPS - 1.0) * (1.0 - normal + normal / _EPS))


# ---- superfluid_film_light_pattern. g = (1 + cos k x) / 2 over two periods between free edges
_LONG, _WAVE, _PULL = 2e-6, 1e-6, 1.5e18
_AMPLITUDE = 2e-4 * _THICKNESS                                               # of the ripple [m]


def _pattern_specs():
    k = 2.0 * math.pi / _WAVE
    strength = 2.0 * _AMPLITUDE * (_STIFF + _TENSION * k * k / _RHO)
    photons = strength * _RHO * 0.25 * _LONG ** 2 / (PLANCK * _PULL)         # int g dA = half the area _LONG^2 / 2
    plate = [GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LONG, 'y1': 0.5 * _LONG})]
    amounts = {'field': {'peak_field_squared': _field(strength, 0.4), 'normal_fraction': 0.4},
               'photons': {'photon_number': photons, 'frequency_pull': _PULL, 'optical_quality': 1e7}}
    return {name: _spec(f'light on a film ({name})',
                        [_light('light', intensity=f'3 * (1 + cos({k!r} * x))', **amount)], _still(), plate,
                        _WAVE / 8.0, 'plate', size=(_LONG, 0.5 * _LONG)) for name, amount in amounts.items()}


def _check_pattern(results_by_name):
    from .light_pattern import ring_pattern, table_pattern
    checks = SubChecks()
    for name, results in results_by_name.items():
        checks.add_relative(f'{name}_thicker', _cell(results, 'light', 'largest_increase'), _AMPLITUDE, 2e-3)
        checks.add_relative(f'{name}_thinner', _cell(results, 'light', 'largest_decrease'), -_AMPLITUDE, 2e-3)
    photons = results_by_name['photons']
    number = _cell(photons, 'light', 'photon_number')
    strength = number * PLANCK * _PULL / (_RHO * 0.25 * _LONG ** 2)
    checks.add_relative('stored_energy', _cell(photons, 'light', 'stored_energy'), number * PLANCK * C0 / 1.55e-6, 1e-9)
    checks.add_relative('power_lost', _cell(photons, 'light', 'power_lost'),
                        2.0 * math.pi * number * PLANCK * (C0 / 1.55e-6) ** 2 / 1e7, 1e-9)
    checks.add_relative('pressure', _cell(photons, 'light', 'peak_pressure'), _RHO * strength, 1e-4)
    checks.add_relative('peak_field', _cell(photons, 'light', 'peak_field_squared'), _field(strength), 1e-4)
    checks.add_relative('optical_shift', _cell(photons, 'light', 'optical_shift'), -0.5 * _PULL * _AMPLITUDE, 2e-3)

    said = [photons.result(_PHYSICS, 'light')['notes'], results_by_name['field'].result(_PHYSICS, 'light')['notes']]
    checks.add('says_heat_left_out', all(len(notes) == 1 and 'not the heat' in notes[0] for notes in said), said)

    # a vortex on the bare plate a x b, a = 2 b: in the middle rho = (2 b / pi) prod tanh(pi n a / 2 b)^(-+ 2) for the
    # (R^2 - r^2) / R of a disk. The map knows one wall at a time, 0.5 e0 D off here: the correction must
    # take off half of that at least
    from .vortex_flow import FilmEdges, FilmFlow
    from .vortex_traps import _Search
    film, mass = photons.session.physics[_PHYSICS], _FRACTION * _RHO * _THICKNESS
    space, flat = film.static_space, np.full(film.static_space.n_dofs, _THICKNESS)
    own = _Search(SimpleNamespace(core=_CORE, solver=film), FilmFlow(FilmEdges(space), _FRACTION * _RHO * flat),
                  np.zeros(0), flat, 1)
    images = sum((-1) ** (n + 1) * math.log(math.tanh(math.pi * n)) for n in range(1, 5))
    checks.add_relative('plate', own.exact(np.array([0.5, 0.25]) * _LONG)[0],
                        _UNIT * mass * (math.log(_LONG / (math.pi * _CORE)) + 2.0 * images), 1e-4)
    away = np.minimum(space.dof_points, np.array([1.0, 0.5]) * _LONG - space.dof_points).min(axis=1)
    values, errors = own._estimate()[0], []
    for index in np.flatnonzero(away > 0.1 * _LONG)[::5]:
        errors.append(values[index] - own.exact(space.dof_points[index])[0])
    checks.add_error('map_of_a_plate', float(np.abs(errors).max()) / (_UNIT * mass), 0.25)

    middle = np.array([1.0, 2.0])

    def at(r, phi):
        return middle + r * np.array([math.cos(phi), math.sin(phi)])
    ring = ring_pattern(3.0, 0.5, 2, 4, 0.6, math.radians(80.0))             # 4 x^2 exp(-x^2) (1 + 0.6 cos)
    crest = -math.radians(80.0) / 8.0                                        # 2 M phi + phase = 0
    for name, point, value in (('ring_crest', at(3.5, crest), 6.4 / math.e), ('ring_dark', at(3.0, crest), 0.0),
                               ('ring_node', at(2.5, crest + math.pi / 8.0), 1.6 / math.e),
                               ('ring_far', at(4.0, crest), 25.6 * math.exp(-4.0))):
        checks.add_error(name, abs(float(ring(point, middle)) - value), 1e-12)
    table = table_pattern([0.0, 1.0, 2.0], [0.0, 4.0, 2.0], centre=(0.0, 0.0))
    checks.add_error('table', float(np.abs(table(np.array([[0.5, 0.0], [0.0, 1.5], [3.0, 0.0]]), middle)
                                           - [2.0, 3.0, 0.0]).max()), 1e-12)
    return checks.result()


# ---- superfluid_film_light_trap. A dark spot in the middle of a disk
_R, _SPOT = 5e-6, 1e-6                                                       # radius of the disk, w [m]
_BOX = 2.2 * _R
_DIP = 0.02 * _THICKNESS                                                     # v0 / f [m]
_GRIP = 0.05                                                                 # friction


def _hankel(radius, order=0, power=0) -> float:
    """int_0^inf k^(1 + power) J_order(k r) dd_k [ln(2 / (k a0)) - gamma_E] dk of the dip dd < 0: _DIP
    exp(-r^2 / w^2), less 2 _DIP^2 / d exp(-2 r^2 / w^2) as a thinner film is stiffer (-alpha / (d + x)^3 = const + f x
    (1 - 2 x / d))."""
    from scipy.special import jv
    k = (np.arange(400) + 0.5) * 16.0 / _SPOT / 400
    square = (k * _SPOT) ** 2
    dip = 0.5 * _SPOT ** 2 * (-_DIP * np.exp(-0.25 * square) + _DIP ** 2 / _THICKNESS * np.exp(-0.125 * square))
    values = (k ** (1 + power) * dip / (1.0 + _TENSION * k * k / (_RHO * _STIFF)) * (np.log(2.0 / (k * _CORE)) - _EULER)
              * jv(order, np.multiply.outer(radius, k)))
    return values.sum(axis=-1) * (k[1] - k[0])


def _spot_energy(radius):
    """(W - W(0), dW / dr) of the spot on the disk, first order in the dip. Last terms: the flow kappa r / (2 pi R^2)
    of the image against that of the vortex, of the mean kappa / (2 pi r) over a circle around the middle inside r, else
    0."""
    unit, mass, image = _UNIT * _FRACTION * _RHO, _THICKNESS, _DIP * (_SPOT / _R) ** 2
    spot = np.exp(-(radius / _SPOT) ** 2)
    return (unit * (_hankel(radius) - _hankel(np.zeros(1)) + mass * np.log(1.0 - radius ** 2 / _R ** 2)
                    + image * (1.0 - spot)),
            unit * (-_hankel(radius, order=1, power=1) - 2.0 * mass * radius / (_R ** 2 - radius ** 2)
                    + image * 2.0 * radius / _SPOT ** 2 * spot))


@lru_cache(maxsize=1)
def _spot_numbers() -> dict:
    """Curvature in the middle [J/m^2], depth [J], distance of the pass, steepest slope [J/m]."""
    radii = np.linspace(0.02, 0.9, 400) * _R
    energy, slope = _spot_energy(radii)
    top, near = int(np.argmax(energy)), np.array([1e-3 * _SPOT])
    return {'curvature': float(_spot_energy(near)[1][0] / near[0]), 'depth': float(energy[top]),
            'distance': float(radii[top]), 'steepest': float(slope.max())}


def _trap_specs():
    spot = f'1 - exp(-((x - {0.5 * _BOX!r}) ** 2 + (y - {0.5 * _BOX!r}) ** 2) / {_SPOT!r} ** 2)'
    numbers, mass = _spot_numbers(), _FRACTION * _RHO * (_THICKNESS - _DIP)
    period = 2.0 * math.pi * CIRCULATION_QUANTUM * mass / numbers['curvature']
    return {'spot': _spec('a vortex in a dark spot', [
        _light('light', intensity=spot, peak_field_squared=_field(_DIP * _STIFF)),
        FeatureSpec('one', 'vortex', [], {'positions': [[0.5 * _BOX + 0.1 * _SPOT, 0.5 * _BOX]]}),
        FeatureSpec('path', 'vortex_motion', [], {'friction': _GRIP, 'duration': 2.25 * period, 'samples': 30}),
        FeatureSpec('traps', 'trap_table')], _still(), _disk(_R, _BOX), _SPOT / 3.0, 'disk', size=(_BOX, _BOX))}


def _check_trap(results_by_name):
    checks, results, numbers = SubChecks(), results_by_name['spot'], _spot_numbers()
    middle, heat = 0.5 * _BOX, K_B * _TYPED['temperature']
    table = results.result(_PHYSICS, 'traps')
    checks.add('one_trap', len(table['rows']) == 1, table['warnings'])
    grip = 1.0 / (CIRCULATION_QUANTUM * _FRACTION * _RHO * _cell(results, 'traps', 'thickness'))          # g
    x, y = (_cell(results, 'traps', name) - middle for name in 'xy')
    checks.add_error('place', math.hypot(x, y) / _SPOT, 1e-2)
    checks.add_relative('depth', _cell(results, 'traps', 'depth'), numbers['depth'], 2e-2)
    checks.add_relative('depth_over_kt', _cell(results, 'traps', 'depth_over_kt'), numbers['depth'] / heat, 2e-2)
    checks.add('to_the_edge', table['rows'][0][table['columns'].index('way_out')] == 'outer_edge')
    exit_x, exit_y = (_cell(results, 'traps', name) - middle for name in ('pass_x', 'pass_y'))
    checks.add_relative('pass', math.hypot(exit_x, exit_y), numbers['distance'], 5e-2)
    orbit, settling = grip * numbers['curvature'], 1.0 / (_GRIP * grip * numbers['curvature'])
    checks.add_relative('orbit_frequency', _cell(results, 'traps', 'orbit_frequency'), orbit / (2.0 * math.pi), 3e-2)
    checks.add_relative('settling_time', _cell(results, 'traps', 'settling_time'), settling, 3e-2)
    checks.add_relative('escape_speed', _cell(results, 'traps', 'escape_speed'), numbers['steepest'] * grip, 3e-2)
    checks.add_relative('scalar', results.session.physics[_PHYSICS].scalars()['trap_depth'], numbers['depth'], 2e-2)

    path = results.result(_PHYSICS, 'path')
    way = np.asarray(path['series']['x_1']) + 1j * np.asarray(path['series']['y_1']) - middle * (1.0 + 1j)
    times = np.asarray(path['x'])
    checks.add_error('against_its_sense', float(np.abs(way / way[0] - np.exp(-(1j * orbit + 1.0 / settling) * times)
                                                       )[:3].max()), 0.1)
    held, = path['held']                                                     # two turns, 13 recorded times in each
    checks.add('held_from_the_start', held['at_the_end'] and held['trap'] == 1 and held['turns'] == 2
               and held['start'] == 0.0 and not any('samples' in text for text in path['notes']), [held, path['notes']])
    checks.add_relative('turns', held['orbit_frequency'], orbit / (2.0 * math.pi), 3e-2)
    checks.add_relative('orbit_shrinks', held['settling_time'] or math.nan, settling, 5e-2)
    checks.add_relative('held_as_listed', held['orbit_frequency'], _cell(results, 'traps', 'orbit_frequency'), 3e-2)
    checks.add_relative('turn_now', path['series']['orbit_frequency_1'][-1], held['orbit_frequency'], 1e-12)

    # the ring of passes: only friction leads out. Radial first passage: 1 / k = Z_0 int dr exp(W / kT) / (2 pi r g a
    # kT), all the way to the edge's side of the pass
    checks.add('ring', table['rows'][0][table['columns'].index('escape')] == 'ring', table['rows'][0][-6:])
    radii = np.linspace(1e-3, 0.95, 8000) * _R
    energy = _spot_energy(radii[::20])[0]
    energy = np.interp(radii, radii[::20], energy) - numbers['depth']
    inside = radii < numbers['distance']
    step = radii[1] - radii[0]
    well = 2.0 * math.pi * float((radii * np.exp(-(energy + numbers['depth']) / heat))[inside].sum()) * step
    wall = float((np.exp(energy / heat) / radii).sum()) * step
    held = well * wall / (2.0 * math.pi * _GRIP * grip * heat) * math.exp(numbers['depth'] / heat)
    checks.add_relative('time_held', _cell(results, 'traps', 'time_held') or math.nan, held, 0.25)

    _check_energy(checks, results)
    _check_heat(checks, results.session.physics[_PHYSICS])
    return checks.result()


def _surface_specs():
    """The same spot on the top of a coated cylinder, whose film ends at its rim."""
    spec = _trap_specs()['spot']
    spec.title = 'Self-test: a vortex in a dark spot on a 3D solid'
    spec.domain.size_z = 1.2 * _R
    spec.geometry = [GeometrySpec('disk', 'cylinder_z', {'cx': 0.5 * _BOX, 'cy': 0.5 * _BOX, 'r': _R, 'z0': 0.1 * _R,
                                                         'z1': 1.1 * _R})]
    spec.meshes = [MeshSpec(name='faces', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.5 * _SPOT, film_only=True)]
    film, = spec.physics
    film.type = 'superfluid_film_3d'
    film.features = [feature for feature in film.features if feature.name in ('coating', 'light', 'traps')]
    film.features[0].params['coated_faces'] = 'direction'
    film.features[-1].params['friction'] = _GRIP
    return {'spot': spec}


def _check_surface(results_by_name):
    checks, results, numbers = SubChecks(), results_by_name['spot'], _spot_numbers()
    table = results.result(_PHYSICS, 'traps')
    checks.add('one_trap', len(table['rows']) == 1, table['warnings'])
    grip = 1.0 / (CIRCULATION_QUANTUM * _FRACTION * _RHO * _cell(results, 'traps', 'thickness'))          # g
    place, exit_place = (np.array([_cell(results, 'traps', name) for name in names]) - [0.5 * _BOX, 0.5 * _BOX, 1.1 * _R]
                         for names in (('x', 'y', 'z'), ('pass_x', 'pass_y', 'pass_z')))
    checks.add_error('place', float(np.linalg.norm(place)) / _SPOT, 5e-2)
    checks.add_error('on_the_face', abs(float(exit_place[2])) / _SPOT, 1e-9)
    checks.add_relative('pass', float(np.linalg.norm(exit_place)), numbers['distance'], 5e-2)
    checks.add_relative('depth', _cell(results, 'traps', 'depth'), numbers['depth'], 3e-2)
    checks.add_relative('orbit_frequency', _cell(results, 'traps', 'orbit_frequency'),
                        grip * numbers['curvature'] / (2.0 * math.pi), 0.15)          # elements of w / 2; its note says so
    checks.add_relative('settling_time', _cell(results, 'traps', 'settling_time'),
                        1.0 / (_GRIP * grip * numbers['curvature']), 0.15)
    checks.add_relative('scalar', results.session.physics[_PHYSICS].scalars()['trap_depth'], numbers['depth'], 3e-2)
    return checks.result()


def _check_heat(checks, film) -> None:
    """The film of the spot warmed so that int s dT = v0 g: heat makes the dip once more, half of W by each. Then the
    superfluid fraction of the table, evenly warm: W goes with it (the amount of helium is held)."""
    from .helium_data import entropy_integral, superfluid_fraction
    from .vortex_flow import FilmFlow
    space, traps, cold = film.static_space, film.vortex_traps, _TYPED['temperature']
    places = 0.5 * _BOX + np.array([[0.0, 0.0], [_spot_numbers()['distance'], 0.0]])

    def energies(film_now):
        flow = FilmFlow(traps.edges(), film_now[1], solver=film.linear_solver)
        return np.array([flow.solve(place[None], [1], np.zeros(0)).energy(_CORE) for place in places])

    def shares(warm):
        values = np.full(int(space.dof_entities.max()) + 1, np.nan)
        values[space.dof_entities] = warm
        film.film_heat.inject(film, values)
        found = traps.light_shares()
        whole = energies((None, found.mass))
        return whole, *found.of(whole, energies)
    grid = np.linspace(cold, cold + 0.4, 2001)
    bright = 1.0 - np.exp(-((space.dof_points - 0.5 * _BOX) ** 2).sum(axis=1) / _SPOT ** 2)
    _, pull, heat = shares(np.interp(bright * _DIP * _STIFF, entropy_integral(grid) - entropy_integral(cold), grid))
    radius = np.array([_spot_numbers()['distance']])
    alone = _UNIT * _FRACTION * _RHO * float((_hankel(radius) - _hankel(np.zeros(1)))[0])
    checks.add_relative('depth_by_heat', heat[1] - heat[0], alone, 0.1)
    checks.add_relative('depth_by_pull', pull[1] - pull[0], heat[1] - heat[0], 1e-3)
    helium = replace(film.helium, superfluid_fraction=lambda h, at=None: superfluid_fraction(
        cold if at is None else at, h))
    film.film_heat.helium_at = lambda temperature: helium
    whole, _, heat = shares(np.full(space.n_dofs, 1.5))
    fall = float(superfluid_fraction(cold) / superfluid_fraction(1.5))
    checks.add_error('superfluid_fraction', float(np.abs(1.0 - heat / whole - fall).max()), 1e-6)


def _check_energy(checks, results) -> None:
    """vortex_traps on films of given D: a deep dip against the exact radial integral, a shallow one beside the vortex
    against the first-order integral, the map against exact solves."""
    from scipy.interpolate import CubicSpline
    from scipy.special import exp1
    from .vortex_flow import FilmEdges, FilmFlow
    from .vortex_traps import _Search
    film, middle = results.session.physics[_PHYSICS], np.array([0.5 * _BOX, 0.5 * _BOX])
    space, mass = film.static_space, _FRACTION * _RHO * _THICKNESS
    edges, spread = FilmEdges(space), ((space.dof_points - middle) ** 2).sum(axis=1) / _SPOT ** 2

    def search(thickness):
        owner = SimpleNamespace(core=_CORE, solver=film, label='test', largest_number=5)
        return _Search(owner, FilmFlow(edges, _FRACTION * _RHO * thickness), np.zeros(0), thickness, 1)
    deep, shallow, flat = (search(_THICKNESS * (1.0 - dip * np.exp(-spread))) for dip in (0.3, 1e-3, 0.0))
    exact = _UNIT * mass * (math.log(_R / _CORE) - 0.15 * float(exp1((_CORE / _SPOT) ** 2) - exp1((_R / _SPOT) ** 2)))
    checks.add_relative('uneven_film', deep.exact(middle)[0], exact, 1e-4)
    # vortex at the distance s from the middle, dD in polar coordinates (r, t) around it: v^2 / 2 of vortex and image
    s = 0.6 * _SPOT
    r = np.geomspace(_CORE, _R + s, 1500)[:, None]
    t = (np.arange(240) + 0.5) * 2.0 * math.pi / 240
    x, y = s + r * np.cos(t), r * np.sin(t)
    image = _R ** 2 / s
    vx = y / r ** 2 - y / ((x - image) ** 2 + y ** 2)
    vy = (x - s) / r ** 2 - (x - image) / ((x - image) ** 2 + y ** 2)
    density = (0.5 * (CIRCULATION_QUANTUM / (2.0 * math.pi)) ** 2 * (vx ** 2 + vy ** 2)
               * np.exp(-(x * x + y * y) / _SPOT ** 2))
    rings = (np.where(x * x + y * y < _R ** 2, density, 0.0) * r ** 2).mean(axis=1) * 2.0 * math.pi
    first = -1e-3 * mass * float(np.trapezoid(rings, np.log(r[:, 0])))
    place = middle + [s, 0.0]
    checks.add_relative('first_order', shallow.exact(place)[0] - flat.exact(place)[0], first, 5e-3)
    slope = deep.exact(place)[1]
    step = np.array([2e-2 * _SPOT, 0.0])
    difference = (deep.exact(place + step)[0] - deep.exact(place - step)[0]) / (2.0 * step[0])
    checks.add_relative('slope', slope[0], difference, 2e-2)
    # an even ring of thick film: no minimum stands out on its valley. 1 / k as for the spot, W from exact solves on one ray
    fence, heat = 0.6 * _R, K_B * _TYPED['temperature']
    even = search(_THICKNESS * (1.0 + 0.2 * np.exp(-((np.sqrt(spread) * _SPOT - fence) / (0.1 * _R)) ** 2)))
    found = even.run()
    checks.add('even_ring', [trap.valley is not None for trap in found.traps] == [True], found.notes)
    if found.traps and found.traps[0].valley is not None:
        trap, radii = found.traps[0], np.linspace(0.02, 0.72, 71) * _R
        energy = np.array([even.exact(middle + [0.6 * r, 0.8 * r])[0] for r in radii])
        top = int(np.argmax(energy))
        bottom = int(np.argmin(energy[:top]))
        checks.add_relative('even_ring_radius', trap.valley.radius.mean(), radii[bottom], 0.02)
        checks.add_relative('even_ring_depth', trap.barrier, energy[top] - energy[bottom], 5e-3)
        fine, low = np.linspace(radii[0], radii[-1], 8000), energy[bottom]
        energy = CubicSpline(radii, energy)(fine)
        well = float((2.0 * math.pi * fine * np.exp((low - energy) / heat))[fine < radii[top]].sum())
        wall = float((np.exp((energy - energy.max()) / heat) / (2.0 * math.pi * fine)).sum())
        grip = _GRIP / (CIRCULATION_QUANTUM * trap.mass)
        held = well * wall * (fine[1] - fine[0]) ** 2 / (grip * heat) * math.exp(trap.barrier / heat)
        checks.add_relative('even_ring_held', trap.escape(heat, _GRIP, 0.0, 1)[1] or math.nan, held, 0.1)
    # the map of the run, a dip of 2 % without the dent of the vortex on it, but for a constant
    values, own = film.vortex_traps.energy_map(), search(film.vortices._rest_thickness)
    errors = [values[index] - own.exact(space.dof_points[index])[0] for index in np.flatnonzero(spread < 9.0)[::97]]
    checks.add_error('map', float(np.abs(np.subtract(errors, np.mean(errors))).max()) / (0.02 * _UNIT * mass * 8.0),
                     5e-2)


# ---- superfluid_film_ring_traps. A bright ring fences the film in; a standing part of the light with M = 2 divides the
# valley inside it into 2 M traps. Without surface tension the thickness follows the light place by place, h^-3 = c -
# v0 g / alpha, c from the mean thickness; the energy to first order in h - d, v of the vortex and its image:
#   W(x) = e0 rho_s d ln((R^2 - x^2) / (R a0)) + rho_s int (h - d) v^2 / 2 dA
_FENCE, _FENCE_WIDTH = 2.2e-6, 0.5e-6
_RING_R, _RING_BOX = 3.2e-6, 7e-6
_BRIGHT, _CONTRAST = 0.1 * _THICKNESS, 0.3


def _ring_specs():
    light = _light('light', shape='ring', ring_radius=_FENCE, ring_width=_FENCE_WIDTH, wave_number=2,
                   contrast=_CONTRAST, phase=90.0, peak_field_squared=_field(_BRIGHT * _STIFF * (1.0 + _CONTRAST)))
    spec = _spec('traps inside a ring of light', [
        light, FeatureSpec('traps', 'trap_table', [], {'friction': 1e-6})], _still(), _disk(_RING_R, _RING_BOX),
        0.25e-6, 'disk', size=(_RING_BOX, _RING_BOX))
    spec.physics[0].settings['surface_tension'] = False
    return {'ring': spec}


def _ring_energy():
    """f(r, phi) -> W [J] of the comment above, phi from a dark ray."""
    from scipy.optimize import brentq

    def cube(r, phi):                          # v0 g / alpha
        return (_BRIGHT * _STIFF / _ALPHA * np.exp(-((r - _FENCE) / _FENCE_WIDTH) ** 2)
                * (1.0 - _CONTRAST * np.cos(4.0 * phi)))
    r, phi = ((np.arange(400) + 0.5) * _RING_R / 400)[:, None], (np.arange(32) + 0.5) * math.pi / 64
    level = brentq(lambda c: float(((c - cube(r, phi)) ** (-1.0 / 3.0) * r).sum() / (32.0 * r.sum())) - _THICKNESS,
                   0.9 * _THICKNESS ** -3, 2.0 * _THICKNESS ** -3)
    around = (np.arange(240) + 0.5) * math.pi / 120

    def energy(r, phi):
        ro = np.geomspace(_CORE, _RING_R + r, 700)[:, None]
        x, y, image = r + ro * np.cos(around), ro * np.sin(around), _RING_R ** 2 / r
        other = (x - image) ** 2 + y ** 2
        speed = 1.0 / ro ** 2 + 1.0 / other - 2.0 * ((x - r) * (x - image) + y * y) / (ro ** 2 * other)
        inside = x * x + y * y < _RING_R ** 2
        change = (level - cube(np.hypot(x, y), phi + np.arctan2(y, x))) ** (-1.0 / 3.0) - _THICKNESS
        rings = (np.where(inside, change * speed, 0.0) * ro ** 2).mean(axis=1)
        return _FRACTION * _RHO * _UNIT * (float(np.trapezoid(rings, np.log(ro[:, 0])))
                                           + _THICKNESS * math.log((_RING_R ** 2 - r * r) / (_RING_R * _CORE)))
    return energy


def _check_ring(results_by_name):
    checks, results = SubChecks(), results_by_name['ring']
    table = results.result(_PHYSICS, 'traps')

    def column(name):
        return np.array([row[table['columns'].index(name)] for row in table['rows']])
    shapes = list(column('shape'))
    checks.add('count', shapes == ['ring'] + 4 * ['point'], table['warnings'])
    if shapes != ['ring'] + 4 * ['point']:
        return checks.result()
    ring, table = dict(zip(table['columns'], table['rows'][0])), {**table, 'rows': table['rows'][1:]}
    x, y, depth = column('x') - 0.5 * _RING_BOX, column('y') - 0.5 * _RING_BOX, column('depth')
    # dark where cos(4 phi + pi / 2) = -1
    off = np.angle(np.exp(4j * (np.arctan2(y, x) - math.pi / 8.0))) / 4.0
    checks.add_error('angles', float(np.abs(off).max()), 3e-2)
    checks.add_error('equal', float(np.ptp(depth) / depth.mean()), 5e-2)
    checks.add('ways', ring['way_out'] == 'outer_edge' and all(way.startswith('trap ') for way in column('way_out')),
               list(column('way_out')))
    from scipy.optimize import minimize_scalar
    energy, bounds = _ring_energy(), (0.35 * _RING_R, _FENCE - 0.2 * _FENCE_WIDTH)
    low, high = (minimize_scalar(energy, bounds=bounds, args=(phi,), method='bounded', options={'xatol': 1e-9})
                 for phi in (0.0, math.pi / 4.0))
    checks.add_relative('distance', float(np.hypot(x, y).mean()), float(low.x), 2e-2)
    checks.add_relative('depth', float(depth.mean()), float(high.fun - low.fun), 3e-2)
    # out of the ring: over the crest at a dark ray
    crest = minimize_scalar(lambda r: -energy(r, 0.0), bounds=(float(low.x), _FENCE), method='bounded', options={'xatol': 1e-9})
    checks.add_relative('ring_depth', ring['depth'], float(-crest.fun - low.fun), 3e-2)
    checks.add_relative('ring_radius', ring['ring_radius'], 0.5 * float(low.x + high.x), 2e-2)
    checks.add_relative('ring_pass', math.hypot(ring['pass_x'] - 0.5 * _RING_BOX, ring['pass_y'] - 0.5 * _RING_BOX), float(crest.x),
                        3e-2)
    own = results.session.physics[_PHYSICS].vortex_traps.analyses()[0].on_map[1:]
    checks.add_error('depths_of_the_map', float(np.abs((own[:, 5] - own[:, 2]) / depth.mean() - 1.0).max()), 0.1)
    # both neighbours count: held_at_least = exp(B / kT) / (2 x orbit frequency) for little friction, but for the
    # errors h of the map between the two passes, exp(-h / kT), and the walls towards the middle and the edge
    bound = np.exp(column('depth_over_kt').astype(float)) / (2.0 * column('orbit_frequency').astype(float))
    checks.add_error('two_ways_out', float(np.abs(column('held_at_least').astype(float) / bound - 1.0).max()), 0.1)
    return checks.result()


# ---- superfluid_film_escape_rates. Isotropic well h, pass with the curvatures (-c, b), friction a, transverse a', g =
#   1: lambda = {a (c - b) + sqrt[a^2 (c + b)^2 + 4 (1 - a')^2 b c]} / 2:   -M H = -[[-a c, -(1 - a') b], [-(1 - a') c,
# a b]] has the trace a (c - b) and the determinant -(a^2 + (1 - a')^2) b c. Without the antisymmetric part (friction
# alone) lambda = a c.
def _check_rates(results_by_name):
    from .vortex_traps import Trap, loss_factor, mobility, ring_rate, saddle_rate
    checks = SubChecks()
    mass, heat = 1.0 / CIRCULATION_QUANTUM, 1.0                              # g = 1 / (kappa D) = 1
    h, c, b = 3.0, 2.0, 5.0
    turn = np.array([[0.6, -0.8], [0.8, 0.6]])
    saddle = turn @ np.diag([-c, b]) @ turn.T
    for name, a, transverse in (('friction_only', 0.7, 1.0), ('both', 0.4, 0.25), ('nearly_free', 1e-6, 0.0)):
        growing = 0.5 * (a * (c - b) + math.sqrt(a * a * (c + b) ** 2 + 4.0 * (1.0 - transverse) ** 2 * b * c))
        expected = growing / (2.0 * math.pi) * h / math.sqrt(b * c)
        for sense in (1, -1):
            found = saddle_rate(h, saddle, mobility(mass, a, transverse, sense))
            checks.add_relative(f'{name}_{"minus" if sense < 0 else "plus"}', found, expected, 1e-9)
    # small losses: Y = delta exp(-0.8239 sqrt(delta)) (0.8239 = -zeta(1/2) / sqrt(pi)); large: 1
    checks.add_relative('small_loss', loss_factor(1e-3), 1e-3 * math.exp(-0.82389 * math.sqrt(1e-3)), 1e-3)
    checks.add_relative('large_loss', loss_factor(60.0), 1.0, 1e-6)
    # a ring of passes with constant height: escape of friction across a barrier of the length 2 pi l
    checks.add_relative('ring', ring_rate(h, 1.5, c, 0.0, mobility(mass, 0.4), 0.1),
                        0.4 * 1.5 * h * math.sqrt(c / (2.0 * math.pi * 0.1)), 1e-9)

    def trap(barrier, along=b, across=-c, orbits=(np.array([0.0, 1000.0]), np.array([40.0, 40.0])), **more):
        return Trap(np.zeros(2), 0.0, h * np.eye(2), mass, 1.0, 0.1, np.array([2.0, 0.0]), barrier,
                    np.diag([across, along]), orbits=orbits, **more)

    def small(delta):
        return delta * math.exp(-0.82389 * math.sqrt(delta))
    delta, held, least, regime = trap(10.0).escape(heat, 1e-5, 0.0, 1)       # I = 40: delta = a I / kT, rate ~ delta
    free = h / (2.0 * math.pi) * math.exp(-10.0)
    checks.add_relative('loss', delta, 4e-4, 1e-9)
    checks.add_relative('held', held, 1.0 / (free * small(4e-4)), 1e-3)
    checks.add_relative('held_at_least', least, 1.0 / free, 1e-4)
    checks.add('saddle', regime == 'saddle', regime)
    checks.add_relative('loss_transverse', trap(10.0).escape(heat, 1e-5, 0.25, 1)[0], 4e-4 / 0.75, 1e-9)
    # two equal passes, walls 60 kT: half the time at large loss, the same time at small loss, the bound half in both
    pair = np.array([[0.0, 60.0], [0.0, 60.0]])
    for name, friction, share in (('small', 1e-5, 2.0 * small(2e-4) / small(4e-4)), ('large', 5.0, 2.0)):
        one, two = (trap(10.0, walls=walls).escape(heat, friction, 0.0, 1) for walls in (None, pair))
        checks.add_relative(f'two_passes_{name}', one[1] / two[1], share, 2e-3)
        checks.add_relative(f'two_passes_bound_{name}', one[2] / two[2], 2.0, 1e-9)
    # a pass 1 kT higher counts exp(-1), less exp(-3) of the wall beside it
    near = trap(10.0, walls=np.array([[0.0, 60.0], [1.0, 3.0]])).escape(heat, 1e-5, 0.0, 1)[2]
    checks.add_relative('higher_pass', least / near, 1.0 + math.exp(-1.0) - math.exp(-3.0), 1e-9)
    # a low wall, 1 kT: count 1 - 1 / e
    slow, count = trap(10.0, walls=np.array([[0.0, 1.0]])).escape(heat, 1e-5, 0.0, 1), 1.0 - math.exp(-1.0)
    checks.add_relative('slow_loss', slow[1], 1.0 / (free * count * small(4e-4 / count)), 1e-3)
    checks.add('slow_loss_name', slow[3] == 'slow_loss', slow)
    hollow = (np.array([0.0, 2.0]), np.array([1.0, 1.0]), np.array([True, False]))
    checks.add_relative('side_hollow', trap(10.0, hollows=hollow).escape(heat, 1e-5, 0.0, 1)[1] / held,
                        1.0 + math.exp(-2.0), 1e-9)
    for name, own, friction, temperature in (
            ('too_shallow', trap(2.9), 1e-5, heat), ('no_friction', trap(10.0), 0.0, heat),
            ('no_friction_given', trap(10.0), None, heat), ('no_temperature', trap(10.0), 1e-5, 0.0),
            ('neither_saddle_nor_ring', trap(10.0, along=0.15), 0.1, heat),
            ('no_pass', trap(10.0, along=-0.5), 1e-5, heat), ('loss_unknown', trap(10.0, orbits=()), 1e-5, heat),
            ('practically_for_ever', trap(900.0), 1e-5, heat)):
        found = own.escape(temperature, friction, 0.0, 1)
        checks.add(name, found[3] == name and found[1] is None, found)
    checks.add('ring_name', trap(10.0, along=1e-3).escape(heat, 1e-5, 0.0, 1)[3] == 'ring')
    _check_map(checks)
    _check_refused(checks)
    return checks.result()


def _check_map(checks) -> None:
    """What is read off the map: basins and passes on chains of points, the loss of an orbit in a cubic well."""
    import scipy.sparse
    from .vortex_traps import _Basins, _persistence, _Search, _Waves, film_temperature

    def chain(n):
        return scipy.sparse.diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tocsr()
    # edge, 12, trap 0, 7, side hollow 5, 8, edge: the trap gets out over the 8; at kT = 1 the hollow is a trap too
    values = np.array([0.0, 12.0, 0.0, 7.0, 5.0, 8.0, 0.0])
    for name, heat, ways in (('side_trap', 1.0, {2: 5, 4: 3}), ('side_part', 3.0, {2: 5}), ('cold', 0.0, {2: 5, 4: 3})):
        basins = _Basins(values, chain(7), [np.array([0]), np.array([6])], 1e-9, np.full(7, heat))
        found = {basins.point[own]: way[0] for own, way in basins.passes.items()}
        checks.add(name, found == ways, found)
    equal = np.array([0.0, 12.0, 0.1, 7.0, 0.0, 8.0, 0.0])                   # two as deep: each leads into the other
    basins = _Basins(equal, chain(7), [np.array([0]), np.array([6])], 1e-9, np.full(7, 1.0))
    checks.add('equal_traps', sorted(way[0] for way in basins.passes.values()) == [3, 3])
    walls = _persistence(np.array([0.0, 4.0, 1.0, 9.0, 0.5, 6.0]), chain(6))
    checks.add_error('walls', float(np.abs(walls - [[0.0, 9.0], [0.5, 9.0], [1.0, 4.0]]).max()), 1e-12)
    # 64 waves around, their overtone and a slow one, from fewer rays than waves
    def line(angles):
        return 3.0 + 2.0 * np.cos(angles - 0.3) - np.cos(64.0 * angles + 0.7) + 0.2 * np.sin(128.0 * angles)
    around = 2.0 * math.pi * np.arange(384) / 384
    waves = _Waves.of(line(around), 1e-3)
    checks.add_error('waves_of_a_ring', float(np.abs(waves.smooth(line(waves.angles)) - line(around)).max()), 1e-9)
    checks.add('few_rays', waves.count < 64 and waves.ripple(line(waves.angles)) < 1e-9, waves.count)
    # W = r^2 / 2 - x^3 / 3, pass at (1, 0) of the height 1 / 6: I = int lap W dA = int (2 - 2 x) 2 y dx = 72 / 35 there
    n = 121
    x, y = (part.ravel() for part in np.meshgrid(np.linspace(-0.8, 1.6, n), np.linspace(-1.2, 1.2, n), indexing='ij'))
    corner = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    elements = np.concatenate([np.stack([corner, corner + n, corner + 1], 1),
                               np.stack([corner + n, corner + n + 1, corner + 1], 1)])
    links = scipy.sparse.coo_matrix((np.ones(9 * len(elements)), (np.repeat(elements, 3, axis=1).ravel(),
                                                                  np.tile(elements, 3).ravel()))).tocsr()
    cubic = 0.5 * (x * x + y * y) - x ** 3 / 3.0
    basins = _Basins(cubic, links, [np.flatnonzero(x > 1.59)], 1e-6, np.full(n * n, 1e-3))
    label = next(own for own in basins.passes if math.hypot(x[basins.point[own]], y[basins.point[own]]) < 0.03)
    heights, integrals = _Search._orbits(SimpleNamespace(pieces=_Search.pieces, space=SimpleNamespace(
        dof_points=np.stack([x, y], 1), element_dofs=elements)), cubic, basins.labels, basins.joined(basins.passes[label][2]),
        float(cubic[basins.point[label]]), 1.0 / 6.0 - 1e-6)
    checks.add_relative('loss_of_an_orbit', integrals[0], 72.0 / 35.0, 1e-2)
    _check_curvature(checks)
    solver = SimpleNamespace(static_space=SimpleNamespace(dof_entities=np.array([2, 0])), film_heat=SimpleNamespace(
        surface_temperature=np.array([0.3, 0.4, 0.5])))
    checks.add_error('local_temperature', float(np.abs(film_temperature(solver) - [0.5, 0.3]).max()), 1e-15)


def _check_curvature(checks) -> None:
    """Dips narrow against the way to the pass, W = 1 - exp(-x^2 - y^2 / 4) with turned axes: the curvatures 2 and
    1 / 2, not those of the differences, 5 % less; with elements as wide as the dip and scatter these stay."""
    from .vortex_traps import USEFUL, Trap, _Search
    turn, stiff = np.array([[0.8, -0.6], [0.6, 0.8]]), np.array([1.0, 0.25])
    before, noise = turn @ np.diag(1.9 * stiff) @ turn.T, np.random.default_rng(1)
    edges = SimpleNamespace(locate=lambda places: (np.zeros(len(places), dtype=np.int64), None),
                            nearest=lambda places: (np.array([9.0]), None))
    for name, size, blur in (('narrow_dip', 0.1, 0.0), ('blurred_dip', 0.6, 0.3)):
        def solve(place):
            own = place @ turn
            rest = math.exp(-float(own @ (stiff * own)))
            return (1.0 - rest + blur * noise.normal(),
                    turn @ (2.0 * rest * stiff * own) + blur * noise.normal(size=2), 1.0, 1.0, size)
        trap = Trap(np.zeros(2), 0.0, before, 1.0, 1.0, size, outlet=turn @ np.array([0.0, 2.4]), barrier=1.0)
        _Search._refine_curvature(SimpleNamespace(
            exact=solve, sizes=np.array([size]), edges=edges, _frame=lambda place: np.eye(2),
            _go=lambda place, steps: place + steps), trap)
        if blur:
            checks.add(name, trap.curvature is before and trap.error > USEFUL, trap.error)
        else:
            checks.add_error(name, float(np.abs(trap.curvature - turn @ np.diag(2.0 * stiff) @ turn.T).max()), 2e-2,
                             estimate=trap.error)


def _check_refused(checks) -> None:
    from ...model.validate import validate

    def errors(*features):
        model = _spec('refusals', features, _still(), _disk(_R, _BOX), _R / 4.0, 'disk', size=(_BOX, _BOX))
        return ' | '.join(issue.message for issue in validate(model) if issue.level == 'error')
    ring = {'shape': 'ring', 'ring_radius': 3e-6, 'ring_width': 3e-7, 'peak_field_squared': 1e9}
    for name, text, params in (
            ('two_amounts', 'exactly one of', {**ring, 'photon_number': 1.0, 'frequency_pull': 1e18}),
            ('no_amount', 'exactly one of', {'intensity': 'x'}),
            ('no_pull', 'needs frequency_pull', {'intensity': 'x', 'stored_energy': 1e-15}),
            ('no_quality', 'optical_quality needs', {**ring, 'optical_quality': 1e6}),
            ('no_shape', 'needs intensity', {'peak_field_squared': 1e9}),
            ('no_crests', 'contrast needs wave_number', {**ring, 'contrast': 0.5}),
            ('half_centre', 'center_y', {**ring, 'center_x': 1e-6}),
            ('radii', 'rise from row to row', {'shape': 'table', 'profile': [[1e-6, 1.0], [0.0, 2.0]],
                                               'peak_field_squared': 1e9})):
        found = errors(_light('light', **params))
        checks.add(name, text in found, found)
    found = errors(_light('light', **ring), FeatureSpec('a', 'trap_table'), FeatureSpec('b', 'trap_table'))
    checks.add('two_tables', 'has one trap_table' in found, found)
    found = errors(_light('light', **ring), FeatureSpec('a', 'trap_table'))
    checks.add('accepted', not found, found)


TRAP_CASES = (
    SelfTestCase(
        'superfluid_film_light_pattern', 'Superfluid film: thickness under a pattern of light',
        'Stripes of light, given by their field and by photons, on a film: height of the ripple with the van der '
        'Waals stiffness and surface tension, stored energy, pressure, shift of the light by the ripple; patterns of '
        'rings and tables at single points. Energy of a vortex on the bare plate against its images, and the map of '
        'it.',
        _pattern_specs, _check_pattern),
    SelfTestCase(
        'superfluid_film_light_trap', 'Superfluid film: a vortex in a dark spot of light',
        'A dark spot in the middle of a disk: depth, pass, orbit frequency, settling time and escape speed against '
        'own integrals; the path of a vortex set free in it, reported as held, its turns and how they shrink; time '
        'held against the radial first passage, also in the valley inside '
        'an even ring of thick film. The same spot made once more by heat: its share of the depth and that of the '
        'light, and the energy with a warm superfluid fraction. Energy of a '
        'vortex over a dip of 30 % (exact) and beside a shallow one (first-order integral), the map against exact '
        'solves.',
        _trap_specs, _check_trap),
    SelfTestCase(
        'superfluid_film_3d_light_trap', 'Superfluid film on a 3D solid: a vortex in a dark spot of light',
        'The dark spot in the middle of the flat top of a cylinder, on a mesh of its faces alone: place, depth, pass, orbit '
        'frequency and settling time of the trap against the integrals of the flat film.',
        _surface_specs, _check_surface),
    SelfTestCase(
        'superfluid_film_ring_traps', 'Superfluid film: traps of a standing ring of light',
        'A bright ring with a standing part of two waves around: four equal traps just inside it at the dark angles, '
        'their depth and that of the whole ring against a first-order integral, both neighbours counted as ways out.',
        _ring_specs, _check_ring),
    SelfTestCase(
        'superfluid_film_escape_rates', 'Superfluid film: rates of escape from a trap',
        'Langer rate at a pass with and without the sideways part of the mobility, the correction for small friction '
        'in both limits, several passes and low walls between them, a ring of passes, side hollows, the loss of an '
        'orbit in a cubic well, the curvature of a narrow dip, and the cases in which no time is given; '
        'contradicting settings of light and trap table are refused.',
        no_runs, _check_rates),
)
