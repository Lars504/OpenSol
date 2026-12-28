"""Self-tests of the picture data of a film (result 'film_view'): places, lift directions, thickness, waves and their
turning pattern, states of a run in time, vortices and currents against hand values; storage; depth order of the lit
pictures."""
import io
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from . import (selftests, selftests_corners, selftests_nonlinear, selftests_traps, selftests_vortices,
               selftests_vortices_outline)
from .selftests import _PHYSICS, _SPHERE_RADIUS, _THICKNESS, _column
from .selftests_vortices import _HOLE, _MIDDLE, _PLACE, _QUANTA, _RADIUS, CIRCULATION_QUANTUM

_ORDER = 1                                                                  # of the waves around the sphere
# P_l^1 over sin(theta), l = 1, 2, 3
_LEGENDRE = (lambda c: np.ones_like(c), lambda c: c, lambda c: 5.0 * c ** 2 - 1.0)


def _scene(results):
    """The FilmScene of a run."""
    from ...core.film_scene import FilmScene
    return FilmScene.from_arrays(results.result(_PHYSICS, 'film_view')['scene'])


def _add_storage(checks, name, scene) -> None:
    """The scene through an npz file."""
    from ...core.film_scene import FilmScene
    arrays, file = scene.to_arrays(), io.BytesIO()
    np.savez(file, **arrays)
    file.seek(0)
    with np.load(file) as stored:
        again = FilmScene.from_arrays({key: stored[key] for key in stored.files}).to_arrays()
    same = arrays.keys() == again.keys() and all(np.array_equal(arrays[key], again[key]) for key in arrays)
    checks.add(f'{name}_storage', same, len(arrays))


# ---- superfluid_film_view_waves ----
def _wave_specs():
    return {'sphere': selftests._sphere_spec(_ORDER), 'time': selftests_nonlinear._time_specs()['small'],
            'post': selftests_corners._post_spec()}


def _check_sphere(checks, results):
    from ...core.film_scene import wave_values
    scene = _scene(results)
    away = scene.positions - [0.0, 0.0, 1.4 * _SPHERE_RADIUS]
    distance = np.linalg.norm(away, axis=1)
    outside = distance > 0.9 * _SPHERE_RADIUS                               # the ring hole inside is a film of its own
    checks.add('sphere_kind', scene.kind == 'outline' and scene.azimuthal_order == _ORDER, scene.kind)
    checks.add_error('sphere_places', float(np.abs(distance[outside] / _SPHERE_RADIUS - 1.0).max()), 1e-4)
    checks.add_error('sphere_lift', float(np.abs(scene.normals - away / distance[:, None])[outside].max()), 2e-2)
    checks.add_relative('sphere_thickness', float(scene.thickness[outside].mean()), _THICKNESS, 5e-3)
    checks.add_error('sphere_frequencies', float(np.abs(
        np.sort([wave.frequency for wave in scene.waves]) / np.sort(_column(results, 'frequency')) - 1.0).max()), 1e-9)
    cosine, sine = away[outside, 2] / _SPHERE_RADIUS, away[outside, 0] / _SPHERE_RADIUS
    waves = sorted(scene.waves, key=lambda wave: wave.frequency)
    for degree, (wave, polynomial) in enumerate(zip(waves, _LEGENDRE), 1):
        exact = sine * polynomial(cosine)
        exact /= exact[np.argmax(np.abs(exact))]
        found = wave.eta[outside]
        turn = found[np.argmax(np.abs(exact))]                              # its phase is free, its largest height is 1
        checks.add_error(f'sphere_l{degree}', float(np.abs(found / turn - exact).max()), 5e-3)
        checks.add_relative(f'sphere_l{degree}_peak', abs(turn), 1.0, 5e-3)
    wave, phi, phase = scene.waves[0], np.array([0.3, 2.0]), 0.7
    expected = np.real(np.exp(1j * (phase - _ORDER * phi))[:, None] * wave.eta)        # runs towards +phi
    checks.add_error('running_pattern', float(np.abs(
        wave_values(scene, wave, wave.eta, phase, phi) - expected).max()), 1e-12)
    checks.add('running_text', all((wave.direction, wave.direction_text) == (1, 'runs counter-clockwise')
                                   for wave in scene.waves), scene.waves[0].direction_text)
    _add_storage(checks, 'sphere', scene)


def _check_direction(checks):
    """Waves J1-like x exp(-+ j phi) on a disk: with exp(+j omega t) the first runs counter-clockwise."""
    from ...core.film_scene import wave_direction
    from ...viz.film_scene import synthetic_disk
    scene = synthetic_disk(rings=8)
    phi, height = np.arctan2(scene.positions[:, 1], scene.positions[:, 0]), np.hypot(*scene.positions.T[:2])
    height = np.sin(0.5 * math.pi * height / height.max())
    found = []
    for shape in (np.exp(-1j * phi), np.exp(1j * phi), np.cos(phi) * np.exp(0.4j)):
        scene.waves[0].eta = height * shape
        found.append(wave_direction(scene, scene.waves[0])[0])
    checks.add('directions', found == [1, -1, 0], found)


def _check_corner(checks, results):
    """A wave of order 0 around a post brings helium from the film into the corner: both volumes cancel. The rise is
    that of the solver's compliance, equivalent_width x height of the film at the corner / length of the arc."""
    scene = _scene(results)
    checks.add('post_corner', len(scene.corners) == 1 and len(scene.waves) == 2, len(scene.corners))
    corner, = scene.corners
    arc, ring = 0.5 * math.pi * corner.radius[0], 2.0 * math.pi * corner.line[0, 0]
    radius = corner.radius[0]                              # the arc's circle lies 1.5 film heights over the walls
    checks.add_relative('post_depth', corner.depth[0], math.sqrt(2.0) * (radius + 1.5 * _THICKNESS) - radius, 1e-3)
    width = float(_column(results, 'equivalent_width', 'lines')[0])
    at_corner = np.linalg.norm(scene.positions - corner.line[0], axis=1).argmin()
    ends = scene.cells
    length = np.linalg.norm(scene.positions[ends[:, 1]] - scene.positions[ends[:, 0]], axis=1)
    for index, wave in enumerate(scene.waves):
        lifted = scene.positions[:, 0] * wave.eta
        film = 2.0 * math.pi * (length * 0.5 * lifted[ends].sum(axis=1)).sum()
        held = corner.rise[index, 0] * arc * ring
        checks.add_error(f'post_volume_{wave.number}', abs(film + held) / abs(held), 1e-2)
        checks.add_error(f'post_rise_{wave.number}', abs(corner.rise[index, 0] * arc / (width * wave.eta[at_corner])
                                                         - 1.0), 3e-2)       # eta at one node of a coarse mesh
    _add_storage(checks, 'post', scene)


def _check_time(checks, results):
    """The standing wave cos(k x) cos(omega t) of the strip, as the thickness history at its end gives its time part."""
    scene, record = _scene(results), results.result(_PHYSICS, 'height')
    states = scene.snapshots
    checks.add('strip_kind', scene.kind == 'strip' and not scene.waves and states is not None, scene.kind)
    if states is None:
        return
    at_end = np.interp(states.times, record['t'], record['values'])
    x = scene.positions[:, 0]
    expected = _THICKNESS + at_end[:, None] * np.cos(math.pi * x / x.max())
    checks.add_error('strip_states', float(np.abs(states.thickness - expected).max() / np.abs(at_end).max()), 2e-3)
    checks.add('strip_moments', 20 < len(states.times) <= 240 and bool(np.all(np.diff(states.times) > 0.0))
               and math.isclose(states.times[-1], record['t'][-1], rel_tol=1e-6), len(states.times))
    _add_storage(checks, 'strip', scene)


def _check_depth(checks):
    """A small red square nearer to the viewer covers the middle of a blue one, whatever the order they are given in."""
    from ...viz.film_render import Camera, Surface, render
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    red, blue = (Surface(np.column_stack([size * corners, np.full(4, height)]), cells, color=color)
                 for size, height, color in ((0.5, 0.1, (1.0, 0.0, 0.0)), (1.0, 0.0, (0.0, 0.0, 1.0))))
    for name, order in (('front', (red, blue)), ('back', (blue, red))):
        picture = render(order, Camera(90.0, -90.0), (-2.0, 2.0, -2.0, 2.0), 40)
        middle, side, outside = picture[20, 20], picture[20, 12], picture[2, 2]
        checks.add(f'depth_{name}', bool(middle[0] > 150 and middle[2] < 50 and side[2] > 150 and side[0] < 50
                                         and outside[3] == 0), [middle.tolist(), side.tolist(), outside.tolist()])


def _check_waves(results_by_name):
    checks = SubChecks()
    _check_sphere(checks, results_by_name['sphere'])
    _check_time(checks, results_by_name['time'])
    _check_direction(checks)
    _check_corner(checks, results_by_name['post'])
    _check_depth(checks)
    return checks.result()


# ---- superfluid_film_view_vortices ----
def _vortex_specs():
    specs, traps = selftests_vortices._flow_specs(), selftests_traps._ring_specs()['ring']
    next(feature for feature in traps.physics[0].features if feature.name == 'traps').params['largest_number'] = 3
    return {**{name: specs[name] for name in ('disk', 'ring')}, 'traps': traps,
            'round': selftests_vortices_outline._specs()['disk']}


def _add_moving(checks, scene, vortex, middle):
    """The stored flow against that of the vortex and its mirror image outside the disk, at each stored place."""
    from ...core.film_scene import FREE
    moving = scene.moving_flow
    checks.add('moving_times', moving is not None and len(moving.times) >= 2
               and bool(np.isin(moving.times, vortex.path_times).all())
               and moving.times[0] == vortex.path_times[0] and moving.times[-1] == vortex.path_times[-1])
    if moving is None:
        return
    at = np.searchsorted(vortex.path_times, moving.times)
    checks.add('moving_places', np.array_equal(moving.positions[:, 0], vortex.path[at]))
    checks.add('moving_free', bool((moving.held == FREE).all() and (vortex.path_held == FREE).all()))
    places, worst = (scene.positions - middle)[:, :2], 0.0
    for own, velocity in zip(moving.positions[:, 0] - middle, moving.velocity):
        own = own[:2]
        exact = np.zeros_like(places)
        for source, sign in ((own, 1.0), (own * (_RADIUS / np.linalg.norm(own)) ** 2, -1.0)):
            apart = places - source
            exact += sign * CIRCULATION_QUANTUM / (2.0 * math.pi) * np.column_stack([-apart[:, 1], apart[:, 0]]) \
                / (apart ** 2).sum(axis=1)[:, None]
        seen = (np.linalg.norm(places - own, axis=1) > 0.3 * _RADIUS) & (np.linalg.norm(places, axis=1) < 0.9 * _RADIUS)
        error = np.linalg.norm(velocity[seen, :2] - exact[seen], axis=1)
        worst = max(worst, float(np.sqrt(np.mean(error ** 2) / np.mean((exact[seen] ** 2).sum(axis=1)))))
    checks.add_error('moving_flow', worst, 3e-2)


def _check_traps(checks, results):
    """A ring trap with four equal traps on its bottom between bright spots, two of these in the table: places, depths and
    light."""
    scene, table = _scene(results), results.result(_PHYSICS, 'traps')
    checks.add('traps_found', sorted(trap.number for trap in scene.traps) == [0, 0, 1, 2, 3]
               and len(scene.vortex_energies) == 1, [trap.number for trap in scene.traps])
    listed, energy = {trap.number: trap for trap in scene.traps if trap.number}, scene.vortex_energies[0]
    for row in table['rows']:
        row = dict(zip(table['columns'], row))
        trap = listed[row['trap']]
        found = [*trap.position[:2], *trap.pass_position[:2], trap.depth, trap.depth_over_heat, trap.time_held]
        exact = [row[name] for name in ('x', 'y', 'pass_x', 'pass_y', 'depth', 'depth_over_kt', 'time_held')]
        found, exact = zip(*((own, value) for own, value in zip(found, exact) if value is not None))       # no time: too shallow
        checks.add_error(f"trap_{row['trap']}", float(np.abs(np.divide(found, exact) - 1.0).max()), 1e-9)
    traps = [trap for trap in scene.traps if trap.number != 1]
    depth, middle = listed[2].depth, 0.5 * selftests_traps._RING_BOX
    checks.add_error('traps_equal', max(abs(trap.depth / depth - 1.0) for trap in traps), 0.1)
    turn = [np.angle(np.exp(4j * (math.atan2(trap.position[1] - middle, trap.position[0] - middle) - math.pi / 8.0)))
            for trap in traps]                           # dark where 4 phi = pi / 2
    checks.add_error('traps_in_the_dark', float(np.abs(turn).max()) / 4.0, 4e-2)
    node = np.linalg.norm(scene.positions - listed[2].pass_position, axis=1).argmin()
    checks.add_relative('energy_at_the_pass', float(energy.energy[node]) - energy.bottom, depth, 0.15)
    x, y = (scene.positions[:, axis] - middle for axis in (0, 1))
    ring = np.exp(-((np.hypot(x, y) - selftests_traps._FENCE) / selftests_traps._FENCE_WIDTH) ** 2)
    light = ring * (1.0 - selftests_traps._CONTRAST * np.sin(4.0 * np.arctan2(y, x)))
    inside = np.hypot(x, y) < 0.95 * selftests_traps._RING_R
    checks.add_error('light', float(np.abs(scene.light - light / light.max())[inside].max()), 5e-2)
    text, trap = scene.holding_text(listed[2]), listed[2]
    checks.add('holding_text', text.startswith('holds a vortex for about ') and scene.light_heating_left_out
               and text.endswith(' at friction 1e-6, without heating by the light'), text)
    out = trap.pass_position - trap.position
    checks.add('inside_the_trap', scene.trap_holding(trap.position + 0.5 * out, 1) is trap
               and scene.trap_holding(trap.position + 0.2 * out, -1) is trap)
    checks.add('inside_the_ring', scene.trap_holding([middle, middle], 1) is listed[1])
    checks.add('outside_the_trap', all(scene.trap_holding(place, 1) is None for place in (
        [middle + 0.97 * selftests_traps._RING_R, middle], [math.nan, math.nan])))
    _add_storage(checks, 'traps', scene)


def _check_unresolved(checks, results):
    """A vortex on a round body that turns some 3 times in 8 records: its way at the angle of the start, outwards to the
    rim, without the turns. Records that are close enough are joined around the axis, others are not."""
    from .film_view import _along_arcs, _drawn_way, _gaps
    scene, motion = _scene(results), results.result(_PHYSICS, 'motion')['series']
    vortex, turns = scene.vortices[0], np.ptp(motion['angle_1']) / 360.0
    distance, angle = np.hypot(*vortex.path.T[:2]), np.arctan2(*vortex.path.T[1::-1])
    start = math.radians(selftests_vortices_outline._START[1])
    checks.add_error('drift_at_one_angle', float(np.abs(angle - start).max()), 1e-9)
    checks.add('drift_outwards', turns > 2.0 and vortex.path_gap is None and bool((np.diff(distance) >= 0.0).all())
               and np.allclose(distance, motion['x_1'], rtol=1e-12), turns)
    checks.add('turns_told', any(f'circles the axis {turns:.0f} times' in note and 'not drawn' in note
                                 for note in scene.notes), scene.notes)
    places = np.zeros((4, 4))
    places[:, 2] = 0.0, 80.0, 160.0, 200.0
    angle, gaps, left_out = _drawn_way(places, np.zeros(4), True, np.zeros(4, dtype=bool))
    checks.add('resolved_as_it_is', not gaps.any() and left_out == 0.0 and np.allclose(np.degrees(angle), places[:, 2]))
    times, *_, angle, held, gaps = _along_arcs(np.arange(4.0), *places.T[:2], angle, np.array([-1, -1, -2, -2]),
                                               np.array([False, False, True, False]))
    checks.add('along_arcs', len(times) == 14 and np.allclose(np.interp(np.arange(4.0), times, np.degrees(angle)),
                                                              places[:, 2]) and np.flatnonzero(gaps).tolist() == [9]
               and np.flatnonzero(held == -2).tolist() == [9, 10, 11, 12, 13], len(times))
    checks.add('gaps', _gaps(np.array([0.0, 1.5, 4.0, 4.1])).tolist() == [False, False, True, False])


def _check_vortices(results_by_name):
    checks = SubChecks()
    scene = _scene(results_by_name['disk'])
    checks.add('one_vortex', [vortex.quanta for vortex in scene.vortices] == [1] and not scene.currents,
               len(scene.vortices))
    vortex = scene.vortices[0]
    middle = np.array([_MIDDLE, _MIDDLE, 0.0])
    checks.add_error('vortex_place', float(np.abs(vortex.position - middle - [_PLACE, 0.0, 0.0]).max()) / _RADIUS, 1e-9)
    checks.add('vortex_free', not vortex.pinned and not scene.pins)
    path = vortex.path - middle
    checks.add_error('path_circle', float(np.abs(np.linalg.norm(path, axis=1) / _PLACE - 1.0).max()), 2e-3)
    checks.add_relative('path_quarter_turn', math.atan2(path[-1, 1], path[-1, 0]), 0.5 * math.pi, 5e-3)
    checks.add('path_resolved', vortex.path_gap is None)
    _add_moving(checks, scene, vortex, middle)
    _check_unresolved(checks, results_by_name['round'])

    scene = _scene(results_by_name['ring'])
    current, away = scene.currents[0], scene.positions - middle
    distance = np.linalg.norm(away, axis=1)
    checks.add('ring_quanta', len(scene.currents) == 1 and current.quanta == _QUANTA and not scene.vortices,
               current.quanta)
    checks.add_relative('ring_circulation', current.circulation, _QUANTA * CIRCULATION_QUANTUM, 1e-9)
    checks.add_error('ring_middle', float(np.abs(current.center - middle).max()) / _HOLE, 1e-2)
    checks.add_relative('ring_radius', current.radius, _HOLE, 5e-3)
    inside = (distance > 1.6 * _HOLE) & (distance < 0.95 * _RADIUS)
    around = np.column_stack([-away[:, 1], away[:, 0]]) / distance[:, None]
    speed = (scene.flow[:, :2] * around).sum(axis=1)[inside]
    exact = _QUANTA * CIRCULATION_QUANTUM / (2.0 * math.pi * distance[inside])
    checks.add_error('ring_flow', float(np.sqrt(np.mean((speed / exact - 1.0) ** 2))), 2e-2)
    _add_storage(checks, 'ring', scene)
    _check_traps(checks, results_by_name['traps'])
    return checks.result()


VIEW_CASES = (
    SelfTestCase(
        'superfluid_film_view_waves', 'Superfluid film: picture data of waves',
        'Places, lift directions, thickness and the waves P_l^1 of a coated sphere with their pattern exp(-j m phi) '
        'and direction; the rise of the helium in a corner against the film, volume of both; '
        'the stored states of a standing wave in time on a strip; both through an npz file; depth order of a lit '
        'picture.',
        _wave_specs, _check_waves),
    SelfTestCase(
        'superfluid_film_view_vortices', 'Superfluid film: picture data of vortices and currents',
        'Place, sign and path of a vortex on a disk and the flow along it against the image vortex; quanta, '
        'circulation, middle, radius and flow of a current around a hole; traps between bright spots of light, their '
        'depths, the vortex energy and the light; storage; the drift of a vortex on a round body without its turns.',
        _vortex_specs, _check_vortices),
)
