"""Self-tests of vortex pinning on superfluid films: places of rest, critical flow, capture and the energy balance of
pinning sites, release from holes and edges, vortices torn off by waves, rough surfaces, snapshots, marks of holes."""
# Uniform film, D = rho_s d, kappa = h / m4, a0 = core radius, e0 = kappa^2 D / (4 pi) (_ENERGY); vortex_pinning.py has
# the formulas of a site. Reference flow in a ring a < r < R, circulation N kappa around the hole, complex places z: a
# vortex of n quanta at z has the images -n at a^2 z / |z|^2 with +n in the middle, -n at R^2 z / |z|^2, and of the
# latter +n at a^2 z / R^2 with -n in the middle, of the first +n at R^2 z / a^2; the next ones are of the relative
# order (a / R)^4.
# Energy of the ring (terms of order (a / R)^2 of e0 left out):
#   N quanta in the hole, no vortex: e0 N^2 ln(R / a);   one quantum of them outside at r: more by
#   dE = e0 [ln(a / a0) + ln(1 - a^2 / r^2) - 2 (N - 1) ln(r / a) + ln(1 - r^2 / R^2)]
# whose slope is the drift of that vortex: outwards it falls beyond r^2 = a^2 N / (N - 1).
# Angular momentum: kappa D [N_hole (R^2 - a^2) + sum n_i (R^2 - r_i^2)] / 2.
# Disk with n1 quanta in the middle, n2 at r:
#   E = e0 [n1^2 ln(R / a0) + n2^2 ln((R^2 - r^2) / (R a0)) + 2 n1 n2 ln(R / r)].
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import K_B
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, StudySpec
from .selftests_vortices import (_ALPHA, _CORE, _ENERGY, _FRACTION, _MASS, _MIDDLE, _PHYSICS, _RADIUS, _RHO,
                                 _THICKNESS, CIRCULATION_QUANTUM, _cell, _circle, _spec, _square, _tables, _vortex)

_HOLE = _RADIUS / 8.0                                                        # a
_PIN_FORCE = 8.0 / (3.0 * math.sqrt(3.0))
_SPEED = CIRCULATION_QUANTUM / (2.0 * math.pi)                               # x quanta / distance: speed


def _still() -> StudySpec:
    return StudySpec(type=STATIONARY_STUDY)


def _ring() -> list:
    return [_circle('disk', _RADIUS), _circle('cut', _HOLE), _circle('post', _HOLE),
            GeometrySpec('ring', 'difference', {'base': 'disk', 'subtract': ['cut']})]


def _current(quanta) -> FeatureSpec:
    return FeatureSpec('current', 'persistent_current', ['post'], {'quantum_number': quanta})


def _typed(places) -> list:
    """Rows [x, y] of complex places about the middle of the drawing."""
    return [[_MIDDLE + place.real, _MIDDLE + place.imag] for place in np.atleast_1d(places)]


def _ring_flow(places, quanta, hole_quanta, at=None) -> np.ndarray:
    """(n,) complex velocity [m/s] of the vortices at complex places in the ring (header), or that of the helium `at`
    other places."""
    places, quanta = np.asarray(places, dtype=complex), np.asarray(quanta, dtype=np.float64)
    out = places / np.abs(places) ** 2
    sources = np.concatenate([[0.0], places, _HOLE ** 2 * out, _RADIUS ** 2 * out, _HOLE ** 2 / _RADIUS ** 2 * places,
                              _RADIUS ** 2 / _HOLE ** 2 * places])
    strengths = np.concatenate([[hole_quanta], quanta, -quanta, -quanta, quanta, quanta])
    apart = np.asarray(places if at is None else at)[:, None] - sources
    if at is None:
        apart[np.arange(len(places)), 1 + np.arange(len(places))] = np.inf
    return _SPEED * 1j * (strengths / apart.conj()).sum(axis=1)


def _depth(critical_velocity, radius) -> float:
    """U [J] of a site that holds one quantum up to that speed."""
    return critical_velocity * CIRCULATION_QUANTUM * _MASS * radius / _PIN_FORCE


def _rest(load) -> float:
    """Displacement of the place of rest / radius of the site."""
    return 2.0 / math.sqrt(3.0) * math.sin(math.asin(load) / 3.0)


def _drift(history) -> float:
    """Largest change of the energy balance [J]."""
    balance = np.asarray(history)
    return float(np.abs(balance - balance[0]).max()) if np.isfinite(balance).all() else math.nan


def _kinds(events) -> list:
    return [event['kind'] for event in events]


def _film_flow(results):
    """FilmFlow of a run that is still alive."""
    return results.session.physics[_PHYSICS].vortices.flow


def _array(places, quanta, hole_quanta=()):
    from .vortex_motion import VortexArray
    return VortexArray(_typed(places), quanta, hole_quanta)


def _places(positions) -> np.ndarray:
    """Complex places about the middle of positions (.., 2)."""
    positions = np.asarray(positions) - _MIDDLE
    return positions[..., 0] + 1j * positions[..., 1]


def _follow(flow, vortices, motion, duration, samples, drive=None, start=0.0):
    """VortexHistory of vortices moved in place."""
    from .vortex_motion import VortexHistory
    history, times = VortexHistory(len(vortices)), start + np.linspace(0.0, duration, samples + 1)
    history.record(start, vortices, flow, _CORE, motion=motion)
    for first, last in zip(times[:-1], times[1:]):
        motion.advance(vortices, flow, first, last - first, drive)
        history.record(last, vortices, flow, _CORE, motion=motion)
    return history


# ---- superfluid_film_pinning_sites. Around the hole with 8 quanta, all at 10 um: sites that start with a vortex under
# the loads 0.5 (counter-clockwise), 0.9 (clockwise) and 1.1 (each strength given in another way), an empty site in the
# way of the one that comes off, and a clockwise vortex that runs into a site that pushes. 130 us
_ORBIT, _TURNS_ROUND, _PIN, _WIDE = 10e-6, 8, 100e-9, 300e-9
_PUSH, _PUSH_LOAD, _TRAP_LOAD = 200e-9, 0.3, 0.1
_LOADS, _PIN_QUANTA = (0.5, 0.9, 1.1), (1, -1, 1)
_PIN_PLACES = _ORBIT * np.exp(1j * np.radians([0.0, 120.0, 240.0]))
_PUSH_PLACE = _ORBIT * np.exp(1j * np.radians(60.0))
_TRAP_PLACE = _PIN_PLACES[2] * np.exp(1j * 1.2e-6 / _ORBIT)


def _pin_speeds() -> tuple:
    """(place of the free vortex, velocities of it and of the three on sites)."""
    free = _PUSH_PLACE - 1j * _PUSH_PLACE / _ORBIT * 1.25 * _PUSH
    for _ in range(3):                                                      # straight against the flow from the middle
        flow = _ring_flow([free, *_PIN_PLACES], (-1, *_PIN_QUANTA), _TURNS_ROUND)
        free = _PUSH_PLACE - 1.25 * _PUSH * flow[0] / abs(flow[0])
    return free, _ring_flow([free, *_PIN_PLACES], (-1, *_PIN_QUANTA), _TURNS_ROUND)


def _site_specs():
    free, flow = _pin_speeds()
    speeds = np.abs(flow)
    critical = [speed / load for speed, load in zip(speeds[1:], _LOADS)]
    thinner = (-critical[2] * 4.0 * math.pi * _THICKNESS * _PIN
               / (_PIN_FORCE * CIRCULATION_QUANTUM * math.log(_PIN / _CORE)))

    def site(name, place, radius, **strength):
        return FeatureSpec(name, 'pin_site', [], {'positions': _typed(place), 'radius': radius, **strength})
    return {'ring': _spec('pinning sites around a hole', [
        _current(_TURNS_ROUND),
        FeatureSpec('free', 'vortex', [], {'positions': _typed(free), 'quantum_number': -1}),
        site('half', _PIN_PLACES[0], _PIN, critical_velocity=critical[0], occupied_quanta=1),
        site('nearly', _PIN_PLACES[1], _PIN, depth=_depth(critical[1], _PIN), occupied_quanta=-1),
        site('over', _PIN_PLACES[2], _PIN, thickness_change=thinner, occupied_quanta=1),
        site('trap', _TRAP_PLACE, _WIDE, critical_velocity=speeds[3] / _TRAP_LOAD),
        site('push', _PUSH_PLACE, _PUSH, depth=-_depth(speeds[0] / _PUSH_LOAD, _PUSH)),
        FeatureSpec('path', 'vortex_motion', [], {'duration': 130e-6, 'samples': 52}),
        FeatureSpec('pins', 'pin_table'), *_tables()], _still(), _ring(), _RADIUS / 10.0, 'ring')}


def _check_sites(results_by_name):
    checks, results = SubChecks(), results_by_name['ring']
    free, flow = _pin_speeds()
    speeds = np.abs(flow)

    # table of the pins against the formulas
    table = results.result(_PHYSICS, 'pins')
    rows = [dict(zip(table['columns'], row)) for row in table['rows']]
    found = [row['place'] for row in rows]
    checks.add('table_places', found[:5] == ['site'] * 5 and sorted(found[5:]) == ['hole', 'outer_edge'], found)
    for index, load in enumerate(_LOADS):
        row, name = rows[index], f'site_{index + 1}'
        depth = _depth(speeds[index + 1] / load, _PIN)
        checks.add_relative(f'{name}_depth', row['depth'], depth, 1e-6)
        checks.add_relative(f'{name}_critical_velocity', row['critical_velocity'], speeds[index + 1] / load, 1e-6)
        checks.add_relative(f'{name}_speed', row['speed'], speeds[index + 1], 5e-3)
        checks.add_relative(f'{name}_load', row['load'], load, 5e-3)
        checks.add_relative(f'{name}_orbit_frequency', row['orbit_frequency'], 4.0 * depth / (
            2.0 * math.pi * CIRCULATION_QUANTUM * _MASS * _PIN ** 2), 1e-6)
        checks.add(f'{name}_vortex', (row['vortex'], row['quanta']) == (index + 2, _PIN_QUANTA[index]), row['vortex'])
    checks.add_relative('site_1_displacement', rows[0]['displacement'], _rest(0.5) * _PIN, 1e-2)
    rest, saddle = (2.0 / math.sqrt(3.0) * math.sin(math.radians(angle)) for angle in (10.0, 50.0))
    barrier = _depth(speeds[1] / 0.5, _PIN) * ((1.0 - rest ** 2) ** 2 - (1.0 - saddle ** 2) ** 2
                                               - 0.5 * _PIN_FORCE * (saddle - rest))
    checks.add_relative('site_1_barrier', rows[0]['barrier'], barrier, 1.5e-2)
    checks.add_relative('site_1_barrier_over_kt', rows[0]['barrier_over_kt'], barrier / (K_B * 0.5), 1.5e-2)
    checks.add_error('site_3_no_barrier', rows[2]['barrier'], 0.0)
    checks.add('empty_sites', rows[3]['vortex'] is None and rows[4]['critical_velocity'] is None
               and rows[4]['depth'] < 0.0)
    hole = next(row for row in rows if row['place'] == 'hole')
    checks.add('hole_quanta', hole['quanta'] == _TURNS_ROUND, hole['quanta'])
    rim = _HOLE * np.exp(1j * np.linspace(0.0, 2.0 * math.pi, 361))
    fastest = float(np.abs(_ring_flow([free, *_PIN_PLACES], (-1, *_PIN_QUANTA), _TURNS_ROUND, rim)).max())
    checks.add_relative('hole_speed', hole['speed'], fastest, 5e-3)
    checks.add_relative('hole_barrier', hole['barrier'], _ENERGY * (math.log(_SPEED / (_CORE * fastest)) - 1.0), 5e-3)
    edge = next(row for row in rows if row['place'] == 'outer_edge')
    checks.add('edge_quanta', edge['quanta'] == _TURNS_ROUND, edge['quanta'])
    states = [row[-1] for row in results.result(_PHYSICS, 'list')['rows']]
    checks.add('states', states == ['free', 'pinned', 'pinned', 'pinned', None], states)

    # the path: number 4 comes off at once and is caught by the next site, number 1 goes around the one that pushes
    path = results.result(_PHYSICS, 'path')
    events, series = path['events'], path['series']
    seen = [(event['kind'], event['vortex'], event.get('site')) for event in events]
    checks.add('events', seen == [('release', 4, 3), ('capture', 4, 4)] and events[0]['time'] == 0.0, seen)
    checks.add('pinned', [int(series['pinned'][k]) for k in (0, 1, -1)] == [3, 2, 3], series['pinned'][:2].tolist())
    x, y = np.asarray(series['x_4'])[-1], np.asarray(series['y_4'])[-1]
    checks.add_error('caught_at_the_centre', abs(_places([x, y]) - _TRAP_PLACE) / _WIDE, 1e-9)
    # across the trap in a flow of load l at the offset x_e along the unit vector of the header, inside its rim by at
    # most b / 4 (step limit): loss = U [1 - PIN_FORCE l x_e - (1 - x^2)^2], x_e = 1 / (PIN_FORCE 1.1) of the first site
    trap = _depth(speeds[3] / _TRAP_LOAD, _WIDE)
    tilt = _TRAP_LOAD / _LOADS[2] * _PIN / _WIDE
    loss = np.asarray(series['capture_loss'])[-1] / trap
    checks.add('capture_loss', 1.0 - tilt - (1.0 - 0.75 ** 2) ** 2 - 0.02 <= loss <= 1.0 - tilt + 0.02, loss, tilt=tilt)
    away = np.abs(np.asarray(series['x_1']) + 1j * np.asarray(series['y_1']) - _MIDDLE * (1 + 1j) - _PUSH_PLACE) / _PUSH
    nearest = min(root.real for root in np.roots([1.0, 0.0, -2.0, -_PIN_FORCE * _PUSH_LOAD, 1.0])
                  if abs(root.imag) < 1e-12 and root.real > 0.0)            # (1 - x^2)^2 = PIN_FORCE l x
    checks.add('goes_around', away.min() > 0.97 * nearest and away.min() < 0.95 and away[-1] > 1.5,
               [float(away.min()), float(away[-1])], nearest=nearest)
    scale = float(np.abs(np.diff(series['pin_energy'])).max())
    checks.add_error('balance', _drift(series['energy_balance']) / scale, 3e-3,
                     values=[float(value) for value in np.asarray(series['energy_balance'])[[0, 1, -1]]], scale=scale)

    # places of rest with friction, no capture, on the same flow: loads 0.5 of both senses, 0.9, 1.1
    from .vortex_motion import CORRECT_EVERY, VortexMotion
    from .vortex_pinning import Pinning, PinSites
    film = _film_flow(results)
    places, quanta = _ORBIT * np.exp(1j * np.radians([0.0, 90.0, 180.0, 270.0])), np.array([1, -1, 1, 1])
    loads = np.array([0.5, 0.5, 0.9, 1.1])
    flow = _ring_flow(places, quanta, _TURNS_ROUND)
    critical = np.abs(flow) / loads
    sites = PinSites(_typed(places), _PIN, [_depth(speed, _PIN) for speed in critical])
    motion = VortexMotion(friction=1.0, pinning=Pinning(sites, capture=False))
    vortices = _array(places, quanta, [_TURNS_ROUND])
    rate = 4.0 * critical.min() / (_PIN_FORCE * _PIN)                       # Omega_0
    history = _follow(film, vortices, motion, 20.0 / rate, 1)
    expected = -np.sign(quanta) * [_rest(min(load, 1.0)) for load in loads] * 1j * flow / np.abs(flow)
    offsets = (_places(vortices.positions) - places) / _PIN
    for index, name in enumerate(('rest_half', 'rest_half_clockwise', 'rest_nearly')):
        checks.add_error(name, abs(offsets[index] - expected[index]), (4e-3, 4e-3, 2e-2)[index],
                         value=[offsets[index].real, offsets[index].imag])
    checks.add_bound('torn_off', abs(offsets[3]), 1.2, at_least=True)
    checks.add('no_events', not history.events, _kinds(history.events))
    booked = history.booked('friction_loss')[-1]
    checks.add_error('balance_with_friction', _drift(history.balance()) / booked, 3e-3, friction_loss=float(booked))
    checks.add_error('force', float(np.abs(sites.force(sites.positions + 0.4 * _PIN * np.array([0.6, 0.8]), quanta)
                                           - _slope(sites, 0.4 * _PIN * np.array([0.6, 0.8]), quanta)).max())
                     / float(sites.depths.max() / _PIN), 1e-6)

    # past a row of six weak sites, 1 um apart: some twenty steps for each
    row = _ORBIT * np.exp(1j * (0.1 * np.arange(1, 7) + 3.0))
    sites = PinSites(_typed(row), _PIN, _depth(np.abs(flow).max() / 3.0, _PIN))
    motion, vortices = VortexMotion(pinning=Pinning(sites)), _array(_ORBIT * np.exp([3.0j]), [1], [_TURNS_ROUND])
    history = _follow(film, vortices, motion, 0.7 * _ORBIT / np.abs(flow).max(), 1)
    turned = float(np.angle(_places(vortices.positions)[0] * np.exp(-3.0j)))
    checks.add('past_weak_sites', turned > 0.61 and not history.events and motion.steps < 200, turned,
               steps=motion.steps)
    checks.add_error('balance_past_sites', _drift(history.balance()) / sites.depths[0], 1e-2)

    # pins far away or absent cost no solves, and change no path
    solves = []
    for pinning in (None, Pinning(PinSites(_typed(-5e-6j), _PIN, 1e-22))):
        vortices, before = _array(places[:2], quanta[:2], [_TURNS_ROUND]), film.n_solves
        motion = VortexMotion(pinning=pinning)
        motion.advance(vortices, film, 0.0, 20e-6)
        solves.append((film.n_solves - before, motion.steps, vortices.positions))
    checks.add('no_extra_solves', solves[0][0] == solves[1][0] and solves[0][0] <= 1 + 6 * (solves[0][1] + 2)
               + math.ceil(solves[0][1] / CORRECT_EVERY), [entry[:2] for entry in solves])
    checks.add_error('same_path', float(np.abs(solves[0][2] - solves[1][2]).max()), 0.0)

    # one step back to a given energy, which takes a tenth of a nanometre
    vortices, motion = _array(places[:1], quanta[:1], [_TURNS_ROUND]), VortexMotion()
    now = motion.at_rest(vortices, film)
    level = motion._energy(now) + 1e-10 * CIRCULATION_QUANTUM * now.mass[0] * np.linalg.norm(now.carried)
    after = motion._correct(vortices, film, now, level, 0.0)
    checks.add_error('step_back', abs(motion._energy(after) - level) / abs(motion._energy(now) - level), 0.1,
                     booked=motion.ledger['mesh_work'])
    return checks.result()


def _slope(sites, offset, quanta) -> np.ndarray:
    """-grad of PinSites.energy at an offset from every centre by central differences."""
    points, step = sites.positions + offset, 1e-4 * sites.radii[0]
    return np.stack([(sites.energy(points - shift, quanta) - sites.energy(points + shift, quanta)) / (2.0 * step)
                     for shift in step * np.eye(2)], axis=1)


# ---- superfluid_film_vortex_release. A hole with -3 quanta and a threshold between the speeds along it of 3 and 2 lets
# one go, which friction carries outwards; a disk whose middle holds 4 quanta on a site, threshold between 4 and 3 at
# the rim, lets one of the opposite sense in, which meets them there. Nothing else ever happens
_CURRENT, _MIDDLE_QUANTA, _DRAG, _REACH = -3, 4, 2.0, 0.5e-6


def _release_specs():
    def motion(speed, **params):
        return FeatureSpec('path', 'vortex_motion', [],
                           {'release_velocity': speed, 'friction': _DRAG, 'samples': 6, **params})
    return {
        'hole': _spec('a hole lets a quantum go', [
            _current(_CURRENT), *_tables(), motion((abs(_CURRENT) - 0.5) * _SPEED / _HOLE, duration=0.75e-3)],
            _still(), _ring(), _RADIUS / 10.0, 'ring'),
        'edge': _spec('an edge lets a quantum in', [
            FeatureSpec('middle', 'pin_site', [], {
                'positions': [[_MIDDLE, _MIDDLE]], 'radius': _PIN, 'critical_velocity': 0.05,
                'occupied_quanta': _MIDDLE_QUANTA}),
            FeatureSpec('pins', 'pin_table'), *_tables(),
            motion((_MIDDLE_QUANTA - 0.5) * _SPEED / _RADIUS, duration=1.5e-3, edge_nucleation=True,
                   capture_distance=_REACH)],
            _still(), [_circle('disk', _RADIUS)], _RADIUS / 10.0, 'disk')}


def _hole_energy(quanta, r) -> float:
    """dE [J] of the header."""
    return _ENERGY * (math.log(_HOLE / _CORE) + math.log(1.0 - (_HOLE / r) ** 2)
                      - 2.0 * (quanta - 1) * math.log(r / _HOLE) + math.log(1.0 - (r / _RADIUS) ** 2))


def _check_snapshot(checks, solver):
    """A run in time by hand on a film at rest with the hole of above and a rough surface that catches after a random
    way: going on from a snapshot repeats it, on a solver that has not solved yet too."""
    from .vortex_pinning import SURFACE, Pinning, SurfacePinning
    vortices, step, still = solver.vortices, 40e-6, SimpleNamespace(phi=np.zeros(solver.static_space.n_dofs))
    vortices.motion.pinning = pinning = Pinning(None, SurfacePinning(1.0, mean_free_path=2e-6), seed=3)
    vortices.motion.reset()

    def go_on(first, last):
        for number in range(first, last):
            vortices.advance(solver, still, number * step, step)
        present, history = vortices.present, vortices.history
        return (present.positions.tolist(), present.held.tolist(), present.next_number, present.events, history.times,
                history.energies, history.ledgers, [place.tolist() for place in history.positions[1:]])
    empty = solver.solution_state()
    go_on(0, 2)
    checks.add('snapshot_while_it_moves', len(vortices.present) == 1 and vortices.present.held[0] != SURFACE,
               vortices.present.held.tolist())
    middle, drawn = solver.solution_state(), pinning.random.bit_generator.state
    whole = go_on(2, 8)
    checks.add('held_by_the_surface', whole[1] == [SURFACE] and drawn != pinning.random.bit_generator.state, whole[1])
    solver.restore_solution(middle)
    checks.add('resumed', go_on(2, 8) == whole, len(whole[4]))
    solver.restore_solution(empty)
    checks.add('back_to_the_start', not len(vortices.present) and not vortices.history.times
               and vortices.present.hole_quanta.tolist() == [_CURRENT], len(vortices.present))
    checks.add('from_the_start', go_on(0, 8)[:7] == whole[:7])
    vortices.edges = vortices.flow = vortices.present = vortices.initial = vortices._rest_thickness = None
    solver.restore_solution(middle)
    checks.add('resumed_unsolved', vortices.present is not None and go_on(2, 8) == whole)


def _check_start(checks, flow, disk) -> None:
    """What a run on the ring (its FilmFlow) leaves starts another one: together as one run of twice the time. Refused:
    a run that was stopped, other films (disk: FilmEdges without a hole), a missing site."""
    import copy
    import json
    import tempfile
    from pathlib import Path

    from .vortex_motion import VortexArray, VortexHistory, VortexMotion
    from .vortex_start import held_states, left_text, place_start, read_start
    def refused(name, words, call) -> None:
        try:
            call()
        except ValueError as error:
            checks.add(name, words in str(error), str(error))
        else:
            checks.add(name, False, 'accepted')
    time = 5e-5
    first, whole = (_array([8e-6, -9e-6j, -12e-6j], [1, 1, -1], [3]) for _ in range(2))
    history = VortexHistory(3)
    history.record(0.0, first, flow, _CORE)
    VortexMotion(friction=0.05).advance(whole, flow, 0.0, 2.0 * time)
    VortexMotion(friction=0.05).advance(first, flow, 0.0, time)
    history.record(time, first, flow, _CORE)
    first.numbers, first.origins = first.numbers + 4, np.array([-1, flow.edges.holes[0], -1])
    summary = {'status': 'completed', 'files': {'exports': ['path.vortices.json']}}
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'path.vortices.json'
        file.write_text(left_text(first, flow.edges, None, time, title='first', temperature=0.5, history=history),
                        encoding='utf-8')

        for name, words, change in (('stopped_run', "ended as 'cancelled'", {'status': 'cancelled'}),
                                    ('sweep', 'a sweep', {'sweep': {'values': [1.0]}})):
            (Path(folder) / 'summary.json').write_text(json.dumps({**summary, **change}), encoding='utf-8')
            refused(name, words, lambda: read_start(folder))
            refused(f'{name}_file', words, lambda: read_start(str(file)))
        (Path(folder) / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        start = read_start(folder)
        early = read_start(folder, 0.2 * time)
        checks.add('earlier_instant', early.state['time'] == 0.0 and np.array_equal(
            early.positions, np.array(_typed([8e-6, -9e-6j, -12e-6j]))) and early.quanta.tolist() == [1, 1, -1]
            and [edge['quanta'] for edge in early.state['edges']] == [edge['quanta'] for edge in start.state['edges']],
            early.positions.tolist())
        refused('time_beyond_the_run', 'recorded its vortices from 0', lambda: read_start(folder, 2.0 * time))
        file.write_text(start.copy_text(), encoding='utf-8')
        refused('time_of_a_copy', 'the copy a run kept', lambda: read_start(str(file), 0.2 * time))
        (Path(folder) / 'summary.json').unlink()
        checks.add('copy_needs_no_summary', read_start(str(file)).source == start.source, start.source)
    holes, places = place_start(start, flow.edges, 'film')
    second = VortexArray(start.positions, start.quanta, holes)
    checks.add('start_found', holes.tolist() == [3] and start.numbers == [5, 6, 7]
               and places[start.state['vortices'][1]['edge']] == flow.edges.holes[0], start.numbers)
    VortexMotion(friction=0.05).advance(second, flow, 0.0, time)
    way = np.linalg.norm(whole.positions - np.array(_typed([8e-6, -9e-6j, -12e-6j])), axis=1)
    miss = np.linalg.norm(second.positions - whole.positions, axis=1)
    checks.add_error('goes_on_as_one_run', float((miss / way).max()), 1e-4)
    other = copy.deepcopy(start)
    other.state['edges'][places.tolist().index(flow.edges.holes[0])]['x'] += 0.5 * _HOLE
    refused('moved_hole', 'no hole of this film', lambda: place_start(other, flow.edges, 'film'))
    refused('no_hole', '1 hole(s), this one 0', lambda: place_start(start, disk, 'film'))
    other.state['vortices'][0].update(held='site', site=_typed(0.0)[0])
    refused('no_site', 'pin_site', lambda: held_states(other, [], False, 'film', True))
    checks.add('no_site_at_rest', len(held_states(other, [], False, 'film', False)[1]) == 1)


def _check_release(results_by_name):
    from scipy.integrate import quad
    from scipy.optimize import brentq

    from .vortex_motion import VortexMotion
    from .vortex_pinning import Pinning, PinSites
    checks, path = SubChecks(), results_by_name['hole'].result(_PHYSICS, 'path')
    series, events = path['series'], path['events']
    checks.add('hole_events', [(event['kind'], event['hole'], event['vortex'], event['time']) for event in events]
               == [('hole_release', 1, 1, 0.0)], events)
    checks.add('hole_quanta', np.asarray(series['hole_quanta_1']).tolist() == [_CURRENT] + [_CURRENT + 1] * 6,
               np.asarray(series['hole_quanta_1']).tolist())
    places = np.abs(np.asarray(series['x_1']) + 1j * np.asarray(series['y_1']) - _MIDDLE * (1 + 1j))
    checks.add('goes_outwards', math.isnan(places[0]) and bool((np.diff(places[1:]) > 0.0).all())
               and places[-1] > 4.0 * _HOLE, places.tolist())
    # the quantum turns as the current did and the one at the outer edge is the same as before
    momentum = 0.5 * CIRCULATION_QUANTUM * _MASS * (2 * (_RADIUS ** 2 - _HOLE ** 2) + _RADIUS ** 2 - places[-1] ** 2)
    checks.add_relative('hole_angular_momentum', series['angular_momentum'][-1], -momentum, 3e-3)
    energy = 3 ** 2 * _ENERGY * math.log(_RADIUS / _HOLE)
    checks.add_relative('hole_energy_before', series['total_energy'][0], energy, 3e-3)
    checks.add_error('hole_energy_after', abs(series['total_energy'][-1] - energy - _hole_energy(3, places[-1]))
                     / _ENERGY, 5e-2)
    checks.add_error('hole_balance', _drift(series['energy_balance']) / _ENERGY, 1e-2)

    # the same flow by hand: where the vortex appears and what that costs, for 3 and 2 quanta; the last quantum stays,
    # and so does any below the threshold
    flow = _film_flow(results_by_name['hole'])
    for quanta, share, released in ((3, 0.98, True), (2, 0.75, True), (-2, 0.75, True), (1, 0.5, False),
                                    (3, 1.02, False)):
        name = f'quanta_{quanta}_threshold_{share:g}'
        motion = VortexMotion(friction=_DRAG, release_velocity=share * abs(quanta) * _SPEED / _HOLE)
        vortices = _array(np.empty(0, dtype=complex), [], [quanta])
        motion.advance(vortices, flow, 0.0, 1e-9)
        checks.add(f'{name}_count', len(vortices) == int(released), len(vortices))
        if len(vortices) != 1 or not released:
            checks.add(f'{name}_nothing', not vortices.events and vortices.hole_quanta.tolist() == [quanta],
                       vortices.events)
            continue
        sense = int(math.copysign(1, quanta))
        found = [*vortices.quanta.tolist(), *vortices.hole_quanta.tolist()]
        checks.add(f'{name}_quanta', found == [sense, quanta - sense], found)
        r = abs(_places(vortices.positions)[0])
        checks.add_bound(f'{name}_beyond_the_top', r / _HOLE, math.sqrt(abs(quanta) / (abs(quanta) - 1.0)),
                         at_least=True)
        checks.add_relative(f'{name}_work', motion.ledger['release_work'], _hole_energy(abs(quanta), r), 5e-3,
                            r=r / _HOLE)
        motion.advance(vortices, flow, 1e-9, 1e-5)
        checks.add_bound(f'{name}_leaves', abs(_places(vortices.positions)[0]) - r, 0.0, at_least=True)
        checks.add(f'{name}_once', _kinds(vortices.events) == ['hole_release'], _kinds(vortices.events))

    # from 5 quanta, threshold 3.5: with the first vortex at x a and X = R / a the flow at the far side is that of
    # 4 + 2 / (x + 1) - 2 x / (X^2 + x), the last from the image in the outer edge; less what may be due to the vortex,
    # 2 / (x - 1), it passes 3.5 at x = 3.31. The vortex gets there with 2 (_DRAG) x the slope. Edges act at the end of
    # a step: stop where a flow wrong by 5e-3, as above for speeds along edges, would pass too early and too late
    vortices, motion = _array(np.empty(0, dtype=complex), [], [5]), VortexMotion(
        friction=_DRAG, release_velocity=3.5 * _SPEED / _HOLE)
    motion.advance(vortices, flow, 0.0, 1e-9)
    start, outer = abs(_places(vortices.positions)[0]) / _HOLE, _RADIUS / _HOLE

    def due(threshold):
        there = brentq(lambda x: 4.0 + 2.0 / (x + 1.0) - 2.0 * x / (outer ** 2 + x) - 2.0 / (x - 1.0) - threshold,
                       2.0, 5.0)
        way = quad(lambda x: 1.0 / (4.0 / x - 1.0 / (x ** 3 - x) + x / (outer ** 2 - x ** 2)), start, there)[0]
        return way * _HOLE ** 2 / (_DRAG * _SPEED)
    early, late = due(3.5 * (1.0 - 5e-3)), due(3.5 * (1.0 + 5e-3))
    history = _follow(flow, vortices, motion, early, 1, start=1e-9)
    checks.add('one_of_five', _kinds(vortices.events) == ['hole_release'], list(vortices.events),
               early=early, late=late)
    checks.add_error('balance_of_one', _drift(history.balance()) / _ENERGY, 1e-2)
    history = _follow(flow, vortices, motion, late - early, 1, start=early)
    checks.add('two_of_five', _kinds(vortices.events) == ['hole_release'] * 2 and vortices.hole_quanta.tolist() == [3]
               and len(vortices) == 2, vortices.events)
    checks.add_error('balance_of_two', _drift(history.balance()) / _ENERGY, 1e-2)

    # vortices that reach the hole and the outer edge
    vortices, motion = _array([4e-6j, 18.5e-6], [-1, 1], [3]), VortexMotion(friction=_DRAG, capture_distance=2e-7,
                                                                            release_velocity=1.0)
    history = _follow(flow, vortices, motion, 0.5e-3, 2)
    checks.add('lost', sorted(_kinds(history.events)) == ['edge', 'hole'] and history.hole_quanta[-1].tolist() == [2],
               history.events)
    checks.add_error('balance_of_losses', _drift(history.balance()) / _ENERGY, 1e-2,
                     removal_loss=history.booked('removal_loss')[-1] / _ENERGY)

    _check_start(checks, flow, _film_flow(results_by_name['edge']).edges)
    _check_snapshot(checks, results_by_name['hole'].session.physics[_PHYSICS])

    # a wide site in the middle of the disk, without friction and capture: a vortex at x b circles at constant energy,
    # turned forwards by its image in the edge and backwards by the site at 3 times that rate
    disk, wide, x = _film_flow(results_by_name['edge']), 0.2 * _RADIUS, 0.6
    image = _SPEED / (_RADIUS ** 2 - (x * wide) ** 2)
    depth = 3.0 * image * CIRCULATION_QUANTUM * _MASS * wide ** 2 / (4.0 * (1.0 - x ** 2))
    motion = VortexMotion(pinning=Pinning(PinSites(_typed(0.0), wide, depth), capture=False))
    vortices = _array([x * wide], [1])
    history = _follow(disk, vortices, motion, 1.0 / image, 2)
    turn = _places(vortices.positions)[0]
    checks.add_error('circles_in_a_wide_site', abs(turn / (x * wide) - np.exp(-2.0j)), 1e-3,
                     angle=float(np.angle(turn)), steps=motion.steps)
    checks.add_error('balance_of_the_circle', _drift(history.balance()) / depth, 1e-5)

    # the disk
    path = results_by_name['edge'].result(_PHYSICS, 'path')
    series, events = path['series'], path['events']
    checks.add('edge_events', [(event['kind'], event['vortex'], event.get('partner')) for event in events]
               == [('nucleation', 2, None), ('pair', 1, 2)] and events[0]['time'] == 0.0, events)
    away = [abs(event['x'] + 1j * event['y'] - _MIDDLE * (1 + 1j)) / _RADIUS for event in events]
    met = [event.get(f'partner_{name}') for event in events[1:] for name in ('quantum_number', 'x', 'y')]
    checks.add('events_tell_what_and_where', [event['quantum_number'] for event in events] == [-1, _MIDDLE_QUANTA]
               and abs(away[0] - 1.0 + 1.5 / (2.0 * _MIDDLE_QUANTA)) < 1e-3 and away[1] < 1e-9
               and met[0] == -1 and math.hypot(met[1] - _MIDDLE, met[2] - _MIDDLE) < 1.1 * _REACH, events)
    checks.add('edge_net_quanta', series['net_quanta'][-1] == _MIDDLE_QUANTA - 1, float(series['net_quanta'][-1]))
    checks.add('edge_pinned', series['pinned'][-1] == 1 and series['vortices'][-1] == 1, float(series['pinned'][-1]))
    place = 1.0 - 1.5 / (2.0 * _MIDDLE_QUANTA)                               # 1.5 s* from the rim, / R
    work = _ENERGY * (math.log((1.0 - place ** 2) * _RADIUS / _CORE) - 2.0 * _MIDDLE_QUANTA * math.log(1.0 / place))
    checks.add_relative('edge_work', series['release_work'][-1], work, 5e-3)
    depth = _depth(0.05, _PIN)
    logarithm = _ENERGY * math.log(_RADIUS / _CORE)
    for name, index, quanta in (('edge_energy_before', 0, _MIDDLE_QUANTA),
                                ('edge_energy_after', -1, _MIDDLE_QUANTA - 1)):
        checks.add_relative(name, series['total_energy'][index], quanta ** 2 * (logarithm - depth), 1e-3)
    checks.add_error('edge_balance', _drift(series['energy_balance']) / float(series['friction_loss'][-1]), 5e-3,
                     friction_loss=float(series['friction_loss'][-1]) / _ENERGY)
    return checks.result()


# ---- superfluid_film_pins_and_waves. The lowest standing wave between the left and right edge of a square, eta = A cos
# k x' cos w t, moves the helium in its middle at V sin w t, V = c3 A / (r d) (r = rho_s / rho, c3^2 = 3 r alpha / d^3):
# the vortex there comes off its site at the first step that ends with V sin w t above the critical flow V / 2, stays
# inside (V / w = 0.13 um, radius 0.4 um) and is caught again as the wave slows down. Half a period. A strip beside the
# square, a film of its own, holds a vortex of the opposite sense in the same wave: the mirrored path
_WAVE = 0.01 * _THICKNESS
_SOUND = math.sqrt(3.0 * _FRACTION * _ALPHA / _THICKNESS ** 3)
_WAVE_SPEED = _SOUND * _WAVE / (_FRACTION * _THICKNESS)
_PERIOD, _PAIR_DISTANCE = 4.0 * _RADIUS / _SOUND, 4e-6
_STRIP = _MIDDLE + 1.6 * _RADIUS                                             # y of its middle [m]


def _wave_specs():
    low, high = _MIDDLE - _RADIUS, _MIDDLE + _RADIUS

    def site(name, y, quanta):
        return FeatureSpec(name, 'pin_site', [], {'positions': [[_MIDDLE, y]], 'radius': 4.0 * _PIN,
                                                  'critical_velocity': 0.5 * _WAVE_SPEED, 'occupied_quanta': quanta})
    return {'square': _spec('a wave tears a vortex off', [
        FeatureSpec('beside', 'film', ['strip'], {'alpha_vdw': _ALPHA}),
        FeatureSpec('start', 'initial_thickness', [],
                    {'thickness_change': f'{_WAVE!r} * cos({0.5 * math.pi / _RADIUS!r} * (x - {low!r}))'}),
        site('site', _MIDDLE, 1), site('other', _STRIP, -1),
        FeatureSpec('path', 'vortex_motion', [], {'friction': 0.1})],
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 0.5 * _PERIOD, 'n_snapshots': 1}),
        [_square(), GeometrySpec('strip', 'rectangle', {'x0': low, 'y0': _STRIP - 0.4 * _RADIUS, 'x1': high,
                                                        'y1': _STRIP + 0.4 * _RADIUS})],
        _RADIUS / 5.0, 'square', size=(2.0 * _MIDDLE, _STRIP + 0.5 * _RADIUS), settings={'time_step': 0.05 * _PERIOD})}


def _check_waves(results_by_name):
    from . import vortex_motion
    from .vortex_motion import VortexMotion
    from .vortex_pinning import FREE, SURFACE, Pinning, PinSites, SurfacePinning
    checks, results = SubChecks(), results_by_name['square']
    path = results.result(_PHYSICS, 'path')
    series, events = path['series'], path['events']
    checks.add('released', bool(events) and events[0]['kind'] == 'release'
               and 0.0 <= _PERIOD / 12.0 - events[0]['time'] <= 0.0501 * _PERIOD, events)
    kinds = sorted((event['kind'], event['vortex'], event['site']) for event in events)
    checks.add('caught_again', kinds == [('capture', 1, 1), ('capture', 2, 2), ('release', 1, 1), ('release', 2, 2)]
               and series['pinned'][-1] == 2.0, kinds)
    ways = [np.asarray(series[f'x_{number}']) - _MIDDLE + sign * 1j * (np.asarray(series[f'y_{number}']) - middle)
            for number, sign, middle in ((1, 1, _MIDDLE), (2, -1, _STRIP))]
    checks.add_error('mirrored_on_the_other_film', float(np.abs(ways[1] - ways[0]).max() / np.abs(ways[0]).max()), 1e-2)
    work = float(np.abs(series['wave_work']).max())
    checks.add('ledger', work > 0.0 and series['friction_loss'][-1] > 0.0 and series['shaking_loss'][-1] > 0.0
               and series['capture_loss'][-1] > 0.0,
               {name: float(series[name][-1])
                for name in ('wave_work', 'friction_loss', 'capture_loss', 'shaking_loss')})
    checks.add_error('balance', _drift(series['energy_balance']) / work if work else math.nan, 1e-4, work=work)

    # a flow u of waves along the lower and upper edge of the square, 1 % weaker 20 um from their middles: one vortex
    # appears at the middle of one of them, 1.5 s* = 1.5 kappa / (4 pi u) away, of the sense that slows the flow there,
    # for the energy e0 ln(2 s / a0), and drifts with u - kappa / (4 pi s)
    flow, along, time = _film_flow(results), 0.02, 1e-4
    vortices = _array(np.empty(0, dtype=complex), [])
    motion = VortexMotion(release_velocity=0.5 * along, edge_nucleation=True)

    def passing(elements, reference):
        x, y = (flow.interpolate(flow.space.dof_points, elements, reference) - _MIDDLE).T
        return np.stack([along * (y < 1.1 * _RADIUS) * (1.0 - 0.01 * (x / _RADIUS) ** 2), np.zeros(len(x))], axis=1)
    history = _follow(flow, vortices, motion, time, 1, passing)
    place, away = _places(vortices.positions)[0], 1.5 * _SPEED / (2.0 * along)
    checks.add('nucleated_by_the_wave', _kinds(vortices.events) == ['nucleation']
               and vortices.quanta.tolist() == [int(math.copysign(1, place.imag))], vortices.quanta.tolist())
    checks.add_relative('nucleated_at', _RADIUS - abs(place.imag), away, 2e-2)
    checks.add_relative('nucleation_work', history.booked('release_work')[-1], _ENERGY * math.log(2.0 * away / _CORE),
                        5e-3)
    way = place.real - (flow.edges.rim_points[:, 0] - _MIDDLE)
    checks.add_error('nucleated_drift', float(np.abs(way - along * time / 3.0).min()) / (along * time / 3.0), 3e-2)
    checks.add_error('nucleation_balance', _drift(history.balance()) / _ENERGY, 1e-3)

    # a flow of 0.5 m/s in +x, 2 % weaker 4 um from one mesh point: a pair there, 1.5 s* = 48 nm wide, the
    # counter-clockwise one below, for the energy 2 e0 ln(s / a0); its own flow and that of a drawn vortex make none.
    # Friction drives the two apart: s' = 2 a (u - kappa / (2 pi s))
    middle = flow.space.dof_points[np.linalg.norm(flow.space.dof_points - _typed(0.0), axis=1).argmin()]
    fast, time, friction = 0.5, 2e-6, 0.1

    def jet(elements, reference):
        x, y = (flow.interpolate(flow.space.dof_points, elements, reference) - middle).T
        return np.stack([fast * np.exp(-0.02 * (x ** 2 + y ** 2) / 4e-6 ** 2), np.zeros(len(x))], axis=1)
    for name, threshold, tolerance in (('slow', 1.01, 1.0), ('pair', 0.99, 1.0), ('pair_small_steps', 0.99, 0.05)):
        vortices = _array([-14e-6], [1])
        motion = VortexMotion(friction=friction, pair_velocity=threshold * fast)
        old = vortex_motion.POSITION_TOLERANCE
        try:
            vortex_motion.POSITION_TOLERANCE = tolerance * old
            history = _follow(flow, vortices, motion, time, 1, jet)
        finally:
            vortex_motion.POSITION_TOLERANCE = old
        events = history.events
        checks.add(f'{name}_events', _kinds(events) == ['pair_nucleation'] * (name != 'slow'), events)
        if name == 'slow' or len(events) != 1:
            continue
        ends = np.array([[events[0]['x'], events[0]['y']], [events[0]['partner_x'], events[0]['partner_y']]]) - middle
        width = 1.5 * _SPEED / fast
        checks.add(f'{name}_quanta', vortices.quanta.tolist() == [1, 1, -1], vortices.quanta.tolist())
        miss = np.abs(ends - [[0.0, -0.5 * width], [0.0, 0.5 * width]]).max()
        checks.add_error(f'{name}_places', float(miss) / width, 1e-2)
        checks.add_relative(f'{name}_work', history.booked('release_work')[-1], 2.0 * _ENERGY * math.log(width / _CORE),
                            1e-3)
        now = float(np.linalg.norm(vortices.positions[1] - vortices.positions[2])) * fast / _SPEED
        checks.add_relative(f'{name}_opens', now - 1.5 + math.log((now - 1.0) / 0.5),
                            2.0 * friction * fast ** 2 * time / _SPEED, 2e-2, width=now)
        checks.add_error(f'{name}_balance', _drift(history.balance()) / _ENERGY, 1e-3)

    def pairs_everywhere():
        VortexMotion(pair_velocity=0.2 * fast, most_pairs=3).advance(_array(np.empty(0, dtype=complex), []), flow, 0.0,
                                                                     time, jet)
    checks.add_raises('too_many_pairs', pairs_everywhere, RuntimeError)

    # rough surface: a pair of opposite vortices, each carried at kappa / (2 pi s)
    speed = _SPEED / _PAIR_DISTANCE
    for name, share in (('rough', 1.1), ('smooth', 0.9)):
        vortices = _array([0.5j * _PAIR_DISTANCE, -0.5j * _PAIR_DISTANCE], [1, -1])
        motion = VortexMotion(pinning=Pinning(surface=SurfacePinning(share * speed)))
        start = vortices.positions
        motion.advance(vortices, flow, 0.0, 2e-4)
        way = np.abs(_places(vortices.positions) - _places(start))
        if name == 'rough':
            checks.add('rough_holds', not way.any() and vortices.held.tolist() == [SURFACE] * 2
                       and _kinds(vortices.events) == ['capture'] * 2, vortices.held.tolist())
        else:
            checks.add('smooth_lets_go', vortices.held.tolist() == [FREE] * 2 and not vortices.events, vortices.events)
            checks.add_relative('smooth_way', way.mean(), speed * 2e-4, 5e-2)
    # shaken by a slow flow (place of rest = speed / Omega_0): friction a kappa D |step|^2 / dt
    sites, motion_time = PinSites(_typed(0.0), _PIN, _depth(1.0, _PIN)), 1e-6
    shaken, held = Pinning(sites), _array([0.0], [1])
    held.held[0] = 0
    for flow_speed in (0.0, 1e-3):
        shaken.shake(held, np.array([[flow_speed, 0.0]]), np.array([_MASS]), motion_time, 0.1)
    moved = 1e-3 * _PIN * _PIN_FORCE / 4.0
    checks.add_relative('shaking_loss', shaken.ledger['shaking_loss'], 0.1 * CIRCULATION_QUANTUM * _MASS * moved ** 2
                        / motion_time, 1e-5)
    # held with the probability 1 - exp(-dx / L), whatever the steps: 4000 vortices, 5 standard deviations
    count, share = 4000, -math.expm1(-0.5)
    crowd = _array(np.zeros(count, dtype=complex), np.ones(count))
    rough = Pinning(surface=SurfacePinning(1.0, mean_free_path=1e-6))
    for _ in range(4):
        rough.transitions(crowd, np.zeros((count, 2)), np.full(count, _MASS), 0.0, np.full(count, 0.125e-6))
    checks.add_error('mean_free_path', abs(float((crowd.held == SURFACE).mean()) - share),
                     5.0 * math.sqrt(share * (1.0 - share) / count))

    # a held vortex and one of the opposite sense that friction brings to it destroy each other
    sites = PinSites(_typed(0.0), _PIN, _depth(0.5, _PIN))
    vortices = _array([0.0, 1e-6], [1, -1])
    vortices.held[0] = 0
    motion = VortexMotion(friction=0.5, capture_distance=2e-7, pinning=Pinning(sites))
    history = _follow(flow, vortices, motion, 1e-4, 1)
    checks.add('held_one_annihilated', not len(vortices) and _kinds(history.events) == ['pair'], _kinds(history.events))
    checks.add_error('nothing_left', abs(history.energies[-1] + history.pin_energies[-1]) / _ENERGY, 1e-9)
    checks.add_error('balance_of_the_pair', _drift(history.balance()) / _ENERGY, 1e-3)
    return checks.result()


# ---- superfluid_film_vortex_thick_disk: a potential makes the film thicker by a third within b of the middle of a
# disk (what helium in a wide hole does; surface tension off, so that the step is sharp). For a vortex at r > b, with 1
# / D as permittivity, D0 outside and D1 inside, g = (D1 - D0) / (D1 + D0), every angular order m of psi is (r^m + g
# b^2m r^-m) (r^-m - r^m / R^2m) / (1 + g (b / R)^2m) of itself without edges, so
#   E(r) = e0 [ln(R / a0) + S], S = sum_m (1 / m) [that - 1],   v_phi = -(dE / dr) / (kappa D0);
# in the middle E = e0 [ln(R / b) + (D1 / D0) ln(b / a0)]. g > 0: the vortex is pushed away.
_THICK, _BESIDE, _DEEP = 0.35 * _RADIUS, 0.55 * _RADIUS, -1.8               # b, r, potential [m^2/s^2]


def _thick_specs():
    return {'disk': _spec('a vortex beside a thicker part of the film', [
        FeatureSpec('deeper', 'static_load', ['patch'], {'potential': _DEEP}), _vortex('one', _BESIDE), *_tables()],
        _still(), [_circle('disk', _RADIUS), _circle('patch', _THICK)], _RADIUS / 20.0, 'disk',
        settings={'helium_surface_tension': 1e-7})}


def _two_thicknesses() -> tuple:
    """(outside, inside) [m]: alpha / h0^3 = alpha / h1^3 - V, same volume as the even film."""
    from scipy.optimize import brentq
    share = (_THICK / _RADIUS) ** 2

    def inside(h0):
        return (_ALPHA / (_ALPHA / h0 ** 3 + _DEEP)) ** (1.0 / 3.0)
    outside = brentq(lambda h0: share * inside(h0) + (1.0 - share) * h0 - _THICKNESS, 0.7 * _THICKNESS, _THICKNESS,
                     xtol=1e-18)
    return outside, inside(outside)


def _check_thick(results_by_name):
    checks, results = SubChecks(), results_by_name['disk']
    outside, inside = _two_thicknesses()
    g, m = (inside - outside) / (inside + outside), np.arange(1, 400)
    mass, rho = _FRACTION * _RHO * outside, _THICK / _RADIUS

    def series(r):
        # r^m and g b^2m r^-m over R^m
        a, b, c = (r / _RADIUS) ** m, (rho * _THICK / r) ** m * g, rho ** (2 * m) * g
        return float((((a + b) * (1.0 / a - a) / (1.0 + c) - 1.0) / m).sum())
    energy, step = CIRCULATION_QUANTUM ** 2 * mass / (4.0 * math.pi), 1e-4 * _RADIUS
    drift = -energy * (series(_BESIDE + step) - series(_BESIDE - step)) / (2.0 * step * CIRCULATION_QUANTUM * mass)
    even = _SPEED * _BESIDE / (_RADIUS ** 2 - _BESIDE ** 2)
    checks.add('thicker', inside > 1.3 * outside, [outside, inside])
    checks.add_relative('drift', _cell(results, 'list', 'velocity_y'), drift, 5e-3, without_the_step=even)
    checks.add_bound('no_radial_drift', abs(_cell(results, 'list', 'velocity_x')), 1e-3 * abs(drift))
    checks.add_relative('energy', _cell(results, 'flow', 'kinetic_energy'),
                        energy * (math.log(_RADIUS / _CORE) + series(_BESIDE)), 1e-3)
    flow = _film_flow(results)
    middle = flow.solve(_typed(0.0), [1])
    checks.add_relative('energy_in_the_middle', middle.energy(_CORE), energy * (
        math.log(1.0 / rho) + inside / outside * math.log(_THICK / _CORE)), 2e-3)
    checks.add('pushed_away', middle.energy(_CORE) > _cell(results, 'flow', 'kinetic_energy') and drift > 1.15 * even,
               [drift, even])
    along = flow.solve(_typed(_BESIDE), [1]).rim_flow()                      # against the exact one at the same places
    turn = _places(flow.edges.rim_points) / _RADIUS
    m, near = m[:60, None], _BESIDE / _RADIUS
    waves = (near ** m + g * rho ** (2 * m) * near ** -m) / (1.0 + g * rho ** (2 * m)) * np.cos(m * np.angle(turn))
    exact = _SPEED / _RADIUS * (1.0 + 2.0 * waves.sum(axis=0))
    checks.add_error('speed_along_the_edge', float(np.abs(along - exact).max() / exact.max()), 1e-3)
    return checks.result()


# ---- superfluid_film_vortex_marks: 2 x 2 holes in a square, their currents by positions or by drawn posts; refusals
_HOLE_QUANTA, _PITCH = (2, -1, 0, 3), 0.8 * _RADIUS


def _mark_specs():
    low, high, r = _MIDDLE - _RADIUS, _MIDDLE + _RADIUS, 0.15 * _RADIUS
    centres = [_MIDDLE + sx * 0.5 * _PITCH + 1j * (_MIDDLE + sy * 0.5 * _PITCH) for sy in (-1, 1) for sx in (-1, 1)]
    geometry = [GeometrySpec('plate', 'rectangle', {'x0': low, 'y0': low, 'x1': high, 'y1': high}),
                GeometrySpec('cut', 'circle', {'cx': centres[0].real, 'cy': centres[0].imag, 'r': r}),
                GeometrySpec('cuts', 'array', {'base': 'cut', 'nx': 2, 'ny': 2, 'pitch_x': _PITCH, 'pitch_y': _PITCH}),
                GeometrySpec('slab', 'difference', {'base': 'plate', 'subtract': ['cuts']}),
                *(GeometrySpec(f'post_{index + 1}', 'circle', {'cx': place.real, 'cy': place.imag, 'r': 0.6 * r})
                  for index, place in enumerate(centres))]
    rows = [[place.real, place.imag] for place in centres]
    sources = {'typed': [FeatureSpec('currents', 'persistent_current', [], {'positions': rows,
                                                                            'quantum_numbers': list(_HOLE_QUANTA)})],
               'drawn': [FeatureSpec(f'current_{index + 1}', 'persistent_current', [f'post_{index + 1}'],
                                     {'quantum_number': quanta})
                         for index, quanta in enumerate(_HOLE_QUANTA) if quanta]}
    return {name: _spec(f'currents around holes ({name})', [*own, *_tables(), _vortex('one', 0.0)], _still(), geometry,
                        _RADIUS / 5.0, 'slab') for name, own in sources.items()}


def _check_marks(results_by_name):
    from ...model.validate import validate
    from .definition_vortices import moves_vortices
    from .vortex_pinning import PinSites
    from .vortices import FilmVortices
    checks, typed = SubChecks(), results_by_name['typed']
    tables = {name: [results.result(_PHYSICS, feature)['rows'] for feature in ('list', 'flow')]
              for name, results in results_by_name.items()}
    checks.add('same_flow', tables['typed'] == tables['drawn'], [rows[1][0][:4] for rows in tables.values()])
    quanta = [row[4] for row in tables['typed'][0] if row[0] == 'current']
    checks.add('quanta', sorted(quanta) == sorted(_HOLE_QUANTA), quanta)
    checks.add_relative('circulation', _cell(typed, 'flow', 'circulation_quanta'), sum(_HOLE_QUANTA) + 1, 1e-12)

    # refused when the film is known: one FilmVortices per try on the film of the first run
    solver, edges = typed.session.physics[_PHYSICS], _film_flow(typed).edges
    film = SimpleNamespace(label='film', static_space=solver.static_space, n_grid_elements=solver.n_grid_elements,
                           **dict.fromkeys(('set_background_velocity', 'add_static_potential', 'add_linear_term'),
                                           lambda *given: None))
    centre, r = 0.5 * _PITCH * (1 + 1j), 0.15 * _RADIUS

    def refuses(name, words, *calls):
        vortices = FilmVortices(film)
        try:
            for method, *given in calls:
                method(vortices, name, *given)
            vortices._place()
        except ValueError as error:
            checks.add(name, words in str(error), str(error))
        else:
            checks.add(name, False, 'accepted')

    def pins(vortices, name, place, radius):
        vortices.add_pins(name, _typed(place), radius=radius, strength=('depth', 1e-22))
    marks = FilmVortices.add_hole_currents_at
    refuses('mark_on_the_film', 'lies on the film', (marks, _typed(0.0), [1]))
    refuses('mark_outside', 'does not lie in a hole', (marks, _typed(1.05 * _RADIUS), [1]))
    refuses('two_marks', 'the same hole', (marks, _typed([centre, centre + 0.5 * r]), [1, 1]))
    refuses('site_in_a_hole', 'does not lie on the film', (pins, centre, _PIN))
    refuses('site_over_an_edge', 'reaches over the edge', (pins, centre + r + 0.5 * _PIN, _PIN))
    refuses('site_as_small_as_a_core', 'vortex core', (pins, 0.0, _CORE))
    checks.add('edge_lines', len(edges.holes) == 4, len(edges.holes))
    checks.add_raises('overlap', lambda: PinSites(_typed([0.0, 1.9 * _PIN]), _PIN, 1e-22))
    checks.add('touching_sites', len(PinSites(_typed([0.0, 2.0 * _PIN]), _PIN, 1e-22)) == 2)
    # many sites of very different size: the one with the nearest rim, against the plain search
    random = np.random.default_rng(1)
    centres, radii = 1e-6 * (np.arange(40) % 8 + 1j * (np.arange(40) // 8)), 10.0 ** random.uniform(-9.0, -6.4, 40)
    points = 1e-6 * (random.uniform(-1.0, 9.0, 500) + 1j * random.uniform(-1.0, 6.0, 500))
    found, distance = PinSites(_typed(centres), radii, 1e-22).nearest(np.array(_typed(points)))
    plain = np.abs(points[:, None] - centres)
    checks.add('nearest_site', np.array_equal(found, (plain - radii).argmin(axis=1)))
    checks.add_error('nearest_distance', float(np.abs(distance - plain[np.arange(500), found]).max()) / 1e-6, 1e-9)

    # refused before the run
    def model(*features):
        return _spec('refusals', features, _still(), _ring(), _RADIUS / 5.0, 'ring')

    def errors(*features):
        return ' | '.join(issue.message for issue in validate(model(*features)) if issue.level == 'error')

    def site(**params):
        return FeatureSpec('site', 'pin_site', [], {'positions': _typed(_ORBIT), 'radius': _PIN, **params})

    def motion(**params):
        return FeatureSpec('path', 'vortex_motion', [], {'duration': 1e-3, **params})
    one, rough = _vortex('one', _ORBIT, 1e-6), {'critical_velocity': 0.01}
    for name, words, features in (
            ('no_strength', 'exactly one of', [site()]),
            ('two_strengths', 'exactly one of', [site(depth=1e-22, critical_velocity=0.01)]),
            ('zero_depth', 'holds nothing', [site(depth=0.0)]),
            ('no_radius', 'radius', [FeatureSpec('site', 'pin_site', [], {'positions': _typed(_ORBIT),
                                                                          'depth': 1e-22})]),
            ('wide_capture', 'larger than radius', [site(depth=1e-22, capture_radius=2.0 * _PIN)]),
            ('pushing_site_with_a_vortex', 'cannot hold one', [site(depth=-1e-22, occupied_quanta=1)]),
            ('thicker_site_with_a_vortex', 'cannot hold one', [site(thickness_change=1e-10, occupied_quanta=1)]),
            ('pair_narrower_than_capture', 'Lower it to', [motion(pair_velocity=0.5, capture_distance=3e-8)]),
            ('no_earlier_run', 'does not exist', [FeatureSpec('left', 'earlier_vortices', [],
                                                              {'start_from': 'no_such_folder'})]),
            ('drawn_and_earlier', 'the same ones twice', [one, FeatureSpec('left', 'earlier_vortices', [],
                                                                           {'start_from': 'no_such_folder'})]),
            ('nucleation_without_speed', 'needs release_velocity', [one, motion(edge_nucleation=True)]),
            ('two_surfaces', 'has one surface_pinning', [one, motion(), FeatureSpec('a', 'surface_pinning', [], rough),
                                                         FeatureSpec('b', 'surface_pinning', [], rough)]),
            ('marked_twice', 'marked twice', [FeatureSpec('current', 'persistent_current', ['post'],
                                                          {'positions': _typed(0.0)})]),
            ('no_mark', 'marks no hole', [FeatureSpec('current', 'persistent_current')]),
            ('missing_quanta', '1 entries for 2', [FeatureSpec('current', 'persistent_current', [], {
                'positions': _typed([0.0, 1e-6]), 'quantum_numbers': [1]})]),
            ('half_a_quantum', 'whole numbers', [FeatureSpec('current', 'persistent_current', [], {
                'positions': _typed(0.0), 'quantum_numbers': [0.5]})]),
            ('nothing_moves', 'no vortex to move', [site(depth=1e-22), motion()])):
        found = errors(*features)
        checks.add(name, words in found, found)
    accepted = [[motion(pair_velocity=0.5)], [site(depth=1e-22, occupied_quanta=1), motion()],
                [_current(3), motion(release_velocity=0.01)],
                [one, site(thickness_change=-1e-10), FeatureSpec('rough', 'surface_pinning', [], rough), motion()]]
    found = [errors(*features) for features in accepted]
    checks.add('accepted', not any(found), found)
    checks.add('motion_counts', [moves_vortices(model(*features).physics[0]) for features in
                                 (*accepted, [one], [site(depth=1e-22), motion()])] == [True] * 4 + [False] * 2)
    return checks.result()


PINNING_CASES = (
    SelfTestCase(
        'superfluid_film_pinning_sites', 'Superfluid film: vortices on pinning sites',
        'Sites around a hole with a current, their strength given in three ways: the pin table against closed '
        'forms, one vortex torn off by 1.1 times the critical flow and caught by the next site, one that goes '
        'around a site that pushes, a constant energy balance; with friction the places of rest at half and 0.9 of '
        'the critical flow, both senses; no solves beyond those of a run without pins.',
        _site_specs, _check_sites),
    SelfTestCase(
        'superfluid_film_vortex_release', 'Superfluid film: holes and edges that release vortices',
        'A hole whose current is above the release velocity with 3 quanta and below with 2 lets one go, once, a '
        'disk with 4 quanta on a site lets one of the opposite sense in, which takes one of them away; films that '
        'start without vortices; work, energies and angular momentum in closed form, constant energy balance, also '
        'when a vortex reaches the hole or the outer edge. The last quantum of a hole stays. A vortex circles in a '
        'wide site at the known rate. A run that goes on from a snapshot repeats itself, one that starts from what '
        'another left goes on as one run; stopped runs and other films are refused.',
        _release_specs, _check_release),
    SelfTestCase(
        'superfluid_film_pins_and_waves', 'Superfluid film: waves shake a pinned vortex loose',
        'A standing wave on a square frees the vortex on a site in its middle at the time its flow passes the '
        'critical one, and it is caught again: constant energy balance with the work of the wave; a second film beside '
        'it with an opposite vortex shows the mirrored path. A flow of 0.5 m/s makes one pair above pair_velocity: '
        'place, sense, 48 nm, energy and how friction opens it. A rough surface '
        'holds a pair of vortices drifting 10 % below its critical velocity and lets one 10 % above it pass; share '
        'held on a way dx: 1 - exp(-dx / L). A held vortex and one of the opposite sense destroy each other.',
        _wave_specs, _check_waves),
    SelfTestCase(
        'superfluid_film_vortex_thick_disk', 'Superfluid film: a vortex beside a thicker part of the film',
        'A potential makes a disk of the film thicker, as helium in a wide hole does: drift and energy of a vortex '
        'beside it and in its middle against the series of a dielectric cylinder; it pushes the vortex away without'
        ' any pinning feature. Speed along the edge line on a film of varying thickness.',
        _thick_specs, _check_thick),
    SelfTestCase(
        'superfluid_film_vortex_marks', 'Superfluid film: currents around the holes of an array, refused pins',
        'Currents around 2 x 2 holes marked by positions give the same flow as marked by drawn posts; marks on the '
        'film, outside it and two in one hole, sites that overlap, touch an edge, have no or two strengths or push '
        'away the vortex they should hold, and settings that contradict each other are refused.',
        _mark_specs, _check_marks),
)
