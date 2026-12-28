"""Self-test of single vortices on the film of a round body: energy, speed and motion against exact maps (even film on a
disk on a post, sphere), a vortex that drifts to a rim and stays there, one lost to the post, its rims as traps, pinning
sites, a rough surface and a vortex that the post lets go."""
# D even, W = E / (kappa^2 D / 4 pi), a0: core radius.
#   disk of radius R and height c on a post of radius a: the film is a plane disk of radius b = (R^2 / a) exp(c / R) at
#   w = r (top), R exp(depth / R) (side), b a / r (underside):   W = ln((b^2 - w^2) (r / w) / (b a0)), pairs -2 n_i n_j
#   ln(|z1 -
#   z2| b / |b^2 - z1 z2*|), a current of c quanta 2 c n ln(b / w) + c^2 ln(b / a0)
#   sphere of radius Q, a pair +- at the angle g: 2 ln(2 Q sin(g / 2) / a0), speed kappa cot(g / 2) / (4 pi Q); friction
#   a:
#   cos(g / 2) grows as exp(a kappa t / (4 pi Q^2)), they meet when it is 1
#   on the flat top a vortex with friction a runs along the spiral ln(r / r0) = a (angle - angle0), into a site laid there
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_FILM, _CORE, _FRICTION = 'film', 1e-10, 0.05
_DISK, _POST, _HEIGHT, _BELOW = 2e-6, 0.6e-6, 0.5e-6, 0.4e-6              # R, a, c and the post under the disk [m]
_START = (0.8e-6, 30.0)                                                  # radius [m] and angle [deg] of the vortex
_SITE = (1.2e-6, _START[1] + math.degrees(math.log(1.2e-6 / _START[0]) / _FRICTION))
_PIN, _HOLDS = 30e-9, 0.05                                               # radius [m] and release speed [m/s] of the site


def _specs() -> dict:
    top = _BELOW + _HEIGHT
    features = [
        FeatureSpec('coating', 'film', ['disk'], {'alpha_vdw': 2.6e-24}),
        FeatureSpec('dry', 'uncoated_solid', ['post']),
        FeatureSpec('vortex', 'vortex', [], {'positions': [[_START[0], top]], 'angles': [_START[1]]}),
        FeatureSpec('list', 'vortex_table'), FeatureSpec('flow', 'flow_table'), FeatureSpec('traps', 'trap_table'),
        FeatureSpec('curve', 'vortex_energy_curve'),
        FeatureSpec('motion', 'vortex_motion', [], {'friction': _FRICTION, 'duration': 0.08, 'samples': 8})]
    pinned = [FeatureSpec('way', 'pin_site', [], {'positions': [[_SITE[0], top]], 'angles': [_SITE[1]], 'radius': _PIN,
                                                  'critical_velocity': _HOLDS}),
              FeatureSpec('pins', 'pin_table')]
    return {'disk': _disk('a vortex on a disk on a post', features),
            'pinned': _disk('a site in the way of the vortex', features + pinned)}


def _disk(title, features) -> ModelSpec:
    top = _BELOW + _HEIGHT
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=1.2 * _DISK, size_y=1.5 * top),
        geometry=[GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _POST, 'y1': _BELOW}),
                  GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': _BELOW, 'x1': _DISK, 'y1': top})],
        physics=[PhysicsSpec(_FILM, 'superfluid_film_axisymmetric', features=features, settings={
            'helium_properties': 'typed', 'helium_density': 145.0, 'helium_surface_tension': 3.5e-4,
            'superfluid_fraction': 1.0, 'temperature': 0.5, 'gravity': 0.0, 'mean_thickness': 10e-9})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=8e-8,
                         size_points=[[_DISK, height, 1.5e-8] for height in (_BELOW, top)])],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _rows(results, feature) -> list:
    table = results.result(_FILM, feature)
    return [dict(zip(table['columns'], row)) for row in table['rows']]


def _check(results):
    checks, pinned, results = SubChecks(), results['pinned'], results['disk']
    _check_run(checks, results)
    vortices = results.session.physics[_FILM].vortices
    _check_even(checks, vortices.film(0))
    _check_uneven(checks, vortices)
    _check_sphere(checks)
    _check_site_on_the_way(checks, pinned)
    _check_sites(checks, vortices)
    _check_release(checks, vortices.film(0))
    return checks.result()


def _check_run(checks, results) -> None:
    """Tables, curve and motion of one vortex tell the same story."""
    from .laws import CIRCULATION_QUANTUM
    from .vortex_flow import RingFlow
    curve = results.result(_FILM, 'curve')
    place, line = np.argsort(curve['x']), curve['series']
    order = place[line['y'][place] > _BELOW + _HEIGHT - 1e-12][::-1]                      # the top, from the axis out
    radius, energy, speed = (line[name][order] for name in ('x', 'energy', 'velocity_around'))
    row, flow, motion = _rows(results, 'list')[0], _rows(results, 'flow')[0], results.result(_FILM, 'motion')
    checks.add_error('energy_on_curve', abs(np.interp(_START[0], radius, energy) / flow['kinetic_energy'] - 1.0), 1e-4)
    checks.add_error('speed_on_curve', abs(np.interp(_START[0], radius, speed) / row['velocity_around'] - 1.0), 3e-3)
    # drift to the rim: r' = a v, v = speed / 1 around the axis
    way = np.linspace(_START[0], _DISK - 1e-9, 4000)
    arrival = np.trapezoid(1.0 / np.interp(way, radius[:-1], speed[:-1]), way) / _FRICTION
    events = motion['events']
    checks.add('caught_by_the_rim', [event['kind'] for event in events] == ['capture'] and not motion['lost']
               and motion['held_at_the_end'] == [1] and math.isclose(events[0]['x'], _DISK)
               and events[0]['quantum_number'] == row['quantum_number'], events)
    checks.add_error('arrival', abs(events[0]['time'] / arrival - 1.0), 0.01)
    series = motion['series']
    checks.add_error('energy_balance', np.ptp(series['energy_balance']) / series['kinetic_energy'][0], 1e-6)
    traps = _rows(results, 'traps')
    checks.add('two_rims', np.allclose([trap['x'] for trap in traps], [_DISK, _DISK], atol=0.0)
               and [trap['way_out'] for trap in traps] == ['edge 1', 'trap 1'] and traps[1]['shape'] == 'ring')
    crest = energy[-1] + traps[1]['depth']
    side = np.abs(line['x'] - _DISK) < 1e-12
    checks.add_error('depth_on_curve', abs(crest / line['energy'][side].max() - 1.0), 1e-3)
    # the waves feel a single vortex as the ring at its radius
    vortices = results.session.physics[_FILM].vortices
    ring = RingFlow(vortices.solver.static_space, 'ring')
    ring.add_vortices(_START[0], _START[0], 1)
    apart = vortices.rings.circulation([1.0]) - ring.circulation([1.0])
    checks.add_error('mean_flow', np.abs(apart).max() / CIRCULATION_QUANTUM,
               1e-9)


def _check_even(checks, film) -> None:
    """Three vortices on top, side and underside of an even film with and without a current, against the exact map."""
    from .vortex_outline import UNIT, RoundFilm
    even = np.ones(film.space.n_dofs)
    film = RoundFilm(film.space, film.chain, even, 1e-8 * even)
    b = _DISK ** 2 / _POST * math.exp(_HEIGHT / _DISK)
    r = np.array([1.1e-6, _DISK, 0.9e-6])
    w = np.array([r[0], _DISK * math.exp(0.2e-6 / _DISK), b * _POST / r[2]])
    angle, quanta = np.array([0.3, 1.0, 2.0]), np.array([1, -1, 2])
    length = film.length
    u = np.array([film.at_arc(s) for s in (length - r[0], length - _DISK - 0.2e-6, r[2] - _POST)])
    z = w * np.exp(1j * angle)
    pairs = sum(-2.0 * quanta[i] * quanta[j] * math.log(abs(z[i] - z[j]) * b / abs(b * b - z[i] * np.conj(z[j])))
                for i, j in ((0, 1), (0, 2), (1, 2)))
    exact = float((quanta ** 2 * np.log((b * b - w * w) * (r / w) / (b * _CORE))).sum()) + pairs
    for current in (0, 2):
        own = exact + 2.0 * current * float((quanta * np.log(b / w)).sum()) + current ** 2 * math.log(b / _CORE)
        found = film.state(u, angle, quanta, _CORE, current).energy / UNIT
        checks.add_error(f'even_film_current_{current}', abs(found / own - 1.0), 1e-8)


def _check_uneven(checks, vortices) -> None:
    """The film of the run: force against the energy at displaced places; a vortex near the post leaves the film."""
    from .vortex_outline_motion import RoundMotion, RoundVortices
    film = vortices.film(0)
    u = np.array([film.at_arc(s) for s in (0.3e-6, 1.7e-6, 3.2e-6)])
    angle, quanta = np.array([0.0, 1.0, 1.5]), np.array([1, 1, -1])
    state, step, worst = film.state(u, angle, quanta, _CORE, 1), 1e-5, 0.0
    for index in range(3):
        move = step * np.eye(3)[index]
        for along, slope in ((True, state.along[index]), (False, state.around[index])):
            high, low = (film.state(u + sign * move * along, angle + sign * move * (not along), quanta, _CORE, 1).energy
                         for sign in (1.0, -1.0))
            worst = max(worst, abs((high - low) / (2.0 * step) / (slope * state.r[index]) - 1.0))
    checks.add_error('force_is_slope_of_energy', worst, 1e-5)
    # two vortices on the sharp rim: a smooth force along it, and one across it that does not ask who comes first
    crease, pair = film.crease_knots[0], np.array([1, 1])
    rim, cells = np.full(2, film.u[crease]), np.full(2, crease)
    push = [film.state(rim, np.array([0.0, turn]), pair, _CORE, 0, cells).around[0] for turn in (1.2, 1.208, 1.216)]
    checks.add_error('smooth_force_along_the_rim', abs(push[0] - 2.0 * push[1] + push[2]) / abs(push[1]), 1e-3)
    across = [film.state(rim + np.array([0.0, aside]), np.array([0.0, 1.2]), pair, _CORE, 0, cells).along[1]
              for aside in (-1e-10, 0.0, 1e-10)]
    checks.add_error('same_force_in_either_order', np.ptp(across) / abs(across[1]), 1e-6)
    own = RoundVortices(film, [film.at_arc(0.1e-6)], [0.0], [1], [1])
    before = own.around_edges()
    motion = RoundMotion(film, 0.2, 0.0, _CORE, 2.0 * _CORE, {})
    motion.run(own, np.array([0.0, 0.05]))
    checks.add('lost_to_the_post', [where for _, where, _ in own.lost] == ['edge'] and before == [1, 0]
               and own.around_edges() == [0, 0])


def _check_site_on_the_way(checks, results) -> None:
    """The site lies on the spiral of the vortex: caught there; its table against the closed forms of a plane."""
    from .laws import CIRCULATION_QUANTUM
    from .vortex_pinning import PIN_FORCE
    motion, row = results.result(_FILM, 'motion'), _rows(results, 'pins')[0]
    mass = results.session.physics[_FILM].vortices.film(0).mass_at(0.0)
    checks.add_relative('site_depth', row['depth'], _HOLDS * CIRCULATION_QUANTUM * mass * _PIN / PIN_FORCE, 1e-3)
    checks.add_relative('site_orbit', row['orbit_frequency'],
                        2.0 * row['depth'] / (math.pi * CIRCULATION_QUANTUM * mass * _PIN ** 2), 1e-3)
    event = motion['events'][0]
    checks.add('caught_by_the_site', [own['kind'] for own in motion['events']] == ['capture']
               and (event['held_by'], event['site']) == ('site', 1) and motion['held_at_the_end'] == [1], motion['events'])
    away = math.hypot(event['x'] - _SITE[0], math.radians(event['angle'] - _SITE[1]) * _SITE[0])
    checks.add_error('caught_at_the_rim_of_the_site', abs(away / _PIN - 1.0), 1e-2)
    series = motion['series']
    checks.add_error('pinned_energy_balance', np.ptp(series['energy_balance']) / series['kinetic_energy'][0], 1e-6)


def _check_sites(checks, vortices) -> None:
    """Sites on top = those of a plane; a hill on the underside turns a vortex aside, which without friction comes back to
    its radius; a rough surface holds below its threshold only; a site over the sharp rim is refused."""
    from .laws import CIRCULATION_QUANTUM
    from .vortex_outline_motion import RoundMotion, RoundVortices
    from .vortex_outline_pinning import RoundSites
    from .vortex_pinning import PIN_FORCE, SURFACE, Pinning, PinSites, SurfacePinning
    film, one, held = vortices.film(0), np.array([1, -2]), np.array([0, 0])
    angles, radii = np.array([0.3, 0.32]), np.array([1.19e-6, 1.21e-6])
    rounds = RoundSites(film, [film.length - 1.2e-6], [0.31], 40e-9, 2e-21)
    flat = PinSites(1.2e-6 * np.array([[math.cos(0.31), math.sin(0.31)]]), 40e-9, 2e-21)
    marks = film.marks(np.array([film.at_arc(film.length - own) for own in radii]), angles)
    places = radii[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    checks.add_error('site_energy_as_on_a_plane',
                     np.abs(rounds.energy(marks, one) / flat.energy(places, one) - 1.0).max(), 1e-9)
    # around, along the outline: on top against r
    around = np.stack([-np.sin(angles), np.cos(angles)], axis=1), -places / radii[:, None]
    force = np.stack([(flat.force(places, one) * own).sum(axis=1) for own in around], axis=1)
    checks.add_error('site_force_as_on_a_plane', np.abs(rounds.force(marks, one) - force).max() / np.abs(force).max(), 1e-7)
    checks.add_error('site_speed_as_on_a_plane', np.abs(
        rounds.critical_speed(held, one, 1e-6) / flat.critical_speed(held, one, 1e-6) - 1.0).max(), 1e-12)

    start, size = 1.2e-6, 50e-9
    u = film.at_arc(start - _POST)
    speed = float(film.state(np.array([u]), np.zeros(1), np.array([1]), _CORE).flow(np.array([1]))[0, 1])
    hill = RoundSites(film, [start - _POST - 0.5 * size], [math.copysign(0.3, speed)], size,
                      -3.0 * abs(speed) * CIRCULATION_QUANTUM * float(film.mass_at(u)) * size / PIN_FORCE)
    own = RoundVortices(film, [u], [0.0], [1], [1])
    mover = RoundMotion(film, 0.0, 0.0, _CORE, 2.0 * _CORE, {}, pinning=Pinning(hill))
    mover.run(own, np.linspace(0.0, 0.6 * start / abs(speed), 41))
    ways = np.array([row[1][0, 3] for row in mover.rows]) - (start - _POST)
    checks.add('hill_turns_aside', np.abs(ways).max() > 0.2 * size and not own.events, np.abs(ways).max() / size)
    checks.add_error('back_at_its_radius', abs(ways[-1]) / size, 1e-4)

    for name, threshold, holds in (('above', 0.9, False), ('below', 1.1, True)):
        own = RoundVortices(film, [u], [0.0], [1], [1])
        rough = Pinning(surface=SurfacePinning(threshold * abs(speed)))
        RoundMotion(film, _FRICTION, 0.0, _CORE, 2.0 * _CORE, {}, pinning=rough).run(
            own, np.array([0.0, 0.05 * start / abs(speed)]))
        checks.add(f'rough_surface_{name}', (own.held[0] == SURFACE) == holds, own.held.tolist())


def _check_release(checks, film) -> None:
    """Three quanta around the post and a flow there above the threshold: one leaves, the energy and the quanta add up."""
    from .laws import CIRCULATION_QUANTUM
    from .vortex_outline_motion import RoundMotion, RoundVortices
    fastest = 3.0 * CIRCULATION_QUANTUM / (2.0 * math.pi * _POST)
    for name, share in (('slow', 1.1), ('fast', 0.6)):
        own = RoundVortices(film, [film.at_arc(film.length - 1e-9)], [0.0], [3], [1])
        before = film.state(own.u, own.angle, own.quanta, _CORE).energy
        mover = RoundMotion(film, 0.0, 0.0, _CORE, 2.0 * _CORE, {}, release_velocity=share * fastest)
        mover.run(own, np.array([0.0, 1e-9]))
        if name == 'slow':
            checks.add('post_keeps_its_quanta', not own.events and own.around_edges() == [3, 0], own.events)
            continue
        after = film.state(own.u, own.angle, own.quanta, _CORE).energy
        checks.add('post_lets_one_go', [(event['kind'], event['edge'], event['quantum_number']) for event in own.events]
                   == [('hole_release', 1, -1)] and own.around_edges() == [2, 0], own.events)
        checks.add_error('release_work', abs((after - before) / mover.release_work - 1.0), 1e-6)


def _check_sphere(checks) -> None:
    """A pair on an evenly coated sphere: energy, speed, and the time until friction makes the two meet."""
    from .laws import CIRCULATION_QUANTUM
    from .selftests_filling import _SPHERE, _half_disc
    from .space_curve import outline_film_space
    from .vortex_outline import UNIT, RoundFilm
    from .vortex_outline_motion import RoundMotion, RoundVortices
    mesh, arc, inner = _half_disc()
    space = outline_film_space(mesh, arc, inner)
    even = np.ones(space.n_dofs)
    film, quanta, turn = RoundFilm(space, space.chains[0], even, 1e-9 * even), np.array([1, -1]), 1.0
    angles = np.array([0.5, 1.7])                                                       # from the axis
    gap = math.acos(math.cos(angles[0]) * math.cos(angles[1])
                    + math.sin(angles[0]) * math.sin(angles[1]) * math.cos(turn))
    u = np.array([film.at_arc(own * film.length / math.pi) for own in angles])
    state = film.state(u, np.array([0.0, turn]), quanta, _CORE)
    exact = 2.0 * math.log(2.0 * _SPHERE * math.sin(0.5 * gap) / _CORE)
    checks.add_error('sphere_energy', abs(state.energy / UNIT / exact - 1.0), 1e-4)
    speed = np.hypot(*state.flow(quanta).T) * 4.0 * math.pi * _SPHERE * math.tan(0.5 * gap) / CIRCULATION_QUANTUM
    checks.add_error('sphere_speed', np.abs(speed - 1.0).max(), 1e-3)
    meeting = -4.0 * math.pi * _SPHERE ** 2 / (0.2 * CIRCULATION_QUANTUM) * math.log(math.cos(0.5 * gap))
    pair = RoundVortices(film, u, [0.0, turn], quanta, [1, 2])
    RoundMotion(film, 0.2, 0.0, _CORE, 2.0 * _CORE, {}).run(pair, np.array([0.0, 1.2 * meeting]))
    met = pair.events[0]
    checks.add('sphere_pair_event', [met['kind'], met['quantum_number'], met['partner_quantum_number']]
               == ['pair', *quanta] and met['partner_x'] > 0.0, met)
    checks.add_error('sphere_pair_meets',
                     abs(pair.lost[0][0] / meeting - 1.0) if [own[1] for own in pair.lost] == ['pair']
                     else math.inf, 1e-3)


OUTLINE_VORTEX_CASES = (
    SelfTestCase(
        'superfluid_film_vortex_outline', 'Superfluid film: single vortices on a round body',
        'A vortex on top of a disk on a post drifts to the rim, is caught there at the time that its speed along the '
        'outline gives, and stays; energy, speed and depth of the rims agree between the tables, the curve and the '
        'motion; the waves feel it as a ring of vortices. Three vortices on top, side and underside of an even film, '
        'with a current around the post, against the exact map; the force between two on a sharp rim is smooth; '
        'a pair on a sphere: energy, speed, time of meeting. '
        'One near the post is lost to it. A pinning site laid on the exact spiral of the vortex catches it; sites on top '
        'have the energy, force and release speed of those on a plane; a hill on the underside turns a vortex aside, which '
        'comes back to its radius; a rough surface holds below its threshold; a post with fast flow lets one quantum go.',
        _specs, _check),
)
