"""Self-test of single vortices on the film of a round body: energy, speed and motion against exact maps (even film on a
disk on a post, sphere), a vortex that drifts to a rim and stays there, one lost to the post, and its rims as traps."""
# D even, W = E / (kappa^2 D / 4 pi), a0: core radius.
#   disk of radius R and height c on a post of radius a: the film is a plane disk of radius b = (R^2 / a) exp(c / R) at
#   w = r (top), R exp(depth / R) (side), b a / r (underside):   W = ln((b^2 - w^2) (r / w) / (b a0)), pairs -2 n_i n_j
#   ln(|z1 -
#   z2| b / |b^2 - z1 z2*|), a current of c quanta 2 c n ln(b / w) + c^2 ln(b / a0)
#   sphere of radius Q, a pair +- at the angle g: 2 ln(2 Q sin(g / 2) / a0), speed kappa cot(g / 2) / (4 pi Q); friction
#   a:
#   cos(g / 2) grows as exp(a kappa t / (4 pi Q^2)), they meet when it is 1
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_FILM, _CORE, _FRICTION = 'film', 1e-10, 0.05
_DISK, _POST, _HEIGHT, _BELOW = 2e-6, 0.6e-6, 0.5e-6, 0.4e-6              # R, a, c and the post under the disk [m]
_START = (0.8e-6, 30.0)                                                  # radius [m] and angle [deg] of the vortex


def _specs() -> dict:
    top = _BELOW + _HEIGHT
    features = [
        FeatureSpec('coating', 'film', ['disk'], {'alpha_vdw': 2.6e-24}),
        FeatureSpec('dry', 'uncoated_solid', ['post']),
        FeatureSpec('vortex', 'vortex', [], {'positions': [[_START[0], top]], 'angles': [_START[1]]}),
        FeatureSpec('list', 'vortex_table'), FeatureSpec('flow', 'flow_table'), FeatureSpec('traps', 'trap_table'),
        FeatureSpec('curve', 'vortex_energy_curve'),
        FeatureSpec('motion', 'vortex_motion', [], {'friction': _FRICTION, 'duration': 0.08, 'samples': 8})]
    return {'disk': ModelSpec(
        title='Self-test: a vortex on a disk on a post', domain=DomainSpec(size_x=1.2 * _DISK, size_y=1.5 * top),
        geometry=[GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _POST, 'y1': _BELOW}),
                  GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': _BELOW, 'x1': _DISK, 'y1': top})],
        physics=[PhysicsSpec(_FILM, 'superfluid_film_axisymmetric', features=features, settings={
            'helium_properties': 'typed', 'helium_density': 145.0, 'helium_surface_tension': 3.5e-4,
            'superfluid_fraction': 1.0, 'temperature': 0.5, 'gravity': 0.0, 'mean_thickness': 10e-9})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=8e-8,
                         size_points=[[_DISK, height, 1.5e-8] for height in (_BELOW, top)])],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))}


def _rows(results, feature) -> list:
    table = results.result(_FILM, feature)
    return [dict(zip(table['columns'], row)) for row in table['rows']]


def _check(results):
    checks, results = SubChecks(), results['disk']
    _check_run(checks, results)
    vortices = results.session.physics[_FILM].vortices
    _check_even(checks, vortices.film(0))
    _check_uneven(checks, vortices)
    _check_sphere(checks)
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
    own = RoundVortices(film, [film.at_arc(0.1e-6)], [0.0], [1], [1])
    before = own.around_edges()
    motion = RoundMotion(film, 0.2, 0.0, _CORE, 2.0 * _CORE, {})
    motion.run(own, np.array([0.0, 0.05]))
    checks.add('lost_to_the_post', [where for _, where, _ in own.lost] == ['edge'] and before == [1, 0]
               and own.around_edges() == [0, 0])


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
        'with a current around the post, against the exact map; a pair on a sphere: energy, speed, time of meeting. '
        'One near the post is lost to it.',
        _specs, _check),
)
